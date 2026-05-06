use std::net::UdpSocket;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use laser_protocol::point::LaserPoint;
use laser_protocol::wire::{self, MsgType, PacketHeader};
use laser_protocol::DEFAULT_PORT;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowAttributes, WindowId};

const W: u32 = 800;
const H: u32 = 800;
const WALL_Z: f32 = 2.5;
const SOURCE: [f32; 3] = [0.0, -1.2, -1.0];
const DISPLAY_BUF: usize = 4096;
// Up to ~3 vertices per laser point (one triangle for each consecutive
// pair, source vertex shared). With DISPLAY_BUF = 4096 points, we may
// emit up to ~12k triangle vertices per frame.
const MAX_LASER_VERTS: usize = DISPLAY_BUF * 3;
// Laser beams extend this far past the conceptual wall — long enough to
// pass the camera when a beam is aimed at it.
const BEAM_LEN: f32 = 50.0;
// Offscreen HDR render target. 16-bit float per channel = ~64K dynamic
// range, plenty for our additive scene. Tone-mapping happens in a
// post-process pass that reads from this texture.
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
// Intermediate target between the tonemap pass and the FXAA pass. Tonemap
// outputs gamma-corrected values; FXAA needs a sampleable texture in
// perceptual space (luma comparisons) — exactly what Rgba8Unorm holding
// post-gamma values gives us. Surface format would also work but is
// platform-dependent; pinning to Rgba8Unorm keeps the AA pass portable.
const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    inv_vp: [[f32; 4]; 4],
    cam_pos: [f32; 4],  // .w = time
    source: [f32; 4],   // .w = turbulence strength
    params: [f32; 4],   // .x = fog_density, .z = wall_z
    sl_apex: [f32; 4],   // searchlight 1 (diffuse): apex xyz, .w = half-angle
    sl_axis: [f32; 4],   // searchlight 1: unit axis xyz, .w = length
    sl_color: [f32; 4],  // searchlight 1: rgb, .a = intensity
    sl2_apex: [f32; 4],  // searchlight 2 (sharp): apex xyz, .w = half-angle
    sl2_axis: [f32; 4],  // searchlight 2: unit axis xyz, .w = length
    sl2_color: [f32; 4], // searchlight 2: rgb, .a = intensity
    sl3_apex: [f32; 4],  // searchlight 3 (wide blue, horizontal): apex xyz, .w = half-angle
    sl3_axis: [f32; 4],  // searchlight 3: unit axis xyz, .w = length
    sl3_color: [f32; 4], // searchlight 3: rgb, .a = intensity
    sl4_apex: [f32; 4],  // searchlight 4 (donut): apex xyz, .w = OUTER half-angle
    sl4_axis: [f32; 4],  // searchlight 4: unit axis xyz, .w = length
    sl4_color: [f32; 4], // searchlight 4: rgb, .a = intensity
    sl4_inner: [f32; 4], // searchlight 4: .x = INNER half-angle (rest reserved)
    vp: [[f32; 4]; 4],   // forward view-projection (used by the laser pipeline)
}

// Vertex format for the laser triangle pipeline. Each consecutive pair of
// unblanked laser points emits one triangle (source, P_i, P_{i+1}) — the
// surface the laser sweeps in 3D between two scanner positions.
//
// `bary` is the per-vertex barycentric weight, used in the fragment shader
// to make triangle EDGES bright and INTERIORS dim. Without this, every
// pixel inside the projected triangle contributes its full color, and
// hundreds of overlapping triangles accumulate to a uniform color wash.
// Vertex 0 (SOURCE):    bary = (1, 0, 0)  → "α slot"
// Vertex 1 (P_i):       bary = (0, 1, 0)  → "β slot"
// Vertex 2 (P_{i+1}):   bary = (0, 0, 1)  → "γ slot"
// In the fragment min(α, β, γ) is small at all 3 edges, large in the
// interior. exp(−k·min) gives bright lines on the edges and dim center.
//
// `vel_comp` is per-point dwell-time / velocity compensation. The galvos
// scan at a constant point rate (one ILDA point per dt). The segment
// length |P_i − P_{i−1}| is therefore proportional to scan velocity, and
// brightness per unit wall area scales as 1/velocity (slow scan → energy
// concentrated; fast scan → energy spread thin). We precompute a
// per-point factor REF_LEN/|ΔP| (clamped) and pass it as a vertex
// attribute. The rasterizer interpolates it across the triangle, so a
// segment that *enters* a corner slowly and *exits* fast brightens
// asymmetrically — matching reality. Blanked points still contribute to
// the velocity calc because they consume one dt of galvo travel time.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LaserVertex {
    pos: [f32; 3],
    color: [f32; 3],
    bary: [f32; 3],
    vel_comp: f32,
}

const SHADER: &str = r#"
struct Uniforms {
    inv_vp: mat4x4<f32>,
    cam: vec4<f32>,
    src: vec4<f32>,
    par: vec4<f32>,
    sl_apex: vec4<f32>,   // searchlight 1: .xyz apex, .w half-angle
    sl_axis: vec4<f32>,   // searchlight 1: .xyz unit axis, .w length
    sl_color: vec4<f32>,  // searchlight 1: .rgb color, .a intensity
    sl2_apex: vec4<f32>,  // searchlight 2: .xyz apex, .w half-angle
    sl2_axis: vec4<f32>,  // searchlight 2: .xyz unit axis, .w length
    sl2_color: vec4<f32>, // searchlight 2: .rgb color, .a intensity
    sl3_apex: vec4<f32>,  // searchlight 3: .xyz apex, .w half-angle
    sl3_axis: vec4<f32>,  // searchlight 3: .xyz unit axis, .w length
    sl3_color: vec4<f32>, // searchlight 3: .rgb color, .a intensity
    sl4_apex: vec4<f32>,  // searchlight 4 (donut): .xyz apex, .w outer half-angle
    sl4_axis: vec4<f32>,  // searchlight 4: .xyz unit axis, .w length
    sl4_color: vec4<f32>, // searchlight 4: .rgb color, .a intensity
    sl4_inner: vec4<f32>, // searchlight 4: .x inner half-angle
    vp: mat4x4<f32>,      // forward view-projection (laser pipeline)
}

@group(0) @binding(0) var<uniform> u: Uniforms;

struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: V;
    o.p = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2(x, y);
    return o;
}

// Closest approach between ray (ro+rd*t, t≥0) and segment (a+e*s, s∈[0,1]).
// Returns vec3(dist², t_on_ray, s_on_segment).
// s: 0.0 = at point a (source), 1.0 = at point b (wall).
fn seg_dsq(ro: vec3<f32>, rd: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let e = b - a;
    let f = ro - a;       // f = ro - a
    let ee = dot(e, e);   // |e|²
    let ed = dot(e, rd);  // e · rd
    let ef = dot(e, f);   // e · (ro - a)
    let df = dot(rd, f);  // rd · (ro - a)
    let dn = ee - ed * ed;
    var s: f32;
    if abs(dn) < 1e-8 { s = clamp(ef / max(ee, 1e-8), 0.0, 1.0); }
    else { s = clamp((ef - ed * df) / dn, 0.0, 1.0); }
    let t = max(s * ed - df, 0.0);
    let d = (a + e * s) - (ro + rd * t);
    return vec3(dot(d, d), t, s);
}

fn hash3(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn hash31s(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn noise3s(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let x0 = mix(mix(hash31s(i), hash31s(i + vec3(1.0, 0.0, 0.0)), w.x),
                 mix(hash31s(i + vec3(0.0, 1.0, 0.0)), hash31s(i + vec3(1.0, 1.0, 0.0)), w.x), w.y);
    let x1 = mix(mix(hash31s(i + vec3(0.0, 0.0, 1.0)), hash31s(i + vec3(1.0, 0.0, 1.0)), w.x),
                 mix(hash31s(i + vec3(0.0, 1.0, 1.0)), hash31s(i + vec3(1.0, 1.0, 1.0)), w.x), w.y);
    return mix(x0, x1, w.z);
}

fn cone_sample_pos(ro: vec3<f32>, rd: vec3<f32>, apex: vec3<f32>, axis: vec3<f32>, len: f32) -> vec3<f32> {
    let tip = apex + axis * len;
    let r = seg_dsq(ro, rd, apex, tip);
    return ro + rd * r.y;
}

fn fog_turb(world_pos: vec3<f32>, time: f32, turb_str: f32) -> f32 {
    let drift = vec3(time * 0.03, time * 0.05, time * -0.02);
    let n1 = noise3s(world_pos * 4.0 + drift);
    let n2 = noise3s(world_pos * 9.0 - drift * 2.0 + vec3(7.3, 3.1, 11.7));
    let n = n1 * 0.6 + n2 * 0.4;
    let sharp = smoothstep(0.2, 0.6, n);
    let density = sharp * sharp * sharp;
    return mix(1.0, density, turb_str);
}

// Searchlight cone parameters: returns (radial, phase*path*falloff).
// - radial: closest distance from view ray to the cone axis, normalized
//           against the cone's expected radius at that s (0 = on axis,
//           1 = on cone surface, >1 = outside).
// - phase*path*falloff: the same Mie phase × volumetric path-length
//   compensation used for laser beams, additionally multiplied by an
//   inverse-square distance falloff along the axis. Physically: a
//   fixed-power cone spreads its energy over a cross-section whose area
//   grows as s², so per-area density drops as 1/s². Without this, the
//   cone would look uniformly bright from apex to tip; with it, the
//   region near the apex is much brighter (more energy per square unit)
//   and the cone fades toward its end.
//   The (1 + s²·k) form keeps the apex finite (would otherwise diverge).
fn cone_params(ro: vec3<f32>, rd: vec3<f32>, apex: vec3<f32>, axis: vec3<f32>,
               half_ang: f32, len: f32) -> vec2<f32> {
    let tip = apex + axis * len;
    let r = seg_dsq(ro, rd, apex, tip);
    let s = r.z;
    let radius_at_s = s * len * tan(half_ang);
    let radial = sqrt(r.x) / max(radius_at_s, 1e-3);
    let cos_a = abs(dot(rd, axis));
    let cos_a2 = cos_a * cos_a;
    let phase = cos_a2 * cos_a2 * 0.9 + 0.1;
    let path = inverseSqrt(max(1.0 - cos_a2, 0.025));
    let falloff = 1.0 / (1.0 + s * s * 8.0);
    return vec2(radial, phase * path * falloff);
}

// Path length of a ray inside a cone's *interior volume* (bounded apex→tip).
// Solves the cone-surface quadratic A·t² + B·t + C = 0 from the implicit
// equation cos²(α)·|v|² = v_axial² with v = ro+t·rd − apex, then clips the
// "inside" interval to:
//   - the ray (t ≥ 0)
//   - the forward axial range (0 ≤ axial(t) ≤ len), excluding the mirror cone
// The interpretation flips with the sign of A:
//   A > 0 (ray more perpendicular than half-angle): inside is between the
//          quadratic's two roots — the standard "ray crosses the cone twice".
//   A < 0 (ray steeper-along-axis than the half-angle): inside is OUTSIDE
//          the roots — the ray is mostly inside the cone, briefly leaving
//          through the surface.
//   A ≈ 0: degenerate, treat linearly.
fn cone_path_len(ro: vec3<f32>, rd: vec3<f32>, apex: vec3<f32>, axis: vec3<f32>,
                 half_ang: f32, len: f32) -> f32 {
    let f = ro - apex;
    let ed = dot(axis, rd);
    let ef = dot(axis, f);
    let df = dot(rd, f);
    let ff = dot(f, f);
    let ca = cos(half_ang);
    let ca2 = ca * ca;
    let A = ca2 - ed * ed;
    let B = 2.0 * (ca2 * df - ef * ed);
    let C = ca2 * ff - ef * ef;

    // Forward axial range: t s.t. 0 ≤ ef + t·ed ≤ len, AND t ≥ 0 (ray).
    var t_lo: f32 = 0.0;
    var t_hi: f32 = 1.0e10;
    if abs(ed) > 1e-6 {
        let ta = -ef / ed;
        let tb = (len - ef) / ed;
        t_lo = max(0.0, min(ta, tb));
        t_hi = max(ta, tb);
    } else if ef < 0.0 || ef > len {
        return 0.0;
    }
    if t_hi <= t_lo { return 0.0; }

    let disc = B * B - 4.0 * A * C;

    // Degenerate A ≈ 0 — linear case
    if abs(A) < 1e-6 {
        if abs(B) < 1e-6 {
            return select(0.0, t_hi - t_lo, C < 0.0);
        }
        let tr = -C / B;
        if B > 0.0 { return max(0.0, min(tr, t_hi) - t_lo); }
        else { return max(0.0, t_hi - max(tr, t_lo)); }
    }

    if disc < 0.0 {
        // No real roots — quadratic has constant sign. A<0 ⇒ always inside,
        // A>0 ⇒ always outside.
        return select(0.0, t_hi - t_lo, A < 0.0);
    }

    let sd = sqrt(disc);
    let r1 = (-B - sd) / (2.0 * A);
    let r2 = (-B + sd) / (2.0 * A);
    let lo = min(r1, r2);
    let hi = max(r1, r2);

    if A > 0.0 {
        // Inside is [lo, hi] ∩ axial range
        return max(0.0, min(hi, t_hi) - max(lo, t_lo));
    } else {
        // Inside is (axial range) \ [lo, hi]
        let total = t_hi - t_lo;
        let hole = max(0.0, min(hi, t_hi) - max(lo, t_lo));
        return total - hole;
    }
}

// Full-screen bloom contribution from a cone. When the cone's axis is aimed
// within its own half-angle of the camera (the camera is "in the beam"),
// every pixel gets brightened by the cone's color — like the lens flare /
// halo you see when a stage spotlight points right at you.
//
// Two factors:
//   alignment: smoothstep(cos(half_ang), 1.0, cos_aim) where cos_aim is
//              how directly the axis points at the camera. 0 at the edge of
//              the emission cone, 1 when perfectly along the axis. Wide
//              cones (low cos(half_ang)) start blooming at wider angles;
//              narrow cones require near-direct alignment.
//   distance:  1 / (1 + d²·k). Falls off with the apex-to-camera distance,
//              so a close, aimed cone produces an intense bloom and a
//              distant one produces a subtle one.
fn cone_bloom(ro: vec3<f32>, apex: vec3<f32>, axis: vec3<f32>, half_ang: f32) -> f32 {
    let to_cam = ro - apex;
    let dist = length(to_cam);
    let dir = to_cam / max(dist, 1e-4);
    let cos_aim = dot(axis, dir);
    let cos_thresh = cos(half_ang);
    let alignment = smoothstep(cos_thresh, 1.0, cos_aim);
    let dist_atten = 1.0 / (1.0 + dist * dist * 0.05);
    return alignment * dist_atten;
}

@fragment fn fs(in: V) -> @location(0) vec4<f32> {
    let ndc = vec4(in.uv * 2.0 - 1.0, 1.0, 1.0);
    let w = u.inv_vp * ndc;
    let ro = u.cam.xyz;
    let rd = normalize(w.xyz / w.w - ro);
    let fog = u.par.x;
    let time = u.cam.w;
    let turb_str = u.src.w;

    // Dark background
    var c = vec3(0.003, 0.003, 0.010);

    // Searchlight 1: diffuse Gaussian falloff.
    let p1 = cone_params(ro, rd, u.sl_apex.xyz, u.sl_axis.xyz, u.sl_apex.w, u.sl_axis.w);
    let d1 = exp(-p1.x * p1.x * 4.0);
    let sp1 = cone_sample_pos(ro, rd, u.sl_apex.xyz, u.sl_axis.xyz, u.sl_axis.w);
    c += u.sl_color.rgb * u.sl_color.a * d1 * p1.y * fog * fog_turb(sp1, time, turb_str);

    // Searchlight 2: smoothstep falloff — hard-edged spotlight.
    let p2 = cone_params(ro, rd, u.sl2_apex.xyz, u.sl2_axis.xyz, u.sl2_apex.w, u.sl2_axis.w);
    let d2 = smoothstep(1.0, 0.85, p2.x);
    let sp2 = cone_sample_pos(ro, rd, u.sl2_apex.xyz, u.sl2_axis.xyz, u.sl2_axis.w);
    c += u.sl2_color.rgb * u.sl2_color.a * d2 * p2.y * fog * fog_turb(sp2, time, turb_str);

    // Searchlight 3: wide blue, horizontal sweep.
    let p3 = cone_params(ro, rd, u.sl3_apex.xyz, u.sl3_axis.xyz, u.sl3_apex.w, u.sl3_axis.w);
    let d3 = exp(-p3.x * p3.x * 1.5);
    let sp3 = cone_sample_pos(ro, rd, u.sl3_apex.xyz, u.sl3_axis.xyz, u.sl3_axis.w);
    c += u.sl3_color.rgb * u.sl3_color.a * d3 * p3.y * fog * fog_turb(sp3, time, turb_str);

    // Searchlight 4: donut (hollow cone).
    let outer_path = cone_path_len(ro, rd, u.sl4_apex.xyz, u.sl4_axis.xyz, u.sl4_apex.w, u.sl4_axis.w);
    let inner_path = cone_path_len(ro, rd, u.sl4_apex.xyz, u.sl4_axis.xyz, u.sl4_inner.x, u.sl4_axis.w);
    let donut_path = max(0.0, outer_path - inner_path);
    // Beer-Lambert (1 − exp(−path·k)) instead of linear path×scale. Linear
    // path makes "tangent" rays — those skimming the cone wall through a
    // long stretch of annular volume — many times brighter than rays that
    // cross perpendicularly through the hole. Side-view of the donut then
    // gets a bright rim and a dim middle, which doesn't match how a real
    // scattering volume looks. Beer-Lambert is the actual physics for
    // light passing through a uniform-density medium: short paths give
    // linear response, long paths saturate. With k=2.0 the rim and middle
    // end up at comparable brightness, killing the rim-band artifact.
    let d4 = (1.0 - exp(-donut_path * 2.0)) * 1.4;
    // Phase depends on the angle between the cone axis and the view ray
    // (Mie scattering is a property of the *light direction*, not the
    // local volume geometry). No 1/sin path factor — donut_path already
    // captures volumetric depth.
    let cos4 = abs(dot(rd, u.sl4_axis.xyz));
    let phase4 = 0.6 + 0.4 * cos4 * cos4;
    let sp4 = cone_sample_pos(ro, rd, u.sl4_apex.xyz, u.sl4_axis.xyz, u.sl4_axis.w);
    c += u.sl4_color.rgb * u.sl4_color.a * d4 * phase4 * fog * fog_turb(sp4, time, turb_str);

    // Full-screen bloom — when a cone is aimed at the camera, the entire
    // image picks up its color. Scaled per cone by an arbitrary factor so
    // the bloom intensity is comparable to the in-cone glow.
    let bloom1 = cone_bloom(ro, u.sl_apex.xyz, u.sl_axis.xyz, u.sl_apex.w);
    c += u.sl_color.rgb * u.sl_color.a * bloom1 * 2.5;
    let bloom2 = cone_bloom(ro, u.sl2_apex.xyz, u.sl2_axis.xyz, u.sl2_apex.w);
    c += u.sl2_color.rgb * u.sl2_color.a * bloom2 * 2.5;
    let bloom3 = cone_bloom(ro, u.sl3_apex.xyz, u.sl3_axis.xyz, u.sl3_apex.w);
    c += u.sl3_color.rgb * u.sl3_color.a * bloom3 * 2.5;

    // Output linear HDR (no tone-mapping or gamma here — that happens in
    // the post-process tonemap pass that reads this Rgba16Float target).
    return vec4(max(c, vec3(0.0)), 1.0);
}
"#;

// Laser triangle pipeline. Each consecutive pair of unblanked laser points
// produces one triangle (source, P_i, P_{i+1}) — the swept surface the
// galvos trace between two scanner positions. We rasterize them with
// additive blending into the same HDR target the scene shader writes to.
// This replaces the in-shader iteration over a beam list, which couldn't
// scale past ~200 beams on integrated GPUs. With rasterization the cost
// is bounded by the (typically small) screen coverage per triangle, not
// by full-screen iteration count.
//
// The vertex shader uses `u.vp` (the forward MVP); the fragment shader is
// trivial — vertex colors are interpolated and output as linear HDR.
const LASER_SHADER: &str = r#"
struct Uniforms {
    inv_vp: mat4x4<f32>,
    cam: vec4<f32>,
    src: vec4<f32>,
    par: vec4<f32>,
    sl_apex: vec4<f32>,  sl_axis: vec4<f32>,  sl_color: vec4<f32>,
    sl2_apex: vec4<f32>, sl2_axis: vec4<f32>, sl2_color: vec4<f32>,
    sl3_apex: vec4<f32>, sl3_axis: vec4<f32>, sl3_color: vec4<f32>,
    sl4_apex: vec4<f32>, sl4_axis: vec4<f32>, sl4_color: vec4<f32>, sl4_inner: vec4<f32>,
    vp: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> u: Uniforms;

// Cheap 3D noise for turbulent fog. Single octave, 8 hash lookups total.
fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let x0 = mix(mix(hash31(i), hash31(i + vec3(1.0, 0.0, 0.0)), w.x),
                 mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), w.x), w.y);
    let x1 = mix(mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), w.x),
                 mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), w.x), w.y);
    return mix(x0, x1, w.z);
}

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) col: vec3<f32>,
    @location(2) bary: vec3<f32>,
    @location(3) vel_comp: f32,
}
struct VOut {
    @builtin(position) p: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) bary: vec3<f32>,
    @location(3) vel_comp: f32,
}

@vertex fn vs(in: VIn) -> VOut {
    var o: VOut;
    o.p = u.vp * vec4(in.pos, 1.0);
    o.col = in.col;
    o.world_pos = in.pos;
    o.bary = in.bary;
    o.vel_comp = in.vel_comp;
    return o;
}

@fragment fn fs(in: VOut) -> @location(0) vec4<f32> {
    // (1) Beer-Lambert attenuation along the laser plane (σ in par.y).
    let sigma = u.par.y;
    let to_frag_from_src = in.world_pos - u.src.xyz;
    let dist = length(to_frag_from_src);
    let beer = exp(-sigma * dist);

    // (2) Edge highlight via barycentric coordinates. Bright on the three
    //     triangle edges (spokes from source, plus the wall-trace line),
    //     dim in the interior — prevents the wash from accumulated
    //     overlapping triangles.
    let edge_min = min(min(in.bary.x, in.bary.y), in.bary.z);
    let edge = exp(-edge_min * 25.0);

    // (3) Mie-style scattering phase. WITHOUT this, beams that point at
    //     the camera are *darker* than perpendicular ones — the opposite
    //     of physics. The cause: a swept-beam triangle whose source-edge
    //     points at the camera is viewed edge-on, projecting to only a
    //     few pixels; a perpendicular triangle is viewed face-on, covering
    //     many. Pure rasterization weights total brightness by projected
    //     area, which is the inverse of what scattering does.
    //     Mie compensates: the per-pixel phase factor peaks for forward
    //     scatter (beam aligned with view → fewer pixels but each MUCH
    //     brighter) and dips for side scatter (more pixels each dimmer),
    //     so the TOTAL brightness ends up matching real scattering.
    //     beam_dir is the local direction the beam was pointing at this
    //     fragment (varies smoothly across the triangle, between v_i and
    //     v_{i+1}). view_dir is from camera to the fragment.
    //     pow(|cos|, 4) * 0.9 + 0.1 = 10:1 forward/perpendicular ratio,
    //     matching the original cone shader's phase term.
    let beam_dir = to_frag_from_src / max(dist, 1e-4);
    let view_dir = normalize(in.world_pos - u.cam.xyz);
    let cos_t = abs(dot(beam_dir, view_dir));
    let cos_t2 = cos_t * cos_t;
    let phase = cos_t2 * cos_t2 * 0.9 + 0.1;

    // (4) Laser source STRENGTH (par.w) — global brightness scale.
    let strength = u.par.w;

    // (5) Velocity compensation.
    let vcomp = in.vel_comp;

    // (6) Turbulent fog — puffs of scattering medium along the beam.
    //     Real laser beams are only visible because particles in the air
    //     scatter photons toward the viewer. More particles (fog puffs) =
    //     brighter beam in that region; clear air = dimmer. The noise
    //     modulates the scattering density: puffs boost brightness above
    //     baseline, clear patches attenuate it.
    let turb_str = u.src.w;
    let time = u.cam.w;
    let drift = vec3(time * 0.03, time * 0.05, time * -0.02);
    let n1 = noise3(in.world_pos * 4.0 + drift);
    let n2 = noise3(in.world_pos * 9.0 - drift * 2.0 + vec3(7.3, 3.1, 11.7));
    let n = n1 * 0.6 + n2 * 0.4;
    // Sharpen into distinct puffs: below threshold → near-zero (clear air),
    // above → bright scattering. pow(x, 3) crushes the low end so clear
    // regions are truly dark even after HDR tonemapping.
    let sharp = smoothstep(0.2, 0.6, n);
    let density = sharp * sharp * sharp;
    let turb = mix(1.0, density, turb_str);

    return vec4(in.col * beer * edge * phase * strength * vcomp * turb, 1.0);
}
"#;

// Post-process tone-mapping shader. Samples the HDR Rgba16Float texture
// produced by the main scene shader, applies Reinhard tone-mapping and
// gamma correction, and writes the result to the LDR surface. Doing this
// in a separate pass means the scene shader can output unbounded HDR
// radiance and the tone-mapping logic is decoupled from the scene math.
const TONEMAP_SHADER: &str = r#"
// Partial mirror of the scene Uniforms struct — we only need time, which
// lives in cam.w. WGSL requires the layout to match up to the field we
// read, so inv_vp is declared even though we don't use it.
struct U {
    inv_vp: mat4x4<f32>,
    cam: vec4<f32>,
}

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var hdr_samp: sampler;
@group(0) @binding(2) var<uniform> u: U;

struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: V;
    o.p = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2(x, y);
    return o;
}

// Cheap pseudo-hash for film-grain noise.
fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(vec3(p.xyx) * 0.1031);
    q = q + dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

@fragment fn fs(in: V) -> @location(0) vec4<f32> {
    // Slight 5-tap blur on linear HDR values (before tone-mapping).
    let dims = vec2<f32>(textureDimensions(hdr_tex));
    let t = 1.0 / dims;
    let c0 = textureSample(hdr_tex, hdr_samp, in.uv).rgb;
    let cn = textureSample(hdr_tex, hdr_samp, in.uv + vec2(0.0,  t.y)).rgb;
    let cs = textureSample(hdr_tex, hdr_samp, in.uv - vec2(0.0,  t.y)).rgb;
    let ce = textureSample(hdr_tex, hdr_samp, in.uv + vec2( t.x, 0.0)).rgb;
    let cw = textureSample(hdr_tex, hdr_samp, in.uv - vec2( t.x, 0.0)).rgb;
    var c = c0 * 0.6 + (cn + cs + ce + cw) * 0.1;

    c = max(c, vec3(0.0));
    c = c / (c + 1.0);           // Reinhard
    c = pow(c, vec3(1.0 / 2.2));  // gamma

    // Film-grain temporal noise. Per-pixel hash seeded by the pixel's
    // screen position plus time, so the pattern is achromatic, fine, and
    // changes every frame. Applied AFTER tone-map/gamma — this is display-
    // space noise simulating sensor/film grain, not scene-space variance.
    // Magnitude small enough to be a texture, not a wash.
    let time = u.cam.w;
    let n = hash21(in.p.xy + vec2(time * 137.137, time * 71.71)) - 0.5;
    c = c + vec3(n) * 0.03;

    return vec4(c, 1.0);
}
"#;

// FXAA post-process pass. Reads the gamma-corrected LDR target produced by
// the tonemap pass and writes anti-aliased output to the swapchain.
//
// Compact "FXAA Console" variant (Timothy Lottes, FXAA 3.11). Algorithm:
//  1. Sample center + 4 corner taps (NW/NE/SW/SE).
//  2. Compute luma range across the 4 corners. If contrast is below the
//     edge threshold, return the center sample untouched (skips ~80% of
//     pixels — flat regions don't need AA).
//  3. Otherwise compute an edge-tangent direction from corner-luma
//     differences, normalize it to texel scale, and clamp its span.
//  4. Sample two pairs along that direction and blend toward whichever
//     average lies inside the local luma range — this softens jaggies
//     along the edge tangent without smearing texture detail.
const FXAA_SHADER: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: V;
    o.p = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2(x, y);
    return o;
}

fn luma(c: vec3<f32>) -> f32 {
    // Rec. 601 luma weights — close enough to perceptual for AA edge
    // detection. (Rec. 709 differs by <2% on these weights and isn't
    // worth the extra mults for this purpose.)
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment fn fs(in: V) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let texel = 1.0 / dims;

    let rgbM  = textureSample(src_tex, src_samp, in.uv).rgb;
    let rgbNW = textureSample(src_tex, src_samp, in.uv + vec2(-texel.x, -texel.y)).rgb;
    let rgbNE = textureSample(src_tex, src_samp, in.uv + vec2( texel.x, -texel.y)).rgb;
    let rgbSW = textureSample(src_tex, src_samp, in.uv + vec2(-texel.x,  texel.y)).rgb;
    let rgbSE = textureSample(src_tex, src_samp, in.uv + vec2( texel.x,  texel.y)).rgb;

    let lM  = luma(rgbM);
    let lNW = luma(rgbNW);
    let lNE = luma(rgbNE);
    let lSW = luma(rgbSW);
    let lSE = luma(rgbSE);

    let lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    let lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    let range = lMax - lMin;

    // Aggressive thresholds: catch lower-contrast edges than the
    // standard FXAA Console preset. Halved relative to the canonical
    // values (0.0312 / 0.125) — picks up faint laser-streak silhouettes
    // and the cone-against-wall horizon that would otherwise pass.
    let EDGE_THRESHOLD_MIN: f32 = 0.0156;
    let EDGE_THRESHOLD:     f32 = 0.0625;
    if range < max(EDGE_THRESHOLD_MIN, lMax * EDGE_THRESHOLD) {
        return vec4<f32>(rgbM, 1.0);
    }

    // Edge-tangent direction: positive Y if luma increases toward south,
    // positive X if luma increases toward east. Pre-rotated by 90° so
    // the resulting `dir` already points along the edge (perpendicular
    // to the gradient).
    var dir: vec2<f32>;
    dir.x = -((lNW + lNE) - (lSW + lSE));
    dir.y =  ((lNW + lSW) - (lNE + lSE));

    // Normalize: divide by min component, scaled by a luma-dependent
    // reduction so dim regions don't get over-blurred. Halved REDUCE_MUL
    // and doubled SPAN_MAX vs the standard preset → the directional
    // offset is bigger, the tangent search reaches further, and the
    // resulting smoothing is visibly stronger.
    let REDUCE_MUL: f32 = 0.0625;
    let REDUCE_MIN: f32 = 0.0078125; // 1/128
    let SPAN_MAX:   f32 = 16.0;
    let reduce = max(REDUCE_MIN, (lNW + lNE + lSW + lSE) * 0.25 * REDUCE_MUL);
    let scale = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * scale, vec2<f32>(-SPAN_MAX), vec2<f32>(SPAN_MAX)) * texel;

    // Two-tap and four-tap averages along the edge tangent.
    let rgbA = 0.5 * (
        textureSample(src_tex, src_samp, in.uv + dir * (1.0 / 3.0 - 0.5)).rgb
      + textureSample(src_tex, src_samp, in.uv + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    let rgbB = rgbA * 0.5 + 0.25 * (
        textureSample(src_tex, src_samp, in.uv + dir * -0.5).rgb
      + textureSample(src_tex, src_samp, in.uv + dir *  0.5).rgb
    );
    let lB = luma(rgbB);

    // Pick the 4-tap result when its luma is in-range, else the safer
    // 2-tap. (The 4-tap can drift outside [lMin, lMax] on curved edges.)
    var fxaa_rgb: vec3<f32>;
    if lB < lMin || lB > lMax {
        fxaa_rgb = rgbA;
    } else {
        fxaa_rgb = rgbB;
    }

    // Subpixel anti-aliasing — the FXAA 3.11 Quality "subpix" term.
    // Mixes the FXAA result toward a 4-corner-neighbor average when the
    // center pixel deviates strongly from its surroundings. This is the
    // path that softens *thin bright features* (single-pixel laser
    // strokes, high-frequency speckle): they have a high
    // |lumaAvg − lM| / range ratio, which the directional FXAA above
    // can't help — it only blurs along the detected edge tangent, not
    // across the line. SUBPIX_BLEND = 0.75 is at the high end of the
    // useful range; 1.0 would over-blur.
    let SUBPIX_BLEND: f32 = 0.75;
    let lumaAvg4 = (lNW + lNE + lSW + lSE) * 0.25;
    let subpix = clamp(abs(lumaAvg4 - lM) / max(range, 1e-4), 0.0, 1.0)
        * SUBPIX_BLEND;
    let avg4 = (rgbNW + rgbNE + rgbSW + rgbSE) * 0.25;
    return vec4<f32>(mix(fxaa_rgb, avg4, subpix), 1.0);
}
"#;

// ---------------------------------------------------------------------------
// Render state
// ---------------------------------------------------------------------------

fn create_hdr_view(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hdr"),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    tex.create_view(&Default::default())
}

fn create_ldr_view(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ldr"),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: LDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    tex.create_view(&Default::default())
}

fn create_fxaa_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ldr_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fxaa-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(ldr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_tonemap_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    hdr_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    ubuf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tonemap-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: ubuf.as_entire_binding(),
            },
        ],
    })
}

struct State {
    window: Arc<Window>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    ubuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    // Laser triangle pipeline (rasterized, additive HDR)
    laser_pipeline: wgpu::RenderPipeline,
    laser_vbuf: wgpu::Buffer,
    // Reusable CPU staging buffer for laser vertices.
    laser_verts: Vec<LaserVertex>,
    // HDR offscreen target + tone-map pass
    hdr_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    tonemap_pipeline_ldr: wgpu::RenderPipeline,
    tonemap_pipeline_surface: wgpu::RenderPipeline,
    tonemap_bgl: wgpu::BindGroupLayout,
    tonemap_bg: wgpu::BindGroup,
    ldr_view: wgpu::TextureView,
    fxaa_pipeline: wgpu::RenderPipeline,
    fxaa_bgl: wgpu::BindGroupLayout,
    fxaa_bg: wgpu::BindGroup,
    fxaa_enabled: bool,
    fog_strength: f32,
    t0: Instant,
    frame_count: u32,
    fps_time: Instant,
    points: Arc<Mutex<Vec<LaserPoint>>>,
    // Mouse orbit
    yaw: f32,
    pitch: f32,
    mouse_down: bool,
    last_mouse: Option<(f64, f64)>,
}

impl State {
    fn new(win: Arc<Window>, pts: Arc<Mutex<Vec<LaserPoint>>>, fxaa_enabled: bool, fog_strength: f32) -> Self {
        // Respects WGPU_BACKEND env var. Default includes GL + Vulkan.
        // GL is more stable on Intel integrated (ANV loses device on Wayland).
        // Use WGPU_BACKEND=gl to force GL if Vulkan crashes.
        let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let surface = inst.create_surface(win.clone()).unwrap();
        let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .or_else(|| {
            // Vulkan adapter failed, retry without surface constraint
            eprintln!("retrying adapter without surface hint...");
            pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions::default()))
        })
        .expect("no suitable GPU adapter found");

        let info = adapter.get_info();
        eprintln!("GPU: {} ({:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor::default(),
            None,
        ))
        .expect("failed to create device");

        let caps = surface.get_capabilities(&adapter);
        eprintln!("Formats: {:?}", caps.formats);
        eprintln!("Present modes: {:?}", caps.present_modes);
        // Prefer linear (non-sRGB) format — shader does its own gamma correction.
        // Using sRGB format would double-gamma and wash out colors.
        let format = caps
            .formats
            .iter()
            .find(|f| !f.is_srgb())
            .copied()
            .unwrap_or(caps.formats[0]);
        eprintln!("Using format: {format:?}");

        // Use actual window size (may differ from requested on Wayland with scaling)
        let size = win.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        // Single uniform binding shared by the scene and laser pipelines.
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                // Scene renders into the HDR offscreen target, NOT the surface.
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        // ---- Laser triangle pipeline ----
        // Reuses the same uniform buffer (shares the scene's `bgl` and `pl`),
        // but takes vertices from a vertex buffer (LaserVertex) and uses
        // additive blending into the HDR target.
        let laser_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("laser-shader"),
            source: wgpu::ShaderSource::Wgsl(LASER_SHADER.into()),
        });
        let laser_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LaserVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    shader_location: 0,
                    offset: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    shader_location: 1,
                    offset: 12, // 3 floats: pos
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    shader_location: 2,
                    offset: 24, // 6 floats: pos + col
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    shader_location: 3,
                    offset: 36, // 9 floats: pos + col + bary
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        };
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let laser_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("laser-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &laser_shader,
                entry_point: Some("vs"),
                buffers: &[laser_vertex_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &laser_shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None, // emissive sheets, viewable from either side
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        // ---- Tone-map post-process pipeline ----
        let tonemap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tonemap-shader"),
            source: wgpu::ShaderSource::Wgsl(TONEMAP_SHADER.into()),
        });
        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap-pl"),
            bind_group_layouts: &[&tonemap_bgl],
            push_constant_ranges: &[],
        });
        // Two tonemap pipelines that share everything except output
        // format: one targets the LDR intermediate (for the FXAA path)
        // and one targets the swapchain (for the direct, no-AA path).
        // We pick which to draw with at render time based on the
        // `--fxaa` flag, avoiding a redundant copy pass when AA is off.
        let make_tonemap_pipeline = |label: &str, target: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&tonemap_pl),
                vertex: wgpu::VertexState {
                    module: &tonemap_shader,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &tonemap_shader,
                    entry_point: Some("fs"),
                    targets: &[Some(target.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let tonemap_pipeline_ldr = make_tonemap_pipeline("tonemap-pipeline-ldr", LDR_FORMAT);
        let tonemap_pipeline_surface = make_tonemap_pipeline("tonemap-pipeline-surface", format);

        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Laser triangle vertex buffer. Sized for the worst case: every
        // point in DISPLAY_BUF participating in two triangles.
        let laser_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("laser-vbuf"),
            size: (MAX_LASER_VERTS * std::mem::size_of::<LaserVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            }],
        });

        let hdr_view = create_hdr_view(&device, config.width, config.height);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hdr-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let tonemap_bg = create_tonemap_bg(&device, &tonemap_bgl, &hdr_view, &sampler, &ubuf);

        // ---- FXAA post-process pipeline ----
        let fxaa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fxaa-shader"),
            source: wgpu::ShaderSource::Wgsl(FXAA_SHADER.into()),
        });
        let fxaa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fxaa-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let fxaa_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fxaa-pl"),
            bind_group_layouts: &[&fxaa_bgl],
            push_constant_ranges: &[],
        });
        let fxaa_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fxaa-pipeline"),
            layout: Some(&fxaa_pl),
            vertex: wgpu::VertexState {
                module: &fxaa_shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fxaa_shader,
                entry_point: Some("fs"),
                // Final output to the swapchain in its native format.
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let ldr_view = create_ldr_view(&device, config.width, config.height);
        let fxaa_bg = create_fxaa_bg(&device, &fxaa_bgl, &ldr_view, &sampler);

        Self {
            window: win,
            device,
            queue,
            surface,
            config,
            pipeline,
            ubuf,
            bg,
            laser_pipeline,
            laser_vbuf,
            laser_verts: Vec::with_capacity(MAX_LASER_VERTS),
            hdr_view,
            sampler,
            tonemap_pipeline_ldr,
            tonemap_pipeline_surface,
            tonemap_bgl,
            tonemap_bg,
            ldr_view,
            fxaa_pipeline,
            fxaa_bgl,
            fxaa_bg,
            fxaa_enabled,
            fog_strength,
            t0: Instant::now(),
            frame_count: 0,
            fps_time: Instant::now(),
            points: pts,
            // Initial look direction: forward (-Z) and slightly down — same
            // view as the previous orbit camera at default settings.
            yaw: 0.0,
            pitch: -0.4,
            mouse_down: false,
            last_mouse: None,
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            // HDR target must match new dimensions; the bind group must
            // also be recreated since the texture view changes.
            self.hdr_view = create_hdr_view(&self.device, width, height);
            self.tonemap_bg = create_tonemap_bg(
                &self.device,
                &self.tonemap_bgl,
                &self.hdr_view,
                &self.sampler,
                &self.ubuf,
            );
            self.ldr_view = create_ldr_view(&self.device, width, height);
            self.fxaa_bg = create_fxaa_bg(
                &self.device,
                &self.fxaa_bgl,
                &self.ldr_view,
                &self.sampler,
            );
        }
    }

    fn render(&mut self) {
        let t = self.t0.elapsed().as_secs_f32();
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;

        // FPS-style camera: position is fixed; yaw/pitch rotate the view
        // direction around the camera itself instead of orbiting a scene
        // center. Mouse drag changes where you look from a stationary head.
        let cam = Vec3::new(0.0, 2.0, 4.5);
        let dir = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        );
        let center = cam + dir;
        let vp = Mat4::perspective_rh(55f32.to_radians(), aspect, 0.1, 50.0)
            * Mat4::look_at_rh(cam, center, Vec3::Y);

        // Build the laser triangle list. For each consecutive pair of
        // unblanked points, emit one triangle (SOURCE, P_i, P_{i+1}) — the
        // surface the beam sweeps in 3D between two scanner positions.
        // Vertex color = laser color × intensity (linear HDR brightness).
        // The source vertex inherits the AVERAGE of the two endpoint colors,
        // which is the natural choice for scattered light: the swept beam
        // along this segment emits roughly that color, and additive
        // blending across many adjacent triangles correctly accumulates the
        // total scattered brightness at the apex.
        //
        // Per-beam endpoint world position: extend BEAM_LEN units from the
        // source along the direction (target − source), where target is the
        // ILDA point lifted to z = WALL_Z. This makes beams visibly extend
        // past the camera when they point at it.
        let endpoint_world = |p: &LaserPoint| -> [f32; 3] {
            let tx = p.x as f32 / 32767.0 * 1.5;
            let ty = p.y as f32 / 32767.0 * 1.5;
            let dx = tx - SOURCE[0];
            let dy = ty - SOURCE[1];
            let dz = WALL_Z - SOURCE[2];
            let inv_len = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
            [
                SOURCE[0] + dx * inv_len * BEAM_LEN,
                SOURCE[1] + dy * inv_len * BEAM_LEN,
                SOURCE[2] + dz * inv_len * BEAM_LEN,
            ]
        };
        let laser_color = |p: &LaserPoint| -> [f32; 3] {
            let inten = p.intensity as f32 / 255.0;
            [
                p.r as f32 / 255.0 * inten,
                p.g as f32 / 255.0 * inten,
                p.b as f32 / 255.0 * inten,
            ]
        };
        // Velocity-compensation tunables. REF_LEN is the segment length
        // (in world units, post-endpoint_world projection) at which
        // vel_comp = 1.0 — i.e. the "neutral" scan speed. Shorter
        // segments brighten up to MAX_COMP; longer segments darken down
        // to MIN_COMP. Clamping prevents division blow-up when two
        // consecutive points coincide (seg_len → 0) and avoids losing
        // long-throw beams entirely.
        const REF_LEN: f32 = 0.05;
        const MIN_COMP: f32 = 0.05;
        const MAX_COMP: f32 = 30.0;
        // Minimum world-space spread for the wall-trace segment. Without
        // this, a stopped galvo (successive identical points) emits a
        // degenerate triangle with zero rasterized area — the corner is
        // mathematically infinitely bright but covers zero pixels, so
        // it's invisible. Real laser beams have nonzero angular width;
        // we synthesize a minimum perpendicular spread so the triangle
        // always has pixels for vel_comp to brighten.
        const MIN_SPREAD: f32 = 0.012;

        self.laser_verts.clear();
        {
            let pts = self.points.lock().unwrap();
            let n = pts.len();
            let max_pairs = (MAX_LASER_VERTS / 3).min(n.saturating_sub(1));

            // Precompute per-point velocity compensation. v_comp[i] uses
            // the segment from point i-1 to point i (the velocity at
            // which the galvo *arrived* at point i). Blanked points are
            // included in the time budget — even though they emit no
            // light themselves, they still consume one dt of scan time,
            // so they correctly contribute to the velocity at the next
            // lit point. v_comp[0] falls back to neutral 1.0.
            let mut v_comp: Vec<f32> = Vec::with_capacity(n);
            let mut prev_pos: Option<[f32; 3]> = None;
            for p in pts.iter() {
                let pos = endpoint_world(p);
                let comp = match prev_pos {
                    Some(pp) => {
                        let dx = pos[0] - pp[0];
                        let dy = pos[1] - pp[1];
                        let dz = pos[2] - pp[2];
                        let seg_len = (dx * dx + dy * dy + dz * dz).sqrt();
                        (REF_LEN / seg_len.max(1e-6)).clamp(MIN_COMP, MAX_COMP)
                    }
                    None => 1.0,
                };
                v_comp.push(comp);
                prev_pos = Some(pos);
            }

            for i in 0..max_pairs {
                let a = &pts[i];
                let b = &pts[i + 1];
                if a.is_blanked() || b.is_blanked() {
                    continue;
                }
                let ca = laser_color(a);
                let cb = laser_color(b);
                let cs = [
                    (ca[0] + cb[0]) * 0.5,
                    (ca[1] + cb[1]) * 0.5,
                    (ca[2] + cb[2]) * 0.5,
                ];
                let pa_raw = endpoint_world(a);
                let pb_raw = endpoint_world(b);
                let comp_a = v_comp[i];
                let comp_b = v_comp[i + 1];
                let comp_s = (comp_a + comp_b) * 0.5;

                // Force a minimum perpendicular spread so the triangle
                // always rasterizes to nonzero area, even when the galvo
                // is fully stopped (pa == pb).
                let dx = pb_raw[0] - pa_raw[0];
                let dy = pb_raw[1] - pa_raw[1];
                let dz = pb_raw[2] - pa_raw[2];
                let seg = (dx * dx + dy * dy + dz * dz).sqrt();
                let (pa, pb) = if seg < MIN_SPREAD {
                    let mid = [
                        (pa_raw[0] + pb_raw[0]) * 0.5,
                        (pa_raw[1] + pb_raw[1]) * 0.5,
                        (pa_raw[2] + pb_raw[2]) * 0.5,
                    ];
                    let bx = mid[0] - SOURCE[0];
                    let by = mid[1] - SOURCE[1];
                    let bz = mid[2] - SOURCE[2];
                    let bl = (bx * bx + by * by + bz * bz).sqrt().max(1e-6);
                    let bnx = bx / bl;
                    let bny = by / bl;
                    let bnz = bz / bl;
                    // Cross beam axis with world-up to get a perpendicular.
                    // If the beam is near-vertical, fall back to world-X.
                    let up = if bny.abs() < 0.9 {
                        [0.0_f32, 1.0, 0.0]
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    let perp = [
                        bny * up[2] - bnz * up[1],
                        bnz * up[0] - bnx * up[2],
                        bnx * up[1] - bny * up[0],
                    ];
                    let pl = (perp[0] * perp[0]
                        + perp[1] * perp[1]
                        + perp[2] * perp[2])
                        .sqrt()
                        .max(1e-6);
                    let h = MIN_SPREAD * 0.5;
                    let off = [perp[0] / pl * h, perp[1] / pl * h, perp[2] / pl * h];
                    (
                        [mid[0] - off[0], mid[1] - off[1], mid[2] - off[2]],
                        [mid[0] + off[0], mid[1] + off[1], mid[2] + off[2]],
                    )
                } else {
                    (pa_raw, pb_raw)
                };

                self.laser_verts.push(LaserVertex {
                    pos: SOURCE,
                    color: cs,
                    bary: [1.0, 0.0, 0.0],
                    vel_comp: comp_s,
                });
                self.laser_verts.push(LaserVertex {
                    pos: pa,
                    color: ca,
                    bary: [0.0, 1.0, 0.0],
                    vel_comp: comp_a,
                });
                self.laser_verts.push(LaserVertex {
                    pos: pb,
                    color: cb,
                    bary: [0.0, 0.0, 1.0],
                    vel_comp: comp_b,
                });
            }
        }
        let laser_vert_count = self.laser_verts.len() as u32;

        // Searchlight 1 (diffuse, warm): apex above the laser source, axis
        // sweeping in the horizontal plane (continuous yaw, never reverses)
        // with a slight downward tilt so the cone slices through the beam
        // volume.
        let sl_yaw = t * 0.4;
        let sl_tilt = -0.18_f32;
        let sl_apex = [0.0, 1.4, 0.5, 0.13_f32]; // .w = half-angle (~7.5°)
        let sl_axis = [
            sl_yaw.sin() * sl_tilt.cos(),
            sl_tilt.sin(),
            sl_yaw.cos() * sl_tilt.cos(),
            5.5_f32, // length
        ];
        let sl_color = [1.0, 0.92, 0.78, 0.45_f32]; // warm white, intensity

        // Searchlight 2 (sharp, cool): offset position, counter-rotating at
        // a different speed so the two beams cross visibly. Narrower cone
        // and lower intensity since the smoothstep edge gives uniform
        // brightness across the interior (no axis hot-spot to tone-map).
        let sl2_yaw = -t * 0.55 + 1.0;
        let sl2_tilt = -0.10_f32;
        let sl2_apex = [-0.4, 1.5, 0.2, 0.09_f32]; // .w = half-angle (~5.2°)
        let sl2_axis = [
            sl2_yaw.sin() * sl2_tilt.cos(),
            sl2_tilt.sin(),
            sl2_yaw.cos() * sl2_tilt.cos(),
            5.0_f32,
        ];
        let sl2_color = [0.7, 0.85, 1.0, 0.3_f32]; // cool blue-white

        // Searchlight 3 (wide pure blue, soft): no panning — fixed forward
        // direction (yaw = 0). Tilt oscillates smoothly between 0° (axis
        // along +Z, horizontal) and 70° (axis pitched upward). Wide
        // half-angle + gentle Gaussian falloff gives a broad, soft volume.
        let sl3_max_tilt = 70.0_f32.to_radians();
        // 0.5*(1 - cos) maps the cycle to [0, max_tilt] starting at 0.
        let sl3_tilt = 0.5 * (1.0 - (t * 0.7).cos()) * sl3_max_tilt;
        let sl3_apex = [0.0, -1.5, 0.5, 0.28_f32]; // .w = half-angle (~16°)
        let sl3_axis = [0.0, sl3_tilt.sin(), sl3_tilt.cos(), 5.5_f32];
        let sl3_color = [0.0, 0.0, 1.0, 0.35_f32]; // pure blue

        // Searchlight 4 (donut): a hollow cone — bright ring instead of
        // filled disk. Slowly pans yaw, slight downward tilt. Magenta to
        // distinguish from the other three.
        let sl4_yaw = t * 0.3 + 1.5;
        let sl4_tilt = -0.15_f32;
        let sl4_outer_ang = 0.18_f32; // ~10.3°
        let sl4_inner_ang = 0.11_f32; // ~6.3°  (ring is between these two)
        let sl4_apex = [0.7, 1.2, 0.4, sl4_outer_ang];
        let sl4_axis = [
            sl4_yaw.sin() * sl4_tilt.cos(),
            sl4_tilt.sin(),
            sl4_yaw.cos() * sl4_tilt.cos(),
            9.0_f32, // length
        ];
        let sl4_color = [0.0, 0.9, 1.0, 0.5_f32]; // cyan
        let sl4_inner = [sl4_inner_ang, 0.0, 0.0, 0.0];

        // Upload
        let uniforms = Uniforms {
            inv_vp: vp.inverse().to_cols_array_2d(),
            cam_pos: [cam.x, cam.y, cam.z, t],
            source: [SOURCE[0], SOURCE[1], SOURCE[2], self.fog_strength],
            // params: .x = fog, .y = Beer-Lambert σ for laser planes,
            // .z = wall_z (kept for shader uses),
            // .w = laser source STRENGTH (global brightness scale for the
            //      laser triangles). 1.0 was the prior baseline; set to 0.1
            //      because at the prior baseline the spokes and wall trace
            //      saturated to white in the additive HDR accumulation,
            //      losing the green color and obscuring the pattern.
            params: [1.0, 0.18, WALL_Z, 0.1],
            sl_apex,
            sl_axis,
            sl_color,
            sl2_apex,
            sl2_axis,
            sl2_color,
            sl3_apex,
            sl3_axis,
            sl3_color,
            sl4_apex,
            sl4_axis,
            sl4_color,
            sl4_inner,
            vp: vp.to_cols_array_2d(),
        };
        self.queue
            .write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&uniforms));
        if laser_vert_count > 0 {
            self.queue.write_buffer(
                &self.laser_vbuf,
                0,
                bytemuck::cast_slice(&self.laser_verts),
            );
        }

        // Draw
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(e) => {
                eprintln!("surface error: {e}");
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());

        // Pass 1: scene → HDR offscreen target (linear, unbounded radiance).
        // Both pipelines bind the same uniform buffer; the second pipeline
        // uses additive blending so it accumulates onto the scene shader's
        // output rather than overwriting it.
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            // Cones, background, bloom (full-screen triangle)
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.draw(0..3, 0..1);
            // Laser swept-beam triangles (additive)
            if laser_vert_count > 0 {
                pass.set_pipeline(&self.laser_pipeline);
                pass.set_bind_group(0, &self.bg, &[]);
                pass.set_vertex_buffer(0, self.laser_vbuf.slice(..));
                pass.draw(0..laser_vert_count, 0..1);
            }
        }

        if self.fxaa_enabled {
            // Pass 2a: HDR → LDR intermediate (tone-map + gamma).
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tonemap-pass-ldr"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.ldr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&self.tonemap_pipeline_ldr);
                pass.set_bind_group(0, &self.tonemap_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            // Pass 2b: LDR → surface, applying FXAA.
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("fxaa-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&self.fxaa_pipeline);
                pass.set_bind_group(0, &self.fxaa_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        } else {
            // Pass 2: HDR → surface directly (tone-map + gamma, no AA).
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap-pass-surface"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.tonemap_pipeline_surface);
            pass.set_bind_group(0, &self.tonemap_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit([enc.finish()]);
        self.window.pre_present_notify();
        frame.present();

        // FPS counter (only counts actually presented frames)
        self.frame_count += 1;
        let now = Instant::now();
        let elapsed = now.duration_since(self.fps_time).as_secs_f32();
        if elapsed >= 1.0 {
            let fps = self.frame_count as f32 / elapsed;
            let n_pts = self.points.lock().unwrap().len();
            let n_tris = self.laser_verts.len() / 3;
            eprintln!("FPS: {fps:.0}  pts: {n_pts}  tris: {n_tris}");
            self.frame_count = 0;
            self.fps_time = now;
        }
    }
}

// ---------------------------------------------------------------------------
// winit application
// ---------------------------------------------------------------------------

struct App {
    state: Option<State>,
    points: Arc<Mutex<Vec<LaserPoint>>>,
    fxaa_enabled: bool,
    fog_strength: f32,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let w = Arc::new(
            el.create_window(
                WindowAttributes::default()
                    .with_title("Laser Preview 3D")
                    .with_inner_size(PhysicalSize::new(W, H))
                    .with_resizable(true),
            )
            .unwrap(),
        );
        self.state = Some(State::new(w, self.points.clone(), self.fxaa_enabled, self.fog_strength));
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            s.window.request_redraw();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if let Some(s) = &mut self.state {
                    s.resize(size.width, size.height);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(s) = &mut self.state {
                    if button == MouseButton::Left {
                        s.mouse_down = state == ElementState::Pressed;
                        if !s.mouse_down {
                            s.last_mouse = None;
                        }
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(s) = &mut self.state {
                    if s.mouse_down {
                        if let Some((lx, ly)) = s.last_mouse {
                            let dx = (position.x - lx) as f32;
                            let dy = (position.y - ly) as f32;
                            // Drag-the-scene convention: dragging the cursor
                            // right pulls the scene right, so the camera
                            // rotates left (yaw decreases). Likewise, drag
                            // down → camera tilts up.
                            s.yaw -= dx * 0.005;
                            s.pitch = (s.pitch + dy * 0.005).clamp(-1.4, 1.4);
                        }
                        s.last_mouse = Some((position.x, position.y));
                    } else {
                        s.last_mouse = None;
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(s) = &mut self.state {
                    s.render();
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------

fn main() {
    // Tiny CLI: `--fxaa` enables the FXAA post-process pass. Off by
    // default — the unfiltered output preserves single-pixel-thin laser
    // strokes that FXAA can over-soften.
    let fxaa_enabled = std::env::args().any(|a| a == "--fxaa");

    let args: Vec<String> = std::env::args().collect();
    let fog_strength: f32 = args
        .iter()
        .position(|a| a == "--fog")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.4);

    let points = Arc::new(Mutex::new(Vec::<LaserPoint>::with_capacity(DISPLAY_BUF)));

    // UDP receiver thread
    {
        let pts = points.clone();
        thread::spawn(move || {
            let sock =
                UdpSocket::bind(format!("0.0.0.0:{DEFAULT_PORT}")).expect("failed to bind UDP");
            let mut buf = [0u8; 1500];
            let mut pbuf = [LaserPoint::blank(); wire::MAX_POINTS_PER_PACKET];
            loop {
                let (len, _) = match sock.recv_from(&mut buf) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let Some(hdr) = wire::decode_header(&buf[..len]) else {
                    continue;
                };
                if hdr.msg_type == MsgType::PointData {
                    let n = wire::decode_points(
                        &buf[PacketHeader::SIZE..len],
                        hdr.param,
                        &mut pbuf,
                    );
                    let mut p = pts.lock().unwrap();
                    p.extend_from_slice(&pbuf[..n]);
                    if p.len() > DISPLAY_BUF {
                        let d = p.len() - DISPLAY_BUF;
                        p.drain(..d);
                    }
                }
            }
        });
    }

    println!("laser-preview-3d: listening on UDP port {DEFAULT_PORT}");
    println!(
        "  FXAA: {}  (toggle with --fxaa)",
        if fxaa_enabled { "on" } else { "off" }
    );
    println!("  fog turbulence: {fog_strength:.2}  (set with --fog <0.0-1.0>)");
    println!("  Camera orbits automatically. Close window or Ctrl+C to exit.");

    let el = EventLoop::new().unwrap();
    el.run_app(&mut App {
        state: None,
        points,
        fxaa_enabled,
        fog_strength,
    })
    .unwrap();
}
