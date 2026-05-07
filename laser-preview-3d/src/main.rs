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
const MAX_LASER_VERTS: usize = DISPLAY_BUF * 3;
const BEAM_LEN: f32 = 50.0;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const NOISE_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    inv_vp: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    source: [f32; 4],
    params: [f32; 4],
    sl_apex: [f32; 4],
    sl_axis: [f32; 4],
    sl_color: [f32; 4],
    sl2_apex: [f32; 4],
    sl2_axis: [f32; 4],
    sl2_color: [f32; 4],
    sl3_apex: [f32; 4],
    sl3_axis: [f32; 4],
    sl3_color: [f32; 4],
    sl4_apex: [f32; 4],
    sl4_axis: [f32; 4],
    sl4_color: [f32; 4],
    sl4_inner: [f32; 4],
    vp: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LaserVertex {
    pos: [f32; 3],
    color: [f32; 3],
    bary: [f32; 3],
    vel_comp: f32,
}

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------

const SHADER: &str = r#"
struct Uniforms {
    inv_vp: mat4x4<f32>,
    cam: vec4<f32>,
    src: vec4<f32>,
    par: vec4<f32>,
    sl_apex: vec4<f32>,
    sl_axis: vec4<f32>,
    sl_color: vec4<f32>,
    sl2_apex: vec4<f32>,
    sl2_axis: vec4<f32>,
    sl2_color: vec4<f32>,
    sl3_apex: vec4<f32>,
    sl3_axis: vec4<f32>,
    sl3_color: vec4<f32>,
    sl4_apex: vec4<f32>,
    sl4_axis: vec4<f32>,
    sl4_color: vec4<f32>,
    sl4_inner: vec4<f32>,
    vp: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var noise_tex: texture_3d<f32>;
@group(0) @binding(2) var noise_samp: sampler;

struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: V;
    o.p = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2(x, y);
    return o;
}

const NS: f32 = 1.0 / 64.0;

fn seg_dsq(ro: vec3<f32>, rd: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let e = b - a;
    let f = ro - a;
    let ee = dot(e, e);
    let ed = dot(e, rd);
    let ef = dot(e, f);
    let df = dot(rd, f);
    let dn = ee - ed * ed;
    var s: f32;
    if abs(dn) < 1e-8 { s = clamp(ef / max(ee, 1e-8), 0.0, 1.0); }
    else { s = clamp((ef - ed * df) / dn, 0.0, 1.0); }
    let t = max(s * ed - df, 0.0);
    let d = (a + e * s) - (ro + rd * t);
    return vec3(dot(d, d), t, s);
}

// Combined cone evaluation. Returns (radial, phase*path*falloff, t_on_ray, 0).
// Eliminates redundant seg_dsq that cone_sample_pos used to repeat.
fn cone_eval(ro: vec3<f32>, rd: vec3<f32>, apex: vec3<f32>, axis: vec3<f32>,
             half_ang: f32, len: f32) -> vec4<f32> {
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
    return vec4(radial, phase * path * falloff, r.y, 0.0);
}

fn fog_turb(world_pos: vec3<f32>, cam_pos: vec3<f32>, time: f32, turb_str: f32) -> f32 {
    let wind = vec3(0.8, 0.4, 0.24) * time;
    let n1 = textureSample(noise_tex, noise_samp, (world_pos * 4.0 + wind) * NS).r;
    let n2 = textureSample(noise_tex, noise_samp, (world_pos * 9.0 + wind * 0.7 + vec3(7.3, 3.1, 11.7)) * NS).r;
    let n = n1 * 0.6 + n2 * 0.4;
    let sharp = smoothstep(0.2, 0.6, n);
    let density = sharp * sharp * sharp;
    let turb = mix(1.0, density, turb_str * 0.25);
    let d_view = length(world_pos - cam_pos);
    let sigma_view = 0.03 + turb_str * 1.0;
    let view_atten = exp(-sigma_view * d_view);
    let scatter_boost = 1.0 + turb_str * 4.0;
    return turb * view_atten * scatter_boost;
}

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
    if abs(A) < 1e-6 {
        if abs(B) < 1e-6 { return select(0.0, t_hi - t_lo, C < 0.0); }
        let tr = -C / B;
        if B > 0.0 { return max(0.0, min(tr, t_hi) - t_lo); }
        else { return max(0.0, t_hi - max(tr, t_lo)); }
    }
    if disc < 0.0 { return select(0.0, t_hi - t_lo, A < 0.0); }
    let sd = sqrt(disc);
    let r1 = (-B - sd) / (2.0 * A);
    let r2 = (-B + sd) / (2.0 * A);
    let lo = min(r1, r2);
    let hi = max(r1, r2);
    if A > 0.0 { return max(0.0, min(hi, t_hi) - max(lo, t_lo)); }
    else {
        let total = t_hi - t_lo;
        let hole = max(0.0, min(hi, t_hi) - max(lo, t_lo));
        return total - hole;
    }
}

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

    var c = vec3(0.003, 0.003, 0.010);

    // Searchlight 1: diffuse Gaussian. Early-exit skips fog when outside cone.
    let e1 = cone_eval(ro, rd, u.sl_apex.xyz, u.sl_axis.xyz, u.sl_apex.w, u.sl_axis.w);
    let d1 = exp(-e1.x * e1.x * 4.0);
    if d1 > 0.001 {
        let sp1 = ro + rd * e1.z;
        c += u.sl_color.rgb * u.sl_color.a * d1 * e1.y * fog * fog_turb(sp1, ro, time, turb_str);
    }

    // Searchlight 2: hard-edged smoothstep.
    let e2 = cone_eval(ro, rd, u.sl2_apex.xyz, u.sl2_axis.xyz, u.sl2_apex.w, u.sl2_axis.w);
    let d2 = smoothstep(1.0, 0.85, e2.x);
    if d2 > 0.001 {
        let sp2 = ro + rd * e2.z;
        c += u.sl2_color.rgb * u.sl2_color.a * d2 * e2.y * fog * fog_turb(sp2, ro, time, turb_str);
    }

    // Searchlight 3: wide blue Gaussian.
    let e3 = cone_eval(ro, rd, u.sl3_apex.xyz, u.sl3_axis.xyz, u.sl3_apex.w, u.sl3_axis.w);
    let d3 = exp(-e3.x * e3.x * 1.5);
    if d3 > 0.001 {
        let sp3 = ro + rd * e3.z;
        c += u.sl3_color.rgb * u.sl3_color.a * d3 * e3.y * fog * fog_turb(sp3, ro, time, turb_str);
    }

    // Searchlight 4: donut (hollow cone).
    let outer_path = cone_path_len(ro, rd, u.sl4_apex.xyz, u.sl4_axis.xyz, u.sl4_apex.w, u.sl4_axis.w);
    let inner_path = cone_path_len(ro, rd, u.sl4_apex.xyz, u.sl4_axis.xyz, u.sl4_inner.x, u.sl4_axis.w);
    let donut_path = max(0.0, outer_path - inner_path);
    let d4 = (1.0 - exp(-donut_path * 2.0)) * 1.4;
    if d4 > 0.001 {
        let cos4 = abs(dot(rd, u.sl4_axis.xyz));
        let phase4 = 0.6 + 0.4 * cos4 * cos4;
        let sp4_tip = u.sl4_apex.xyz + u.sl4_axis.xyz * u.sl4_axis.w;
        let r4 = seg_dsq(ro, rd, u.sl4_apex.xyz, sp4_tip);
        let sp4 = ro + rd * r4.y;
        c += u.sl4_color.rgb * u.sl4_color.a * d4 * phase4 * fog * fog_turb(sp4, ro, time, turb_str);
    }

    // Full-screen bloom.
    let bloom1 = cone_bloom(ro, u.sl_apex.xyz, u.sl_axis.xyz, u.sl_apex.w);
    c += u.sl_color.rgb * u.sl_color.a * bloom1 * 2.5;
    let bloom2 = cone_bloom(ro, u.sl2_apex.xyz, u.sl2_axis.xyz, u.sl2_apex.w);
    c += u.sl2_color.rgb * u.sl2_color.a * bloom2 * 2.5;
    let bloom3 = cone_bloom(ro, u.sl3_apex.xyz, u.sl3_axis.xyz, u.sl3_apex.w);
    c += u.sl3_color.rgb * u.sl3_color.a * bloom3 * 2.5;

    return vec4(max(c, vec3(0.0)), 1.0);
}
"#;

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
@group(0) @binding(1) var noise_tex: texture_3d<f32>;
@group(0) @binding(2) var noise_samp: sampler;

const NS: f32 = 1.0 / 64.0;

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
    let sigma = u.par.y;
    let to_frag_from_src = in.world_pos - u.src.xyz;
    let dist = length(to_frag_from_src);

    let edge = mix(1.0, 0.15, in.bary.x);

    let beam_dir = to_frag_from_src / max(dist, 1e-4);
    let to_cam = in.world_pos - u.cam.xyz;
    let d_view = length(to_cam);
    let view_dir = to_cam / max(d_view, 1e-4);
    let cos_t = abs(dot(beam_dir, view_dir));
    let cos_t2 = cos_t * cos_t;
    let phase = cos_t2 * cos_t2 * 0.9 + 0.1;

    let sigma_view = 0.03 + u.src.w * 0.1;
    let atten = exp(-(sigma * dist + sigma_view * d_view));

    let strength = u.par.w;
    let vcomp = in.vel_comp;

    let turb_str = u.src.w;
    var turb = 1.0;
    var scatter_boost = 1.0 + turb_str * 4.0;
    if turb_str > 0.1 {
        let time = u.cam.w;
        let wind = vec3(0.8, 0.4, 0.24) * time;
        let n = textureSample(noise_tex, noise_samp, (in.world_pos * 4.0 + wind) * NS).r;
        let sharp = smoothstep(0.2, 0.6, n);
        let density = sharp * sharp * sharp;
        turb = mix(1.0, density, turb_str * 0.25);
    }

    return vec4(in.col * atten * edge * phase * strength * vcomp * turb * scatter_boost, 1.0);
}
"#;

const TONEMAP_SHADER: &str = r#"
struct U {
    inv_vp: mat4x4<f32>,
    cam: vec4<f32>,
    src: vec4<f32>,
    par: vec4<f32>,
}

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var laser_tex: texture_2d<f32>;
@group(0) @binding(2) var tex_samp: sampler;
@group(0) @binding(3) var<uniform> u: U;

struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: V;
    o.p = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2(x, y);
    return o;
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(vec3(p.xyx) * 0.1031);
    q = q + dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

@fragment fn fs(in: V) -> @location(0) vec4<f32> {
    // Scene (searchlights): upsampled from half-res via bilinear sampler.
    // Already smooth — no blur needed.
    let scene = textureSample(scene_tex, tex_samp, in.uv).rgb;

    let l0 = textureSample(laser_tex, tex_samp, in.uv).rgb;
    let bloom_str = u.par.z;
    var laser = l0;
    if bloom_str > 0.0 {
        let dims = vec2<f32>(textureDimensions(laser_tex));
        let t = 1.0 / dims;
        let t2 = t * 2.0;
        let n1 = textureSample(laser_tex, tex_samp, in.uv + vec2(0.0,  t.y)).rgb;
        let s1 = textureSample(laser_tex, tex_samp, in.uv - vec2(0.0,  t.y)).rgb;
        let e1 = textureSample(laser_tex, tex_samp, in.uv + vec2( t.x, 0.0)).rgb;
        let w1 = textureSample(laser_tex, tex_samp, in.uv - vec2( t.x, 0.0)).rgb;
        let n2 = textureSample(laser_tex, tex_samp, in.uv + vec2(0.0, t2.y)).rgb;
        let s2 = textureSample(laser_tex, tex_samp, in.uv - vec2(0.0, t2.y)).rgb;
        let e2 = textureSample(laser_tex, tex_samp, in.uv + vec2(t2.x, 0.0)).rgb;
        let w2 = textureSample(laser_tex, tex_samp, in.uv - vec2(t2.x, 0.0)).rgb;
        let ring1 = (n1 + s1 + e1 + w1) * 0.25;
        let ring2 = (n2 + s2 + e2 + w2) * 0.25;
        let blurred = l0 * 0.5 + ring1 * 0.35 + ring2 * 0.15;
        laser = mix(l0, blurred, bloom_str);
    }

    // Composite and tonemap (luminance-based Reinhard preserves saturation).
    var c = max(scene + laser, vec3(0.0));
    let lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    let mapped = lum / (1.0 + lum);
    c = c * (mapped / max(lum, 1e-6));
    c = pow(c, vec3(1.0 / 2.2));

    let time = u.cam.w;
    let n = hash21(in.p.xy + vec2(time * 137.137, time * 71.71)) - 0.5;
    c = c + vec3(n) * 0.03;

    return vec4(c, 1.0);
}
"#;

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

    let EDGE_THRESHOLD_MIN: f32 = 0.0156;
    let EDGE_THRESHOLD:     f32 = 0.0625;
    if range < max(EDGE_THRESHOLD_MIN, lMax * EDGE_THRESHOLD) {
        return vec4<f32>(rgbM, 1.0);
    }

    var dir: vec2<f32>;
    dir.x = -((lNW + lNE) - (lSW + lSE));
    dir.y =  ((lNW + lSW) - (lNE + lSE));

    let REDUCE_MUL: f32 = 0.0625;
    let REDUCE_MIN: f32 = 0.0078125;
    let SPAN_MAX:   f32 = 16.0;
    let reduce = max(REDUCE_MIN, (lNW + lNE + lSW + lSE) * 0.25 * REDUCE_MUL);
    let scale = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * scale, vec2<f32>(-SPAN_MAX), vec2<f32>(SPAN_MAX)) * texel;

    let rgbA = 0.5 * (
        textureSample(src_tex, src_samp, in.uv + dir * (1.0 / 3.0 - 0.5)).rgb
      + textureSample(src_tex, src_samp, in.uv + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    let rgbB = rgbA * 0.5 + 0.25 * (
        textureSample(src_tex, src_samp, in.uv + dir * -0.5).rgb
      + textureSample(src_tex, src_samp, in.uv + dir *  0.5).rgb
    );
    let lB = luma(rgbB);

    var fxaa_rgb: vec3<f32>;
    if lB < lMin || lB > lMax {
        fxaa_rgb = rgbA;
    } else {
        fxaa_rgb = rgbB;
    }

    let SUBPIX_BLEND: f32 = 0.75;
    let lumaAvg4 = (lNW + lNE + lSW + lSE) * 0.25;
    let subpix = clamp(abs(lumaAvg4 - lM) / max(range, 1e-4), 0.0, 1.0)
        * SUBPIX_BLEND;
    let avg4 = (rgbNW + rgbNE + rgbSW + rgbSE) * 0.25;
    return vec4<f32>(mix(fxaa_rgb, avg4, subpix), 1.0);
}
"#;

// ---------------------------------------------------------------------------
// GPU resource helpers
// ---------------------------------------------------------------------------

fn create_hdr_view(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hdr"),
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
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
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: LDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    tex.create_view(&Default::default())
}

fn generate_noise_3d(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let n = NOISE_SIZE;
    let mut data = vec![0u8; (n * n * n) as usize];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let mut h = x.wrapping_mul(374761393)
                    .wrapping_add(y.wrapping_mul(668265263))
                    .wrapping_add(z.wrapping_mul(2654435761));
                h = (h ^ (h >> 13)).wrapping_mul(1274126177);
                h = h ^ (h >> 16);
                data[(z * n * n + y * n + x) as usize] = (h & 0xFF) as u8;
            }
        }
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("noise-3d"),
        size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(n),
            rows_per_image: Some(n),
        },
        wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
    );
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
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(ldr_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

fn create_tonemap_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene_hdr_view: &wgpu::TextureView,
    laser_hdr_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    ubuf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tonemap-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(scene_hdr_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(laser_hdr_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: ubuf.as_entire_binding() },
        ],
    })
}

// ---------------------------------------------------------------------------
// Render state
// ---------------------------------------------------------------------------

struct State {
    window: Arc<Window>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    ubuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    laser_pipeline: wgpu::RenderPipeline,
    laser_vbuf: wgpu::Buffer,
    laser_verts: Vec<LaserVertex>,
    scene_hdr_view: wgpu::TextureView,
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
    bloom_strength: f32,
    t0: Instant,
    frame_count: u32,
    fps_time: Instant,
    points: Arc<Mutex<Vec<LaserPoint>>>,
    yaw: f32,
    pitch: f32,
    mouse_down: bool,
    last_mouse: Option<(f64, f64)>,
}

impl State {
    fn new(win: Arc<Window>, pts: Arc<Mutex<Vec<LaserPoint>>>, fxaa_enabled: bool, fog_strength: f32, bloom_strength: f32) -> Self {
        let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let surface = inst.create_surface(win.clone()).unwrap();
        let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .or_else(|| {
            eprintln!("retrying adapter without surface hint...");
            pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions::default()))
        })
        .expect("no suitable GPU adapter found");

        let info = adapter.get_info();
        eprintln!("GPU: {} ({:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("laser-preview"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("failed to create device");

        let caps = surface.get_capabilities(&adapter);
        eprintln!("Formats: {:?}", caps.formats);
        eprintln!("Present modes: {:?}", caps.present_modes);
        let format = caps
            .formats
            .iter()
            .find(|f| !f.is_srgb())
            .copied()
            .unwrap_or(caps.formats[0]);
        eprintln!("Using format: {format:?}");

        // Prefer Mailbox (uncapped, no tearing) > Immediate > Fifo (vsync-capped).
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::Fifo
        };
        eprintln!("Present mode: {present_mode:?}");

        let size = win.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // Generate 3D noise texture (replaces per-fragment procedural noise).
        let noise_view = generate_noise_3d(&device, &queue);
        let noise_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("noise-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        // Scene + laser bind group layout: uniform + noise_tex(3D) + noise_samp.
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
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
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        // Laser triangle pipeline.
        let laser_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("laser-shader"),
            source: wgpu::ShaderSource::Wgsl(LASER_SHADER.into()),
        });
        let laser_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LaserVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { shader_location: 0, offset: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { shader_location: 1, offset: 12, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { shader_location: 2, offset: 24, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { shader_location: 3, offset: 36, format: wgpu::VertexFormat::Float32 },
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
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        // Tonemap pipeline: composites half-res scene + full-res laser, tonemaps.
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let laser_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("laser-vbuf"),
            size: (MAX_LASER_VERTS * std::mem::size_of::<LaserVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&noise_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&noise_sampler) },
            ],
        });

        let scene_hdr_view = create_hdr_view(&device, config.width, config.height);
        let hdr_view = create_hdr_view(&device, config.width, config.height);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hdr-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let tonemap_bg = create_tonemap_bg(
            &device, &tonemap_bgl, &scene_hdr_view, &hdr_view, &sampler, &ubuf,
        );

        // FXAA pipeline.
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
            scene_hdr_view,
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
            bloom_strength,
            t0: Instant::now(),
            frame_count: 0,
            fps_time: Instant::now(),
            points: pts,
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
            self.scene_hdr_view = create_hdr_view(&self.device, width, height);
            self.hdr_view = create_hdr_view(&self.device, width, height);
            self.tonemap_bg = create_tonemap_bg(
                &self.device,
                &self.tonemap_bgl,
                &self.scene_hdr_view,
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

        let cam = Vec3::new(0.0, 2.0, 4.5);
        let dir = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        );
        let center = cam + dir;
        let vp = Mat4::perspective_rh(55f32.to_radians(), aspect, 0.1, 50.0)
            * Mat4::look_at_rh(cam, center, Vec3::Y);

        let srgb = |c: f32| -> f32 { c.powf(2.2) };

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
                srgb(p.r as f32 / 255.0) * inten,
                srgb(p.g as f32 / 255.0) * inten,
                srgb(p.b as f32 / 255.0) * inten,
            ]
        };
        const REF_LEN: f32 = 0.05;
        const MIN_COMP: f32 = 0.05;
        const MAX_COMP: f32 = 3.0;
        const MIN_SEG: f32 = 0.004;

        // Snapshot points under the lock, then release immediately so the
        // UDP receiver thread is never blocked by vertex generation.
        let pts_snapshot: Vec<LaserPoint> = {
            let pts = self.points.lock().unwrap();
            pts.clone()
        };

        self.laser_verts.clear();
        let n = pts_snapshot.len();
        let max_pairs = (MAX_LASER_VERTS / 3).min(n.saturating_sub(1));

        // Pre-compute endpoints + colors once per point (was computed twice).
        let endpoints: Vec<[f32; 3]> = pts_snapshot.iter().map(|p| endpoint_world(p)).collect();
        let colors: Vec<[f32; 3]> = pts_snapshot.iter().map(|p| laser_color(p)).collect();

        let mut v_comp: Vec<f32> = Vec::with_capacity(n);
        for i in 0..n {
            let comp = if i > 0 {
                let dx = endpoints[i][0] - endpoints[i - 1][0];
                let dy = endpoints[i][1] - endpoints[i - 1][1];
                let dz = endpoints[i][2] - endpoints[i - 1][2];
                let seg_len = (dx * dx + dy * dy + dz * dz).sqrt();
                (REF_LEN / seg_len.max(1e-6)).sqrt().clamp(MIN_COMP, MAX_COMP)
            } else {
                1.0
            };
            v_comp.push(comp);
        }

        for i in 0..max_pairs {
            if pts_snapshot[i].is_blanked() || pts_snapshot[i + 1].is_blanked() {
                continue;
            }
            let pa = endpoints[i];
            let pb = endpoints[i + 1];
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let dz = pb[2] - pa[2];
            let seg = (dx * dx + dy * dy + dz * dz).sqrt();
            if seg < MIN_SEG {
                continue;
            }
            let ca = colors[i];
            let cb = colors[i + 1];
            let cs = [(ca[0] + cb[0]) * 0.5, (ca[1] + cb[1]) * 0.5, (ca[2] + cb[2]) * 0.5];
            let comp_a = v_comp[i];
            let comp_b = v_comp[i + 1];
            let comp_s = (comp_a + comp_b) * 0.5;

            self.laser_verts.push(LaserVertex {
                pos: SOURCE, color: cs, bary: [1.0, 0.0, 0.0], vel_comp: comp_s,
            });
            self.laser_verts.push(LaserVertex {
                pos: pa, color: ca, bary: [0.0, 1.0, 0.0], vel_comp: comp_a,
            });
            self.laser_verts.push(LaserVertex {
                pos: pb, color: cb, bary: [0.0, 0.0, 1.0], vel_comp: comp_b,
            });
        }
        let laser_vert_count = self.laser_verts.len() as u32;

        // Searchlight animations.
        let sl_yaw = t * 0.4;
        let sl_tilt = -0.18_f32;
        let sl_apex = [0.0, 1.4, 0.5, 0.13_f32];
        let sl_axis = [
            sl_yaw.sin() * sl_tilt.cos(), sl_tilt.sin(),
            sl_yaw.cos() * sl_tilt.cos(), 5.5_f32,
        ];
        let sl_color = [srgb(1.0), srgb(0.92), srgb(0.78), 0.45_f32];

        let sl2_yaw = -t * 0.55 + 1.0;
        let sl2_tilt = -0.10_f32;
        let sl2_apex = [-0.4, 1.5, 0.2, 0.09_f32];
        let sl2_axis = [
            sl2_yaw.sin() * sl2_tilt.cos(), sl2_tilt.sin(),
            sl2_yaw.cos() * sl2_tilt.cos(), 5.0_f32,
        ];
        let sl2_color = [srgb(0.7), srgb(0.85), srgb(1.0), 0.3_f32];

        let sl3_max_tilt = 70.0_f32.to_radians();
        let sl3_tilt = 0.5 * (1.0 - (t * 0.7).cos()) * sl3_max_tilt;
        let sl3_apex = [0.0, -1.5, 0.5, 0.28_f32];
        let sl3_axis = [0.0, sl3_tilt.sin(), sl3_tilt.cos(), 5.5_f32];
        let sl3_color = [srgb(0.0), srgb(0.0), srgb(1.0), 0.35_f32];

        let sl4_yaw = t * 0.3 + 1.5;
        let sl4_tilt = -0.15_f32;
        let sl4_outer_ang = 0.18_f32;
        let sl4_inner_ang = 0.11_f32;
        let sl4_apex = [0.7, 1.2, 0.4, sl4_outer_ang];
        let sl4_axis = [
            sl4_yaw.sin() * sl4_tilt.cos(), sl4_tilt.sin(),
            sl4_yaw.cos() * sl4_tilt.cos(), 9.0_f32,
        ];
        let sl4_color = [srgb(0.0), srgb(0.9), srgb(1.0), 0.5_f32];
        let sl4_inner = [sl4_inner_ang, 0.0, 0.0, 0.0];

        let uniforms = Uniforms {
            inv_vp: vp.inverse().to_cols_array_2d(),
            cam_pos: [cam.x, cam.y, cam.z, t],
            source: [SOURCE[0], SOURCE[1], SOURCE[2], self.fog_strength],
            params: [1.0, 0.18, self.bloom_strength, 0.8],
            sl_apex, sl_axis, sl_color,
            sl2_apex, sl2_axis, sl2_color,
            sl3_apex, sl3_axis, sl3_color,
            sl4_apex, sl4_axis, sl4_color, sl4_inner,
            vp: vp.to_cols_array_2d(),
        };
        self.queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&uniforms));
        if laser_vert_count > 0 {
            self.queue.write_buffer(
                &self.laser_vbuf, 0, bytemuck::cast_slice(&self.laser_verts),
            );
        }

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

        // Pass 1: Scene (searchlights + bloom) → half-res HDR.
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 2: Laser triangles → full-res HDR. Clear is always needed
        // (tonemap reads this texture), but skip draw setup when empty.
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("laser-pass"),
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
            if laser_vert_count > 0 {
                pass.set_pipeline(&self.laser_pipeline);
                pass.set_bind_group(0, &self.bg, &[]);
                pass.set_vertex_buffer(0, self.laser_vbuf.slice(..));
                pass.draw(0..laser_vert_count, 0..1);
            }
        }

        // Pass 3+: Tonemap (composites half-res scene + full-res laser).
        if self.fxaa_enabled {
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
    bloom_strength: f32,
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
        self.state = Some(State::new(w, self.points.clone(), self.fxaa_enabled, self.fog_strength, self.bloom_strength));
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
    let fxaa_enabled = std::env::args().any(|a| a == "--fxaa");
    let no_bloom = std::env::args().any(|a| a == "--no-bloom");

    let args: Vec<String> = std::env::args().collect();
    let fog_strength: f32 = args
        .iter()
        .position(|a| a == "--fog")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.15);
    let bloom_strength: f32 = if no_bloom { 0.0 } else { 1.0 };

    let points = Arc::new(Mutex::new(Vec::<LaserPoint>::with_capacity(DISPLAY_BUF)));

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
    println!(
        "  bloom: {}  (disable with --no-bloom)",
        if no_bloom { "off" } else { "on" }
    );
    println!("  Camera orbits automatically. Close window or Ctrl+C to exit.");

    let el = EventLoop::new().unwrap();
    el.run_app(&mut App {
        state: None,
        points,
        fxaa_enabled,
        fog_strength,
        bloom_strength,
    })
    .unwrap();
}
