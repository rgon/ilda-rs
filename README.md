# ilda-rs

A networked laser projector control system in Rust. Streams ILDA laser content over UDP to physical galvo hardware or a desktop 3D preview.

## Crates

| Crate | Target | Purpose |
|-------|--------|---------|
| `laser-protocol` | `no_std` | Wire format, point types, ring buffer |
| `laser-optimizer` | `no_std` + `alloc` | Scan-path optimizer: corner anchors, resampling, blank-transit TSP |
| `laser-galvo-sim` | `no_std` | Physically-based galvo scanner simulation (motor + PID servo) |
| `laser-sender` | std | CLI: parse `.ild` files, optimize, stream over UDP |
| `laser-preview` | std | 2D desktop receiver/simulator |
| `laser-preview-3d` | std | 3D volumetric preview (wgpu) |
| `laser-hw` | `no_std` | DAC + PWM hardware driver traits |
| `laser-firmware` | `no_std` (STM32H7) | Embassy firmware for galvo hardware |

## Quick start

```sh
# Terminal 1: start 3D preview (binds UDP :7777)
cargo run -p laser-preview-3d

# Terminal 2: stream an ILDA file
cargo run -p laser-sender -- test.ild --target 127.0.0.1:7777
```

## 2D Preview
```
cargo run -p laser-preview
```

## 3D Preview
```
cargo run -p laser-preview-3d
```
`laser-preview-3d` renders laser beams volumetrically using wgpu + WGSL ray-marching shaders:

- **Cone/searchlight**: ray-marched volumetric cone from projector position
- **Laser beams**: rasterized triangles `(SOURCE, P_i, P_{i+1})` with additive HDR blending
- **Beer-Lambert attenuation**: `exp(-σ · dist_from_source)` dims intensity with distance
- **Barycentric edge highlighting**: `exp(-min(α,β,γ) · k)` concentrates brightness on beam edges (the visible "spokes" plus the wall trace), leaving the interior dim
- **Mie scattering phase**: `pow(|cos(beam_dir, view_dir)|, 4) · 0.9 + 0.1` — forward scatter is brightest, matching real particle scattering in haze/fog
- **HDR pipeline**: Rgba16Float offscreen target → Reinhard tone-mapping → 5-tap blur → film grain

### Physical simulations

The 3D preview is not a stylised effect — each visible behaviour is grounded in a physics or signal-processing model. The fragment shader composes them multiplicatively, so each one's contribution is independent and tunable:

| Simulation | Math | What it captures |
|------------|------|------------------|
| **Inverse-square falloff** (volumetric cones) | `1 / (1 + k·d²)` along the ray-march | Light from a point source spreading over a sphere of area `4πd²` |
| **Beer-Lambert attenuation** | `exp(−σ · d)` per fragment, with `d` = distance from laser source | Absorption / out-scatter as the beam traverses haze. `σ` is the medium's extinction coefficient |
| **Mie scattering phase** | `pow(\|cos θ\|, 4) · 0.9 + 0.1` where `θ` = angle between beam and view | Forward scatter dominates in haze/fog (large particles): beams pointing toward the camera are brighter than perpendicular ones. Compensates for the inverse weighting that pure rasterized triangle area gives |
| **Velocity / dwell-time compensation** | `vel_comp = clamp(REF_LEN / \|P_i − P_{i−1}\|, MIN, MAX)` per ILDA point, interpolated across the swept-beam triangle | Constant scan rate means short segments concentrate energy per unit wall area; long fast segments spread it thin. Brightness ∝ 1/velocity. Blanked points still consume time, so they correctly influence the velocity at the next lit point |
| **Barycentric edge highlight** | `exp(−min(α,β,γ) · k)` | Not strictly physical — it's the consequence of beams being thin pencils, not filled triangles. Concentrates radiance on the swept-beam edges (the two source-spokes plus the wall-trace line), where the actual photons are |
| **Reinhard tone-mapping** | `L / (1 + L)` per channel, then γ-correct | Sensor / eye response: HDR radiance is unbounded but display range is `[0, 1]`. Compresses highlights without clipping |
| **Bloom** | 5-tap separable Gaussian blur on the HDR target before tonemap | Lens / atmospheric scatter of bright sources into surrounding pixels. Real cameras and the human eye both produce this around point lights |
| **Film grain** | Per-pixel pseudo-random offset added in the tonemap pass | Sensor shot noise / film emulation. Breaks up the otherwise plastic-clean output |
| **FXAA** | Luma-based edge-tangent filter (Lottes FXAA 3.11 console variant) over the post-tonemap LDR target | Anti-aliasing on laser triangle silhouettes, cone edges, and the wall horizon. Single fullscreen pass, ~9 texture taps for edge pixels and 1 for flat regions |
| **Apparent persistence** | Ring-buffer accumulation of last 4096 points (additive HDR) | Emergent look-alike for phosphor persistence — see note below |

### Persistence / phosphor note

The preview retains the last 4096 received points in a ring buffer. Because a looping ILDA pattern cycles through the same coordinates repeatedly, multiple passes accumulate additively in the HDR frame — visually resembling phosphor persistence. This is **not** a deliberate decay model: all buffered points contribute equally regardless of age. A true phosphor effect would timestamp each point and weight its contribution by `exp(-(now - t) · τ)`, producing a bright leading edge and a fading tail. That is not implemented; the current behaviour is emergent from buffer accumulation and additive blending.

## Protocol

UDP unicast on port `7777`. Packet layout:

```
Header (8 bytes):
  magic:       u16 = 0x4C53 ("LS")
  msg_type:    u8
  flags:       u8
  sequence:    u16
  point_count: u16

LaserPoint (8 bytes):
  x, y:        i16   (±32767 full DAC range)
  r, g, b:     u8
  intensity:   u8    (0 = blanked)
```

174 points/packet at a 1400-byte MTU. At 30 kpps this is ~172 packets/s.

## Firmware (STM32H743)

The firmware crate is excluded from the default workspace build (requires `thumbv7em-none-eabihf`):

```sh
cargo build -p laser-firmware --target thumbv7em-none-eabihf
```

Hardware: Nucleo-H743ZI2. Ethernet via built-in MAC + LAN8742A PHY. SPI DAC for X/Y galvos (MCP4922 / DAC8562). PWM (TIM1) for R/G/B laser diodes.
