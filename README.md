# ilda-rs

A networked laser projector control system in Rust. Streams ILDA laser content over UDP to physical galvo hardware or a desktop 3D preview.

## Crates

| Crate | Target | Purpose |
|-------|--------|---------|
| `laser-protocol` | `no_std` | Wire format, point types, ring buffer |
| `laser-sender` | std | CLI: parse `.ild` files and stream over UDP |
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

## 3D Preview

`laser-preview-3d` renders laser beams volumetrically using wgpu + WGSL ray-marching shaders:

- **Cone/searchlight**: ray-marched volumetric cone from projector position
- **Laser beams**: rasterized triangles `(SOURCE, P_i, P_{i+1})` with additive HDR blending
- **Beer-Lambert attenuation**: `exp(-σ · dist_from_source)` dims intensity with distance
- **Barycentric edge highlighting**: `exp(-min(α,β,γ) · k)` concentrates brightness on beam edges (the visible "spokes" plus the wall trace), leaving the interior dim
- **Mie scattering phase**: `pow(|cos(beam_dir, view_dir)|, 4) · 0.9 + 0.1` — forward scatter is brightest, matching real particle scattering in haze/fog
- **HDR pipeline**: Rgba16Float offscreen target → Reinhard tone-mapping → 5-tap blur → film grain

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
