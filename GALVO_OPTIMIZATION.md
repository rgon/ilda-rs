# Galvanometer Optimization: Beyond the Stock Servo

## 1. Why stock galvo drivers leave performance on the table

A typical closed-loop galvo driver runs a PID loop comparing the position sensor (capacitive or optical) against the command input and driving the coil to minimize error. The factory PID gains are tuned for a specific mirror+load inertia and optimized for **zero overshoot** on a step input — because overshoot means the beam momentarily points somewhere unintended (visible glitch, or a safety hazard if the beam enters an audience zone).

This means the servo is **critically damped or slightly overdamped by design**. It settles slower than the physics allows. The mirror, coil, and bearings can move faster — the servo firmware is the conservative bottleneck.

Everything below exploits that gap: the difference between what the servo *permits* and what the electromechanics *can do*.

---

## 2. Command-side techniques (no hardware modification)

These work by reshaping the signal *before* it reaches the servo's command input. The PID loop still runs; you're just giving it a more favorable input to track.

### 2.1 Input shaping / pre-emphasis ("overshoot")

Instead of sending a step from position A to position B, send a signal that overshoots B and then pulls back:

```
command(t) = B + (B − A) · k · exp(−t / τ)
```

where `k` controls the overshoot amplitude and `τ` is the decay time constant (matched to the servo's natural settling).

**Why it works:** the PID sees a larger initial error → more current → more torque → faster acceleration. By the time the command settles to B, the mirror is already most of the way there. The PID's own damping absorbs the overshoot without ringing, provided `k` and `τ` are within the servo's stability margin.

This is the amplitude-domain equivalent of ILDA anchor points. Anchor points waste samples dwelling at the target after arrival; pre-emphasis gets the mirror there faster in the first place, freeing those samples for actual content.

**Tuning:** start with `k ≈ 0.3`, `τ ≈ 0.5 / servo_bandwidth_hz`. Increase `k` until the position sensor shows the first sign of ringing, then back off 20%. This is hardware-specific — a 20 kpps scanner and a 60 kpps scanner will have very different `k` and `τ`.

### 2.2 Trapezoidal / S-curve velocity profiling

Instead of jumping from point to point (each jump is a step function demanding infinite acceleration at t=0), plan a velocity profile for each move:

```
Phase 1: accelerate at a_max until reaching v_cruise
Phase 2: cruise at v_cruise
Phase 3: decelerate at −a_max to arrive at v=0 at the target
```

An S-curve profile further smooths the jerk (da/dt), rounding the transitions between phases so the coil never sees a sudden torque demand.

**Why it works:** the servo's PID tracks a smoothly moving target with near-zero following error. A step input creates a large transient error that the PID must recover from — that recovery is the slow part. By never exceeding the servo's actual acceleration capability, the mirror follows the commanded path tightly with no settling delay at all.

This is the same motion-planning approach used in CNC firmware (GRBL, Marlin, LinuxCNC). The trapezoidal generator needs to know `a_max` and `v_max` for the galvo, which can be measured experimentally by sending increasing-amplitude step inputs and observing the position sensor.

**Lookahead:** with a buffer of upcoming points (which we already have — the ring buffer), the planner can decelerate proactively before a sharp corner and accelerate out of it, rather than discovering the corner after the fact. This is exactly the "galvo lookahead / motion planning" described in SCANNING_KPPS_EXPLANATION.md §4.4, applied at the servo level rather than the ILDA sample level.

### 2.3 Notch filtering at the mechanical resonance

Every galvo+mirror assembly has a mechanical resonance — typically 1–5 kHz depending on mirror mass, shaft stiffness, and bearing type. The factory PID gains are rolled off below this frequency to avoid exciting it. If the command signal contains energy at the resonant frequency (which step inputs do — they have broadband spectral content), the mirror will ring at that frequency.

Insert a **notch filter** (band-reject) at the resonant frequency in the command path:

```
H(s) = (s² + ω_r²) / (s² + (ω_r/Q)·s + ω_r²)
```

where `ω_r` is the resonant frequency and `Q` controls notch width.

With the resonance suppressed, you can safely increase PID gains (or pre-emphasis amplitude `k`) without triggering oscillation. The mirror moves faster because the gain margin freed up by the notch filter is redirected into faster response.

**Measuring ω_r:** send a chirp (swept sine) to the command input and observe the position output. The resonance shows as a sharp peak in the frequency response. Alternatively, send a step and FFT the ringing in the position signal — the dominant frequency is ω_r.

### 2.4 Combining the techniques

These are composable. A practical high-performance command pipeline:

```
ILDA points
  → lookahead velocity planner (trapezoidal / S-curve)
  → pre-emphasis filter (overshoot on direction changes)
  → notch filter (suppress mechanical resonance)
  → DAC output to servo command input
```

Each stage addresses a different bottleneck: the planner prevents impossible demands, pre-emphasis accelerates the servo's response to the demands that remain, and the notch filter prevents the increased aggressiveness from exciting resonance.

---

## 3. Closing the loop yourself (hardware access required)

If you have access to the servo's **position feedback signal** (some drivers expose it as an analog output, or you can tap the position sensor directly), you can bypass the stock PID entirely and implement your own controller.

### 3.1 LQR (linear-quadratic regulator)

Model the galvo as a second-order system (angle, angular velocity) with coil current as the input:

```
ẋ = Ax + Bu       where x = [θ, θ̇]ᵀ, u = coil voltage
y = Cx             (position sensor output)
```

The LQR controller computes optimal gain K that minimizes a cost function trading off tracking error against control effort:

```
J = ∫ (xᵀQx + uᵀRu) dt
```

Increasing Q/R penalizes tracking error more → faster response at the cost of higher coil current (heat). The result is a state-feedback controller `u = −Kx` that is provably optimal for the linear model, unlike a hand-tuned PID which is at best locally optimal.

**Practical advantage:** 20–40% faster settling than a well-tuned PID on the same hardware, because LQR exploits the velocity state (θ̇) directly rather than approximating it through a derivative term with its noise/filtering tradeoffs.

### 3.2 Model-predictive control (MPC)

Plans the optimal trajectory N steps ahead, explicitly respecting constraints:

- Maximum coil current (thermal limit)
- Maximum angular velocity (back-EMF limit)
- Position bounds (scan-fail safety interlock)

At each timestep, solve a small quadratic program (the galvo model is linear, so the QP is convex and fast). Apply the first control output, then re-plan.

**Why it matters for laser:** MPC naturally handles the multi-point lookahead case. Given the next 50 points from the ring buffer, it plans a coil-current trajectory that hits all of them as fast as physically possible while respecting all constraints — no separate anchor-point heuristic, no separate velocity planner, no manual pre-emphasis tuning. The constraints encode the physics; the optimizer finds the fastest legal path.

**Cost:** solving a QP at 30+ kHz requires either a fast MCU (STM32H7 at 480 MHz can manage a small horizon N ≈ 10–20) or a dedicated FPGA. This is the approach used in high-end medical and industrial galvo systems.

### 3.3 Resonance-aware state estimation

For either LQR or MPC, the position sensor alone doesn't give you velocity directly. Options:

- **Numerical differentiation** of the position signal (noisy — requires low-pass filtering, which adds phase lag).
- **Kalman filter / state observer:** model-based estimation of θ̇ from the θ measurements. The resonance frequency is part of the model, so the estimator naturally separates true velocity from resonant ringing. This eliminates the need for a separate notch filter — the controller already "knows" which part of the motion is useful and which is resonance.

---

## 4. Hard physical limits

No amount of signal processing overcomes these:

| Limit | Source | Scales as |
|-------|--------|-----------|
| **Mirror inertia** | J = ½ · m · r². Mass grows as r³ (volume); inertia grows as r⁵ for a disk. | A 3 mm mirror is ~4× faster than a 6 mm mirror |
| **Coil thermal mass** | Sustained high current raises coil temperature → resistance increases → less torque per volt → eventual failure. Duty cycle matters: short bursts of high current are fine; sustained is not. | Copper wire gauge, coil form factor |
| **Back-EMF** | At high angular velocity the spinning magnet generates voltage opposing the drive. `V_emf = k_e · θ̇`. When V_emf ≈ V_supply, no further acceleration is possible. | Supply voltage (higher V_supply → higher velocity ceiling) |
| **Bearing limits** | Flexure bearings (fast scanners): near-zero friction, but finite angular range (~±25°). Ball bearings (cheap scanners): significant stiction at direction reversals + wear over time. | Bearing type, lubrication, preload |
| **Position sensor bandwidth** | Capacitive sensors typically max out at 50–100 kHz. Above that, the feedback loop has no data — the controller is running open-loop. | Sensor technology |

### Practical ceiling

For a typical show-laser galvo (Cambridge Technology 6215H or similar):
- **Stock driver:** ~30 kpps @ ILDA 8° test pattern
- **Optimized command signal (§2):** ~40–45 kpps achievable
- **Custom controller (§3):** ~50–55 kpps achievable
- **Physical limit of the mirror+coil:** ~60–70 kpps (estimated from the motor's torque constant and mirror inertia, ignoring thermal limits)
- **Thermal limit under sustained operation:** ~50–55 kpps (coil heating reduces the practical ceiling back down)

So command-side optimization captures roughly half the gap between stock and physics; a custom controller captures most of the rest; and sustained thermal limits eat back some of that.

---

## 5. Where this fits in the codebase

### Firmware (laser-firmware)

The command pipeline in §2.4 would live in `laser-firmware/src/scanner.rs`, between the ring buffer pop and the DAC write:

```
ring_buffer.pop()
  → velocity_planner.next()    // trapezoidal/S-curve, uses lookahead into the buffer
  → pre_emphasis.filter()      // overshoot filter
  → notch.filter()             // resonance suppression
  → dac.write(x, y)           // SPI to MCP4922/DAC8562
```

The STM32H7's DSP instructions and FPU make the filter math cheap at 30 kHz. The lookahead planner is the most complex piece — it needs to read ahead in the ring buffer without consuming points.

### Preview (laser-preview-3d)

The 3D preview currently assumes instantaneous mirror positioning. To test command-side optimizations without hardware, we could add an optional **simulated servo model**:

- Second-order transfer function (inertia + damping + resonance)
- Apply the command pipeline to the ILDA points
- Feed the pipeline output through the servo model
- Render the *servo output* position, not the commanded position

This would let you see the effect of pre-emphasis, velocity planning, and resonance on the projected image before flashing firmware. The simulated position would lag, overshoot, and ring — exactly like a real galvo — and you could tune the pipeline parameters in real-time.

### Calibration

Measuring the servo parameters (resonant frequency, bandwidth, step response) requires hardware. The firmware could include a **calibration mode** that:

1. Sends a series of test signals (steps, chirps) to the DAC
2. Records the position sensor output via ADC
3. Streams the measurements over UDP to a desktop tool
4. The desktop tool fits the transfer function and outputs the filter coefficients

This closes the loop between hardware measurement and software tuning without requiring an oscilloscope.

---

## 6. Alternative scanner technologies

When galvo optimization hits the physical wall, the next step is a different scanning technology entirely:

| Technology | Speed | Tradeoff |
|------------|-------|----------|
| **MEMS mirrors** | 100+ kpps | Tiny aperture (1–2 mm), low optical power handling, limited angle |
| **Polygon scanners** | Very fast single-axis | One axis only (need a galvo for the other); fixed scan pattern |
| **Acousto-optic deflectors** | MHz-class | Expensive, small deflection angle, chromatic (different angle per wavelength) |
| **Phased-array beam steering** | No moving parts | Experimental / military; not commercially available for show laser use |

For show-laser applications, the practical frontier is MEMS for small-venue / low-power and optimized galvos for everything else. The techniques in §2–§3 are the highest-leverage improvements available without changing the scanner hardware.
