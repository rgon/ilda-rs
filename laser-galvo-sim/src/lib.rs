//! Physically-based galvanometer scanner simulation.
//!
//! Models both axes (X, Y) of a galvo scanner as independent second-
//! order electromechanical systems driven by a PID servo controller.
//! Accepts ILDA-coordinate commands (i16, ±32767) and returns simulated
//! positions in the same space, reflecting the physical lag, overshoot,
//! resonance, and settling behaviour of a real scanner.
//!
//! # Model
//!
//! Each axis is a DC motor (moving-magnet or moving-coil) driving a
//! mirror on a flexure or ball bearing:
//!
//! ```text
//! J·θ̈ = K_t·I − b·θ̇           (Newton's second law, rotational)
//! V_drive = PID(θ_cmd − θ)      (servo controller output)
//! I = (V_drive − K_e·θ̇) / R    (coil electrical model)
//! ```
//!
//! The PID controller models the driver board's closed-loop servo. Its
//! gains, together with the motor's physical parameters, determine the
//! scanner's bandwidth, damping, and settling behaviour.
//!
//! # `no_std`
//!
//! This crate is `no_std` — no heap allocation, pure fixed-size state.
//! Math via `libm`. Runs on embedded targets for firmware-side
//! simulation, pre-emphasis filter design, or feed-forward calculation.

#![no_std]

use libm::sqrtf;

// -----------------------------------------------------------------------
// Motor + driver parameters
// -----------------------------------------------------------------------

/// Complete physical description of one galvo axis: motor, driver, and
/// simulation parameters. Both X and Y axes typically use identical
/// params (same galvo model), but they don't have to.
#[derive(Clone, Debug)]
pub struct GalvoParams {
    // -- Motor mechanical --

    /// Rotor + mirror moment of inertia [kg·m²].
    /// Dominates the system's natural frequency. Real values from
    /// datasheets: CT6215H rotor = 0.011 g·cm² ≈ 1.1e-9 kg·m²,
    /// CT6900H rotor = 0.0019 g·cm² ≈ 1.9e-10 kg·m². With mirror
    /// load, typical range is 3e-10 (small fast) to 5e-9 (budget).
    pub inertia: f32,

    /// Viscous damping coefficient [N·m·s/rad].
    /// Mechanical friction in the bearings. Small for flexure bearings
    /// (~1e-6), larger for ball bearings (~1e-4). Usually dominated by
    /// the electrical damping term K_t·K_e/R from back-EMF.
    pub damping: f32,

    /// Motor torque constant [N·m/A]. Torque = K_t × coil current.
    pub torque_const: f32,

    /// Back-EMF constant [V·s/rad]. V_emf = K_e × angular velocity.
    /// Equals `torque_const` for an ideal motor (energy conservation).
    pub back_emf_const: f32,

    /// Coil DC resistance [Ω].
    pub coil_resistance: f32,

    /// Maximum mechanical deflection angle from center [rad].
    /// Flexure bearings typically limit to ±20° optical (±10° mech).
    /// This is the physical hard stop — the mirror cannot deflect past
    /// this regardless of drive signal. Independent of `projection_angle`.
    pub max_angle: f32,

    /// Projection half-angle [rad]. ILDA full-scale (±32767) maps to
    /// ±projection_angle. This is the *optical* field the show designer
    /// has chosen, not the hardware limit.
    ///
    /// A scanner rated "30 kpps @ 8° ILDA" means it can track the ILDA
    /// test pattern when projection_angle = 4°×(π/180) ≈ 0.070 rad
    /// (half of the 8° total optical angle). The same scanner at 30°
    /// optical (projection_angle ≈ 0.262 rad) needs 3.75× more angular
    /// travel per ILDA unit, so it can only track at ~8 kpps equivalent.
    ///
    /// Must be ≤ max_angle.
    pub projection_angle: f32,

    // -- Driver (PID servo) --

    /// Proportional gain [V/rad]. Primary spring-like restoring force.
    /// Determines the closed-loop natural frequency:
    ///   ω_n ≈ sqrt(K_p · K_t / (R · J))
    pub kp: f32,

    /// Integral gain [V/(rad·s)]. Eliminates steady-state position
    /// error. Usually small relative to K_p to avoid windup oscillation.
    pub ki: f32,

    /// Derivative gain [V·s/rad]. Adds electronic damping on top of the
    /// mechanical + back-EMF damping. Controls overshoot and settling.
    pub kd: f32,

    /// Driver supply voltage [V]. The PID output is hard-clamped to
    /// ±supply_voltage — this models the amplifier's voltage rail, which
    /// limits the maximum coil current and therefore the maximum torque
    /// and acceleration.
    pub supply_voltage: f32,

    /// Integral windup limit [V·s]. Clamps the integral accumulator to
    /// prevent runaway when the galvo is saturated against a hard stop
    /// or the command is beyond reach. Set to supply_voltage / ki for
    /// anti-windup, or f32::MAX to disable.
    pub integral_limit: f32,

    // -- Simulation --

    /// Physics sub-steps per ILDA sample period. Higher values improve
    /// integration accuracy at sharp transients. 4–8 is adequate for
    /// most scan rates; 1 works for smooth content.
    pub substeps: u32,
}

impl GalvoParams {
    /// Derive PID gains from desired closed-loop bandwidth and damping
    /// ratio, given the already-set motor parameters. Overwrites kp, ki,
    /// kd. Call after setting the motor fields.
    ///
    /// - `bandwidth_hz`: desired small-signal -3dB bandwidth [Hz].
    /// - `zeta`: damping ratio. 1.0 = critically damped (no overshoot),
    ///   0.7 = standard underdamped (fast, ~5% overshoot), >1.0 =
    ///   overdamped (slow, no overshoot).
    pub fn tune_pid(&mut self, bandwidth_hz: f32, zeta: f32) {
        let omega_n = 2.0 * core::f32::consts::PI * bandwidth_hz;
        let j = self.inertia;
        let r = self.coil_resistance;
        let kt = self.torque_const;
        let ke = self.back_emf_const;
        let b = self.damping;

        // K_p: sets the natural frequency of the closed loop.
        //   ω_n² = K_p · K_t / (R · J)  →  K_p = ω_n² · R · J / K_t
        self.kp = omega_n * omega_n * r * j / kt;

        // K_d: total damping = mechanical (b) + electrical (K_t·K_e/R)
        //   + electronic (K_d·K_t/R). Solve for the desired ζ:
        //   2·ζ·ω_n·J = b + K_t·K_e/R + K_d·K_t/R
        //   K_d = (2·ζ·ω_n·J − b − K_t·K_e/R) · R / K_t
        let natural_damping = b + kt * ke / r;
        let target_damping = 2.0 * zeta * omega_n * j;
        self.kd = if target_damping > natural_damping {
            (target_damping - natural_damping) * r / kt
        } else {
            0.0
        };

        // K_i: small, for DC accuracy. ω_n / 20 gives a slow integrator
        // that removes steady-state error without destabilizing.
        self.ki = self.kp * omega_n / 20.0;

        // Anti-windup: limit integral to ±1 radian-second worth of supply.
        self.integral_limit = self.supply_voltage / self.ki.max(1e-10);
    }
}

// -----------------------------------------------------------------------
// Presets
// -----------------------------------------------------------------------

/// Budget galvo — heavy mirror, low bandwidth, visible lag and rounding
/// on anything above ~15 kpps. Ball bearings with noticeable friction.
/// Typical of cheap Chinese "20 kpps" scanners that actually track well
/// only at ~12 kpps.
pub fn preset_budget() -> GalvoParams {
    let mut p = GalvoParams {
        inertia: 5.0e-9,
        damping: 1e-5,
        torque_const: 2.0e-3,
        back_emf_const: 2.0e-3,
        coil_resistance: 5.0,
        max_angle: 0.175,            // ±10° mechanical hard stop
        projection_angle: 0.070,     // 8° optical (ILDA test standard)
        kp: 0.0,
        ki: 0.0,
        kd: 0.0,
        supply_voltage: 12.0,
        integral_limit: f32::MAX,
        substeps: 8,
    };
    p.tune_pid(800.0, 0.75);
    p
}

/// Mid-range galvo — 3–4 mm mirror, ~30 kpps rated. Flexure bearings.
/// Modelled after the Cambridge Technology 6215H class. Well-tuned PID,
/// critically damped for zero overshoot on step inputs.
pub fn preset_standard() -> GalvoParams {
    let mut p = GalvoParams {
        inertia: 2.0e-9,
        damping: 2e-6,
        torque_const: 1.5e-3,
        back_emf_const: 1.5e-3,
        coil_resistance: 3.5,
        max_angle: 0.175,            // ±10° mechanical hard stop
        projection_angle: 0.070,     // 8° optical (ILDA test standard)
        kp: 0.0,
        ki: 0.0,
        kd: 0.0,
        supply_voltage: 24.0,
        integral_limit: f32::MAX,
        substeps: 6,
    };
    p.tune_pid(2500.0, 1.0);
    p
}

/// High-performance galvo — small 1.5–2 mm mirror, ~60 kpps rated.
/// Low inertia, high supply voltage, aggressive PID tuning with slight
/// underdamping for speed. Modelled after CT6900H / ScannerMAX class.
pub fn preset_fast() -> GalvoParams {
    let mut p = GalvoParams {
        inertia: 3.0e-10,
        damping: 1e-6,
        torque_const: 0.8e-3,
        back_emf_const: 0.8e-3,
        coil_resistance: 2.5,
        max_angle: 0.14,            // ±8° mechanical hard stop
        projection_angle: 0.070,    // 8° optical (ILDA test standard)
        kp: 0.0,
        ki: 0.0,
        kd: 0.0,
        supply_voltage: 30.0,
        integral_limit: f32::MAX,
        substeps: 4,
    };
    p.tune_pid(5000.0, 0.85);
    p
}

/// Helper: convert an optical projection angle in degrees to the
/// `projection_angle` field value (half-angle in radians).
/// Example: `degrees_to_projection_angle(8.0)` → 0.0698 rad.
pub fn degrees_to_projection_angle(optical_degrees: f32) -> f32 {
    optical_degrees * 0.5 * core::f32::consts::PI / 180.0
}

// -----------------------------------------------------------------------
// Single-axis state
// -----------------------------------------------------------------------

/// State of one galvo axis. Two of these (X, Y) make a complete
/// scanner. All quantities are in SI units (radians, rad/s).
#[derive(Clone, Debug)]
pub struct GalvoAxis {
    /// Current mechanical angle [rad].
    pub theta: f32,
    /// Current angular velocity [rad/s].
    pub omega: f32,
    /// PID integral accumulator [rad·s].
    integral: f32,
    /// Previous position error [rad] — for the derivative term.
    prev_error: f32,
}

impl GalvoAxis {
    pub fn new() -> Self {
        Self {
            theta: 0.0,
            omega: 0.0,
            integral: 0.0,
            prev_error: 0.0,
        }
    }

    /// Advance the axis by one sample period at the given scan rate.
    ///
    /// `command_rad`: target angle [rad].
    /// `scan_rate`: points per second (e.g. 30000).
    /// `params`: motor + driver parameters.
    ///
    /// Returns the simulated position [rad] after the step.
    pub fn step(&mut self, command_rad: f32, scan_rate: u32, params: &GalvoParams) -> f32 {
        let dt_total = 1.0 / scan_rate as f32;
        let n = params.substeps.max(1);
        let dt = dt_total / n as f32;

        for _ in 0..n {
            let error = command_rad - self.theta;

            // PID controller (velocity-form derivative to avoid kick on
            // command changes — differentiate the process variable, not
            // the error).
            self.integral += error * dt;
            // Anti-windup clamp.
            if self.integral > params.integral_limit {
                self.integral = params.integral_limit;
            } else if self.integral < -params.integral_limit {
                self.integral = -params.integral_limit;
            }
            // Derivative-on-measurement: differentiate the process
            // variable (theta) instead of the error. Avoids derivative
            // kick on step command changes. prev_error stores the
            // previous theta; on the first call it's 0, which gives a
            // one-step transient — acceptable.
            let derivative = (self.theta - self.prev_error) / dt;
            self.prev_error = self.theta;

            let v_drive = params.kp * error
                + params.ki * self.integral
                - params.kd * derivative;

            // Clamp to supply rails.
            let v_clamped = clampf(v_drive, -params.supply_voltage, params.supply_voltage);

            // Coil current: I = (V_drive − V_bemf) / R
            let v_bemf = params.back_emf_const * self.omega;
            let i_coil = (v_clamped - v_bemf) / params.coil_resistance;

            // Torque and acceleration.
            let torque = params.torque_const * i_coil - params.damping * self.omega;
            let alpha = torque / params.inertia;

            // Semi-implicit Euler (symplectic): update velocity first,
            // then position using the new velocity. More stable than
            // explicit Euler for oscillatory systems.
            self.omega += alpha * dt;
            self.theta += self.omega * dt;

            // Hard stops at ±max_angle (flexure limit or physical stop).
            if self.theta > params.max_angle {
                self.theta = params.max_angle;
                if self.omega > 0.0 {
                    self.omega = 0.0;
                }
            } else if self.theta < -params.max_angle {
                self.theta = -params.max_angle;
                if self.omega < 0.0 {
                    self.omega = 0.0;
                }
            }
        }

        self.theta
    }
}

impl Default for GalvoAxis {
    fn default() -> Self {
        Self::new()
    }
}

// -----------------------------------------------------------------------
// Dual-axis scanner
// -----------------------------------------------------------------------

/// A complete two-axis galvo scanner: X and Y axes with independent
/// state, shared parameters. Accepts ILDA coordinates (i16) and returns
/// simulated positions in the same space.
#[derive(Clone, Debug)]
pub struct GalvoScanner {
    pub params: GalvoParams,
    pub x: GalvoAxis,
    pub y: GalvoAxis,
    pub scan_rate: u32,
}

impl GalvoScanner {
    pub fn new(params: GalvoParams, scan_rate: u32) -> Self {
        Self {
            params,
            x: GalvoAxis::new(),
            y: GalvoAxis::new(),
            scan_rate,
        }
    }

    /// Convert an ILDA coordinate (±32767) to mechanical angle [rad].
    /// Uses `projection_angle` for the mapping — ±32767 spans the
    /// configured projection field, not the physical hard stop.
    #[inline]
    pub fn ilda_to_rad(&self, val: i16) -> f32 {
        val as f32 / 32767.0 * self.params.projection_angle
    }

    /// Convert a mechanical angle [rad] back to ILDA coordinate.
    /// Uses `projection_angle` — the inverse of `ilda_to_rad`.
    #[inline]
    pub fn rad_to_ilda(&self, rad: f32) -> i16 {
        let v = rad / self.params.projection_angle * 32767.0;
        clampf(v, -32767.0, 32767.0) as i16
    }

    /// Set the projection angle from a total optical angle in degrees.
    /// Example: `set_projection_degrees(30.0)` makes ±32767 span ±15°
    /// mechanical — 3.75× more travel than the ILDA 8° standard.
    pub fn set_projection_degrees(&mut self, optical_degrees: f32) {
        self.params.projection_angle = degrees_to_projection_angle(optical_degrees);
    }

    /// Advance both axes by one sample period. Returns the simulated
    /// (x, y) position in ILDA coordinates.
    pub fn step(&mut self, cmd_x: i16, cmd_y: i16) -> (i16, i16) {
        let rx = self.ilda_to_rad(cmd_x);
        let ry = self.ilda_to_rad(cmd_y);

        let sx = self.x.step(rx, self.scan_rate, &self.params);
        let sy = self.y.step(ry, self.scan_rate, &self.params);

        (self.rad_to_ilda(sx), self.rad_to_ilda(sy))
    }

    /// Step and return the position error magnitude in ILDA units.
    /// Useful for diagnostics — large error means the galvo can't keep
    /// up with the commanded trajectory.
    pub fn step_with_error(&mut self, cmd_x: i16, cmd_y: i16) -> ((i16, i16), f32) {
        let (sx, sy) = self.step(cmd_x, cmd_y);
        let ex = cmd_x as f32 - sx as f32;
        let ey = cmd_y as f32 - sy as f32;
        let err = sqrtf(ex * ex + ey * ey);
        ((sx, sy), err)
    }

    /// Reset both axes to center (0, 0) with zero velocity. Call before
    /// starting a new stream to avoid a transient from the previous
    /// state.
    pub fn reset(&mut self) {
        self.x = GalvoAxis::new();
        self.y = GalvoAxis::new();
    }

    /// Read the current simulated position without advancing time.
    pub fn position(&self) -> (i16, i16) {
        (self.rad_to_ilda(self.x.theta), self.rad_to_ilda(self.y.theta))
    }

    /// Read the current velocity in ILDA units per second.
    pub fn velocity(&self) -> (f32, f32) {
        let scale = 32767.0 / self.params.projection_angle;
        (self.x.omega * scale, self.y.omega * scale)
    }

    /// Read the current position error (command − actual) in radians.
    pub fn error_rad(&self, cmd_x: i16, cmd_y: i16) -> (f32, f32) {
        let rx = self.ilda_to_rad(cmd_x);
        let ry = self.ilda_to_rad(cmd_y);
        (rx - self.x.theta, ry - self.y.theta)
    }
}

// -----------------------------------------------------------------------
// Utilities
// -----------------------------------------------------------------------

#[inline]
fn clampf(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Estimate the small-signal bandwidth [Hz] of a `GalvoParams` config.
/// Useful for verifying that a manually-tuned parameter set produces the
/// expected performance.
pub fn estimate_bandwidth(p: &GalvoParams) -> f32 {
    let omega_n = sqrtf(p.kp * p.torque_const / (p.coil_resistance * p.inertia));
    omega_n / (2.0 * core::f32::consts::PI)
}

/// Estimate the damping ratio ζ of a `GalvoParams` config.
pub fn estimate_damping_ratio(p: &GalvoParams) -> f32 {
    let omega_n = sqrtf(p.kp * p.torque_const / (p.coil_resistance * p.inertia));
    let total_damping = p.damping
        + p.torque_const * p.back_emf_const / p.coil_resistance
        + p.kd * p.torque_const / p.coil_resistance;
    total_damping / (2.0 * p.inertia * omega_n)
}

/// Estimate the maximum angular acceleration [rad/s²] at stall (ω=0).
/// This is the hard physical limit set by supply voltage, coil
/// resistance, torque constant, and inertia.
pub fn estimate_max_accel(p: &GalvoParams) -> f32 {
    let i_max = p.supply_voltage / p.coil_resistance;
    let torque_max = p.torque_const * i_max;
    torque_max / p.inertia
}

/// Estimate the maximum angular velocity [rad/s] at steady-state (no
/// acceleration). Limited by back-EMF: when V_bemf = V_supply, no
/// further current flows and torque drops to zero.
pub fn estimate_max_velocity(p: &GalvoParams) -> f32 {
    p.supply_voltage / p.back_emf_const
}
