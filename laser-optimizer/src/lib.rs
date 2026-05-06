//! Laser point-stream optimizer.
//!
//! Takes a frame of `LaserPoint`s (from an ILDA file, SVG tessellation,
//! or any other source) and optimizes the scan path for galvanometer
//! playback:
//!
//! - **Corner detection**: measures turning angle at each vertex.
//! - **Anchor insertion**: adds dwell points at sharp corners so the
//!   galvo has time to settle (proportional to 1 − cos θ).
//! - **Resampling**: subdivides long segments (too-fast galvo sweeps)
//!   and decimates short segments (wasted point budget on straight runs).
//! - **Path reordering**: greedy nearest-neighbour TSP over disjoint lit
//!   paths with direction reversal, minimizing blanked-transit distance.
//! - **Blank transit rebuild**: proper pre/post-blank anchors between
//!   disjoint paths to prevent stroke-start light leak.
//!
//! # `no_std` support
//!
//! This crate is `no_std` + `alloc` — it runs on embedded targets with
//! a heap allocator (e.g. `embedded-alloc` on STM32). The `std` feature
//! (on by default) is only used to gate `laser-protocol/std`.

#![no_std]

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use laser_protocol::point::LaserPoint;
use libm::{atan2f, ceilf, cosf, sqrtf};

/// Configuration for the frame optimizer.
pub struct OptimizeConfig {
    /// Anchor point multiplier. N_anchor = k_corner · (1 − cos θ).
    pub anchor_scale: f32,
    /// Minimum direction-change angle (radians) to trigger anchor insertion.
    pub corner_threshold_rad: f32,
    /// Maximum ILDA-unit distance between consecutive lit points.
    /// Segments longer than this are subdivided (resampled).
    pub max_seg_len: f32,
    /// Minimum ILDA-unit distance between consecutive lit points.
    /// Segments shorter than this are pruned (decimated) — unless they
    /// are anchor/dwell points at a corner.
    pub min_seg_len: f32,
    /// Number of blanked pre-transition points (laser off, moving toward
    /// the next path's start) inserted before each blank transit.
    pub blank_pre: usize,
    /// Number of blanked post-transition points (laser off, dwelling at
    /// the next path's start before laser-on) inserted after each blank
    /// transit.
    pub blank_post: usize,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            anchor_scale: 10.0,
            corner_threshold_rad: 0.2618, // ~15°
            max_seg_len: 800.0,
            min_seg_len: 80.0,
            blank_pre: 3,
            blank_post: 5,
        }
    }
}

/// Result of optimizing a frame, with statistics.
pub struct OptimizeResult {
    pub points: Vec<LaserPoint>,
    pub original_count: usize,
    pub path_count: usize,
}

fn dist(a: &LaserPoint, b: &LaserPoint) -> f32 {
    let dx = b.x as f32 - a.x as f32;
    let dy = b.y as f32 - a.y as f32;
    sqrtf(dx * dx + dy * dy)
}

fn lerp_point(a: &LaserPoint, b: &LaserPoint, t: f32) -> LaserPoint {
    let x = (a.x as f32 + (b.x as f32 - a.x as f32) * t) as i16;
    let y = (a.y as f32 + (b.y as f32 - a.y as f32) * t) as i16;
    let r = (a.r as f32 + (b.r as f32 - a.r as f32) * t) as u8;
    let g = (a.g as f32 + (b.g as f32 - a.g as f32) * t) as u8;
    let b_ch = (a.b as f32 + (b.b as f32 - a.b as f32) * t) as u8;
    let i = (a.intensity as f32 + (b.intensity as f32 - a.intensity as f32) * t) as u8;
    LaserPoint::new(x, y, r, g, b_ch, i)
}

/// Split a frame into disjoint lit paths, separated by blanked points.
/// Each path is a `Vec<LaserPoint>` of only lit points. Blanked
/// transitions between them are discarded — the optimizer rebuilds
/// them with proper anchor/transit points.
fn split_paths(frame: &[LaserPoint]) -> Vec<Vec<LaserPoint>> {
    let mut paths: Vec<Vec<LaserPoint>> = Vec::new();
    let mut current: Vec<LaserPoint> = Vec::new();

    for p in frame {
        if p.is_blanked() {
            if !current.is_empty() {
                paths.push(core::mem::take(&mut current));
            }
        } else {
            current.push(*p);
        }
    }
    if !current.is_empty() {
        paths.push(current);
    }
    paths
}

/// Compute the turning angle (in radians) at point `b` given the
/// segments a→b and b→c. Returns 0 for collinear; π for a full
/// reversal. Uses `atan2(cross, dot)` for a signed angle, then takes
/// the absolute value — the sign (left/right turn) doesn't matter for
/// anchor insertion.
fn turning_angle(a: &LaserPoint, b: &LaserPoint, c: &LaserPoint) -> f32 {
    let d1x = b.x as f32 - a.x as f32;
    let d1y = b.y as f32 - a.y as f32;
    let d2x = c.x as f32 - b.x as f32;
    let d2y = c.y as f32 - b.y as f32;
    let dot = d1x * d2x + d1y * d2y;
    let cross = d1x * d2y - d1y * d2x;
    let angle = atan2f(cross, dot);
    if angle < 0.0 { -angle } else { angle }
}

/// Insert anchor (dwell) points at detected corners within a single
/// lit path. A corner is any vertex where the turning angle exceeds
/// `corner_threshold_rad`. The number of inserted dwell copies is
/// `anchor_scale · (1 − cos θ)`, which gives 0 for smooth curves,
/// ~10 for a 90° corner, and ~20 for a 180° cusp.
fn insert_anchors(path: &[LaserPoint], cfg: &OptimizeConfig) -> Vec<LaserPoint> {
    if path.len() < 3 {
        return path.to_vec();
    }

    let mut out = Vec::with_capacity(path.len() * 2);
    out.push(path[0]);

    for i in 1..path.len() - 1 {
        let angle = turning_angle(&path[i - 1], &path[i], &path[i + 1]);
        if angle > cfg.corner_threshold_rad {
            let n = ((cfg.anchor_scale * (1.0 - cosf(angle))) as usize).max(1);
            for _ in 0..n {
                out.push(path[i]);
            }
        } else {
            out.push(path[i]);
        }
    }

    out.push(path[path.len() - 1]);
    out
}

/// Resample a lit path so that no segment exceeds `max_seg_len` and
/// (approximately) no segment is shorter than `min_seg_len`.
///
/// - **Long segments** (> `max_seg_len`) are subdivided with linearly
///   interpolated intermediate points. This limits the galvo's per-step
///   velocity, keeping it within the servo's tracking bandwidth.
/// - **Short segments** (< `min_seg_len`) are decimated (skipped) to
///   save point budget. Exception: anchor clusters (consecutive near-
///   identical points) are preserved — they are intentional dwell points.
fn resample_path(path: &[LaserPoint], cfg: &OptimizeConfig) -> Vec<LaserPoint> {
    if path.len() < 2 {
        return path.to_vec();
    }

    let mut out = Vec::with_capacity(path.len());
    out.push(path[0]);

    let mut i = 1;
    while i < path.len() {
        let prev = *out.last().unwrap();
        let cur = &path[i];
        let d = dist(&prev, cur);

        if d < 0.5 {
            // Near-identical to previous → anchor dwell point, keep it.
            out.push(*cur);
            i += 1;
            continue;
        }

        if d > cfg.max_seg_len {
            // Subdivide: insert intermediate points evenly along the
            // segment so each sub-step ≤ max_seg_len.
            let n = ceilf(d / cfg.max_seg_len) as usize;
            for k in 1..=n {
                let t = k as f32 / n as f32;
                out.push(lerp_point(&prev, cur, t));
            }
            i += 1;
        } else if d < cfg.min_seg_len && i + 1 < path.len() {
            // Too short: skip this point unless the *next* point is a
            // dwell (anchor cluster). Decimation connects prev directly
            // to path[i+1] on the next iteration.
            let next_d = dist(cur, &path[i + 1]);
            if next_d < 0.5 {
                // Next point is part of an anchor cluster — keep current.
                out.push(*cur);
            }
            // Either way, advance past this point.
            i += 1;
        } else {
            out.push(*cur);
            i += 1;
        }
    }

    out
}

/// Solve a greedy nearest-neighbour ordering of `paths` to minimize
/// total blanked-transit distance. For each path, considers both
/// traversal directions (start→end and end→start) since open paths
/// can be scanned either way. This is an O(n²) heuristic for the
/// rural-postman / TSP-with-orientations problem — within ~25% of
/// optimal for typical laser content.
fn reorder_paths(paths: Vec<Vec<LaserPoint>>) -> Vec<Vec<LaserPoint>> {
    if paths.len() <= 1 {
        return paths;
    }

    let n = paths.len();
    let mut used = vec![false; n];
    let mut order: Vec<(usize, bool)> = Vec::with_capacity(n);

    // Seed: pick the path whose endpoint is closest to origin (0, 0).
    let origin = LaserPoint::blank();
    let mut best_i = 0;
    let mut best_d = f32::MAX;
    let mut best_rev = false;
    for (i, p) in paths.iter().enumerate() {
        let d_fwd = dist(&origin, p.first().unwrap());
        let d_rev = dist(&origin, p.last().unwrap());
        if d_fwd < best_d {
            best_d = d_fwd;
            best_i = i;
            best_rev = false;
        }
        if d_rev < best_d {
            best_d = d_rev;
            best_i = i;
            best_rev = true;
        }
    }
    used[best_i] = true;
    order.push((best_i, best_rev));

    // Greedy: always attach the nearest unvisited path to the end of
    // the current tour, choosing whichever direction minimizes the gap.
    for _ in 1..n {
        let (last_i, last_rev) = *order.last().unwrap();
        let last_end = if last_rev {
            paths[last_i].first().unwrap()
        } else {
            paths[last_i].last().unwrap()
        };

        let mut best_i = 0;
        let mut best_d = f32::MAX;
        let mut best_rev = false;

        for (i, p) in paths.iter().enumerate() {
            if used[i] {
                continue;
            }
            let d_fwd = dist(last_end, p.first().unwrap());
            let d_rev = dist(last_end, p.last().unwrap());
            if d_fwd < best_d {
                best_d = d_fwd;
                best_i = i;
                best_rev = false;
            }
            if d_rev < best_d {
                best_d = d_rev;
                best_i = i;
                best_rev = true;
            }
        }

        used[best_i] = true;
        order.push((best_i, best_rev));
    }

    order
        .into_iter()
        .map(|(i, rev)| {
            let mut p = paths[i].clone();
            if rev {
                p.reverse();
            }
            p
        })
        .collect()
}

/// Emit blanked transition points between the end of path `from` and
/// the start of path `to`:
///
/// 1. `blank_pre` points interpolating from `from` toward `to` (laser
///    off, galvo moving). These give the galvo a head start toward the
///    destination before any light is emitted.
/// 2. `blank_post` points dwelling at `to` (laser off, galvo settling).
///    These let the servo damp any residual oscillation before the laser
///    turns back on, preventing a visible "leak" streak at the stroke
///    start.
fn blank_transit(from: &LaserPoint, to: &LaserPoint, cfg: &OptimizeConfig) -> Vec<LaserPoint> {
    let total = cfg.blank_pre + cfg.blank_post;
    let mut out = Vec::with_capacity(total);

    for k in 1..=cfg.blank_pre {
        let t = k as f32 / (cfg.blank_pre + 1) as f32;
        let mut p = lerp_point(from, to, t);
        p.intensity = 0;
        out.push(p);
    }

    for _ in 0..cfg.blank_post {
        let mut p = *to;
        p.intensity = 0;
        out.push(p);
    }

    out
}

/// Optimize a single frame of laser points.
///
/// Pipeline:
/// 1. Split into disjoint lit paths (strip existing blanked transits).
/// 2. For each path: insert anchor points at corners.
/// 3. For each path: resample segments (subdivide long, decimate short).
/// 4. Reorder paths by nearest-neighbour to minimize blank travel.
/// 5. Reassemble with proper blanked transitions between paths.
pub fn optimize_frame(frame: &[LaserPoint], cfg: &OptimizeConfig) -> OptimizeResult {
    let original_count = frame.len();

    let paths = split_paths(frame);
    if paths.is_empty() {
        return OptimizeResult {
            points: Vec::new(),
            original_count,
            path_count: 0,
        };
    }
    let path_count = paths.len();

    let paths: Vec<Vec<LaserPoint>> = paths
        .iter()
        .map(|p| {
            let anchored = insert_anchors(p, cfg);
            resample_path(&anchored, cfg)
        })
        .collect();

    let paths = reorder_paths(paths);

    let mut out: Vec<LaserPoint> = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        if i > 0 {
            let prev_end = out.last().unwrap();
            let next_start = path.first().unwrap();
            let transit = blank_transit(prev_end, next_start, cfg);
            out.extend_from_slice(&transit);
        }
        out.extend_from_slice(path);
    }

    OptimizeResult {
        points: out,
        original_count,
        path_count,
    }
}
