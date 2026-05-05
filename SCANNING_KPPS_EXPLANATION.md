# Scanning, kpps, and Vector-to-ILDA Conversion

## 1. What kpps actually means

A laser projector scans **points**, not lines. The galvanometer pair receives a stream of `(x, y, r, g, b)` samples and is driven to each one in turn. The scan rate, expressed in **kpps** (kilo-points per second), is the rate at which those samples are clocked out. It is the laser-projector equivalent of a CRT's pixel clock or an audio DAC's sample rate.

For a stream at *R* kpps:

```
dt_per_point = 1 / (R · 1000)        seconds
             = 1000 / R              microseconds
```

| Scan rate | dt per point |
|-----------|--------------|
| 12 kpps   | 83.3 µs      |
| 20 kpps   | 50.0 µs      |
| 30 kpps   | 33.3 µs      |
| 40 kpps   | 25.0 µs      |
| 60 kpps   | 16.7 µs      |

That `dt_per_point` is fixed for the whole stream. Whether the next point is right next to the current one (a "stopped" galvo) or all the way across the field (a long jump), the projector takes **exactly the same amount of time** to consume it.

The implication is the central fact of laser-show timing:

> **Scan rate is a temporal clock, not a spatial step.** Distance between consecutive points becomes velocity, not duration.

```
v_galvo[i]  =  |P_i − P_{i−1}|  ·  R · 1000     (units / second)
```

A 30 kpps stream that puts 100 points around a unit circle traverses each tiny arc in 33 µs. A 30 kpps stream that puts 2 points at opposite corners of the field traverses the entire diagonal in the same 33 µs (which a real galvo can't physically do, but more on that below).

### Frame rate is derived, not chosen

There is no native concept of a "frame" in the scan stream. A "frame" is just *N* points worth of stream:

```
frame_rate = R · 1000 / N           Hz
```

A 1500-point figure played at 30 kpps refreshes at 20 Hz — flickery. The same figure at 60 kpps refreshes at 40 Hz — solid. To raise the frame rate at fixed kpps you must **reduce the point count**, which means simplifying the figure or increasing the per-step distance (and per-step velocity).

This is the fundamental laser-show tradeoff: **detail vs. flicker vs. brightness** all share one budget.

---

## 2. ILDA vs. traditional vector formats

A traditional vector format (SVG, PostScript, PDF, EPS, DXF) describes a picture as **shape primitives with implicit time**:

- "draw a Bezier curve from (0, 0) to (1, 1) with control points (0.3, 0.8) and (0.7, 0.2)"
- "stroke width 2 px, color blue"
- "draw a circle of radius 5 at (3, 4)"

The renderer can take however long it likes to rasterize this. Time is not part of the format. Resolution is set by the *output device* (the printer, the screen, the rasterizer's tessellation tolerance), not by the file.

ILDA, by contrast, describes a picture as a **point stream with implicit time**:

- "go to (x₀, y₀) emitting color c₀"
- "go to (x₁, y₁) emitting color c₁"
- "go to (x₂, y₂) emitting color c₂"
- ...
- (loop)

Time is *baked in* via the playback rate. The renderer does not get to choose its own resolution — every point in the file is drawn, no points are added, and they are drawn at exactly `dt_per_point` apart.

| Aspect              | SVG / PostScript                   | ILDA                              |
|---------------------|------------------------------------|-----------------------------------|
| Primitive           | Curve / shape                      | Discrete point                    |
| Resolution control  | Renderer-chosen tessellation       | Fixed by file's point count       |
| Time / playback     | Not part of format                 | Implicit via kpps                 |
| Color model         | Per-shape stroke / fill            | Per-point RGB                     |
| Repeated detail     | Cheap (geometry references)        | Expensive (every point is stored) |
| Sharp corners       | Free (vertex of a polyline)        | Require **anchor points**         |
| Variable line width | Stroke width attribute             | Encoded as scan-velocity dwell    |

The semantic gap is profound. SVG says *what to draw*; ILDA says *what the galvo does over time*. Two ILDA files can describe the "same" geometric picture and look completely different on a real projector — corner sharpness, brightness, and flicker all depend on the temporal sampling, not the geometry.

---

## 3. Converting a vector file to ILDA

Given a vector file (a tree of paths and primitives), the goal is to produce an ILDA point stream that, when played at rate *R*, displays the picture with target frame rate *F*. The math factors into four stages.

### 3.1 Point budget

```
N_total = R · 1000 / F              points per frame
```

At 30 kpps and a 25 Hz target: `30000 / 25 = 1200` points per frame. Every line, every corner, every blanked transit must fit in those 1200 samples. Choose *F* to balance flicker (≥ 20 Hz visually solid, ≥ 24 Hz comfortable) against complexity that fits.

### 3.2 Tessellation: turning curves into points

Every curve must be sampled into points. The naive "uniform parameter" sampling (evenly spaced *t* on a Bezier) is wrong because parametric speed varies along the curve. The right rule is **arc-length-uniform sampling**:

```
ds      =  arc length per step                    (chosen, see §3.3)
N_curve =  ⌈ L / ds ⌉                             (points along the curve)
t_k     =  invert_arclength(k · L / N_curve)      (k = 0..N_curve)
P_k     =  curve(t_k)
```

`invert_arclength` is the standard parametric-arc-length inverse: precompute a table of `(s, t)` pairs by adaptive subdivision, then binary-search for each desired `s`. Closed-form for circles and lines; numerical for Beziers.

This guarantees per-step distance ≈ `ds`, which means **per-step velocity ≈ `ds · R · 1000`** is uniform along the curve — i.e. uniform brightness with no compensation needed.

### 3.3 Choosing `ds` (per-step distance)

Two competing constraints:

**Lower bound — flicker / point budget.** `ds` cannot be too small or you'll exhaust the point budget on a single curve and leave nothing for the rest of the frame.

```
ds_min  =  L_total / N_total       (with margin for corners and blanks)
```

**Upper bound — galvo bandwidth.** Real galvos have finite slew rate and settling time. The galvo can track segments below a critical step before it starts visibly lagging or rounding corners. As a rule of thumb (per ILDA test pattern conventions):

```
v_max ≈ (0.10 × field_diagonal) · R       (conservative, well under saturation)
ds_max ≈ v_max / (R · 1000) ≈ 1e-4 × field_diagonal
```

In ILDA's i16 coordinate space (±32767, diagonal ≈ 92681), this gives `ds_max ≈ 9` units per step at any *R* — surprisingly small. Long unbroken straight lines that exceed this are why high-velocity sweeps look dim and blurred on real hardware.

**Pick `ds`** in the range `[ds_min, ds_max]` per curve. Short, detailed curves use small `ds`; long simple sweeps can use larger `ds` up to the bandwidth limit.

### 3.4 Corners: the anchor-point rule

A vertex where the path direction changes by angle θ requires the galvo to decelerate, stop, and re-accelerate. If the stream just hands it the corner point once and moves on, the galvo will physically "round off" the corner because it doesn't have time to reverse direction.

The fix is **anchor points** (also called dwell points): emit *N* identical samples at the corner before continuing. This holds the galvo command steady for `N · dt` while the mechanical system catches up.

```
N_anchor(θ) = round( k_corner · (1 − cos θ) )
```

Typical `k_corner ≈ 8`, so:

| Corner angle | Anchor points |
|--------------|---------------|
| 0° (smooth)  | 0             |
| 30°          | 1             |
| 60°          | 4             |
| 90°          | 8             |
| 135°         | 14            |
| 180° (cusp)  | 16            |

Anchor points have a **second** beneficial side effect that is the topic of this codebase: because they are short-segment / zero-segment dwells, the **velocity-compensation model** correctly identifies them as bright spots. A real laser projecting a square will have visibly brighter corners than edges — exactly what `slowfast` and `12beams` test for in `laser-sender`. So anchor points serve both the mechanical correctness *and* the photometric correctness of the output.

### 3.5 Blanking transits between disjoint paths

A vector file with multiple disjoint paths (e.g. two unconnected shapes) needs blanked transits — laser off — between them. These also consume samples:

```
N_blank ≈ ⌈ |P_end_a − P_start_b| / ds_max_blank ⌉
       +  N_blank_anchor_pre + N_blank_anchor_post
```

Blanked sweeps can use `ds_max_blank ≈ 3 × ds_max` because no light is emitted, so motion blur doesn't matter — only that the galvo arrives intact at the next start point. The pre/post anchors (a few points with laser off, then the same point with laser on, or vice versa) prevent visible "leak" at the start of the next stroke from the laser turning on while the galvo is still moving.

### 3.6 Putting it together

```
budget breakdown for one frame:
  N_curves   = Σ_curve  ceil( L_curve / ds_curve )
  N_anchors  = Σ_corner N_anchor(θ_corner)
  N_blanks   = Σ_gap    N_blank(gap)
  N_total    = N_curves + N_anchors + N_blanks

if N_total > R·1000/F:
  reduce F, or
  increase ds (subject to ds_max), or
  prune detail
```

The conversion routine should report which constraint binds. A "this frame won't fit at 25 Hz / 30 kpps; pick 20 Hz or simplify" diagnostic is far more useful than silently dropping points.

---

## 4. Path optimization

Once a vector file is tessellated into points, the **order** in which paths are visited matters enormously. Two figures with identical strokes and identical tessellation can have a 5× difference in total point count purely because of how the path planner laid out the blanked transits and corner approaches. Optimization is the difference between a frame that fits at 30 Hz and one that fits at 12 Hz.

### 4.1 Travelling-Salesman over disjoint strokes

If the vector file has *K* disjoint open paths, the order they are scanned in determines the total blanked-transit distance:

```
minimize:  Σ_k  |end(path_σ(k)) − start(path_σ(k+1))|
over:      permutations σ of {1..K} and direction choices for each open path
```

This is a generalized TSP with the wrinkle that each path has *two* possible orientations (start→end and end→start) — a problem variant sometimes called the **rural postman problem**. Heuristics that work well in practice:

1. Nearest-neighbour insertion (greedy) — `O(K²)`, gets within ~25% of optimal for typical laser content.
2. 2-opt swap on the resulting tour — refine to within ~5% of optimal.
3. For *K* < 15 (small frame), exact DP-TSP `O(K² · 2^K)` is tractable.

This step alone often shaves 30-50% off blank-transit cost.

### 4.2 Joining co-incident endpoints

If two paths share an endpoint (or are within a small ε), join them into one. This eliminates one blanked transit and its anchor points entirely. For typical SVG output from illustration tools this is huge — illustrators often draw single-stroke logos as dozens of separate Bezier segments that all meet exactly at their endpoints.

### 4.3 Velocity-aware tessellation

Vanilla arc-length-uniform sampling treats every section of every curve identically. A smarter scheme adapts `ds` to local curvature:

```
ds_local(s)  =  clamp( k_quality · (1 / κ(s))^α, ds_min, ds_max )
```

Where `κ(s)` is local curvature. Tight bends (high κ) get small `ds` (more points, slower scan, brighter, sharper). Long gentle arcs (low κ) get larger `ds` (fewer points, faster scan, dimmer but the eye doesn't care about resolution there). The `α ≈ 0.5` exponent gives a nice perceptual balance.

The effect on the velocity-compensation rendering is desirable: tight curves naturally emerge brighter (small step → high comp), straight glides naturally stay dim. This matches how human vision attends to detail in high-curvature regions.

### 4.4 Galvo lookahead / motion planning

The most aggressive optimizer treats the point stream like a CNC trajectory and applies real motion planning:

```
for each segment i:
  v_target[i]  =  ds[i] / dt
  v_max[i]     =  galvo bandwidth-limited max velocity at this curvature
  a_max        =  galvo max acceleration
```

Then forward/backward smooth `v_actual` so it never exceeds `v_max[i]` and never demands an acceleration above `a_max`. This is the classic **lookahead** algorithm from CNC firmware (GRBL, Marlin). Where the bandwidth limit forces a slowdown approaching a sharp corner, *insert anchor points proactively* rather than waiting for the galvo to lag.

Result: visible motion exactly matches the commanded geometry, no rounded corners, no overshoot, no "scanner trails" past sharp cusps. A well-planned 30 kpps stream looks better than a poorly-planned 60 kpps stream on identical hardware.

### 4.5 Brightness equalization via dwell injection

Conversely, if the vector file has thin lines that should look bright and thick areas that should look uniform, we can **add anchor-style dwells along straight runs** to inflate brightness in segments the renderer would otherwise dim out. The velocity-compensation model in this codebase (and on real hardware) makes this directly tunable: brightness ∝ 1/v ∝ 1/ds, so injecting one dwell point every N samples scales perceived brightness by `(N+1)/N`.

This is the inverse of `slowfast`: instead of testing the renderer's velocity comp by emitting an obvious test pattern, an optimizer can shape the brightness of artistic content by choosing where to spend extra dwell budget.

### 4.6 Summary checklist for a good optimizer

When converting a vector file to an ILDA stream targeted at *R* kpps and *F* Hz:

- [ ] Compute point budget `N_total = R·1000/F` and respect it
- [ ] Tessellate curves with arc-length-uniform sampling, `ds` adapted to curvature
- [ ] Insert anchor points at every corner with `N_anchor ∝ (1 − cos θ)`
- [ ] Solve TSP over disjoint open paths to minimize blanked-transit length
- [ ] Join coincident endpoints to eliminate redundant blanks
- [ ] Add small pre/post-blank anchors to prevent stroke-start leak
- [ ] Validate `v[i]` against galvo bandwidth limit; insert dwells where exceeded
- [ ] Apply lookahead acceleration smoothing if the renderer/hardware supports it
- [ ] Optionally: brightness-equalize by injecting dwells in low-curvature regions

A frame that satisfies all of the above will play crisp, bright, and flicker-free on hardware of the modeled bandwidth — which is exactly what the velocity-compensation rendering in `laser-preview` and `laser-preview-3d` is designed to verify before the bits ever hit a real galvo.
