mod discover;
mod ilda;
mod stream;

use clap::Parser;
use laser_protocol::DEFAULT_PORT;
use std::fs::File;
use std::io::BufReader;
use std::net::SocketAddr;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "laser-sender", about = "Stream ILDA files to laser devices")]
struct Cli {
    /// Path to an .ild file to stream (not required with --test-pattern).
    file: Option<String>,

    /// Target device address (ip:port). If omitted, uses mDNS discovery.
    #[arg(short, long)]
    target: Option<String>,

    /// Scan rate in points per second.
    #[arg(short, long, default_value_t = 30000)]
    scan_rate: u32,

    /// Number of loops (0 = infinite).
    #[arg(short, long, default_value_t = 0)]
    loops: u32,

    /// Discovery timeout in seconds.
    #[arg(long, default_value_t = 3)]
    discover_timeout: u64,

    /// Generate a test pattern instead of reading a file. Accepts a name:
    /// `circle` (default), `slowfast`. `--test-pattern` alone uses `circle`.
    #[arg(long, value_name = "NAME", num_args = 0..=1, default_missing_value = "circle")]
    test_pattern: Option<String>,

    /// Optimize frames before streaming: insert anchor points at corners,
    /// resample long/short segments, reorder disjoint paths to minimize
    /// blanked travel. Operates per-frame.
    #[arg(long)]
    optimize: bool,

    /// Anchor point multiplier for corner dwell insertion (with --optimize).
    /// Higher = more dwell points at sharp corners. Default: 10.
    #[arg(long, default_value_t = 10.0)]
    anchor_scale: f32,

    /// Max segment length in ILDA units (with --optimize). Segments longer
    /// than this are subdivided. Default: 800.
    #[arg(long, default_value_t = 800.0)]
    max_seg: f32,

    /// Min segment length in ILDA units (with --optimize). Segments shorter
    /// than this are decimated (unless they are anchor dwells). Default: 80.
    #[arg(long, default_value_t = 80.0)]
    min_seg: f32,
}

fn main() {
    let cli = Cli::parse();

    // Load frames.
    let frames = if let Some(name) = cli.test_pattern.as_deref() {
        match name {
            "circle" => {
                println!("generating test circle pattern");
                vec![generate_test_circle(500)]
            }
            "slowfast" => {
                println!("generating slowfast square pattern");
                vec![generate_slowfast_square()]
            }
            "12beams" => {
                println!("generating 12beams pattern");
                vec![generate_12beams()]
            }
            other => {
                eprintln!("unknown --test-pattern '{other}' (expected: circle, slowfast, 12beams)");
                return;
            }
        }
    } else if let Some(path) = cli.file.as_deref() {
        println!("loading {path}");
        let mut reader = BufReader::new(File::open(path).expect("failed to open file"));
        let frames = ilda::parse_ilda(&mut reader).expect("failed to parse ILDA file");
        println!("loaded {} frames", frames.len());
        frames
    } else {
        println!("generating lissajous pattern");
        generate_lissajous_frames(1200, 500)
    };

    if frames.is_empty() {
        eprintln!("no frames found");
        return;
    }

    // Optimize frames if requested.
    let frames = if cli.optimize {
        let cfg = laser_optimizer::OptimizeConfig {
            anchor_scale: cli.anchor_scale,
            max_seg_len: cli.max_seg,
            min_seg_len: cli.min_seg,
            ..Default::default()
        };
        println!("optimizing {} frame(s)...", frames.len());
        frames
            .iter()
            .map(|f| {
                let res = laser_optimizer::optimize_frame(f, &cfg);
                eprintln!(
                    "  optimize: {} pts → {} pts ({} paths, {:.0}% of original)",
                    res.original_count,
                    res.points.len(),
                    res.path_count,
                    res.points.len() as f32 / res.original_count.max(1) as f32 * 100.0
                );
                res.points
            })
            .collect()
    } else {
        frames
    };

    // Resolve target.
    let target = if let Some(addr_str) = &cli.target {
        let addr: SocketAddr = if addr_str.contains(':') {
            addr_str.parse().expect("invalid target address")
        } else {
            format!("{addr_str}:{DEFAULT_PORT}")
                .parse()
                .expect("invalid target address")
        };
        addr
    } else {
        println!("discovering laser devices...");
        let devices = discover::discover_devices(Duration::from_secs(cli.discover_timeout));
        if devices.is_empty() {
            eprintln!("no devices found. Use --target <ip> to specify manually.");
            return;
        }
        println!("found {} device(s):", devices.len());
        for (i, d) in devices.iter().enumerate() {
            println!("  [{i}] {} @ {}", d.name, d.addr);
        }
        // Use first device.
        devices[0].addr
    };

    stream::stream_points(target, &frames, cli.scan_rate, cli.loops)
        .expect("streaming failed");
}

/// Generate a test circle with `n` points.
fn generate_test_circle(n: usize) -> Vec<laser_protocol::point::LaserPoint> {
    use std::f64::consts::TAU;

    let mut points = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64 / n as f64) * TAU;
        let x = (t.cos() * 20000.0) as i16;
        let y = (t.sin() * 20000.0) as i16;
        points.push(laser_protocol::point::LaserPoint::new(x, y, 0, 255, 0, 255));
    }
    points
}

/// Generate a "slowfast" square: traverses the four corners of a square,
/// dwelling at each corner so the galvo sits still (short segments → high
/// velocity compensation → bright dot), then sweeping fast between corners
/// (long segments → low compensation → dim trail).
///
/// Designed to make the velocity-compensation behaviour obvious: corners
/// should glow as bright pinpoints; edges should appear as faint connecting
/// streaks.
fn generate_slowfast_square() -> Vec<laser_protocol::point::LaserPoint> {
    use laser_protocol::point::LaserPoint;

    const HALF: i16 = 18000;
    const DWELL_POINTS: usize = 200; // points spent stopped at each corner
    const TRAVEL_POINTS: usize = 12; // points spent traversing each edge (fast)

    let corners: [(i16, i16, u8, u8, u8); 4] = [
        (-HALF, -HALF, 255, 64, 64),  // red corner
        (HALF, -HALF, 64, 255, 64),   // green corner
        (HALF, HALF, 64, 64, 255),    // blue corner
        (-HALF, HALF, 255, 255, 64),  // yellow corner
    ];

    let mut points = Vec::with_capacity(corners.len() * (DWELL_POINTS + TRAVEL_POINTS));

    for i in 0..corners.len() {
        let (cx, cy, r, g, b) = corners[i];
        // Dwell: emit DWELL_POINTS samples at the same (cx, cy). Segment
        // length between successive points is ~0, so velocity comp pins
        // to the maximum and the corner reads as a bright dot.
        for _ in 0..DWELL_POINTS {
            points.push(LaserPoint::new(cx, cy, r, g, b, 255));
        }

        // Travel: linearly interpolate to the next corner across
        // TRAVEL_POINTS samples. Long per-step distance → low velocity
        // comp → dim streak. Color fades from this corner's color into
        // the next, just to make the direction visually unambiguous.
        let (nx, ny, nr, ng, nb) = corners[(i + 1) % corners.len()];
        for k in 1..=TRAVEL_POINTS {
            let t = k as f32 / TRAVEL_POINTS as f32;
            let x = (cx as f32 + (nx as f32 - cx as f32) * t) as i16;
            let y = (cy as f32 + (ny as f32 - cy as f32) * t) as i16;
            let cr = (r as f32 + (nr as f32 - r as f32) * t) as u8;
            let cg = (g as f32 + (ng as f32 - g as f32) * t) as u8;
            let cb = (b as f32 + (nb as f32 - b as f32) * t) as u8;
            points.push(LaserPoint::new(x, y, cr, cg, cb, 255));
        }
    }

    points
}

/// Generate the "12beams" pattern: 12 dots in a horizontal line, with the
/// laser dwelling on each dot for many sample periods, then jumping to
/// the next dot in a *single* sample period (the maximum-velocity move
/// the constant-rate scan model allows). The laser is on (unblanked) the
/// entire time — so the transition between dots is one fast streak per
/// gap, not a blanked traversal.
///
/// Expected rendering: 12 bright pinpoints (slow scan → high vel_comp)
/// connected by very faint streaks (single-sample fast move → minimum
/// vel_comp).
fn generate_12beams() -> Vec<laser_protocol::point::LaserPoint> {
    use laser_protocol::point::LaserPoint;

    const N_DOTS: usize = 12;
    const DWELL_POINTS: usize = 150;
    const HALF: f32 = 24000.0;

    let mut points = Vec::with_capacity(N_DOTS * DWELL_POINTS);
    for i in 0..N_DOTS {
        let t = i as f32 / (N_DOTS - 1) as f32;
        let x = (-HALF + 2.0 * HALF * t) as i16;
        let y = 0i16;
        for _ in 0..DWELL_POINTS {
            points.push(LaserPoint::new(x, y, 255, 255, 255, 255));
        }
    }
    points
}

/// Generate Lissajous frames with a slowly changing frequency ratio.
///
/// Holds `a = 3` fixed and sweeps `b` from 1 to 5 across `num_frames` frames,
/// producing morphing closed figures (3:1 → 3:2 → 3:3 → 3:4 → 3:5).
fn generate_lissajous_frames(
    num_frames: usize,
    points_per_frame: usize,
) -> Vec<Vec<laser_protocol::point::LaserPoint>> {
    use std::f64::consts::{PI, TAU};
    use laser_protocol::point::LaserPoint;

    const A: f64 = 3.0;
    const DELTA: f64 = PI / 2.0; // phase offset keeps figures open and non-degenerate
    const SCALE: f64 = 20000.0;

    (0..num_frames)
        .map(|fi| {
            // b sweeps 1.0 → 5.0 (exclusive) then wraps
            let b = 1.0 + (fi as f64 / num_frames as f64) * 4.0;
            (0..points_per_frame)
                .map(|pi| {
                    let t = (pi as f64 / points_per_frame as f64) * TAU;
                    let x = ((A * t + DELTA).sin() * SCALE) as i16;
                    let y = ((b * t).sin() * SCALE) as i16;
                    LaserPoint::new(x, y, 255, 255, 255, 255)
                })
                .collect()
        })
        .collect()
}
