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

    /// Generate a test pattern instead of reading a file.
    #[arg(long)]
    test_pattern: bool,
}

fn main() {
    let cli = Cli::parse();

    // Load frames.
    let frames = if cli.test_pattern {
        println!("generating test circle pattern");
        vec![generate_test_circle(500)]
    } else {
        let path = cli.file.as_deref().expect("provide an .ild file or use --test-pattern");
        println!("loading {path}");
        let mut reader = BufReader::new(File::open(path).expect("failed to open file"));
        let frames = ilda::parse_ilda(&mut reader).expect("failed to parse ILDA file");
        println!("loaded {} frames", frames.len());
        frames
    };

    if frames.is_empty() {
        eprintln!("no frames found");
        return;
    }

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
