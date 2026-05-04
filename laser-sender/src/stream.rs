use laser_protocol::point::LaserPoint;
use laser_protocol::wire::{self, MAX_POINTS_PER_PACKET};
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

/// Streams laser points to a target at the given scan rate (points per second).
/// Loops the content `loops` times (0 = infinite).
pub fn stream_points(
    target: SocketAddr,
    frames: &[Vec<LaserPoint>],
    scan_rate: u32,
    loops: u32,
) -> io::Result<()> {
    if frames.is_empty() {
        eprintln!("no frames to stream");
        return Ok(());
    }

    let socket = UdpSocket::bind("0.0.0.0:0")?;
    let point_interval = Duration::from_secs_f64(1.0 / scan_rate as f64);

    // Flatten all frames into one point sequence.
    let all_points: Vec<LaserPoint> = frames.iter().flat_map(|f| f.iter().copied()).collect();
    let total_points = all_points.len();
    println!(
        "streaming {} points ({} frames) at {} pps to {}",
        total_points,
        frames.len(),
        scan_rate,
        target,
    );

    let mut buf = [0u8; 1500];
    let mut sequence: u16 = 0;
    let mut iteration = 0u32;

    loop {
        let start = Instant::now();
        let mut offset = 0;

        while offset < total_points {
            let chunk_end = (offset + MAX_POINTS_PER_PACKET).min(total_points);
            let chunk = &all_points[offset..chunk_end];
            let len = wire::encode_point_data(&mut buf, sequence, chunk);
            socket.send_to(&buf[..len], target)?;

            sequence = sequence.wrapping_add(1);
            offset = chunk_end;

            // Pace sending: wait for the time it takes to play this chunk.
            let elapsed = start.elapsed();
            let expected = point_interval * offset as u32;
            if expected > elapsed {
                std::thread::sleep(expected - elapsed);
            }
        }

        iteration += 1;
        if loops > 0 && iteration >= loops {
            break;
        }
        // Brief inter-frame gap (real device would loop seamlessly via its ring buffer).
        std::thread::sleep(Duration::from_millis(50));
    }

    println!("streaming complete ({iteration} loops)");
    Ok(())
}
