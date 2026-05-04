use std::net::UdpSocket;
use std::sync::{Arc, Mutex};
use std::thread;

use laser_protocol::point::LaserPoint;
use laser_protocol::wire::{self, MsgType, PacketHeader, StatusPayload, DeviceState};
use laser_protocol::{DEFAULT_PORT, DEFAULT_SCAN_RATE};
use minifb::{Key, Window, WindowOptions};

const WIDTH: usize = 800;
const HEIGHT: usize = 800;
/// How many points to keep for rendering (visible trail).
const DISPLAY_BUFFER_SIZE: usize = 8192;
/// Fade factor per frame (0.0 = instant clear, 1.0 = never fades). Simulates phosphor persistence.
const FADE: f32 = 0.88;

fn main() {
    let bind_addr = format!("0.0.0.0:{DEFAULT_PORT}");
    println!("laser-preview: listening on {bind_addr}");

    let points = Arc::new(Mutex::new(Vec::<LaserPoint>::with_capacity(DISPLAY_BUFFER_SIZE)));
    let points_rx = Arc::clone(&points);

    // Network receiver thread.
    thread::spawn(move || {
        let socket = UdpSocket::bind(&bind_addr).expect("failed to bind UDP socket");
        let mut buf = [0u8; 1500];
        let mut point_buf = [LaserPoint::blank(); wire::MAX_POINTS_PER_PACKET];
        let mut sender_addr = None;

        loop {
            let (len, src) = match socket.recv_from(&mut buf) {
                Ok(v) => v,
                Err(_) => continue,
            };
            sender_addr = Some(src);

            let Some(header) = wire::decode_header(&buf[..len]) else { continue };

            match header.msg_type {
                MsgType::PointData => {
                    let n = wire::decode_points(
                        &buf[PacketHeader::SIZE..len],
                        header.param,
                        &mut point_buf,
                    );
                    let mut pts = points_rx.lock().unwrap();
                    pts.extend_from_slice(&point_buf[..n]);
                    // Keep only the latest points.
                    if pts.len() > DISPLAY_BUFFER_SIZE {
                        let drain = pts.len() - DISPLAY_BUFFER_SIZE;
                        pts.drain(..drain);
                    }
                }
                MsgType::Command => {
                    // Respond to Ping with a Status.
                    if header.param == laser_protocol::Command::Ping as u16 {
                        if let Some(addr) = sender_addr {
                            let status = StatusPayload {
                                buffer_fill: 0,
                                buffer_capacity: DISPLAY_BUFFER_SIZE as u16,
                                scan_rate: DEFAULT_SCAN_RATE,
                                state: DeviceState::Playing,
                            };
                            let mut resp = [0u8; PacketHeader::SIZE + StatusPayload::SIZE];
                            let hdr = PacketHeader::new(MsgType::Status, header.sequence, 0);
                            let mut hdr_buf = [0u8; PacketHeader::SIZE];
                            hdr.encode(&mut hdr_buf);
                            resp[..PacketHeader::SIZE].copy_from_slice(&hdr_buf);
                            let mut st_buf = [0u8; StatusPayload::SIZE];
                            status.encode(&mut st_buf);
                            resp[PacketHeader::SIZE..].copy_from_slice(&st_buf);
                            let _ = socket.send_to(&resp, addr);
                        }
                    }
                }
                _ => {}
            }
        }
    });

    // Render window.
    let mut window = Window::new(
        "Laser Preview",
        WIDTH,
        HEIGHT,
        WindowOptions::default(),
    )
    .expect("failed to create window");

    // ~60 fps
    window.set_target_fps(60);

    let mut framebuf = vec![0u32; WIDTH * HEIGHT];

    while window.is_open() && !window.is_key_down(Key::Escape) {
        // Fade existing pixels (phosphor decay).
        for pixel in framebuf.iter_mut() {
            if *pixel != 0 {
                let r = ((*pixel >> 16) & 0xFF) as f32 * FADE;
                let g = ((*pixel >> 8) & 0xFF) as f32 * FADE;
                let b = (*pixel & 0xFF) as f32 * FADE;
                *pixel = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
            }
        }

        // Draw new points.
        let pts: Vec<LaserPoint> = {
            let mut lock = points.lock().unwrap();
            lock.drain(..).collect()
        };

        if pts.len() >= 2 {
            for pair in pts.windows(2) {
                let a = &pair[0];
                let b = &pair[1];
                // Don't draw lines from or to blanked points.
                if a.is_blanked() || b.is_blanked() {
                    continue;
                }
                let color = point_color(b);
                draw_line(&mut framebuf, a, b, color);
            }
        }

        window
            .update_with_buffer(&framebuf, WIDTH, HEIGHT)
            .expect("failed to update window");
    }
}

fn point_color(p: &LaserPoint) -> u32 {
    // Scale by intensity.
    let scale = p.intensity as u32;
    let r = (p.r as u32 * scale) / 255;
    let g = (p.g as u32 * scale) / 255;
    let b = (p.b as u32 * scale) / 255;
    (r << 16) | (g << 8) | b
}

/// Map laser coordinate (-32768..32767) to pixel coordinate (0..dimension-1).
fn laser_to_px(val: i16, dimension: usize) -> usize {
    let normalized = (val as f32 + 32768.0) / 65535.0;
    let px = (normalized * (dimension - 1) as f32) as isize;
    px.clamp(0, (dimension - 1) as isize) as usize
}

/// Bresenham line drawing.
fn draw_line(buf: &mut [u32], a: &LaserPoint, b: &LaserPoint, color: u32) {
    let x0 = laser_to_px(a.x, WIDTH) as isize;
    let y0 = laser_to_px(a.y, HEIGHT) as isize;
    let x1 = laser_to_px(b.x, WIDTH) as isize;
    let y1 = laser_to_px(b.y, HEIGHT) as isize;

    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx: isize = if x0 < x1 { 1 } else { -1 };
    let sy: isize = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;

    loop {
        if x >= 0 && x < WIDTH as isize && y >= 0 && y < HEIGHT as isize {
            let idx = y as usize * WIDTH + x as usize;
            // Additive blending (simulates laser brightness stacking).
            buf[idx] = add_color(buf[idx], color);
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Additive color blend (saturating).
fn add_color(existing: u32, new: u32) -> u32 {
    let r = ((existing >> 16) & 0xFF) + ((new >> 16) & 0xFF);
    let g = ((existing >> 8) & 0xFF) + ((new >> 8) & 0xFF);
    let b = (existing & 0xFF) + (new & 0xFF);
    (r.min(255) << 16) | (g.min(255) << 8) | b.min(255)
}
