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

// Velocity / dwell-time compensation. Scan rate is constant (one ILDA
// point per dt), so segment length in pixels is proportional to galvo
// velocity. Brightness per pixel scales as 1/velocity: slow scan
// concentrates energy, fast scan spreads it thin. Blanked points still
// consume one dt of travel time, so they correctly affect the velocity
// at the next lit point.
const VEL_REF_LEN: f32 = 10.0;
const VEL_MIN_COMP: f32 = 0.1;
const VEL_MAX_COMP: f32 = 20.0;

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
    // Carries the last point across frames so the velocity at the first
    // point of a new batch is still computed correctly (rather than
    // defaulting to neutral when each frame's batch is short).
    let mut prev_for_velocity: Option<LaserPoint> = None;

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

        if !pts.is_empty() {
            // Per-point velocity compensation. v_comp[i] is computed from
            // the pixel-space distance between point i-1 and point i —
            // i.e. the velocity at which the galvo arrived at point i.
            // Blanked points participate in the time budget (constant
            // scan rate), so a lit point preceded by a blanked traversal
            // still gets the right velocity.
            let mut v_comp: Vec<f32> = Vec::with_capacity(pts.len());
            let mut prev = prev_for_velocity;
            for p in &pts {
                let comp = match prev {
                    Some(pp) => {
                        let dx = laser_to_px(p.x, WIDTH) as f32 - laser_to_px(pp.x, WIDTH) as f32;
                        let dy = laser_to_px(p.y, HEIGHT) as f32 - laser_to_px(pp.y, HEIGHT) as f32;
                        let seg = (dx * dx + dy * dy).sqrt();
                        (VEL_REF_LEN / seg.max(1e-3)).clamp(VEL_MIN_COMP, VEL_MAX_COMP)
                    }
                    None => 1.0,
                };
                v_comp.push(comp);
                prev = Some(*p);
            }
            prev_for_velocity = pts.last().copied();

            for i in 0..pts.len().saturating_sub(1) {
                let a = &pts[i];
                let b = &pts[i + 1];
                if a.is_blanked() || b.is_blanked() {
                    continue;
                }
                // Average comp across the segment endpoints — Bresenham
                // draws a flat-color line, so per-line scaling is the
                // best we can do without a per-pixel interpolator.
                let comp = (v_comp[i] + v_comp[i + 1]) * 0.5;
                let color = scale_color(point_color(b), comp);
                draw_line(&mut framebuf, a, b, color);

                // Halo stamp for slow/stopped points. A 1-pixel line at a
                // dwell coordinate caps at 255/channel under additive
                // blending — invisible against streaks. Real laser dots
                // bloom outward; we approximate by stamping a small disk
                // whose radius grows with comp. comp ≤ 1 → no extra
                // (already a streak); comp = 20 → ~3px radius dot.
                let halo_r = ((comp - 1.0).max(0.0).sqrt() * 0.9) as i32;
                if halo_r > 0 {
                    stamp_disk(&mut framebuf, b, halo_r, color);
                }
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

/// Stamp a filled disk of given pixel radius at point `p`, additively.
/// Falloff is quadratic toward the edge (1 - r²/R²).
fn stamp_disk(buf: &mut [u32], p: &LaserPoint, radius: i32, color: u32) {
    let cx = laser_to_px(p.x, WIDTH) as i32;
    let cy = laser_to_px(p.y, HEIGHT) as i32;
    let r2 = (radius * radius) as f32;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let d2 = (dx * dx + dy * dy) as f32;
            if d2 > r2 {
                continue;
            }
            let x = cx + dx;
            let y = cy + dy;
            if x < 0 || x >= WIDTH as i32 || y < 0 || y >= HEIGHT as i32 {
                continue;
            }
            let falloff = 1.0 - d2 / r2.max(1.0);
            let scaled = scale_color(color, falloff);
            let idx = y as usize * WIDTH + x as usize;
            buf[idx] = add_color(buf[idx], scaled);
        }
    }
}

/// Scale an 0xRRGGBB color by a float factor, saturating to 255.
fn scale_color(color: u32, factor: f32) -> u32 {
    let r = (((color >> 16) & 0xFF) as f32 * factor).min(255.0) as u32;
    let g = (((color >> 8) & 0xFF) as f32 * factor).min(255.0) as u32;
    let b = ((color & 0xFF) as f32 * factor).min(255.0) as u32;
    (r << 16) | (g << 8) | b
}

/// Additive color blend (saturating).
fn add_color(existing: u32, new: u32) -> u32 {
    let r = ((existing >> 16) & 0xFF) + ((new >> 16) & 0xFF);
    let g = ((existing >> 8) & 0xFF) + ((new >> 8) & 0xFF);
    let b = (existing & 0xFF) + (new & 0xFF);
    (r.min(255) << 16) | (g.min(255) << 8) | b.min(255)
}
