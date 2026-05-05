use defmt::*;
use embassy_net::udp::{PacketMetadata, UdpSocket};
use embassy_net::Stack;

use laser_protocol::buffer::PointRingBuffer;
use laser_protocol::point::LaserPoint;
use laser_protocol::wire::{self, MsgType, PacketHeader, StatusPayload, DeviceState};
use laser_protocol::{DEFAULT_PORT, DEFAULT_SCAN_RATE};

/// Size of the point buffer (must match main.rs).
const POINT_BUFFER_SIZE: usize = 2048;

/// Network receiver task. Listens for UDP laser stream packets and pushes
/// points into the shared ring buffer.
#[embassy_executor::task]
pub async fn net_task(
    stack: Stack<'static>,
    buffer: &'static mut PointRingBuffer<POINT_BUFFER_SIZE>,
) {
    // Wait for DHCP lease.
    info!("waiting for network link...");
    stack.wait_config_up().await;
    info!("network up, IP: {:?}", stack.config_v4());

    // UDP socket.
    let mut rx_meta = [PacketMetadata::EMPTY; 16];
    let mut tx_meta = [PacketMetadata::EMPTY; 4];
    let mut rx_buf = [0u8; 1500 * 8];
    let mut tx_buf = [0u8; 256];

    let mut socket = UdpSocket::new(
        stack,
        &mut rx_meta,
        &mut rx_buf,
        &mut tx_meta,
        &mut tx_buf,
    );
    socket.bind(DEFAULT_PORT).unwrap();
    info!("listening on UDP port {}", DEFAULT_PORT);

    let mut point_buf = [LaserPoint::blank(); 174]; // max per packet

    loop {
        let mut pkt_buf = [0u8; 1500];
        let (len, remote) = match socket.recv_from(&mut pkt_buf).await {
            Ok(v) => v,
            Err(e) => {
                warn!("recv error: {:?}", e);
                continue;
            }
        };

        let Some(header) = wire::decode_header(&pkt_buf[..len]) else {
            continue;
        };

        match header.msg_type {
            MsgType::PointData => {
                let n = wire::decode_points(
                    &pkt_buf[PacketHeader::SIZE..len],
                    header.param,
                    &mut point_buf,
                );
                let pushed = buffer.push_slice(&point_buf[..n]);
                if pushed < n {
                    // Buffer full — dropped points.
                    trace!("buffer full, dropped {} points", n - pushed);
                }
            }
            MsgType::Command => {
                if header.param == laser_protocol::Command::Ping as u16 {
                    // Respond with status.
                    let status = StatusPayload {
                        buffer_fill: buffer.len() as u16,
                        buffer_capacity: buffer.capacity() as u16,
                        scan_rate: DEFAULT_SCAN_RATE,
                        state: if buffer.is_empty() {
                            DeviceState::Idle
                        } else {
                            DeviceState::Playing
                        },
                    };
                    let mut resp = [0u8; PacketHeader::SIZE + StatusPayload::SIZE];
                    let hdr = PacketHeader::new(MsgType::Status, header.sequence, 0);
                    let mut hdr_buf = [0u8; PacketHeader::SIZE];
                    hdr.encode(&mut hdr_buf);
                    resp[..PacketHeader::SIZE].copy_from_slice(&hdr_buf);
                    let mut st_buf = [0u8; StatusPayload::SIZE];
                    status.encode(&mut st_buf);
                    resp[PacketHeader::SIZE..PacketHeader::SIZE + StatusPayload::SIZE]
                        .copy_from_slice(&st_buf);
                    let _ = socket.send_to(&resp[..PacketHeader::SIZE + StatusPayload::SIZE], remote).await;
                }
            }
            _ => {}
        }
    }
}
