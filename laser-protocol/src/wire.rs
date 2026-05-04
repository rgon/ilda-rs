use crate::point::LaserPoint;

/// Magic bytes: "LS" (Laser Stream).
pub const MAGIC: u16 = 0x4C53;

/// Packet header — 8 bytes, prefixed to every UDP datagram.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PacketHeader {
    pub magic: u16,
    pub msg_type: MsgType,
    pub flags: u8,
    pub sequence: u16,
    /// Interpretation depends on `msg_type`:
    /// - `PointData`: number of `LaserPoint` entries in payload
    /// - `Status`: reserved
    /// - `Command`: sub-command id
    pub param: u16,
}

impl PacketHeader {
    pub const SIZE: usize = 8;

    pub fn new(msg_type: MsgType, sequence: u16, param: u16) -> Self {
        Self { magic: MAGIC, msg_type, flags: 0, sequence, param }
    }

    pub fn encode(&self, buf: &mut [u8; Self::SIZE]) {
        buf[0..2].copy_from_slice(&self.magic.to_le_bytes());
        buf[2] = self.msg_type as u8;
        buf[3] = self.flags;
        buf[4..6].copy_from_slice(&self.sequence.to_le_bytes());
        buf[6..8].copy_from_slice(&self.param.to_le_bytes());
    }

    pub fn decode(buf: &[u8; Self::SIZE]) -> Option<Self> {
        let magic = u16::from_le_bytes([buf[0], buf[1]]);
        if magic != MAGIC {
            return None;
        }
        let msg_type = MsgType::from_u8(buf[2])?;
        Some(Self {
            magic,
            msg_type,
            flags: buf[3],
            sequence: u16::from_le_bytes([buf[4], buf[5]]),
            param: u16::from_le_bytes([buf[6], buf[7]]),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MsgType {
    PointData = 0x01,
    Status = 0x02,
    DeviceInfo = 0x03,
    Command = 0x04,
}

impl MsgType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x01 => Some(Self::PointData),
            0x02 => Some(Self::Status),
            0x03 => Some(Self::DeviceInfo),
            0x04 => Some(Self::Command),
            _ => None,
        }
    }
}

/// Status payload sent from device → sender (12 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatusPayload {
    /// Current number of points buffered on the device.
    pub buffer_fill: u16,
    /// Total buffer capacity.
    pub buffer_capacity: u16,
    /// Current scan rate (points per second).
    pub scan_rate: u32,
    /// Device state flags.
    pub state: DeviceState,
}

impl StatusPayload {
    pub const SIZE: usize = 10;

    pub fn encode(&self, buf: &mut [u8; Self::SIZE]) {
        buf[0..2].copy_from_slice(&self.buffer_fill.to_le_bytes());
        buf[2..4].copy_from_slice(&self.buffer_capacity.to_le_bytes());
        buf[4..8].copy_from_slice(&self.scan_rate.to_le_bytes());
        buf[8] = self.state as u8;
        buf[9] = 0; // padding
    }

    pub fn decode(buf: &[u8; Self::SIZE]) -> Option<Self> {
        Some(Self {
            buffer_fill: u16::from_le_bytes([buf[0], buf[1]]),
            buffer_capacity: u16::from_le_bytes([buf[2], buf[3]]),
            scan_rate: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            state: DeviceState::from_u8(buf[8])?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DeviceState {
    Idle = 0x00,
    Playing = 0x01,
    Blanked = 0x02,
}

impl DeviceState {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(Self::Idle),
            0x01 => Some(Self::Playing),
            0x02 => Some(Self::Blanked),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Packet encode/decode helpers
// ---------------------------------------------------------------------------

/// Maximum points that fit in a single UDP datagram (targeting 1400-byte payload).
pub const MAX_POINTS_PER_PACKET: usize =
    (1400 - PacketHeader::SIZE) / LaserPoint::SIZE;

/// Encode a `PointData` packet into `buf`. Returns the number of bytes written.
///
/// `buf` must be at least `PacketHeader::SIZE + points.len() * LaserPoint::SIZE`.
pub fn encode_point_data(
    buf: &mut [u8],
    sequence: u16,
    points: &[LaserPoint],
) -> usize {
    let point_count = points.len().min(MAX_POINTS_PER_PACKET);
    let total = PacketHeader::SIZE + point_count * LaserPoint::SIZE;
    assert!(buf.len() >= total);

    let header = PacketHeader::new(MsgType::PointData, sequence, point_count as u16);
    let mut hdr_buf = [0u8; PacketHeader::SIZE];
    header.encode(&mut hdr_buf);
    buf[..PacketHeader::SIZE].copy_from_slice(&hdr_buf);

    let mut offset = PacketHeader::SIZE;
    let mut pt_buf = [0u8; LaserPoint::SIZE];
    for p in &points[..point_count] {
        p.to_bytes(&mut pt_buf);
        buf[offset..offset + LaserPoint::SIZE].copy_from_slice(&pt_buf);
        offset += LaserPoint::SIZE;
    }
    total
}

/// Decode a received datagram. On success returns the header and a point count.
/// Points can then be read from `&buf[PacketHeader::SIZE..]` in chunks of `LaserPoint::SIZE`.
pub fn decode_header(buf: &[u8]) -> Option<PacketHeader> {
    if buf.len() < PacketHeader::SIZE {
        return None;
    }
    let mut hdr = [0u8; PacketHeader::SIZE];
    hdr.copy_from_slice(&buf[..PacketHeader::SIZE]);
    PacketHeader::decode(&hdr)
}

/// Extract points from a `PointData` packet payload (after the header).
/// Writes into `out` and returns how many points were decoded.
pub fn decode_points(payload: &[u8], point_count: u16, out: &mut [LaserPoint]) -> usize {
    let n = (point_count as usize)
        .min(payload.len() / LaserPoint::SIZE)
        .min(out.len());
    for i in 0..n {
        let off = i * LaserPoint::SIZE;
        let mut pt_buf = [0u8; LaserPoint::SIZE];
        pt_buf.copy_from_slice(&payload[off..off + LaserPoint::SIZE]);
        out[i] = LaserPoint::from_bytes(&pt_buf);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip() {
        let hdr = PacketHeader::new(MsgType::PointData, 42, 10);
        let mut buf = [0u8; PacketHeader::SIZE];
        hdr.encode(&mut buf);
        let decoded = PacketHeader::decode(&buf).unwrap();
        assert_eq!(decoded, hdr);
    }

    #[test]
    fn bad_magic_rejected() {
        let mut buf = [0u8; PacketHeader::SIZE];
        buf[0] = 0xFF;
        buf[1] = 0xFF;
        assert!(PacketHeader::decode(&buf).is_none());
    }

    #[test]
    fn point_data_round_trip() {
        let points = [
            LaserPoint::new(-1000, 2000, 255, 0, 128, 200),
            LaserPoint::new(500, -700, 0, 255, 0, 100),
            LaserPoint::blank(),
        ];
        let mut buf = [0u8; 1400];
        let len = encode_point_data(&mut buf, 7, &points);
        assert_eq!(len, PacketHeader::SIZE + 3 * LaserPoint::SIZE);

        let hdr = decode_header(&buf).unwrap();
        assert_eq!(hdr.msg_type, MsgType::PointData);
        assert_eq!(hdr.sequence, 7);
        assert_eq!(hdr.param, 3);

        let mut out = [LaserPoint::blank(); 8];
        let n = decode_points(
            &buf[PacketHeader::SIZE..len],
            hdr.param,
            &mut out,
        );
        assert_eq!(n, 3);
        assert_eq!(out[0], points[0]);
        assert_eq!(out[1], points[1]);
        assert_eq!(out[2], points[2]);
    }

    #[test]
    fn status_round_trip() {
        let status = StatusPayload {
            buffer_fill: 1024,
            buffer_capacity: 2048,
            scan_rate: 30000,
            state: DeviceState::Playing,
        };
        let mut buf = [0u8; StatusPayload::SIZE];
        status.encode(&mut buf);
        let decoded = StatusPayload::decode(&buf).unwrap();
        assert_eq!(decoded, status);
    }
}
