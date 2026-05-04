/// A single laser output point.
///
/// 8 bytes, packed, suitable for zero-copy network transfer.
/// Coordinates use the full `i16` range (±32767) mapped to the DAC output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct LaserPoint {
    pub x: i16,
    pub y: i16,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    /// Master intensity. When 0, the point is blanked (beam off).
    pub intensity: u8,
}

impl LaserPoint {
    pub const SIZE: usize = 8;

    pub const fn new(x: i16, y: i16, r: u8, g: u8, b: u8, intensity: u8) -> Self {
        Self { x, y, r, g, b, intensity }
    }

    /// A blanked point at the origin — safe default output.
    pub const fn blank() -> Self {
        Self { x: 0, y: 0, r: 0, g: 0, b: 0, intensity: 0 }
    }

    #[inline]
    pub const fn is_blanked(&self) -> bool {
        self.intensity == 0
    }

    /// Encode to little-endian bytes.
    pub fn to_bytes(&self, buf: &mut [u8; Self::SIZE]) {
        buf[0..2].copy_from_slice(&self.x.to_le_bytes());
        buf[2..4].copy_from_slice(&self.y.to_le_bytes());
        buf[4] = self.r;
        buf[5] = self.g;
        buf[6] = self.b;
        buf[7] = self.intensity;
    }

    /// Decode from little-endian bytes.
    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Self {
        Self {
            x: i16::from_le_bytes([buf[0], buf[1]]),
            y: i16::from_le_bytes([buf[2], buf[3]]),
            r: buf[4],
            g: buf[5],
            b: buf[6],
            intensity: buf[7],
        }
    }
}
