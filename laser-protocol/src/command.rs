/// Commands sent from sender → device (or device → sender as acknowledgement).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum Command {
    /// Begin playback (start consuming buffer).
    Start = 0x0001,
    /// Stop playback, blank output, flush buffer.
    Stop = 0x0002,
    /// Blank output but keep buffer contents.
    Blank = 0x0003,
    /// Request device info (device responds with `DeviceInfo`).
    Ping = 0x0004,
    /// Set scan rate. Payload: u32 scan rate in points/sec (in the 4 bytes following the header).
    SetScanRate = 0x0010,
}

impl Command {
    pub fn from_u16(v: u16) -> Option<Self> {
        match v {
            0x0001 => Some(Self::Start),
            0x0002 => Some(Self::Stop),
            0x0003 => Some(Self::Blank),
            0x0004 => Some(Self::Ping),
            0x0010 => Some(Self::SetScanRate),
            _ => None,
        }
    }
}
