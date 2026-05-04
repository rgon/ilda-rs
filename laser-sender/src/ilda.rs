use laser_protocol::point::LaserPoint;
use std::io::{self, Read, Seek, SeekFrom};

/// ILDA file magic: "ILDA"
const ILDA_MAGIC: &[u8; 4] = b"ILDA";

/// Default ILDA color palette (64 entries, standard).
/// Only first 64 colors defined — extended palettes exist but this covers most files.
static DEFAULT_PALETTE: [(u8, u8, u8); 64] = [
    (255, 0, 0),
    (255, 16, 0),
    (255, 32, 0),
    (255, 48, 0),
    (255, 64, 0),
    (255, 80, 0),
    (255, 96, 0),
    (255, 112, 0),
    (255, 128, 0),
    (255, 144, 0),
    (255, 160, 0),
    (255, 176, 0),
    (255, 192, 0),
    (255, 208, 0),
    (255, 224, 0),
    (255, 240, 0),
    (255, 255, 0),
    (224, 255, 0),
    (192, 255, 0),
    (160, 255, 0),
    (128, 255, 0),
    (96, 255, 0),
    (64, 255, 0),
    (32, 255, 0),
    (0, 255, 0),
    (0, 255, 36),
    (0, 255, 73),
    (0, 255, 109),
    (0, 255, 146),
    (0, 255, 182),
    (0, 255, 219),
    (0, 255, 255),
    (0, 227, 255),
    (0, 198, 255),
    (0, 170, 255),
    (0, 142, 255),
    (0, 113, 255),
    (0, 85, 255),
    (0, 56, 255),
    (0, 28, 255),
    (0, 0, 255),
    (32, 0, 255),
    (64, 0, 255),
    (96, 0, 255),
    (128, 0, 255),
    (160, 0, 255),
    (192, 0, 255),
    (224, 0, 255),
    (255, 0, 255),
    (255, 0, 224),
    (255, 0, 192),
    (255, 0, 160),
    (255, 0, 128),
    (255, 0, 96),
    (255, 0, 64),
    (255, 0, 32),
    (128, 128, 128),
    (160, 160, 160),
    (192, 192, 192),
    (224, 224, 224),
    (255, 255, 255),
    (255, 255, 255),
    (255, 255, 255),
    (255, 255, 255),
];

/// Parse an ILDA file and return a vec of frames, each being a vec of `LaserPoint`.
pub fn parse_ilda<R: Read + Seek>(reader: &mut R) -> io::Result<Vec<Vec<LaserPoint>>> {
    let mut frames = Vec::new();

    loop {
        // Read section header (32 bytes).
        let mut header = [0u8; 32];
        match reader.read_exact(&mut header) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }

        // Verify magic.
        if &header[0..4] != ILDA_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not an ILDA file"));
        }

        let format_code = header[7];
        let num_records = u16::from_be_bytes([header[24], header[25]]);
        // let frame_number = u16::from_be_bytes([header[26], header[27]]);
        // let total_frames = u16::from_be_bytes([header[28], header[29]]);

        // num_records == 0 signals end of category.
        if num_records == 0 {
            continue;
        }

        match format_code {
            // Format 0: 3D, indexed color
            0 => {
                let frame = parse_indexed_3d(reader, num_records)?;
                frames.push(frame);
            }
            // Format 1: 2D, indexed color
            1 => {
                let frame = parse_indexed_2d(reader, num_records)?;
                frames.push(frame);
            }
            // Format 2: Color palette — skip for now, use default.
            2 => {
                reader.seek(SeekFrom::Current(num_records as i64 * 3))?;
            }
            // Format 4: 3D, true color (most common in modern files)
            4 => {
                let frame = parse_true_color_3d(reader, num_records)?;
                frames.push(frame);
            }
            // Format 5: 2D, true color
            5 => {
                let frame = parse_true_color_2d(reader, num_records)?;
                frames.push(frame);
            }
            // Unknown format — try to skip.
            _ => {
                eprintln!("ilda: unknown format code {format_code}, skipping section");
                // Can't know record size for unknown formats. Break to avoid corruption.
                break;
            }
        }
    }

    Ok(frames)
}

/// Format 0: 3D indexed color. Each record is 8 bytes.
fn parse_indexed_3d<R: Read>(reader: &mut R, count: u16) -> io::Result<Vec<LaserPoint>> {
    let mut points = Vec::with_capacity(count as usize);
    let mut rec = [0u8; 8];
    for _ in 0..count {
        reader.read_exact(&mut rec)?;
        let x = i16::from_be_bytes([rec[0], rec[1]]);
        let y = i16::from_be_bytes([rec[2], rec[3]]);
        // rec[4..6] = z (ignored for 2D output)
        let status = rec[6];
        let color_idx = rec[7] as usize;
        let blanked = (status & 0x40) != 0;
        let (r, g, b) = if blanked {
            (0, 0, 0)
        } else {
            palette_color(color_idx)
        };
        points.push(LaserPoint::new(x, y, r, g, b, if blanked { 0 } else { 255 }));
    }
    Ok(points)
}

/// Format 1: 2D indexed color. Each record is 6 bytes.
fn parse_indexed_2d<R: Read>(reader: &mut R, count: u16) -> io::Result<Vec<LaserPoint>> {
    let mut points = Vec::with_capacity(count as usize);
    let mut rec = [0u8; 6];
    for _ in 0..count {
        reader.read_exact(&mut rec)?;
        let x = i16::from_be_bytes([rec[0], rec[1]]);
        let y = i16::from_be_bytes([rec[2], rec[3]]);
        let status = rec[4];
        let color_idx = rec[5] as usize;
        let blanked = (status & 0x40) != 0;
        let (r, g, b) = if blanked {
            (0, 0, 0)
        } else {
            palette_color(color_idx)
        };
        points.push(LaserPoint::new(x, y, r, g, b, if blanked { 0 } else { 255 }));
    }
    Ok(points)
}

/// Format 4: 3D true color. Each record is 10 bytes.
fn parse_true_color_3d<R: Read>(reader: &mut R, count: u16) -> io::Result<Vec<LaserPoint>> {
    let mut points = Vec::with_capacity(count as usize);
    let mut rec = [0u8; 10];
    for _ in 0..count {
        reader.read_exact(&mut rec)?;
        let x = i16::from_be_bytes([rec[0], rec[1]]);
        let y = i16::from_be_bytes([rec[2], rec[3]]);
        // rec[4..6] = z (ignored)
        let status = rec[6];
        let blanked = (status & 0x40) != 0;
        let b = rec[7];
        let g = rec[8];
        let r = rec[9];
        points.push(LaserPoint::new(
            x,
            y,
            if blanked { 0 } else { r },
            if blanked { 0 } else { g },
            if blanked { 0 } else { b },
            if blanked { 0 } else { 255 },
        ));
    }
    Ok(points)
}

/// Format 5: 2D true color. Each record is 8 bytes.
fn parse_true_color_2d<R: Read>(reader: &mut R, count: u16) -> io::Result<Vec<LaserPoint>> {
    let mut points = Vec::with_capacity(count as usize);
    let mut rec = [0u8; 8];
    for _ in 0..count {
        reader.read_exact(&mut rec)?;
        let x = i16::from_be_bytes([rec[0], rec[1]]);
        let y = i16::from_be_bytes([rec[2], rec[3]]);
        let status = rec[4];
        let blanked = (status & 0x40) != 0;
        let b = rec[5];
        let g = rec[6];
        let r = rec[7];
        points.push(LaserPoint::new(
            x,
            y,
            if blanked { 0 } else { r },
            if blanked { 0 } else { g },
            if blanked { 0 } else { b },
            if blanked { 0 } else { 255 },
        ));
    }
    Ok(points)
}

fn palette_color(idx: usize) -> (u8, u8, u8) {
    if idx < DEFAULT_PALETTE.len() {
        DEFAULT_PALETTE[idx]
    } else {
        (255, 255, 255) // fallback: white
    }
}
