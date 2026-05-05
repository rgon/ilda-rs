use crate::dac::GalvoDac;
use crate::laser_driver::LaserDriver;
use laser_protocol::buffer::PointRingBuffer;
use laser_protocol::point::LaserPoint;

/// The scan engine is called by a hardware timer ISR at the scan rate.
/// Each tick it pops one point from the buffer and outputs it to the DAC and laser driver.
pub struct ScanEngine<D: GalvoDac, L: LaserDriver, const N: usize> {
    pub dac: D,
    pub laser: L,
    pub buffer: PointRingBuffer<N>,
    /// Incremented on each underrun (no points available).
    pub underrun_count: u32,
}

impl<D: GalvoDac, L: LaserDriver, const N: usize> ScanEngine<D, L, N> {
    pub fn new(dac: D, laser: L) -> Self {
        Self {
            dac,
            laser,
            buffer: PointRingBuffer::new(),
            underrun_count: 0,
        }
    }

    /// Called by the timer ISR at scan rate. Outputs the next point.
    /// On underrun, outputs a blanked point at origin (safety).
    pub fn tick(&mut self) {
        let point = match self.buffer.pop() {
            Some(p) => p,
            None => {
                self.underrun_count = self.underrun_count.wrapping_add(1);
                LaserPoint::blank()
            }
        };

        // Ignore errors in ISR context — can't do much about them.
        let _ = self.dac.write_xy(point.x, point.y);
        let _ = self.laser.set_output(point.r, point.g, point.b, point.intensity);
    }
}
