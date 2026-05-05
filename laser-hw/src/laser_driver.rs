/// Trait for RGB laser modulation output.
pub trait LaserDriver {
    type Error;

    /// Set laser output levels. Each channel 0-255. Intensity is a master dimmer.
    fn set_output(&mut self, r: u8, g: u8, b: u8, intensity: u8) -> Result<(), Self::Error>;

    /// Blank the laser (all channels off).
    fn blank(&mut self) -> Result<(), Self::Error> {
        self.set_output(0, 0, 0, 0)
    }
}
