/// Trait for a dual-channel galvanometer DAC (X/Y axes).
pub trait GalvoDac {
    type Error;

    /// Write X and Y values to the DAC channels.
    /// Values are in the range ±32767 and should be mapped to the DAC's native resolution.
    fn write_xy(&mut self, x: i16, y: i16) -> Result<(), Self::Error>;
}
