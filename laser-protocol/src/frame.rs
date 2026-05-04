use crate::point::LaserPoint;

/// A borrowed view of a sequence of laser points forming one frame.
///
/// Frames are a logical grouping used by the ILDA file format and the sender.
/// The streaming protocol sends raw points — frame boundaries are not preserved
/// on the wire. The device simply consumes points from its buffer.
#[derive(Clone, Debug)]
pub struct LaserFrame<'a> {
    points: &'a [LaserPoint],
}

impl<'a> LaserFrame<'a> {
    pub const fn new(points: &'a [LaserPoint]) -> Self {
        Self { points }
    }

    pub const fn points(&self) -> &[LaserPoint] {
        self.points
    }

    pub const fn len(&self) -> usize {
        self.points.len()
    }

    pub const fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}
