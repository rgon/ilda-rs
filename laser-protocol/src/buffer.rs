use crate::point::LaserPoint;

/// Fixed-capacity single-producer single-consumer ring buffer for `LaserPoint`.
///
/// Designed for the firmware use-case: the network task pushes points,
/// the scanner ISR pops them. Uses raw index arithmetic (no atomics) —
/// the caller must ensure SPSC discipline (one writer, one reader, with
/// appropriate memory barriers on the target platform).
///
/// `N` must be a power of two.
pub struct PointRingBuffer<const N: usize> {
    buf: [LaserPoint; N],
    /// Next write position (only modified by producer).
    head: usize,
    /// Next read position (only modified by consumer).
    tail: usize,
}

impl<const N: usize> PointRingBuffer<N> {
    const MASK: usize = N - 1;

    pub const fn new() -> Self {
        // Compile-time check: N must be a power of two.
        assert!(N > 0 && (N & (N - 1)) == 0, "N must be a power of two");
        Self {
            buf: [LaserPoint::blank(); N],
            head: 0,
            tail: 0,
        }
    }

    /// Number of points available to read.
    #[inline]
    pub fn len(&self) -> usize {
        self.head.wrapping_sub(self.tail) & Self::MASK
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head == self.tail
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == N - 1
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        N - 1
    }

    /// Push a single point. Returns `false` if full.
    #[inline]
    pub fn push(&mut self, point: LaserPoint) -> bool {
        if self.is_full() {
            return false;
        }
        self.buf[self.head & Self::MASK] = point;
        self.head = self.head.wrapping_add(1);
        true
    }

    /// Push a slice of points. Returns the number actually pushed.
    pub fn push_slice(&mut self, points: &[LaserPoint]) -> usize {
        let mut count = 0;
        for &p in points {
            if !self.push(p) {
                break;
            }
            count += 1;
        }
        count
    }

    /// Pop a single point. Returns `None` if empty.
    #[inline]
    pub fn pop(&mut self) -> Option<LaserPoint> {
        if self.is_empty() {
            return None;
        }
        let point = self.buf[self.tail & Self::MASK];
        self.tail = self.tail.wrapping_add(1);
        Some(point)
    }

    /// Discard all buffered points.
    pub fn clear(&mut self) {
        self.tail = self.head;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_pop_basic() {
        let mut buf = PointRingBuffer::<8>::new();
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), 7);

        let p = LaserPoint::new(100, 200, 255, 0, 0, 255);
        assert!(buf.push(p));
        assert_eq!(buf.len(), 1);

        let out = buf.pop().unwrap();
        assert_eq!(out, p);
        assert!(buf.is_empty());
    }

    #[test]
    fn fill_and_overflow() {
        let mut buf = PointRingBuffer::<4>::new();
        // capacity is 3 (N-1)
        assert!(buf.push(LaserPoint::blank()));
        assert!(buf.push(LaserPoint::blank()));
        assert!(buf.push(LaserPoint::blank()));
        assert!(buf.is_full());
        assert!(!buf.push(LaserPoint::blank())); // overflow
    }

    #[test]
    fn push_slice() {
        let mut buf = PointRingBuffer::<8>::new();
        let points = [LaserPoint::new(1, 2, 3, 4, 5, 6); 10];
        let pushed = buf.push_slice(&points);
        assert_eq!(pushed, 7); // capacity is 7
        assert!(buf.is_full());
    }

    #[test]
    fn wrap_around() {
        let mut buf = PointRingBuffer::<4>::new();
        for i in 0..20u16 {
            let p = LaserPoint::new(i as i16, 0, 0, 0, 0, 255);
            // drain one to make room
            if buf.is_full() {
                buf.pop();
            }
            assert!(buf.push(p));
        }
        // last 3 pushed: 17, 18, 19
        assert_eq!(buf.pop().unwrap().x, 17);
        assert_eq!(buf.pop().unwrap().x, 18);
        assert_eq!(buf.pop().unwrap().x, 19);
        assert!(buf.is_empty());
    }

    #[test]
    fn clear() {
        let mut buf = PointRingBuffer::<8>::new();
        buf.push_slice(&[LaserPoint::blank(); 5]);
        assert_eq!(buf.len(), 5);
        buf.clear();
        assert!(buf.is_empty());
    }
}
