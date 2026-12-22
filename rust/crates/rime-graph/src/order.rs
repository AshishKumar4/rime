/// Which operations come before which, one row of bits an operation.
pub(crate) struct Order {
    words: usize,
    bits: Vec<u64>,
}

impl Order {
    /// `ops` operations, none before another.
    pub(crate) fn new(ops: usize) -> Self {
        let words = ops.div_ceil(64);
        Self {
            words,
            bits: vec![0; words * ops],
        }
    }

    /// Whether `first` comes before `next`.
    pub(crate) fn has(&self, first: usize, next: usize) -> bool {
        (self.bits[next * self.words + first / 64] >> (first % 64)) & 1 == 1
    }

    /// Puts `first`, and all that comes before it, before `next`.
    pub(crate) fn put(&mut self, first: usize, next: usize) {
        let mut word = 0usize;
        while word < self.words {
            let before_first = self.bits[first * self.words + word];
            self.bits[next * self.words + word] |= before_first;
            word += 1;
        }
        self.bits[next * self.words + first / 64] |= 1 << (first % 64);
    }
}
