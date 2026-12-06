use std::ops::Range;

/// Sorted, disjoint runs. Short gaps in fragmented spatial lists cost one byte.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Spans(Vec<u8>);

impl Spans {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(super) fn from_words(words: &[u64], origin: usize) -> Self {
        let mut runs = SpanBuilder::default();
        for (i, &bits) in words.iter().enumerate() {
            let mut remaining = bits;
            while remaining != 0 {
                let first = remaining.trailing_zeros();
                let last = first + (remaining >> first).trailing_ones();
                let base = origin + i * 64;
                runs.append(base + first as usize..base + last as usize, true);
                remaining = if last == 64 {
                    0
                } else {
                    remaining & (u64::MAX << last)
                };
            }
        }
        runs.finish()
    }
    pub(super) fn bytes(&self) -> usize {
        self.0.capacity()
    }

    fn integer(&mut self, mut n: usize) {
        while n >= 128 {
            self.0.push(n as u8 | 128);
            n >>= 7;
        }
        self.0.push(n as u8);
    }

    pub(super) fn push(&mut self, previous: usize, run: Range<usize>) {
        self.integer(run.start - previous);
        self.integer(run.len());
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        let mut bytes = self.0.iter().copied();
        let mut end = 0;
        std::iter::from_fn(move || {
            let mut next = || {
                let mut value = 0;
                for shift in (0..usize::BITS).step_by(7) {
                    let byte = bytes.next()?;
                    value |= usize::from(byte & 127) << shift;
                    if byte < 128 {
                        return Some(value);
                    }
                }
                unreachable!("span exceeds address space")
            };
            let start = end + next()?;
            end = start + next().expect("span length");
            Some(start..end)
        })
    }
}

#[derive(Default, Clone)]
pub(super) struct SpanBuilder {
    spans: Spans,
    previous: usize,
    pending: Range<usize>,
}

impl SpanBuilder {
    pub(super) fn append(&mut self, run: Range<usize>, join: bool) {
        if run.is_empty() {
            return;
        }
        if join && self.pending.end == run.start && !self.pending.is_empty() {
            self.pending.end = run.end;
        } else {
            self.flush();
            self.pending = run;
        }
    }

    fn flush(&mut self) {
        if !self.pending.is_empty() {
            self.spans.push(self.previous, self.pending.clone());
            self.previous = self.pending.end;
        }
    }

    pub(super) fn finish(mut self) -> Spans {
        self.flush();
        self.spans.0.shrink_to_fit();
        self.spans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_runs() {
        let mut builder = SpanBuilder::default();
        builder.append(7..7, true);
        builder.append(130..290, true);
        builder.append(290..312, true);
        builder.append(312..313, false);
        builder.append(780..990, true);
        let runs = builder.finish();
        assert_eq!(
            runs.iter().collect::<Vec<_>>(),
            [130..312, 312..313, 780..990]
        );
    }
}
