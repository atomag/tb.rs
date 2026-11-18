//! Geometry-static integral tiles. The dense metric and Hamiltonian keep their
//! solver layout; only directed ten-component integral records are tiled.
//! A small tile directory gives constant-time access in Fock/Mulliken kernels.
use crate::error::{Error, Result};

pub(crate) const TILE: usize = 16;

#[derive(Debug, Clone)]
pub(crate) struct IntegralTiles {
    pub(crate) n: usize,
    pub(crate) tiles_per_row: usize,
    pub(crate) offsets: Vec<u32>,
    pub(crate) header_records: usize,
    pub(crate) record_count: usize,
}

impl IntegralTiles {
    pub(crate) fn consider(n: usize) -> bool { n >= 256 }
    /// Retain whole tiles touched by potentially nonzero shell pairs. This
    /// prefilter proves that *all* primitives fail the existing intcut test.
    /// In particular a*b/(a+b) >= min(a,b)/2. The extra factor of two below
    /// leaves ample margin for native/twofold coordinate and exponent rounding.
    /// Coefficients, cancellation and density magnitudes never screen support.
    pub(crate) fn from_shells(
        n: usize,
        starts: &[usize],
        counts: &[usize],
        minimum_exponents: &[f64],
        intcut: f64,
        distance_squared: impl Fn(usize, usize) -> f64,
    ) -> Result<Option<Self>> {
        if !Self::consider(n) {
            return Ok(None);
        }
        if starts.len() != counts.len()
            || starts.len() != minimum_exponents.len()
            || !intcut.is_finite()
            || intcut <= 0.0
        {
            return Err(Error::InvalidInput(
                "invalid integral tile shell descriptors".into(),
            ));
        }
        for ((&start, &count), &exponent) in starts.iter().zip(counts).zip(minimum_exponents) {
            if count == 0
                || count > TILE
                || start.checked_add(count).is_none_or(|end| end > n)
                || !exponent.is_finite()
                || exponent <= 0.0
            {
                return Err(Error::InvalidInput(
                    "invalid integral tile shell range or exponent".into(),
                ));
            }
        }
        let side = n.div_ceil(TILE);
        let directory_len = side
            .checked_mul(side)
            .ok_or_else(|| Error::InvalidInput("integral tile directory overflows usize".into()))?;
        let mut active = vec![false; directory_len];
        for row in 0..starts.len() {
            for col in 0..starts.len() {
                let r2 = distance_squared(row, col);
                if r2.is_nan() || r2 < 0.0 {
                    return Err(Error::InvalidInput("invalid integral tile distance".into()));
                }
                // Infinity denotes the absence of any image in the exact image list.
                if r2 == f64::INFINITY {
                    continue;
                }
                let exponent = minimum_exponents[row].min(minimum_exponents[col]);
                let lower_bound = 0.25 * exponent * r2;
                if exponent >= f64::from(f32::MIN_POSITIVE) && lower_bound > intcut {
                    continue;
                }
                for r in starts[row] / TILE..=(starts[row] + counts[row] - 1) / TILE {
                    for c in starts[col] / TILE..=(starts[col] + counts[col] - 1) / TILE {
                        active[r * side + c] = true;
                    }
                }
            }
        }
        Self::from_mask(n, active)
    }

    pub(crate) fn from_hamiltonian_integrals(
        n: usize,
        integrals: &crate::electronic::integrals::HamiltonianIntegrals,
    ) -> Result<Option<Self>> {
        if !Self::consider(n) {
            return Ok(None);
        }
        let side = n.div_ceil(TILE);
        let directory_len = side
            .checked_mul(side)
            .ok_or_else(|| Error::InvalidInput("integral tile directory overflows usize".into()))?;
        let mut active = vec![false; directory_len];
        for col_shell in 0..integrals.overlap_shells.len() {
            for span in integrals.overlap_shells.column(col_shell) {
                if span.nrows == 0
                    || span.ncols == 0
                    || span.row_start.checked_add(span.nrows).is_none_or(|end| end > n)
                    || span.col_start.checked_add(span.ncols).is_none_or(|end| end > n)
                {
                    return Err(Error::InvalidInput(
                        "invalid HamiltonianIntegrals overlap block range".into(),
                    ));
                }
                for r in span.row_start / TILE..=(span.row_start + span.nrows - 1) / TILE {
                    for c in span.col_start / TILE..=(span.col_start + span.ncols - 1) / TILE {
                        active[r * side + c] = true;
                    }
                }
            }
        }
        for block in &integrals.multipole_blocks {
            let span = block.span;
            if span.nrows == 0
                || span.ncols == 0
                || span.row_start.checked_add(span.nrows).is_none_or(|end| end > n)
                || span.col_start.checked_add(span.ncols).is_none_or(|end| end > n)
            {
                return Err(Error::InvalidInput(
                    "invalid HamiltonianIntegrals multipole block range".into(),
                ));
            }
            for r in span.row_start / TILE..=(span.row_start + span.nrows - 1) / TILE {
                for c in span.col_start / TILE..=(span.col_start + span.ncols - 1) / TILE {
                    active[r * side + c] = true;
                }
            }
        }
        Self::from_mask(n, active)
    }

    fn from_mask(n: usize, active: Vec<bool>) -> Result<Option<Self>> {
        let side = n.div_ceil(TILE);
        let header_records = 1 + active.len().div_ceil(10);
        let count = active.iter().filter(|&&x| x).count();
        let record_count = count
            .checked_mul(TILE * TILE)
            .and_then(|v| v.checked_add(header_records))
            .ok_or_else(|| Error::InvalidInput("integral tile payload overflows usize".into()))?;
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("integral tile dense extent overflows usize".into())
        })?;
        // Dense storage is the explicit high-occupancy layout. A useful memory
        // margin avoids padding/index overhead for small or compact geometries.
        if record_count > square - square / 4 {
            return Ok(None);
        }
        if record_count > u32::MAX as usize {
            return Err(Error::InvalidInput(
                "integral tile offsets exceed u32".into(),
            ));
        }
        let mut next = header_records;
        let offsets = active
            .into_iter()
            .map(|live| {
                if live {
                    let start = next;
                    next += TILE * TILE;
                    start as u32
                } else {
                    0
                }
            })
            .collect();
        Ok(Some(Self {
            n,
            tiles_per_row: side,
            offsets,
            header_records,
            record_count,
        }))
    }

    pub(crate) fn prefix(&self) -> Vec<[u32; 10]> {
        let mut words = vec![[0; 10]; self.header_records];
        words[0] = [
            self.tiles_per_row as u32,
            self.n as u32,
            TILE as u32,
            self.header_records as u32,
            self.record_count as u32,
            0,
            0,
            0,
            0,
            0,
        ];
        for (i, &offset) in self.offsets.iter().enumerate() {
            words[1 + i / 10][i % 10] = offset;
        }
        words
    }

    #[inline]
    pub(crate) fn index(&self, row: usize, col: usize) -> Option<usize> {
        let offset = self.offsets[(row / TILE) * self.tiles_per_row + col / TILE];
        (offset != 0).then_some(offset as usize + (row % TILE) * TILE + col % TILE)
    }

    #[inline]
    pub(crate) fn component(&self, records: &[[f32; 10]], row: usize, col: usize, c: usize) -> f32 {
        self.index(row, col).map_or(0.0, |i| records[i][c])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn integral_tiles_cover_shell_boundaries_and_account_for_directory() {
        let n = 273;
        let starts: Vec<_> = (0..n).collect();
        let tiles =
            IntegralTiles::from_shells(n, &starts, &vec![1; n], &vec![1.0; n], 25.0, |r, c| {
                if r.abs_diff(c) <= 1 {
                    0.0
                } else {
                    1.0e6
                }
            })
            .unwrap()
            .unwrap();
        let mut records = vec![[0.0; 10]; tiles.record_count];
        for r in 0..n {
            for c in 0..n {
                if r.abs_diff(c) <= 1 {
                    records[tiles.index(r, c).unwrap()][0] = (r * n + c) as f32;
                }
            }
        }
        for r in 0..n {
            for c in 0..n {
                assert_eq!(
                    tiles.component(&records, r, c, 0),
                    if r.abs_diff(c) <= 1 {
                        (r * n + c) as f32
                    } else {
                        0.0
                    }
                );
            }
        }
        let live = tiles.offsets.iter().filter(|&&o| o != 0).count();
        assert_eq!(
            records.len() * 40,
            live * TILE * TILE * 40 + tiles.header_records * 40
        );
        assert!(records.len() * 40 < n * n * 40 / 2);
        assert!(IntegralTiles::from_shells(
            n,
            &starts,
            &vec![1; n],
            &vec![1.0; n],
            25.0,
            |_, _| 0.0
        )
        .unwrap()
        .is_none());
    }
    #[test]
    fn integral_tiles_keep_every_pair_near_the_primitive_cutoff() {
        let n = 256;
        let starts: Vec<_> = (0..n).collect();
        let exponents: Vec<_> = (0..n).map(|i| 0.05 + (i % 7) as f64).collect();
        let counts = vec![1; n];
        let distance = |r: usize, c: usize| {
            if r.abs_diff(c) < 3 {
                24.999 * (exponents[r] + exponents[c]) / (exponents[r] * exponents[c])
            } else {
                1e9
            }
        };
        let tiles = IntegralTiles::from_shells(n, &starts, &counts, &exponents, 25.0, distance)
            .unwrap()
            .unwrap();
        for r in 0..n {
            for c in 0..n {
                if r.abs_diff(c) < 3 {
                    assert!(tiles.index(r, c).is_some());
                }
            }
        }
    }
}
