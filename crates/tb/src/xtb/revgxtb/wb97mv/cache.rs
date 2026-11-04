//! Geometry-owned optional storage. The budget excludes the existing chunk scratch.
use super::*;
use std::sync::{Arc, OnceLock};

#[derive(Clone, Debug)]
pub(super) struct GridCache {
    budget: usize,
    values: Arc<OnceLock<Vec<f64>>>,
}
impl Default for GridCache {
    fn default() -> Self {
        Self::new(128 * 1024 * 1024)
    }
}
impl GridCache {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            budget,
            values: Arc::new(OnceLock::new()),
        }
    }
    pub(super) fn plan(
        &self,
        grid: &AoGridEvaluation,
        occupied: usize,
    ) -> Result<(Option<&[f64]>, bool)> {
        let rows = grid
            .ngrids
            .checked_mul(4)
            .ok_or_else(|| invalid("grid row count overflow"))?;
        let ao_len = rows
            .checked_mul(grid.nao)
            .ok_or_else(|| invalid("AO grid size overflow"))?;
        let ao_bytes = ao_len
            .checked_mul(8)
            .ok_or_else(|| invalid("AO grid bytes overflow"))?;
        let mo_bytes = rows
            .checked_mul(occupied)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| invalid("MO grid bytes overflow"))?;
        let keep_ao = ao_bytes <= self.budget;
        let remaining = self.budget - if keep_ao { ao_bytes } else { 0 };
        let values = if keep_ao {
            Some(
                self.values
                    .get_or_init(|| {
                        let mut values = vec![0.0; ao_len];
                        for first in (0..grid.ngrids).step_by(512) {
                            let last = (first + 512).min(grid.ngrids);
                            grid.evaluate_chunk(
                                first,
                                last,
                                &mut values[4 * first * grid.nao..4 * last * grid.nao],
                            );
                        }
                        values
                    })
                    .as_slice(),
            )
        } else {
            None
        };
        Ok((values, mo_bytes <= remaining))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn revgxtb_cache_budget() {
        let grid = AoGridEvaluation {
            ngrids: 513,
            nao: 3,
            shells: Arc::new(Vec::new()),
            coords: Arc::new(vec![[0.0; 3]; 513]),
        };
        let ao = 32 * grid.ngrids * grid.nao;
        let mo = 32 * grid.ngrids;
        for (budget, has_ao, has_mo) in [
            (0, false, false),
            (mo, false, true),
            (ao, true, false),
            (ao + mo, true, true),
        ] {
            let cache = GridCache::new(budget);
            assert!(cache.values.get().is_none());
            let (values, keep_mo) = cache.plan(&grid, 1).unwrap();
            assert_eq!(values.is_some(), has_ao);
            assert_eq!(keep_mo, has_mo);
            assert!(values.map_or(0, |v| v.len() * 8) + if keep_mo { mo } else { 0 } <= budget);
            let clone = cache.clone();
            let (again, _) = clone.plan(&grid, 1).unwrap();
            if let (Some(a), Some(b)) = (values, again) {
                assert_eq!(a.as_ptr(), b.as_ptr());
            }
        }
    }
}
