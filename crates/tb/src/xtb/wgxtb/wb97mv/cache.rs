//! Geometry-owned optional storage. The budget excludes the existing chunk scratch.
use super::*;
use std::sync::{Arc, OnceLock};

#[derive(Clone, Debug)]
pub(super) struct GridCache {
    budget: usize,
    compact_tiles: Arc<OnceLock<Vec<super::super::gaussian_integrals::CompactAoTile>>>,
}
impl Default for GridCache {
    fn default() -> Self {
        Self::new(8 * 1024 * 1024)
    }
}
impl GridCache {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            budget,
            compact_tiles: Arc::new(OnceLock::new()),
        }
    }
    pub(super) fn compact_tiles(
        &self,
        grid: &AoGridEvaluation,
    ) -> &[super::super::gaussian_integrals::CompactAoTile] {
        if self.budget == 0 {
            return &[];
        }
        self.compact_tiles
            .get_or_init(|| {
                let mut tiles = Vec::new();
                let mut used_bytes = 0usize;
                for first in (0..grid.ngrids).step_by(512) {
                    let last = (first + 512).min(grid.ngrids);
                    let mut tile = super::super::gaussian_integrals::CompactAoTile::default();
                    grid.evaluate_compact_chunk(first, last, &mut tile);
                    let tile_bytes = tile.byte_len();
                    if used_bytes.saturating_add(tile_bytes) > self.budget {
                        break;
                    }
                    used_bytes += tile_bytes;
                    tiles.push(tile);
                }
                tiles
            })
            .as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wgxtb_cache_budget() {
        let grid = AoGridEvaluation {
            ngrids: 513,
            nao: 3,
            shells: Arc::new(Vec::new()),
            coords: Arc::new(vec![[0.0; 3]; 513]),
        };
        let empty = GridCache::new(0);
        assert!(empty.compact_tiles.get().is_none());
        assert!(empty.compact_tiles(&grid).is_empty());

        let cache = GridCache::new(1024);
        assert!(cache.compact_tiles.get().is_none());
        let tiles = cache.compact_tiles(&grid);
        assert_eq!(tiles.len(), 2);
        let used: usize = tiles.iter().map(|t| t.byte_len()).sum();
        assert!(used <= 1024);
        let clone = cache.clone();
        let again = clone.compact_tiles(&grid);
        assert_eq!(tiles.as_ptr(), again.as_ptr());
    }
}
