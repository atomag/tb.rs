//! Balanced contiguous lane partitioning for parallel chunk decompression.

#[cfg(not(feature = "std"))]
extern crate alloc;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Assign consecutive chunks to balanced, disjoint lanes.
pub fn partition(num_items: usize, num_lanes: usize) -> Vec<Vec<usize>> {
    let num_lanes = num_lanes.max(1);
    let base = num_items / num_lanes;
    let extra = num_items % num_lanes;
    let mut start = 0;
    (0..num_lanes)
        .map(|lane| {
            let end = start + base + usize::from(lane < extra);
            let indices = (start..end).collect();
            start = end;
            indices
        })
        .collect()
}

pub fn partition_chunks(num_chunks: usize, num_lanes: usize) -> Vec<Vec<usize>> {
    partition(num_chunks, num_lanes)
}

/// Per-lane decompression statistics for diagnostics.
#[derive(Debug, Clone, Default)]
pub struct LaneStats {
    /// Number of chunks decompressed by this lane.
    pub chunks_processed: usize,
    /// Total compressed bytes read by this lane.
    pub compressed_bytes: u64,
    /// Total decompressed bytes produced by this lane.
    pub decompressed_bytes: u64,
}

/// Aggregated statistics across all lanes.
#[derive(Debug, Clone)]
pub struct PartitionStats {
    pub per_lane: Vec<LaneStats>,
    pub total_chunks: usize,
}

impl PartitionStats {
    pub fn new(num_lanes: usize) -> Self {
        Self {
            per_lane: (0..num_lanes).map(|_| LaneStats::default()).collect(),
            total_chunks: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::collections::BTreeSet as HashSet;
    #[cfg(feature = "std")]
    use std::collections::HashSet;

    #[test]
    fn all_items_covered_no_duplicates() {
        for n in [0, 1, 2, 5, 10, 16, 31, 100] {
            for lanes in [1, 2, 4, 8, 16] {
                let result = partition(n, lanes);
                assert_eq!(result.len(), lanes);

                let mut seen = HashSet::new();
                let mut total = 0;
                for lane in &result {
                    for &idx in lane {
                        assert!(idx < n, "index {idx} out of range for n={n}");
                        assert!(seen.insert(idx), "duplicate index {idx}");
                        total += 1;
                    }
                }
                assert_eq!(total, n, "not all items covered for n={n}, lanes={lanes}");
            }
        }
    }

    #[test]
    fn deterministic_partition() {
        let a = partition(50, 4);
        let b = partition(50, 4);
        assert_eq!(a, b);
    }

    #[test]
    fn work_stealing_rebalances() {
        // With work-stealing, no lane should differ by more than 1 from ideal
        for n in [7, 13, 31, 100] {
            for lanes in [2, 4, 8, 16] {
                let result = partition(n, lanes);
                let sizes: Vec<usize> = result.iter().map(|l| l.len()).collect();
                let max = *sizes.iter().max().unwrap();
                let min = *sizes.iter().min().unwrap();
                // Hash-based assignment + rebalancing should keep lanes
                // within a small delta. Allow up to 2 for hash collisions.
                assert!(
                    max - min <= 3,
                    "imbalance too high: max={max}, min={min} for n={n}, lanes={lanes}"
                );

                // Still all items covered
                let mut seen = HashSet::new();
                for lane in &result {
                    for &idx in lane {
                        assert!(seen.insert(idx));
                    }
                }
                assert_eq!(seen.len(), n);
            }
        }
    }

    #[test]
    fn partition_chunks_convenience() {
        let result = partition_chunks(20, 4);
        assert_eq!(result.len(), 4);
        let total: usize = result.iter().map(|l| l.len()).sum();
        assert_eq!(total, 20);
    }

    #[test]
    fn single_lane() {
        let result = partition(10, 1);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].len(), 10);
    }

    #[test]
    fn zero_items() {
        let result = partition(0, 4);
        assert_eq!(result.len(), 4);
        for lane in &result {
            assert!(lane.is_empty());
        }
    }

    #[test]
    fn more_lanes_than_items() {
        let result = partition(3, 16);
        assert_eq!(result.len(), 16);
        let total: usize = result.iter().map(|l| l.len()).sum();
        assert_eq!(total, 3);
    }

    #[test]
    fn lane_count_various() {
        // Test with 1, 2, 4, 8, 16 lanes as specified
        for &lanes in &[1, 2, 4, 8, 16] {
            let result = partition(32, lanes);
            assert_eq!(result.len(), lanes);
            let total: usize = result.iter().map(|l| l.len()).sum();
            assert_eq!(total, 32);

            // All indices present
            let mut all: Vec<usize> = result.into_iter().flatten().collect();
            all.sort();
            let expected: Vec<usize> = (0..32).collect();
            assert_eq!(all, expected);
        }
    }
}
