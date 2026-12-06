//! Lebedev-Laikov octahedral spherical quadrature grids.
//!
//! Weights are normalized to unit sum (`sum_i w_i = 1.0`). Multiply by `4 * PI`
//! for solid-angle quadrature weights over the unit sphere.
//!
//! References:
//! - V. I. Lebedev and D. N. Laikov, Dokl. Math. 59, 477 (1999).
//! - D. M. York and M. Karplus, J. Phys. Chem. A 103, 11060 (1999), Table 1.
//! - A. W. Lange and J. M. Herbert, J. Chem. Phys. 133, 244111 (2010), Eq. 3.2, 3.18.

use crate::{SolvationError, SolvationResult};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[path = "lebedev_data.rs"]
mod data;

/// Point counts for the 32 Lebedev-Laikov grids (`order = 3..=131`).
pub const GRID_SIZE: [usize; 32] = [
    6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350, 434, 590, 770, 974, 1202,
    1454, 1730, 2030, 2354, 2702, 3074, 3470, 3890, 4334, 4802, 5294, 5810,
];

/// Point count for a 1-based Lebedev grid index (`1..=32`), or `0` if out of range.
pub const fn grid_size(index: usize) -> usize {
    if index >= 1 && index <= GRID_SIZE.len() {
        GRID_SIZE[index - 1]
    } else {
        0
    }
}

/// 1-based index of the largest Lebedev grid with `<= n_points` points.
pub fn list_bisection(n_points: usize) -> usize {
    if n_points == 0 {
        return 1;
    }
    let mut low = 0usize;
    let mut high = GRID_SIZE.len() - 1;
    while low < high {
        let mid = (low + high).div_ceil(2);
        if GRID_SIZE[mid] <= n_points {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low + 1
}

/// Calibrated York-Karplus / Lange-Herbert SWIG Gaussian width `zeta` for
/// positive-weight Lebedev grids (matching PySCF `pcm.XI`).
///
/// Rejects negative-weight Lebedev rules (74, 230, 266) and uncalibrated counts.
pub fn swig_lebedev_zeta(points: usize) -> SolvationResult<f64> {
    match points {
        6 => Ok(4.845_660_778_68),
        14 => Ok(4.864_587_143_34),
        26 => Ok(4.854_782_262_19),
        38 => Ok(4.901_058_126_85),
        50 => Ok(4.892_506_732_95),
        86 => Ok(4.897_413_725_80),
        110 => Ok(4.901_010_609_87),
        146 => Ok(4.898_251_873_92),
        170 => Ok(4.906_855_177_25),
        194 => Ok(4.903_376_442_48),
        302 => Ok(4.904_980_881_69),
        350 => Ok(4.868_794_748_32),
        434 => Ok(4.905_673_490_80),
        590 => Ok(4.906_240_713_59),
        770 => Ok(4.906_564_357_79),
        974 => Ok(4.906_851_679_98),
        1202 => Ok(4.907_040_982_16),
        1454 => Ok(4.907_210_238_69),
        1730 => Ok(4.907_332_706_91),
        2030 => Ok(4.907_444_991_42),
        2354 => Ok(4.907_530_828_25),
        2702 => Ok(4.907_609_727_66),
        3074 => Ok(4.907_672_823_94),
        3470 => Ok(4.907_731_413_71),
        3890 => Ok(4.907_779_659_81),
        4334 => Ok(4.907_824_695_26),
        4802 => Ok(4.907_491_255_53),
        5294 => Ok(4.907_620_734_52),
        5810 => Ok(4.907_929_025_22),
        _ => Err(SolvationError::InvalidInput(format!(
            "SWIG Lebedev cavity requires a positive-weight calibrated point count (e.g. 50, 110, 194, 302, 434, 590), got {points}"
        ))),
    }
}

/// Lange-Herbert SWIG Lebedev switching-width ratio `sqrt(14 / N)`.
pub fn swig_lebedev_switch_width(points: usize) -> SolvationResult<f64> {
    let _ = swig_lebedev_zeta(points)?;
    Ok((14.0 / points as f64).sqrt())
}

/// Algebraic order of a Lebedev-Laikov quadrature rule on the unit sphere.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LebedevOrder {
    Order3 = 3,
    Order5 = 5,
    Order7 = 7,
    Order9 = 9,
    Order11 = 11,
    Order13 = 13,
    Order15 = 15,
    Order17 = 17,
    Order19 = 19,
    Order21 = 21,
    Order23 = 23,
    Order25 = 25,
    Order27 = 27,
    Order29 = 29,
    Order31 = 31,
    Order35 = 35,
    Order41 = 41,
    Order47 = 47,
    Order53 = 53,
    Order59 = 59,
    Order65 = 65,
    Order71 = 71,
    Order77 = 77,
    Order83 = 83,
    Order89 = 89,
    Order95 = 95,
    Order101 = 101,
    Order107 = 107,
    Order113 = 113,
    Order119 = 119,
    Order125 = 125,
    Order131 = 131,
}

impl LebedevOrder {
    pub const ALL: [Self; 32] = [
        Self::Order3,
        Self::Order5,
        Self::Order7,
        Self::Order9,
        Self::Order11,
        Self::Order13,
        Self::Order15,
        Self::Order17,
        Self::Order19,
        Self::Order21,
        Self::Order23,
        Self::Order25,
        Self::Order27,
        Self::Order29,
        Self::Order31,
        Self::Order35,
        Self::Order41,
        Self::Order47,
        Self::Order53,
        Self::Order59,
        Self::Order65,
        Self::Order71,
        Self::Order77,
        Self::Order83,
        Self::Order89,
        Self::Order95,
        Self::Order101,
        Self::Order107,
        Self::Order113,
        Self::Order119,
        Self::Order125,
        Self::Order131,
    ];

    /// Number of unit-sphere points for this quadrature order.
    pub const fn npoints(self) -> usize {
        match self {
            Self::Order3 => 6,
            Self::Order5 => 14,
            Self::Order7 => 26,
            Self::Order9 => 38,
            Self::Order11 => 50,
            Self::Order13 => 74,
            Self::Order15 => 86,
            Self::Order17 => 110,
            Self::Order19 => 146,
            Self::Order21 => 170,
            Self::Order23 => 194,
            Self::Order25 => 230,
            Self::Order27 => 266,
            Self::Order29 => 302,
            Self::Order31 => 350,
            Self::Order35 => 434,
            Self::Order41 => 590,
            Self::Order47 => 770,
            Self::Order53 => 974,
            Self::Order59 => 1202,
            Self::Order65 => 1454,
            Self::Order71 => 1730,
            Self::Order77 => 2030,
            Self::Order83 => 2354,
            Self::Order89 => 2702,
            Self::Order95 => 3074,
            Self::Order101 => 3470,
            Self::Order107 => 3890,
            Self::Order113 => 4334,
            Self::Order119 => 4802,
            Self::Order125 => 5294,
            Self::Order131 => 5810,
        }
    }

    /// Maximum spherical-harmonic degree integrated exactly by this rule.
    pub const fn max_angular_momentum(self) -> usize {
        self as usize
    }

    /// Resolve a 1-based grid index (`1..=32`).
    pub fn from_grid_index(index: usize) -> SolvationResult<Self> {
        if (1..=Self::ALL.len()).contains(&index) {
            Ok(Self::ALL[index - 1])
        } else {
            Err(SolvationError::InvalidInput(format!(
                "Lebedev grid index {index} is out of range; supported indices are 1..=32"
            )))
        }
    }

    /// Resolve an exact point count (`6, 14, 26, ..., 5810`).
    pub fn from_points(points: usize) -> SolvationResult<Self> {
        match GRID_SIZE.binary_search(&points) {
            Ok(idx) => Ok(Self::ALL[idx]),
            Err(_) => Err(SolvationError::InvalidInput(format!(
                "unsupported Lebedev point count {points}"
            ))),
        }
    }

    /// Smallest Lebedev order integrating angular momentum `l` (`0..=131`).
    pub fn for_angular_momentum(l: usize) -> SolvationResult<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|o| o.max_angular_momentum() >= l)
            .ok_or_else(|| {
                SolvationError::InvalidInput(format!(
                    "Lebedev angular momentum {l} exceeds maximum supported order 131"
                ))
            })
    }

    /// Closest Lebedev order to `n_points`.
    pub fn nearest_points(n_points: usize) -> Self {
        let mut best_idx = 0usize;
        let mut best_delta = usize::MAX;
        for (idx, &count) in GRID_SIZE.iter().enumerate() {
            let delta = n_points.abs_diff(count);
            if delta < best_delta {
                best_delta = delta;
                best_idx = idx;
            }
        }
        Self::ALL[best_idx]
    }

    fn orbits(self) -> &'static [(u8, f64, f64, f64)] {
        match self {
            Self::Order3 => data::ORBITS_6,
            Self::Order5 => data::ORBITS_14,
            Self::Order7 => data::ORBITS_26,
            Self::Order9 => data::ORBITS_38,
            Self::Order11 => data::ORBITS_50,
            Self::Order13 => data::ORBITS_74,
            Self::Order15 => data::ORBITS_86,
            Self::Order17 => data::ORBITS_110,
            Self::Order19 => data::ORBITS_146,
            Self::Order21 => data::ORBITS_170,
            Self::Order23 => data::ORBITS_194,
            Self::Order25 => data::ORBITS_230,
            Self::Order27 => data::ORBITS_266,
            Self::Order29 => data::ORBITS_302,
            Self::Order31 => data::ORBITS_350,
            Self::Order35 => data::ORBITS_434,
            Self::Order41 => data::ORBITS_590,
            Self::Order47 => data::ORBITS_770,
            Self::Order53 => data::ORBITS_974,
            Self::Order59 => data::ORBITS_1202,
            Self::Order65 => data::ORBITS_1454,
            Self::Order71 => data::ORBITS_1730,
            Self::Order77 => data::ORBITS_2030,
            Self::Order83 => data::ORBITS_2354,
            Self::Order89 => data::ORBITS_2702,
            Self::Order95 => data::ORBITS_3074,
            Self::Order101 => data::ORBITS_3470,
            Self::Order107 => data::ORBITS_3890,
            Self::Order113 => data::ORBITS_4334,
            Self::Order119 => data::ORBITS_4802,
            Self::Order125 => data::ORBITS_5294,
            Self::Order131 => data::ORBITS_5810,
        }
    }
}

/// Unit-sphere Lebedev quadrature points and unit-normalized weights (`sum = 1.0`).
#[derive(Clone, Debug)]
pub struct LebedevGrid {
    pub order: LebedevOrder,
    pub points: Vec<[f64; 3]>,
    /// Quadrature weights normalized so `weights.iter().sum::<f64>() == 1.0`.
    pub weights: Vec<f64>,
}

impl LebedevGrid {
    /// Generate the unit-normalized Lebedev grid for `order`.
    pub fn new(order: LebedevOrder) -> Self {
        let n = order.npoints();
        let mut points = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for &(kind, a, b, v) in order.orbits() {
            match kind {
                1 => gen_oh1(&mut points, &mut weights, v),
                2 => gen_oh2(&mut points, &mut weights, v),
                3 => gen_oh3(&mut points, &mut weights, v),
                4 => gen_oh4(&mut points, &mut weights, a, v),
                5 => gen_oh5(&mut points, &mut weights, a, v),
                6 => gen_oh6(&mut points, &mut weights, a, b, v),
                _ => unreachable!("invalid Lebedev Oh orbit kind"),
            }
        }
        debug_assert_eq!(points.len(), n);
        debug_assert_eq!(weights.len(), n);
        Self {
            order,
            points,
            weights,
        }
    }

    pub fn from_points(points: usize) -> SolvationResult<Self> {
        Ok(Self::new(LebedevOrder::from_points(points)?))
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Solid-angle weights (`4 * PI * w_i`, summing to `4 * PI`).
    pub fn solid_angle_weights(&self) -> Vec<f64> {
        let four_pi = 4.0 * PI;
        self.weights.iter().map(|&w| w * four_pi).collect()
    }
}

#[inline]
fn gen_oh1(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, v: f64) {
    points.extend_from_slice(&[
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]);
    weights.extend_from_slice(&[v; 6]);
}

#[inline]
fn gen_oh2(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, v: f64) {
    let a = 0.5_f64.sqrt();
    points.extend_from_slice(&[
        [0.0, a, a],
        [0.0, -a, a],
        [0.0, a, -a],
        [0.0, -a, -a],
        [a, 0.0, a],
        [-a, 0.0, a],
        [a, 0.0, -a],
        [-a, 0.0, -a],
        [a, a, 0.0],
        [-a, a, 0.0],
        [a, -a, 0.0],
        [-a, -a, 0.0],
    ]);
    weights.extend_from_slice(&[v; 12]);
}

#[inline]
fn gen_oh3(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, v: f64) {
    let a = (1.0 / 3.0_f64).sqrt();
    points.extend_from_slice(&[
        [a, a, a],
        [-a, a, a],
        [a, -a, a],
        [-a, -a, a],
        [a, a, -a],
        [-a, a, -a],
        [a, -a, -a],
        [-a, -a, -a],
    ]);
    weights.extend_from_slice(&[v; 8]);
}

#[inline]
fn gen_oh4(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, a: f64, v: f64) {
    let b = (1.0 - 2.0 * a * a).sqrt();
    points.extend_from_slice(&[
        [a, a, b],
        [-a, a, b],
        [a, -a, b],
        [-a, -a, b],
        [a, a, -b],
        [-a, a, -b],
        [a, -a, -b],
        [-a, -a, -b],
        [a, b, a],
        [-a, b, a],
        [a, -b, a],
        [-a, -b, a],
        [a, b, -a],
        [-a, b, -a],
        [a, -b, -a],
        [-a, -b, -a],
        [b, a, a],
        [-b, a, a],
        [b, -a, a],
        [-b, -a, a],
        [b, a, -a],
        [-b, a, -a],
        [b, -a, -a],
        [-b, -a, -a],
    ]);
    weights.extend_from_slice(&[v; 24]);
}

#[inline]
fn gen_oh5(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, a: f64, v: f64) {
    let b = (1.0 - a * a).sqrt();
    points.extend_from_slice(&[
        [a, b, 0.0],
        [-a, b, 0.0],
        [a, -b, 0.0],
        [-a, -b, 0.0],
        [b, a, 0.0],
        [-b, a, 0.0],
        [b, -a, 0.0],
        [-b, -a, 0.0],
        [a, 0.0, b],
        [-a, 0.0, b],
        [a, 0.0, -b],
        [-a, 0.0, -b],
        [b, 0.0, a],
        [-b, 0.0, a],
        [b, 0.0, -a],
        [-b, 0.0, -a],
        [0.0, a, b],
        [0.0, -a, b],
        [0.0, a, -b],
        [0.0, -a, -b],
        [0.0, b, a],
        [0.0, -b, a],
        [0.0, b, -a],
        [0.0, -b, -a],
    ]);
    weights.extend_from_slice(&[v; 24]);
}

#[inline]
fn gen_oh6(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, a: f64, b: f64, v: f64) {
    let c = (1.0 - a * a - b * b).sqrt();
    points.extend_from_slice(&[
        [a, b, c],
        [-a, b, c],
        [a, -b, c],
        [-a, -b, c],
        [a, b, -c],
        [-a, b, -c],
        [a, -b, -c],
        [-a, -b, -c],
        [a, c, b],
        [-a, c, b],
        [a, -c, b],
        [-a, -c, b],
        [a, c, -b],
        [-a, c, -b],
        [a, -c, -b],
        [-a, -c, -b],
        [b, a, c],
        [-b, a, c],
        [b, -a, c],
        [-b, -a, c],
        [b, a, -c],
        [-b, a, -c],
        [b, -a, -c],
        [-b, -a, -c],
        [b, c, a],
        [-b, c, a],
        [b, -c, a],
        [-b, -c, a],
        [b, c, -a],
        [-b, c, -a],
        [b, -c, -a],
        [-b, -c, -a],
        [c, a, b],
        [-c, a, b],
        [c, -a, b],
        [-c, -a, b],
        [c, a, -b],
        [-c, a, -b],
        [c, -a, -b],
        [-c, -a, -b],
        [c, b, a],
        [-c, b, a],
        [c, -b, a],
        [-c, -b, a],
        [c, b, -a],
        [-c, b, -a],
        [c, -b, -a],
        [-c, -b, -a],
    ]);
    weights.extend_from_slice(&[v; 48]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lebedev_unit_sphere_weights() {
        for &order in &LebedevOrder::ALL {
            let grid = LebedevGrid::new(order);
            assert_eq!(grid.len(), order.npoints());
            let sum: f64 = grid.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-11, "{order:?}: sum={sum}");
            for p in &grid.points {
                let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                assert!((r2 - 1.0).abs() < 1e-12, "{order:?}: r2={r2}");
            }
        }
        assert!(swig_lebedev_zeta(110).is_ok());
        assert!(swig_lebedev_zeta(302).is_ok());
        // Negative-weight rules must be rejected for SWIG PCM cavities.
        assert!(swig_lebedev_zeta(74).is_err());
        assert!(swig_lebedev_zeta(230).is_err());
        assert!(swig_lebedev_zeta(266).is_err());
    }
}
