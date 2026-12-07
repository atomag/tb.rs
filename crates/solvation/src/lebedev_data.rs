//! Compact Oh-symmetry orbit tables for all 32 Lebedev-Laikov grids (6..=5810 points).
//!
//! Each orbit tuple is `(oh_kind, a, b, weight)` with `oh_kind` in `1..=6`
//! and weights normalized so the full grid sums to 1.0.
//!
//! Each grid is stored in `lebedev_data/orbits_<points>.bin` as rows of four
//! little-endian `f64` values `[oh_kind, a, b, weight]` (the kind is an exact
//! small integer) and decoded at compile time. No generator script exists in
//! this repository; the files were converted losslessly from the earlier Rust
//! literals.

use crate::f64_table;

/// Rebuilds `N` orbit tuples from `[oh_kind, a, b, weight]` rows.
const fn orbits<const N: usize>(bytes: &[u8]) -> [(u8, f64, f64, f64); N] {
    let rows: [[f64; 4]; N] = f64_table::matrix(bytes);
    let mut out = [(0, 0.0, 0.0, 0.0); N];
    let mut i = 0;
    while i < N {
        let [kind, a, b, weight] = rows[i];
        let oh_kind = kind as u8;
        assert!(
            matches!(oh_kind, 1..=6) && oh_kind as f64 == kind,
            "invalid Lebedev Oh orbit kind"
        );
        out[i] = (oh_kind, a, b, weight);
        i += 1;
    }
    out
}

pub(super) const ORBITS_6: &[(u8, f64, f64, f64)] =
    &orbits::<1>(include_bytes!("lebedev_data/orbits_6.bin"));

pub(super) const ORBITS_14: &[(u8, f64, f64, f64)] =
    &orbits::<2>(include_bytes!("lebedev_data/orbits_14.bin"));

pub(super) const ORBITS_26: &[(u8, f64, f64, f64)] =
    &orbits::<3>(include_bytes!("lebedev_data/orbits_26.bin"));

pub(super) const ORBITS_38: &[(u8, f64, f64, f64)] =
    &orbits::<3>(include_bytes!("lebedev_data/orbits_38.bin"));

pub(super) const ORBITS_50: &[(u8, f64, f64, f64)] =
    &orbits::<4>(include_bytes!("lebedev_data/orbits_50.bin"));

pub(super) const ORBITS_74: &[(u8, f64, f64, f64)] =
    &orbits::<5>(include_bytes!("lebedev_data/orbits_74.bin"));

pub(super) const ORBITS_86: &[(u8, f64, f64, f64)] =
    &orbits::<5>(include_bytes!("lebedev_data/orbits_86.bin"));

pub(super) const ORBITS_110: &[(u8, f64, f64, f64)] =
    &orbits::<6>(include_bytes!("lebedev_data/orbits_110.bin"));

pub(super) const ORBITS_146: &[(u8, f64, f64, f64)] =
    &orbits::<7>(include_bytes!("lebedev_data/orbits_146.bin"));

pub(super) const ORBITS_170: &[(u8, f64, f64, f64)] =
    &orbits::<8>(include_bytes!("lebedev_data/orbits_170.bin"));

pub(super) const ORBITS_194: &[(u8, f64, f64, f64)] =
    &orbits::<9>(include_bytes!("lebedev_data/orbits_194.bin"));

pub(super) const ORBITS_230: &[(u8, f64, f64, f64)] =
    &orbits::<10>(include_bytes!("lebedev_data/orbits_230.bin"));

pub(super) const ORBITS_266: &[(u8, f64, f64, f64)] =
    &orbits::<11>(include_bytes!("lebedev_data/orbits_266.bin"));

pub(super) const ORBITS_302: &[(u8, f64, f64, f64)] =
    &orbits::<12>(include_bytes!("lebedev_data/orbits_302.bin"));

pub(super) const ORBITS_350: &[(u8, f64, f64, f64)] =
    &orbits::<13>(include_bytes!("lebedev_data/orbits_350.bin"));

pub(super) const ORBITS_434: &[(u8, f64, f64, f64)] =
    &orbits::<16>(include_bytes!("lebedev_data/orbits_434.bin"));

pub(super) const ORBITS_590: &[(u8, f64, f64, f64)] =
    &orbits::<20>(include_bytes!("lebedev_data/orbits_590.bin"));

pub(super) const ORBITS_770: &[(u8, f64, f64, f64)] =
    &orbits::<25>(include_bytes!("lebedev_data/orbits_770.bin"));

pub(super) const ORBITS_974: &[(u8, f64, f64, f64)] =
    &orbits::<30>(include_bytes!("lebedev_data/orbits_974.bin"));

pub(super) const ORBITS_1202: &[(u8, f64, f64, f64)] =
    &orbits::<36>(include_bytes!("lebedev_data/orbits_1202.bin"));

pub(super) const ORBITS_1454: &[(u8, f64, f64, f64)] =
    &orbits::<42>(include_bytes!("lebedev_data/orbits_1454.bin"));

pub(super) const ORBITS_1730: &[(u8, f64, f64, f64)] =
    &orbits::<49>(include_bytes!("lebedev_data/orbits_1730.bin"));

pub(super) const ORBITS_2030: &[(u8, f64, f64, f64)] =
    &orbits::<56>(include_bytes!("lebedev_data/orbits_2030.bin"));

pub(super) const ORBITS_2354: &[(u8, f64, f64, f64)] =
    &orbits::<64>(include_bytes!("lebedev_data/orbits_2354.bin"));

pub(super) const ORBITS_2702: &[(u8, f64, f64, f64)] =
    &orbits::<72>(include_bytes!("lebedev_data/orbits_2702.bin"));

pub(super) const ORBITS_3074: &[(u8, f64, f64, f64)] =
    &orbits::<81>(include_bytes!("lebedev_data/orbits_3074.bin"));

pub(super) const ORBITS_3470: &[(u8, f64, f64, f64)] =
    &orbits::<90>(include_bytes!("lebedev_data/orbits_3470.bin"));

pub(super) const ORBITS_3890: &[(u8, f64, f64, f64)] =
    &orbits::<100>(include_bytes!("lebedev_data/orbits_3890.bin"));

pub(super) const ORBITS_4334: &[(u8, f64, f64, f64)] =
    &orbits::<110>(include_bytes!("lebedev_data/orbits_4334.bin"));

pub(super) const ORBITS_4802: &[(u8, f64, f64, f64)] =
    &orbits::<121>(include_bytes!("lebedev_data/orbits_4802.bin"));

pub(super) const ORBITS_5294: &[(u8, f64, f64, f64)] =
    &orbits::<132>(include_bytes!("lebedev_data/orbits_5294.bin"));

pub(super) const ORBITS_5810: &[(u8, f64, f64, f64)] =
    &orbits::<144>(include_bytes!("lebedev_data/orbits_5810.bin"));
