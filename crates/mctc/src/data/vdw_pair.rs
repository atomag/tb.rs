// This file is generated from ref/mctc-lib/src/mctc/data/vdwrad.f90.
// Regenerate with `python3 scripts/extract_eeqbc2025_multicharge_params.py`.
//
// The Fortran source stores this table as `aatoau * [...]`; multicharge EEQBC
// immediately multiplies by `autoaa`, so the table holds the bracketed
// pair radii used by the bond-capacitor formula. They are stored as raw
// little-endian f64 values, packed lower triangle, in vdw_pair/vdw_pair_radii.bin.

use crate::env::Real;

pub const VDW_PAIR_MAX_ELEM: usize = 103;

const VDW_PAIR_COUNT: usize = VDW_PAIR_MAX_ELEM * (VDW_PAIR_MAX_ELEM + 1) / 2;

pub const VDW_PAIR_RADII: &[Real] =
    &crate::table::vector::<VDW_PAIR_COUNT>(include_bytes!("vdw_pair/vdw_pair_radii.bin"));

pub fn vdw_pair_radius(atomic_number_i: usize, atomic_number_j: usize) -> Option<Real> {
    if atomic_number_i == 0
        || atomic_number_j == 0
        || atomic_number_i > VDW_PAIR_MAX_ELEM
        || atomic_number_j > VDW_PAIR_MAX_ELEM
    {
        return None;
    }
    let high = atomic_number_i.max(atomic_number_j);
    let low = atomic_number_i.min(atomic_number_j);
    let index = high * (high - 1) / 2 + low - 1;
    VDW_PAIR_RADII.get(index).copied()
}
