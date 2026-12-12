// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Converted losslessly from simple-dftd3 v1.2.1, commit
// 3425201769e7c56e98e3831f9bdb7be71cfaec0d.
// Sources: src/dftd3/reference.f90 and src/dftd3/data/{covrad,r4r2,vdwrad}.f90.
// No generator script for these tables exists in this repository.
//
// The `*_SCALED` tables hold the exact source decimals times 10_000 as raw
// little-endian integers in reference_data/, decoded at compile time. Dividing
// by `DECIMAL_SCALE` is correctly rounded, so every lookup starts from the f64
// nearest the source decimal.

use mctc::table;

pub(super) const MAX_ELEMENT: usize = 103;
pub(super) const MAX_REFERENCE: usize = 7;
pub(super) const DECIMAL_SCALE: f64 = 10_000.0;
pub(super) const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;

#[rustfmt::skip]
pub(super) const REFERENCE_COUNT: [u8; 104] = [
    0, 2, 1, 2, 3, 5, 5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2, 1, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 2, 2, 4, 5, 4, 3, 2, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 4, 5, 4, 3, 2, 1, 2, 3, 3, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 2, 2, 4, 5, 4, 3, 2, 1, 2, 3, 7, 5, 7, 6, 7, 7, 6, 6, 5, 6, 7, 7, 6, 7, 7,
];

pub(super) const REFERENCE_CN_SCALED: [i32; 728] =
    table::vector_i32(include_bytes!("reference_data/reference_cn_scaled.bin"));

#[derive(Clone, Copy)]
struct ReferenceBlock {
    refs_before: u16,
    c6_start: u16,
}

// Pairs for a fixed high element occupy consecutive blocks in C6_SCALED.
// Each lower element contributes n_high * n_low entries.
static REFERENCE_BLOCKS: [ReferenceBlock; MAX_ELEMENT + 1] = {
    let mut next = ReferenceBlock {
        refs_before: 0,
        c6_start: 0,
    };
    let mut blocks = [next; MAX_ELEMENT + 1];
    let mut z = 1;
    while z <= MAX_ELEMENT {
        blocks[z] = next;
        let count = REFERENCE_COUNT[z] as u16;
        next.refs_before += count;
        next.c6_start += count * next.refs_before;
        z += 1;
    }
    assert!(next.c6_start as usize == C6_SCALED.len());
    blocks
};

pub(super) const C6_SCALED: [u32; 57810] =
    table::vector_u32(include_bytes!("reference_data/c6_scaled.bin"));

pub(super) const VDW_RADII_SCALED: [u16; 5356] =
    table::vector_u16(include_bytes!("reference_data/vdw_radii_scaled.bin"));

pub(super) const COVALENT_RADII_2009_SCALED: [u16; 119] = table::vector_u16(include_bytes!(
    "reference_data/covalent_radii_2009_scaled.bin"
));

pub(super) const R4_OVER_R2_SCALED: [u32; 119] =
    table::vector_u32(include_bytes!("reference_data/r4_over_r2_scaled.bin"));

#[inline]
pub(super) fn reference_count(atomic_number: usize) -> usize {
    REFERENCE_COUNT.get(atomic_number).copied().unwrap_or(0) as usize
}

#[inline]
pub(super) fn reference_cn(atomic_number: usize, reference: usize) -> f64 {
    if atomic_number == 0 || atomic_number > MAX_ELEMENT || reference >= MAX_REFERENCE {
        return -1.0;
    }
    REFERENCE_CN_SCALED[atomic_number * MAX_REFERENCE + reference] as f64 / DECIMAL_SCALE
}

#[inline]
pub(super) fn reference_c6(
    atomic_number_i: usize,
    atomic_number_j: usize,
    reference_i: usize,
    reference_j: usize,
) -> f64 {
    reference_c6_scaled(atomic_number_i, atomic_number_j, reference_i, reference_j) as f64
        / DECIMAL_SCALE
}

#[inline]
pub(super) fn reference_c6_scaled(
    atomic_number_i: usize,
    atomic_number_j: usize,
    reference_i: usize,
    reference_j: usize,
) -> u32 {
    if atomic_number_i == 0
        || atomic_number_j == 0
        || atomic_number_i > MAX_ELEMENT
        || atomic_number_j > MAX_ELEMENT
    {
        return 0;
    }
    let (high, low, ref_high, ref_low) = if atomic_number_i > atomic_number_j {
        (atomic_number_i, atomic_number_j, reference_i, reference_j)
    } else {
        (atomic_number_j, atomic_number_i, reference_j, reference_i)
    };
    let n_high = reference_count(high);
    let n_low = reference_count(low);
    if ref_high >= n_high || ref_low >= n_low {
        return 0;
    }
    let pair_start = usize::from(REFERENCE_BLOCKS[high].c6_start)
        + n_high * usize::from(REFERENCE_BLOCKS[low].refs_before);
    let offset = pair_start + ref_high * n_low + ref_low;
    C6_SCALED[offset]
}

#[inline]
pub(super) const fn covalent_radius(atomic_number: usize) -> f64 {
    if atomic_number >= COVALENT_RADII_2009_SCALED.len() {
        return 0.0;
    }
    COVALENT_RADII_2009_SCALED[atomic_number] as f64 / DECIMAL_SCALE
        * (4.0 / 3.0)
        * ANGSTROM_TO_BOHR
}

#[inline]
pub(super) fn r4r2(atomic_number: usize) -> f64 {
    let raw = R4_OVER_R2_SCALED.get(atomic_number).copied().unwrap_or(0) as f64 / DECIMAL_SCALE;
    (0.5 * raw * (atomic_number as f64).sqrt()).sqrt()
}

#[inline]
pub(super) fn vdw_radius(atomic_number_i: usize, atomic_number_j: usize) -> f64 {
    vdw_radius_scaled(atomic_number_i, atomic_number_j) as f64 / DECIMAL_SCALE * ANGSTROM_TO_BOHR
}

#[inline]
pub(super) fn vdw_radius_scaled(atomic_number_i: usize, atomic_number_j: usize) -> u16 {
    if atomic_number_i == 0
        || atomic_number_j == 0
        || atomic_number_i > MAX_ELEMENT
        || atomic_number_j > MAX_ELEMENT
    {
        return 0;
    }
    let high = atomic_number_i.max(atomic_number_j);
    let low = atomic_number_i.min(atomic_number_j);
    let pair = low + high * (high - 1) / 2 - 1;
    VDW_RADII_SCALED[pair]
}
