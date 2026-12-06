//! Atomic van der Waals radii in bohr for continuum-solvation cavities,
//! Born radii, and solvent-accessible surface areas.
//!
//! - `MODIFIED_BONDI_BOHR` matches `pyscf.solvent.pcm.modified_Bondi` in PySCF 2.15
//!   (`BOHR = 0.52917721092` Å, H = `1.1 Å`).
//! - `VDW_RADII_D3_ANGSTROM`, `VDW_RADII_COSMO_ANGSTROM`, and
//!   `VDW_RADII_BONDI_ANGSTROM` match `tblite`'s tabulated radius sets
//!   (`ANGSTROM_TO_BOHR = 1.889_726_124_620_440_4`).

use crate::{SolvationError, SolvationResult};

/// NIST Bohr radius in ångström used by `pyscf.data.nist.BOHR`.
pub const PYSCF_BOHR_ANGSTROM: f64 = 0.52917721092;

/// Ångström-to-bohr conversion factor used by `tblite` / `mctc`.
pub const TBLITE_ANGSTROM_TO_BOHR: f64 = 1.889_726_124_620_440_4;

const UNKNOWN_ANGSTROM: f64 = 1.999999;
const MISSING_VDW: f64 = -1.0;
const COSMO_STUB: f64 = 2.223;

const fn to_pyscf_bohr(angstrom: f64) -> f64 {
    angstrom / PYSCF_BOHR_ANGSTROM
}

/// Modified Bondi radii in bohr indexed by atomic number `Z` (`0..=103`).
///
/// Entry `0` is the PySCF ghost placeholder (`1.999999 / BOHR`); use
/// [`modified_bondi_radius_bohr`] to reject invalid atomic numbers.
pub const MODIFIED_BONDI_BOHR: [f64; 104] = [
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //   0 Ghost
    to_pyscf_bohr(1.10),             //   1 H  (modified Bondi)
    to_pyscf_bohr(1.40),             //   2 He
    to_pyscf_bohr(1.82),             //   3 Li
    to_pyscf_bohr(1.53),             //   4 Be
    to_pyscf_bohr(1.92),             //   5 B
    to_pyscf_bohr(1.70),             //   6 C
    to_pyscf_bohr(1.55),             //   7 N
    to_pyscf_bohr(1.52),             //   8 O
    to_pyscf_bohr(1.47),             //   9 F
    to_pyscf_bohr(1.54),             //  10 Ne
    to_pyscf_bohr(2.27),             //  11 Na
    to_pyscf_bohr(1.73),             //  12 Mg
    to_pyscf_bohr(1.84),             //  13 Al
    to_pyscf_bohr(2.10),             //  14 Si
    to_pyscf_bohr(1.80),             //  15 P
    to_pyscf_bohr(1.80),             //  16 S
    to_pyscf_bohr(1.75),             //  17 Cl
    to_pyscf_bohr(1.88),             //  18 Ar
    to_pyscf_bohr(2.75),             //  19 K
    to_pyscf_bohr(2.31),             //  20 Ca
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  21 Sc
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  22 Ti
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  23 V
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  24 Cr
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  25 Mn
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  26 Fe
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  27 Co
    to_pyscf_bohr(1.63),             //  28 Ni
    to_pyscf_bohr(1.40),             //  29 Cu
    to_pyscf_bohr(1.39),             //  30 Zn
    to_pyscf_bohr(1.87),             //  31 Ga
    to_pyscf_bohr(2.11),             //  32 Ge
    to_pyscf_bohr(1.85),             //  33 As
    to_pyscf_bohr(1.90),             //  34 Se
    to_pyscf_bohr(1.85),             //  35 Br
    to_pyscf_bohr(2.02),             //  36 Kr
    to_pyscf_bohr(3.03),             //  37 Rb
    to_pyscf_bohr(2.49),             //  38 Sr
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  39 Y
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  40 Zr
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  41 Nb
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  42 Mo
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  43 Tc
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  44 Ru
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  45 Rh
    to_pyscf_bohr(1.63),             //  46 Pd
    to_pyscf_bohr(1.72),             //  47 Ag
    to_pyscf_bohr(1.58),             //  48 Cd
    to_pyscf_bohr(1.93),             //  49 In
    to_pyscf_bohr(2.17),             //  50 Sn
    to_pyscf_bohr(2.06),             //  51 Sb
    to_pyscf_bohr(2.06),             //  52 Te
    to_pyscf_bohr(1.98),             //  53 I
    to_pyscf_bohr(2.16),             //  54 Xe
    to_pyscf_bohr(3.43),             //  55 Cs
    to_pyscf_bohr(2.49),             //  56 Ba
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  57 La
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  58 Ce
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  59 Pr
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  60 Nd
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  61 Pm
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  62 Sm
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  63 Eu
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  64 Gd
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  65 Tb
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  66 Dy
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  67 Ho
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  68 Er
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  69 Tm
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  70 Yb
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  71 Lu
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  72 Hf
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  73 Ta
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  74 W
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  75 Re
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  76 Os
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  77 Ir
    to_pyscf_bohr(1.75),             //  78 Pt
    to_pyscf_bohr(1.66),             //  79 Au
    to_pyscf_bohr(1.55),             //  80 Hg
    to_pyscf_bohr(1.96),             //  81 Tl
    to_pyscf_bohr(2.02),             //  82 Pb
    to_pyscf_bohr(2.07),             //  83 Bi
    to_pyscf_bohr(1.97),             //  84 Po
    to_pyscf_bohr(2.02),             //  85 At
    to_pyscf_bohr(2.20),             //  86 Rn
    to_pyscf_bohr(3.48),             //  87 Fr
    to_pyscf_bohr(2.83),             //  88 Ra
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  89 Ac
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  90 Th
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  91 Pa
    to_pyscf_bohr(1.86),             //  92 U
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  93 Np
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  94 Pu
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  95 Am
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  96 Cm
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  97 Bk
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  98 Cf
    to_pyscf_bohr(UNKNOWN_ANGSTROM), //  99 Es
    to_pyscf_bohr(UNKNOWN_ANGSTROM), // 100 Fm
    to_pyscf_bohr(UNKNOWN_ANGSTROM), // 101 Md
    to_pyscf_bohr(UNKNOWN_ANGSTROM), // 102 No
    to_pyscf_bohr(UNKNOWN_ANGSTROM), // 103 Lr
];

/// D3 van der Waals radii in ångström for `Z = 1..=94` (0-indexed: `table[Z - 1]`).
pub const VDW_RADII_D3_ANGSTROM: [f64; 94] = [
    1.09155, 0.86735, 1.74780, 1.54910, 1.60800, 1.45515, 1.31125, 1.24085, 1.14980, 1.06870,
    1.85410, 1.74195, 2.00530, 1.89585, 1.75085, 1.65535, 1.55230, 1.45740, 2.12055, 2.05175,
    1.94515, 1.88210, 1.86055, 1.72070, 1.77310, 1.72105, 1.71635, 1.67310, 1.65040, 1.61545,
    1.97895, 1.93095, 1.83125, 1.76340, 1.68310, 1.60480, 2.30880, 2.23820, 2.10980, 2.02985,
    1.92980, 1.87715, 1.78450, 1.73115, 1.69875, 1.67625, 1.66540, 1.73100, 2.13115, 2.09370,
    2.00750, 1.94505, 1.86900, 1.79445, 2.52835, 2.59070, 2.31305, 2.31005, 2.28510, 2.26355,
    2.24480, 2.22575, 2.21170, 2.06215, 2.12135, 2.07705, 2.13970, 2.12250, 2.11040, 2.09930,
    2.00650, 2.12250, 2.04900, 1.99275, 1.94775, 1.87450, 1.72280, 1.67625, 1.62820, 1.67995,
    2.15635, 2.13820, 2.05875, 2.00270, 1.93220, 1.86080, 2.53980, 2.46470, 2.35215, 2.21260,
    2.22970, 2.19785, 2.17695, 2.21705,
];

/// Klamt COSMO radii in ångström for `Z = 1..=96` (0-indexed: `table[Z - 1]`).
pub const VDW_RADII_COSMO_ANGSTROM: [f64; 96] = [
    1.3000, 1.6380, 1.5700, 1.0530, 2.0480, 2.0000, 1.8300, 1.7200, 1.7200, 1.8018, 1.8000, 1.6380,
    2.1530, 2.2000, 2.1060, 2.1600, 2.0500, 2.2000, 2.2230, COSMO_STUB, COSMO_STUB, 2.2930,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, 1.6260,
    COSMO_STUB, 2.7000, 2.3500, 2.2000, 2.1600, 2.3630, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, 2.2580, 2.5500, 2.4100, 2.4100, 2.3200, 2.5270, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, 2.3600, 2.4220, 2.3050, 2.3630, 2.5740, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
];

/// Bondi van der Waals radii in ångström for `Z = 1..=91` matching `tblite` (missing = `-1.0`).
pub const VDW_RADII_BONDI_ANGSTROM: [f64; 91] = [
    1.10,
    1.40,
    1.81,
    1.53,
    1.92,
    1.70,
    1.55,
    1.52,
    1.47,
    1.54,
    2.27,
    1.73,
    1.84,
    2.10,
    1.80,
    1.80,
    1.75,
    1.88,
    2.75,
    2.31,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    1.87,
    2.11,
    1.85,
    1.90,
    1.83,
    2.02,
    3.03,
    2.49,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    1.93,
    2.17,
    2.06,
    2.06,
    1.98,
    2.16,
    3.43,
    2.68,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    1.96,
    2.02,
    2.07,
    1.97,
    2.02,
    2.20,
    3.48,
    2.83,
];

/// Look up the unscaled modified Bondi radius in bohr for `atomic_number` (`1..=103`).
pub fn modified_bondi_radius_bohr(atomic_number: u8) -> SolvationResult<f64> {
    let index = usize::from(atomic_number);
    if index == 0 || index >= MODIFIED_BONDI_BOHR.len() {
        return Err(SolvationError::InvalidInput(format!(
            "modified Bondi radius is unavailable for atomic number {atomic_number}"
        )));
    }
    Ok(MODIFIED_BONDI_BOHR[index])
}

/// Look up the D3 van der Waals radius in bohr (`Z = 1..=94`).
pub fn d3_radius_bohr(atomic_number: u8) -> SolvationResult<f64> {
    let index = usize::from(atomic_number);
    if index == 0 || index > VDW_RADII_D3_ANGSTROM.len() {
        return Err(SolvationError::InvalidInput(format!(
            "D3 van der Waals radius is unavailable for atomic number {atomic_number}"
        )));
    }
    Ok(VDW_RADII_D3_ANGSTROM[index - 1] * TBLITE_ANGSTROM_TO_BOHR)
}

/// Look up the Klamt COSMO radius in bohr (`Z = 1..=96`).
pub fn cosmo_radius_bohr(atomic_number: u8) -> SolvationResult<f64> {
    let index = usize::from(atomic_number);
    if index == 0 || index > VDW_RADII_COSMO_ANGSTROM.len() {
        return Err(SolvationError::InvalidInput(format!(
            "COSMO radius is unavailable for atomic number {atomic_number}"
        )));
    }
    Ok(VDW_RADII_COSMO_ANGSTROM[index - 1] * TBLITE_ANGSTROM_TO_BOHR)
}

/// Look up the Bondi radius in bohr (tblite table; errors for elements without a tabulated Bondi radius).
pub fn bondi_radius_bohr(atomic_number: u8) -> SolvationResult<f64> {
    let index = usize::from(atomic_number);
    if index == 0 || index > VDW_RADII_BONDI_ANGSTROM.len() {
        return Err(SolvationError::InvalidInput(format!(
            "Bondi radius is unavailable for atomic number {atomic_number}"
        )));
    }
    let ang = VDW_RADII_BONDI_ANGSTROM[index - 1];
    if ang <= 0.0 {
        return Err(SolvationError::InvalidInput(format!(
            "Bondi radius is unavailable for atomic number {atomic_number}"
        )));
    }
    Ok(ang * TBLITE_ANGSTROM_TO_BOHR)
}

/// Raw tblite-compatible radius lookup returning `-1.0` when missing.
pub fn tblite_vdw_radius_bohr(table: &[f64], atomic_number: usize) -> f64 {
    if atomic_number == 0 || atomic_number > table.len() {
        MISSING_VDW
    } else {
        let ang = table[atomic_number - 1];
        if ang > 0.0 {
            ang * TBLITE_ANGSTROM_TO_BOHR
        } else {
            ang
        }
    }
}
