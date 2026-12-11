//! Pure-Rust molecular quadrature grids (Treutler–Ahlrichs radial + Lebedev angular + Becke partition).
//!
//! The discrete VV10 scalar uses the same quadrature on both arguments:
//! Vydrov and Van Voorhis, JCP 133, 244103 (2010), Eqs. (1), (12), (23)-(25).
//! Signed angular weights and complete, geometry-stable atomic node sets are retained.

#[cfg(test)]
mod tests;

use crate::error::{Error, Result};
use mctc::io::Structure;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{LN_2, PI};

const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;

const BRAGG_RADII_ANGSTROM: [f64; 119] = [
    1.999_999, 0.35, 1.40, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 1.50, 1.80, 1.50, 1.25, 1.10,
    1.00, 1.00, 1.00, 1.80, 2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35,
    1.30, 1.25, 1.15, 1.15, 1.15, 1.90, 2.35, 2.00, 1.80, 1.55, 1.45, 1.45, 1.35, 1.30, 1.35, 1.40,
    1.60, 1.55, 1.55, 1.45, 1.45, 1.40, 1.40, 2.10, 2.60, 2.15, 1.95, 1.85, 1.85, 1.85, 1.85, 1.85,
    1.85, 1.80, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.55, 1.45, 1.35, 1.35, 1.30, 1.35, 1.35,
    1.35, 1.50, 1.90, 1.80, 1.60, 1.90, 1.45, 2.10, 1.80, 2.15, 1.95, 1.80, 1.80, 1.75, 1.75, 1.75,
    1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75,
    1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75,
];

const TREUTLER_AHLRICHS_XI: [f64; 104] = [
    1.0, 0.8, 0.9, 1.8, 1.4, 1.3, 1.1, 0.9, 0.9, 0.9, 0.9, 1.4, 1.3, 1.3, 1.2, 1.1, 1.0, 1.0, 1.0,
    1.5, 1.4, 1.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1, 1.1, 1.0, 0.9, 0.9, 0.9, 0.9, 2.0,
    1.7, 1.5, 1.5, 1.35, 1.35, 1.25, 1.2, 1.25, 1.3, 1.5, 1.5, 1.3, 1.2, 1.2, 1.15, 1.15, 1.15,
    2.5, 2.2, 2.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
    1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 2.5, 2.1, 3.685, 1.5, 1.5,
    1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
];

const PERIOD_BOUNDARIES: [usize; 7] = [2, 10, 18, 36, 54, 86, 118];

const RAD_GRIDS: [[usize; 7]; 5] = [
    [6, 8, 12, 14, 16, 18, 20],
    [30, 40, 50, 60, 65, 70, 75],
    [40, 60, 65, 75, 80, 85, 90],
    [50, 75, 80, 90, 95, 100, 105],
    [60, 90, 95, 105, 110, 115, 120],
];

const ANG_ORDER: [[usize; 7]; 5] = [
    [11, 11, 15, 15, 15, 15, 15],
    [17, 23, 23, 23, 23, 23, 23],
    [23, 29, 29, 29, 29, 29, 29],
    [29, 29, 35, 35, 35, 35, 35],
    [35, 35, 35, 35, 35, 35, 35],
];

const LEBEDEV_NGRID_FROM_38: [usize; 13] =
    [38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350, 434];

fn invalid(msg: &str) -> Error {
    Error::InvalidInput(format!("wgxtb dft_grid: {msg}"))
}

fn default_rad(atomic_number: usize, level: usize) -> Result<usize> {
    if !(1..=103).contains(&atomic_number) || level >= RAD_GRIDS.len() {
        return Err(invalid("unsupported atomic number or grid level"));
    }
    let period = PERIOD_BOUNDARIES
        .iter()
        .filter(|&&b| atomic_number > b)
        .count();
    Ok(RAD_GRIDS[level][period])
}

fn default_ang(atomic_number: usize, level: usize) -> Result<usize> {
    if !(1..=103).contains(&atomic_number) || level >= ANG_ORDER.len() {
        return Err(invalid("unsupported atomic number or grid level"));
    }
    let period = PERIOD_BOUNDARIES
        .iter()
        .filter(|&&b| atomic_number > b)
        .count();
    match ANG_ORDER[level][period] {
        9 => Ok(38),
        11 => Ok(50),
        15 => Ok(86),
        17 => Ok(110),
        23 => Ok(194),
        29 => Ok(302),
        35 => Ok(434),
        _ => Err(invalid("unsupported Lebedev angular order")),
    }
}

fn treutler_ahlrichs_grid(atomic_number: usize, radial_points: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if radial_points == 0 || !(1..TREUTLER_AHLRICHS_XI.len()).contains(&atomic_number) {
        return Err(invalid("invalid Treutler-Ahlrichs radial grid specification"));
    }
    let xi = TREUTLER_AHLRICHS_XI[atomic_number];
    let step = PI / (radial_points as f64 + 1.0);
    let ln2 = xi / LN_2;
    let mut radii_bohr = Vec::with_capacity(radial_points);
    let mut weights_dr = Vec::with_capacity(radial_points);
    for i in 0..radial_points {
        let x = (((i + 1) as f64) * step).cos();
        let one_plus_x = 1.0 + x;
        let log_term = ((1.0 - x) / 2.0).ln();
        let radial = -ln2 * one_plus_x.powf(0.6) * log_term;
        let derivative = step
            * (((i + 1) as f64) * step).sin()
            * ln2
            * one_plus_x.powf(0.6)
            * (-0.6 / one_plus_x * log_term + 1.0 / (1.0 - x));
        radii_bohr.push(radial);
        weights_dr.push(derivative);
    }
    radii_bohr.reverse();
    weights_dr.reverse();
    Ok((radii_bohr, weights_dr))
}

fn treutler_radii_adjustment(atomic_numbers: &[usize]) -> Result<Vec<f64>> {
    let natoms = atomic_numbers.len();
    let mut radii = Vec::with_capacity(natoms);
    for &z in atomic_numbers {
        if !(1..BRAGG_RADII_ANGSTROM.len()).contains(&z) {
            return Err(invalid("atomic number out of range for Bragg radii"));
        }
        radii.push(BRAGG_RADII_ANGSTROM[z].sqrt() + 1.0e-200);
    }
    let mut table = vec![0.0; natoms * natoms];
    for i in 0..natoms {
        for j in 0..natoms {
            let value = (0.25 * (radii[j] / radii[i] - radii[i] / radii[j])).clamp(-0.5, 0.5);
            table[i * natoms + j] = value;
        }
    }
    Ok(table)
}

fn nwchem_angular_points(
    atomic_number: usize,
    radial_coordinates_bohr: &[f64],
    max_angular_points: usize,
) -> Result<Vec<usize>> {
    if max_angular_points < 50 {
        return Ok(vec![max_angular_points; radial_coordinates_bohr.len()]);
    }
    let leb_l = if max_angular_points == 50 {
        [0, 1, 1, 1, 0]
    } else {
        let idx = LEBEDEV_NGRID_FROM_38
            .iter()
            .position(|&v| v == max_angular_points)
            .ok_or_else(|| invalid("unsupported Lebedev grid in NWChem pruning"))?;
        [0, 1, idx - 1, idx, idx - 1]
    };
    let alphas = if atomic_number <= 2 {
        [0.25, 0.5, 1.0, 4.5]
    } else if atomic_number <= 10 {
        [0.1667, 0.5, 0.9, 3.5]
    } else {
        [0.1, 0.4, 0.8, 2.5]
    };
    let atomic_radius = BRAGG_RADII_ANGSTROM[atomic_number] * ANGSTROM_TO_BOHR + 1.0e-200;
    Ok(radial_coordinates_bohr
        .iter()
        .map(|&radial| {
            let scaled = radial / atomic_radius;
            let place = alphas.iter().filter(|&&alpha| scaled > alpha).count();
            LEBEDEV_NGRID_FROM_38[leb_l[place]]
        })
        .collect())
}

fn sph_gen_oh(out: &mut Vec<[f64; 4]>, code: i32, a: f64, b: f64, v: f64) {
    match code {
        0 => {
            let a = 1.0;
            out.extend_from_slice(&[
                [a, 0.0, 0.0, v],
                [-a, 0.0, 0.0, v],
                [0.0, a, 0.0, v],
                [0.0, -a, 0.0, v],
                [0.0, 0.0, a, v],
                [0.0, 0.0, -a, v],
            ]);
        }
        1 => {
            let a = 0.5_f64.sqrt();
            out.extend_from_slice(&[
                [0.0, a, a, v],
                [0.0, -a, a, v],
                [0.0, a, -a, v],
                [0.0, -a, -a, v],
                [a, 0.0, a, v],
                [-a, 0.0, a, v],
                [a, 0.0, -a, v],
                [-a, 0.0, -a, v],
                [a, a, 0.0, v],
                [-a, a, 0.0, v],
                [a, -a, 0.0, v],
                [-a, -a, 0.0, v],
            ]);
        }
        2 => {
            let a = (1.0 / 3.0_f64).sqrt();
            out.extend_from_slice(&[
                [a, a, a, v],
                [-a, a, a, v],
                [a, -a, a, v],
                [-a, -a, a, v],
                [a, a, -a, v],
                [-a, a, -a, v],
                [a, -a, -a, v],
                [-a, -a, -a, v],
            ]);
        }
        3 => {
            let b = (1.0 - 2.0 * a * a).sqrt();
            out.extend_from_slice(&[
                [a, a, b, v],
                [-a, a, b, v],
                [a, -a, b, v],
                [-a, -a, b, v],
                [a, a, -b, v],
                [-a, a, -b, v],
                [a, -a, -b, v],
                [-a, -a, -b, v],
                [a, b, a, v],
                [-a, b, a, v],
                [a, -b, a, v],
                [-a, -b, a, v],
                [a, b, -a, v],
                [-a, b, -a, v],
                [a, -b, -a, v],
                [-a, -b, -a, v],
                [b, a, a, v],
                [-b, a, a, v],
                [b, -a, a, v],
                [-b, -a, a, v],
                [b, a, -a, v],
                [-b, a, -a, v],
                [b, -a, -a, v],
                [-b, -a, -a, v],
            ]);
        }
        4 => {
            let b = (1.0 - a * a).sqrt();
            out.extend_from_slice(&[
                [a, b, 0.0, v],
                [-a, b, 0.0, v],
                [a, -b, 0.0, v],
                [-a, -b, 0.0, v],
                [b, a, 0.0, v],
                [-b, a, 0.0, v],
                [b, -a, 0.0, v],
                [-b, -a, 0.0, v],
                [a, 0.0, b, v],
                [-a, 0.0, b, v],
                [a, 0.0, -b, v],
                [-a, 0.0, -b, v],
                [b, 0.0, a, v],
                [-b, 0.0, a, v],
                [b, 0.0, -a, v],
                [-b, 0.0, -a, v],
                [0.0, a, b, v],
                [0.0, -a, b, v],
                [0.0, a, -b, v],
                [0.0, -a, -b, v],
                [0.0, b, a, v],
                [0.0, -b, a, v],
                [0.0, b, -a, v],
                [0.0, -b, -a, v],
            ]);
        }
        5 => {
            let c = (1.0 - a * a - b * b).sqrt();
            out.extend_from_slice(&[
                [a, b, c, v],
                [-a, b, c, v],
                [a, -b, c, v],
                [-a, -b, c, v],
                [a, b, -c, v],
                [-a, b, -c, v],
                [a, -b, -c, v],
                [-a, -b, -c, v],
                [a, c, b, v],
                [-a, c, b, v],
                [a, -c, b, v],
                [-a, -c, b, v],
                [a, c, -b, v],
                [-a, c, -b, v],
                [a, -c, -b, v],
                [-a, -c, -b, v],
                [b, a, c, v],
                [-b, a, c, v],
                [b, -a, c, v],
                [-b, -a, c, v],
                [b, a, -c, v],
                [-b, a, -c, v],
                [b, -a, -c, v],
                [-b, -a, -c, v],
                [b, c, a, v],
                [-b, c, a, v],
                [b, -c, a, v],
                [-b, -c, a, v],
                [b, c, -a, v],
                [-b, c, -a, v],
                [b, -c, -a, v],
                [-b, -c, -a, v],
                [c, a, b, v],
                [-c, a, b, v],
                [c, -a, b, v],
                [-c, -a, b, v],
                [c, a, -b, v],
                [-c, a, -b, v],
                [c, -a, -b, v],
                [-c, -a, -b, v],
                [c, b, a, v],
                [-c, b, a, v],
                [c, -b, a, v],
                [-c, -b, a, v],
                [c, b, -a, v],
                [-c, b, -a, v],
                [c, -b, -a, v],
                [-c, -b, -a, v],
            ]);
        }
        _ => unreachable!(),
    }
}

fn make_angular_grid(n: usize) -> Result<Vec<[f64; 4]>> {
    let mut g = Vec::with_capacity(n);
    match n {
        // Lebedev degree 5 and 7 rules. Weights are normalized to one.
        // PySCF dft/LebedevGrid.py::MakeAngularGrid_14 / _26.
        #[cfg(test)]
        14 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 1.0 / 15.0);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 3.0 / 40.0);
        }
        #[cfg(test)]
        26 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 1.0 / 21.0);
            sph_gen_oh(&mut g, 1, 0.0, 0.0, 4.0 / 105.0);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 9.0 / 280.0);
        }
        38 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.9523809523809524e-2);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.3214285714285714e-1);
            sph_gen_oh(&mut g, 4, 0.4597008433809831, 0.0, 0.2857142857142857e-1);
        }
        50 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 1.269_841_269_841_27e-2);
            sph_gen_oh(&mut g, 1, 0.0, 0.0, 0.2257495590828924e-1);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 2.109_375e-2);
            sph_gen_oh(&mut g, 3, 0.3015113445777636, 0.0, 0.2017333553791887e-1);
        }
        74 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.5130671797338464e-3);
            sph_gen_oh(&mut g, 1, 0.0, 0.0, 0.1660406956574204e-1);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, -0.2958603896103896e-1);
            sph_gen_oh(&mut g, 3, 0.4803844614152614, 0.0, 0.2657620708215946e-1);
            sph_gen_oh(&mut g, 4, 0.3207726489807764, 0.0, 0.1652217099371571e-1);
        }
        86 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.1154401154401154e-1);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.1194390908585628e-1);
            sph_gen_oh(&mut g, 3, 0.3696028464541502, 0.0, 1.111_055_571_060_34e-2);
            sph_gen_oh(&mut g, 3, 0.6943540066026664, 0.0, 0.1187650129453714e-1);
            sph_gen_oh(&mut g, 4, 0.3742430390903412, 0.0, 0.1181230374690448e-1);
        }
        110 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.3828270494937162e-2);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.9793737512487512e-2);
            sph_gen_oh(&mut g, 3, 0.1851156353447362, 0.0, 0.8211737283191111e-2);
            sph_gen_oh(&mut g, 3, 0.6904210483822922, 0.0, 0.9942814891178103e-2);
            sph_gen_oh(&mut g, 3, 0.3956894730559419, 0.0, 0.9595471336070963e-2);
            sph_gen_oh(&mut g, 4, 0.4783690288121502, 0.0, 0.9694996361663028e-2);
        }
        146 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.5996313688621381e-3);
            sph_gen_oh(&mut g, 1, 0.0, 0.0, 0.7372999718620756e-2);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.7210515360144488e-2);
            sph_gen_oh(&mut g, 3, 0.6764410400114264, 0.0, 0.7116355493117555e-2);
            sph_gen_oh(&mut g, 3, 0.4174961227965453, 0.0, 0.6753829486314477e-2);
            sph_gen_oh(&mut g, 3, 0.1574676672039082, 0.0, 0.7574394159054034e-2);
            sph_gen_oh(
                &mut g,
                5,
                0.1403553811713183,
                0.4493328323269557,
                0.6991087353303262e-2,
            );
        }
        170 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.5544842902037365e-2);
            sph_gen_oh(&mut g, 1, 0.0, 0.0, 0.6071332770670752e-2);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.6383674773515093e-2);
            sph_gen_oh(&mut g, 3, 0.2551252621114134, 0.0, 5.183_387_587_747_79e-3);
            sph_gen_oh(&mut g, 3, 0.6743601460362766, 0.0, 0.6317929009813725e-2);
            sph_gen_oh(&mut g, 3, 4.318_910_696_719_41e-1, 0.0, 0.6201670006589077e-2);
            sph_gen_oh(&mut g, 4, 0.2613931360335988, 0.0, 0.5477143385137348e-2);
            sph_gen_oh(
                &mut g,
                5,
                0.4990453161796037,
                0.1446630744325115,
                0.5968383987681156e-2,
            );
        }
        194 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.1782340447244611e-2);
            sph_gen_oh(&mut g, 1, 0.0, 0.0, 0.5716905949977102e-2);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.5573383178848738e-2);
            sph_gen_oh(&mut g, 3, 0.6712973442695226, 0.0, 0.5608704082587997e-2);
            sph_gen_oh(&mut g, 3, 0.2892465627575439, 0.0, 0.5158237711805383e-2);
            sph_gen_oh(&mut g, 3, 0.4446933178717437, 0.0, 0.5518771467273614e-2);
            sph_gen_oh(&mut g, 3, 0.1299335447650067, 0.0, 0.4106777028169394e-2);
            sph_gen_oh(&mut g, 4, 0.3457702197611283, 0.0, 0.5051846064614808e-2);
            sph_gen_oh(
                &mut g,
                5,
                1.590_417_105_383_53e-1,
                0.8360360154824589,
                0.5530248916233094e-2,
            );
        }
        230 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, -0.5522639919727325e-1);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.4450274607445226e-2);
            sph_gen_oh(&mut g, 3, 0.4492044687397611, 0.0, 0.4496841067921404e-2);
            sph_gen_oh(&mut g, 3, 0.2520419490210201, 0.0, 5.049_153_450_478_75e-3);
            sph_gen_oh(&mut g, 3, 0.6981906658447242, 0.0, 0.3976408018051883e-2);
            sph_gen_oh(&mut g, 3, 6.587_405_243_460_96e-1, 0.0, 0.4401400650381014e-2);
            sph_gen_oh(&mut g, 3, 4.038_544_050_097_66e-2, 0.0, 0.1724544350544401e-1);
            sph_gen_oh(&mut g, 4, 0.5823842309715585, 0.0, 0.4231083095357343e-2);
            sph_gen_oh(&mut g, 4, 0.3545877390518688, 0.0, 0.5198069864064399e-2);
            sph_gen_oh(
                &mut g,
                5,
                0.2272181808998187,
                0.4864661535886647,
                0.4695720972568883e-2,
            );
        }
        266 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, -0.1313769127326952e-2);
            sph_gen_oh(&mut g, 1, 0.0, 0.0, -0.2522728704859336e-2);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.4186853881700583e-2);
            sph_gen_oh(&mut g, 3, 0.7039373391585475, 0.0, 0.5315167977810885e-2);
            sph_gen_oh(&mut g, 3, 0.1012526248572414, 0.0, 0.4047142377086219e-2);
            sph_gen_oh(&mut g, 3, 0.4647448726420539, 0.0, 4.112_482_394_406_99e-3);
            sph_gen_oh(&mut g, 3, 0.3277420654971629, 0.0, 0.3595584899758782e-2);
            sph_gen_oh(&mut g, 3, 0.6620338663699974, 0.0, 0.4256131351428158e-2);
            sph_gen_oh(&mut g, 4, 0.8506508083520399, 0.0, 4.229_582_700_647_24e-3);
            sph_gen_oh(
                &mut g,
                5,
                0.3233484542692899,
                0.1153112011009701,
                0.4080914225780505e-2,
            );
            sph_gen_oh(
                &mut g,
                5,
                0.2314790158712601,
                0.5244939240922365,
                0.4071467593830964e-2,
            );
        }
        302 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.8545911725128148e-3);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.3599119285025571e-2);
            sph_gen_oh(&mut g, 3, 0.3515640345570105, 0.0, 0.3449788424305883e-2);
            sph_gen_oh(&mut g, 3, 0.6566329410219612, 0.0, 0.3604822601419882e-2);
            sph_gen_oh(&mut g, 3, 0.4729054132581005, 0.0, 0.3576729661743367e-2);
            sph_gen_oh(&mut g, 3, 0.9618308522614784e-1, 0.0, 0.2352101413689164e-2);
            sph_gen_oh(&mut g, 3, 0.2219645236294178, 0.0, 0.3108953122413675e-2);
            sph_gen_oh(&mut g, 3, 0.7011766416089545, 0.0, 0.3650045807677255e-2);
            sph_gen_oh(&mut g, 4, 0.2644152887060663, 0.0, 0.2982344963171804e-2);
            sph_gen_oh(&mut g, 4, 0.5718955891878961, 0.0, 3.600_820_932_216_46e-3);
            sph_gen_oh(
                &mut g,
                5,
                0.2510034751770465,
                0.8000727494073952,
                0.3571540554273387e-2,
            );
            sph_gen_oh(
                &mut g,
                5,
                0.1233548532583327,
                0.4127724083168531,
                3.392_312_205_006_17e-3,
            );
        }
        350 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.3006796749453936e-2);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.3050627745650771e-2);
            sph_gen_oh(&mut g, 3, 0.7068965463912316, 0.0, 0.1621104600288991e-2);
            sph_gen_oh(&mut g, 3, 0.4794682625712025, 0.0, 0.3005701484901752e-2);
            sph_gen_oh(&mut g, 3, 0.1927533154878019, 0.0, 0.2990992529653774e-2);
            sph_gen_oh(&mut g, 3, 0.6930357961327123, 0.0, 0.2982170644107595e-2);
            sph_gen_oh(&mut g, 3, 0.3608302115520091, 0.0, 0.2721564237310992e-2);
            sph_gen_oh(&mut g, 3, 0.6498486161496169, 0.0, 0.3033513795811141e-2);
            sph_gen_oh(&mut g, 4, 0.1932945013230339, 0.0, 0.3007949555218533e-2);
            sph_gen_oh(&mut g, 4, 0.3800494919899303, 0.0, 0.2881964603055307e-2);
            sph_gen_oh(
                &mut g,
                5,
                0.2899558825499574,
                0.7934537856582316,
                0.2958357626535696e-2,
            );
            sph_gen_oh(
                &mut g,
                5,
                0.9684121455103957e-1,
                0.8280801506686862,
                0.3036020026407088e-2,
            );
            sph_gen_oh(
                &mut g,
                5,
                0.1833434647041659,
                0.9074658265305127,
                0.2832187403926303e-2,
            );
        }
        434 => {
            sph_gen_oh(&mut g, 0, 0.0, 0.0, 0.5265897968224436e-3);
            sph_gen_oh(&mut g, 1, 0.0, 0.0, 0.2548219972002607e-2);
            sph_gen_oh(&mut g, 2, 0.0, 0.0, 0.2512317418927307e-2);
            sph_gen_oh(&mut g, 3, 0.6909346307509111, 0.0, 0.2530403801186355e-2);
            sph_gen_oh(&mut g, 3, 0.1774836054609158, 0.0, 0.2014279020918528e-2);
            sph_gen_oh(&mut g, 3, 0.4914342637784746, 0.0, 0.2501725168402936e-2);
            sph_gen_oh(&mut g, 3, 0.6456664707424256, 0.0, 0.2513267174597564e-2);
            sph_gen_oh(&mut g, 3, 0.2861289010307638, 0.0, 0.2302694782227416e-2);
            sph_gen_oh(&mut g, 3, 0.7568084367178018e-1, 0.0, 0.1462495621594614e-2);
            sph_gen_oh(&mut g, 3, 0.3927259763368002, 0.0, 2.445_373_437_312_98e-3);
            sph_gen_oh(&mut g, 4, 0.8818132877794288, 0.0, 0.2417442375638981e-2);
            sph_gen_oh(&mut g, 4, 0.9776428111182649, 0.0, 0.1910951282179532e-2);
            sph_gen_oh(
                &mut g,
                5,
                0.2054823696403044,
                0.8689460322872412,
                0.2416930044324775e-2,
            );
            sph_gen_oh(
                &mut g,
                5,
                0.5905157048925271,
                0.7999278543857286,
                0.2512236854563495e-2,
            );
            sph_gen_oh(
                &mut g,
                5,
                0.5550152361076807,
                0.7717462626915901,
                0.2496644054553086e-2,
            );
            sph_gen_oh(
                &mut g,
                5,
                0.9371809858553722,
                0.3344363145343455,
                0.2236607760437849e-2,
            );
        }
        _ => return Err(invalid("unsupported Lebedev grid size")),
    }
    Ok(g)
}

#[inline]
fn becke_switch(value: f64) -> f64 {
    #[inline]
    fn h(x: f64) -> f64 {
        1.5 * x - 0.5 * x * x * x
    }
    h(h(h(value)))
}

#[derive(Clone, Copy)]
struct BeckePair {
    left: usize,
    right: usize,
    centre_distance: f64,
    radius_adjustment: f64,
}

impl BeckePair {
    fn apply(&self, distances: &[f64], products: &mut [f64]) {
        let (left, right) = (self.left, self.right);
        if products[left] == 0.0 && products[right] == 0.0 { return; }
        let delta = distances[left] - distances[right];
        // These endpoints are exact after the original distance clamp.
        // A spatial cutoff inside this interval would change Becke weights.
        if delta >= self.centre_distance { products[left] = 0.0; return; }
        if delta <= -self.centre_distance { products[right] = 0.0; return; }
        let mut val = delta / self.centre_distance;
        val += self.radius_adjustment * (1.0 - val * val);
        let switched = becke_switch(val.clamp(-1.0, 1.0));
        products[left] *= 0.5 * (1.0 - switched);
        products[right] *= 0.5 * (1.0 + switched);
    }
}

// Match intrinsic angular nodes before translation or molecular partitioning.
// A subset uses its own quadrature weights, never the weights of the finer rule.
#[cfg(test)]
fn nested_angular_weights(grid: &[[f64; 4]]) -> Result<Vec<f64>> {
    let rule26 = make_angular_grid(26)?;
    let contains = |point: &[f64; 4]| grid.iter().any(|p| p[..3] == point[..3]);
    let coarse = if rule26.iter().all(contains) {
        rule26
    } else {
        make_angular_grid(14)?
    };
    let mut weights = vec![0.0; grid.len()];
    for point in coarse {
        let i = grid.iter().position(|p| p[..3] == point[..3])
            .ok_or_else(|| invalid("Lebedev grid lacks a complete nested angular rule"))?;
        weights[i] = point[3];
    }
    Ok(weights)
}

// Share the forward partition's image selection with its nuclear derivative.
// Image indices are constant within each differentiable geometry branch.
#[inline]
fn partition_vector(
    a: [f64; 3],
    b: [f64; 3],
    lattice: Option<&(nalgebra::Matrix3<f64>, nalgebra::Matrix3<f64>)>,
) -> [f64; 3] {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    let Some((lat, inv)) = lattice else {
        return [dx, dy, dz];
    };
    let fx = inv[(0, 0)] * dx + inv[(0, 1)] * dy + inv[(0, 2)] * dz;
    let fy = inv[(1, 0)] * dx + inv[(1, 1)] * dy + inv[(1, 2)] * dz;
    let fz = inv[(2, 0)] * dx + inv[(2, 1)] * dy + inv[(2, 2)] * dz;
    let rx = fx - fx.round();
    let ry = fy - fy.round();
    let rz = fz - fz.round();
    let mut best = [dx, dy, dz];
    let mut best_r2 = (dx * dx + dy * dy + dz * dz) * (1.0 - 1e-3);
    for ix in -1..=1 {
        for iy in -1..=1 {
            for iz in -1..=1 {
                let ux = rx + f64::from(ix);
                let uy = ry + f64::from(iy);
                let uz = rz + f64::from(iz);
                let cx = lat[(0, 0)] * ux + lat[(0, 1)] * uy + lat[(0, 2)] * uz;
                let cy = lat[(1, 0)] * ux + lat[(1, 1)] * uy + lat[(1, 2)] * uz;
                let cz = lat[(2, 0)] * ux + lat[(2, 1)] * uy + lat[(2, 2)] * uz;
                let r2 = cx * cx + cy * cy + cz * cz;
                if r2 < best_r2 {
                    best_r2 = r2 * (1.0 - 2e-2);
                    best = [cx, cy, cz];
                }
            }
        }
    }
    best
}

struct AtomicGrid {
    coords: Vec<[f64; 3]>,
    weights: Vec<f64>,
    #[cfg(test)]
    nlc_weights: Vec<f64>,
}

/// Atom-partitioned molecular quadrature grid in Bohr.
#[derive(Clone, Debug)]
pub struct MolecularGrid {
    /// Grid point coordinates `[x, y, z]` in Bohr.
    pub coords: Vec<[f64; 3]>,
    /// Quadrature weights $w_g$ (including radial, Lebedev angular, and Treutler–Becke partition weights).
    pub weights: Vec<f64>,
    /// Host atom index `0..natoms` on which each grid point is centered.
    pub atom_indices: Vec<usize>,
    // Optional lower angular rule with all retained radial shells. Membership is
    // fixed by atomic quadrature identities and is independent of Becke weights.
    #[cfg(test)]
    pub(crate) nlc_indices: Vec<usize>,
    #[cfg(test)]
    pub(crate) nlc_weights: Vec<f64>,
}

impl MolecularGrid {
    /// Build a molecular quadrature grid for `structure` at PySCF grid `level` (`0..=4`)
    /// with optional NWChem angular pruning.
    pub fn build(structure: &Structure, level: usize, prune: bool) -> Result<Self> {
        if structure.natoms == 0 {
            return Err(invalid("molecular grid requires at least one atom"));
        }
        let atomic_numbers: Vec<usize> = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .collect();
        let positions: Vec<[f64; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        if positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite atomic coordinates"));
        }
        let lat_inv = if !matches!(structure.periodic, dispersion::d4::PeriodicBoundary::None) {
            structure
                .lattice
                .as_ref()
                .and_then(|l| l.vectors.try_inverse().map(|inv| (l.vectors, inv)))
        } else {
            None
        };
        let min_image_dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
            let [dx, dy, dz] = partition_vector(a, b, lat_inv.as_ref());
            (dx * dx + dy * dy + dz * dz).sqrt()
        };

        let adjustment = treutler_radii_adjustment(&atomic_numbers)?;
        let ncentre = structure.natoms;
        let mut pairs = Vec::with_capacity(ncentre * ncentre.saturating_sub(1) / 2);
        for left in 0..ncentre {
            for right in 0..left {
                let dist = min_image_dist(positions[left], positions[right]);
                if dist == 0.0 || !dist.is_finite() {
                    return Err(invalid("coincident or non-finite atomic center distance in Becke partition"));
                }
                pairs.push(BeckePair {
                    left,
                    right,
                    centre_distance: dist,
                    radius_adjustment: adjustment[left * ncentre + right],
                });
            }
        }

        let mut atomic_grids: BTreeMap<usize, AtomicGrid> = BTreeMap::new();
        for &z in &atomic_numbers {
            if atomic_grids.contains_key(&z) {
                continue;
            }
            let n_rad = default_rad(z, level)?;
            let n_ang = default_ang(z, level)?;
            let (rad, dr) = treutler_ahlrichs_grid(z, n_rad)?;
            let rad_weight: Vec<f64> = rad
                .iter()
                .zip(&dr)
                .map(|(&r, &d)| 4.0 * PI * r * r * d)
                .collect();
            let angs = if prune {
                nwchem_angular_points(z, &rad, n_ang)?
            } else {
                vec![n_ang; n_rad]
            };
            let mut atom_coords = Vec::new();
            let mut atom_vol = Vec::new();
            #[cfg(test)]
            let mut atom_nlc_vol = Vec::new();
            for n in angs.iter().copied().collect::<BTreeSet<_>>() {
                let grid = make_angular_grid(n)?;
                #[cfg(test)]
                let nlc_weights = nested_angular_weights(&grid)?;
                let idx: Vec<usize> = angs
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &pts)| (pts == n).then_some(i))
                    .collect();
                for chunk in idx.chunks(12) {
                    for (_angular, &[gx, gy, gz, gw]) in grid.iter().enumerate() {
                        for &r_idx in chunk {
                            let r = rad[r_idx];
                            if r > 18.0 {
                                continue;
                            }
                            let vol = rad_weight[r_idx] * gw;
                            atom_coords.push([r * gx, r * gy, r * gz]);
                            // Signed Lebedev weights are part of the rule.
                            atom_vol.push(vol);
                            #[cfg(test)]
                            atom_nlc_vol.push(rad_weight[r_idx] * nlc_weights[_angular]);
                        }
                    }
                }
            }
            atomic_grids.insert(z, AtomicGrid {
                coords: atom_coords,
                weights: atom_vol,
                #[cfg(test)]
                nlc_weights: atom_nlc_vol,
            });
        }

        let total_points: usize = atomic_numbers.iter()
            .map(|z| atomic_grids[z].coords.len()).sum();
        let partition_atom = |ia: usize, distances: &mut [f64], products: &mut [f64]| -> Result<AtomicGrid> {
            let atom = &atomic_grids[&atomic_numbers[ia]];
            let pos = positions[ia];
            let mut out = AtomicGrid {
                coords: Vec::with_capacity(atom.coords.len()),
                weights: Vec::with_capacity(atom.coords.len()),
                #[cfg(test)]
                nlc_weights: Vec::with_capacity(atom.coords.len()),
            };
            for (_local, (&local_pt, &vol)) in atom.coords.iter().zip(&atom.weights).enumerate() {
                let pt = [local_pt[0] + pos[0], local_pt[1] + pos[1], local_pt[2] + pos[2]];
                let partition = if ncentre == 1 {
                    1.0
                } else {
                    for (d, &cpos) in distances.iter_mut().zip(&positions) {
                        *d = min_image_dist(pt, cpos);
                    }
                    products.fill(1.0);
                    for c in 0..ncentre {
                        if c == ia { continue; }
                        let (left, right) = if ia > c { (ia, c) } else { (c, ia) };
                        pairs[left * (left - 1) / 2 + right].apply(distances, products);
                    }
                    for pair in &pairs {
                        if pair.left != ia && pair.right != ia {
                            pair.apply(distances, products);
                        }
                    }
                    let sum: f64 = products.iter().sum();
                    if sum == 0.0 || !sum.is_finite() {
                        return Err(invalid("Becke partition normalization is zero or non-finite"));
                    }
                    products[ia] / sum
                };
                // Keep zero and signed weights. Geometry must not change grid membership.
                out.coords.push(pt);
                out.weights.push(vol * partition);
                #[cfg(test)]
                out.nlc_weights.push(atom.nlc_weights[_local] * partition);
            }
            Ok(out)
        };
        let min_centres = if cfg!(test) || cfg!(debug_assertions) { 16 } else { 4 };
        let threads = if ncentre >= min_centres {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
                .min(8).min(ncentre)
        } else {
            1
        };
        let mut partitions: Vec<Option<AtomicGrid>> = (0..ncentre).map(|_| None).collect();
        if threads > 1 {
            let work = std::sync::Mutex::new(partitions.iter_mut().enumerate().collect::<Vec<_>>());
            std::thread::scope(|scope| -> Result<()> {
                let workers: Vec<_> = (0..threads).map(|_| scope.spawn(|| -> Result<()> {
                    let mut distances = vec![0.0; ncentre];
                    let mut products = vec![1.0; ncentre];
                    loop {
                        let Some((ia, out)) = work.lock().unwrap().pop() else { break; };
                        *out = Some(partition_atom(ia, &mut distances, &mut products)?);
                    }
                    Ok(())
                })).collect();
                for worker in workers {
                    worker.join().map_err(|_| invalid("grid worker panicked"))??;
                }
                Ok(())
            })?;
        } else {
            let mut distances = vec![0.0; ncentre];
            let mut products = vec![1.0; ncentre];
            for (ia, out) in partitions.iter_mut().enumerate() {
                *out = Some(partition_atom(ia, &mut distances, &mut products)?);
            }
        }
        let mut coords = Vec::with_capacity(total_points);
        let mut weights = Vec::with_capacity(total_points);
        let mut atom_indices = Vec::with_capacity(total_points);
        #[cfg(test)]
        let mut nlc_indices = Vec::new();
        #[cfg(test)]
        let mut nlc_weights = Vec::new();
        for (ia, atom) in partitions.into_iter().enumerate() {
            let atom = atom.expect("completed atomic grid");
            #[cfg(test)]
            for (i, &weight) in atom.nlc_weights.iter().enumerate() {
                // Membership follows the atomic rule, including zero partition weights.
                if atomic_grids[&atomic_numbers[ia]].nlc_weights[i] != 0.0 {
                    nlc_indices.push(coords.len() + i);
                    nlc_weights.push(weight);
                }
            }
            atom_indices.extend(std::iter::repeat_n(ia, atom.coords.len()));
            coords.extend(atom.coords);
            weights.extend(atom.weights);
        }
        Ok(Self {
            coords, weights, atom_indices,
            #[cfg(test)]
            nlc_indices,
            #[cfg(test)]
            nlc_weights,
        })
    }

    /// Accumulate $\sum_g (\partial E / \partial w_g)\, \nabla_{\mathbf{R}_A} w_g$ into `grad` (`(natoms, 3)`),
    /// differentiating the Treutler–Becke cell partition weights at moving host-centered grid points
    /// $\mathbf{r}_g(\mathbf{R}) = \mathbf{R}_{\text{host}[g]} + \mathbf{r}_{g,\text{local}}$.
    pub(crate) fn accumulate_weight_nuclear_gradient(
        &self,
        structure: &Structure,
        d_e_dw: &[f64],
        grad: &mut ndarray::Array2<f64>,
        mut strain: Option<&mut nalgebra::Matrix3<f64>>,
    ) -> Result<()> {
        let ncentre = structure.natoms;
        if ncentre <= 1 || self.coords.is_empty() {
            return Ok(());
        }
        let atomic_numbers: Vec<usize> = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .collect();
        let positions: Vec<[f64; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let lat_inv = if !matches!(structure.periodic, dispersion::d4::PeriodicBoundary::None) {
            structure
                .lattice
                .as_ref()
                .and_then(|l| l.vectors.try_inverse().map(|inv| (l.vectors, inv)))
        } else {
            None
        };
        let adjustment = treutler_radii_adjustment(&atomic_numbers)?;
        let mut pairs = Vec::with_capacity(ncentre * (ncentre - 1) / 2);
        let mut pair_unit = Vec::with_capacity(ncentre * (ncentre - 1) / 2);
        let mut pair_image = Vec::new();
        let mut point_image = Vec::new();
        if strain.is_some() {
            pair_image.reserve(ncentre * (ncentre - 1) / 2);
            point_image.resize(ncentre, [0.0_f64; 3]);
        }
        for left in 0..ncentre {
            for right in 0..left {
                let [dx, dy, dz] =
                    partition_vector(positions[left], positions[right], lat_inv.as_ref());
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist == 0.0 || !dist.is_finite() {
                    return Err(invalid(
                        "coincident or non-finite atomic center distance in Becke weight gradient",
                    ));
                }
                pairs.push(BeckePair {
                    left,
                    right,
                    centre_distance: dist,
                    radius_adjustment: adjustment[left * ncentre + right],
                });
                pair_unit.push([dx / dist, dy / dist, dz / dist]);
                if strain.is_some() {
                    let delta = [dx, dy, dz];
                    pair_image.push(std::array::from_fn(|d| {
                        delta[d] - (positions[left][d] - positions[right][d])
                    }));
                }
            }
        }

        let mut distances = vec![0.0_f64; ncentre];
        let mut unit_vecs = vec![[0.0_f64; 3]; ncentre];
        let mut products = vec![1.0_f64; ncentre];
        #[inline]
        fn h(x: f64) -> f64 {
            1.5 * x - 0.5 * x * x * x
        }
        #[inline]
        fn dh(x: f64) -> f64 {
            1.5 * (1.0 - x * x)
        }

        for (g, (&pt, &ia)) in self.coords.iter().zip(&self.atom_indices).enumerate() {
            let wg = self.weights[g];
            let dedw = d_e_dw[g];
            if wg == 0.0 || dedw == 0.0 {
                continue;
            }
            for c in 0..ncentre {
                let [dx, dy, dz] = partition_vector(pt, positions[c], lat_inv.as_ref());
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                distances[c] = r;
                unit_vecs[c] = if r > 1e-18 {
                    [dx / r, dy / r, dz / r]
                } else {
                    [0.0; 3]
                };
                if strain.is_some() {
                    // The radial grid offset stays fixed when the host atom moves.
                    let delta = [dx, dy, dz];
                    point_image[c] =
                        std::array::from_fn(|d| delta[d] - (pt[d] - positions[c][d]));
                }
            }
            products.fill(1.0);
            for c in 0..ncentre {
                if c == ia {
                    continue;
                }
                let (left, right) = if ia > c { (ia, c) } else { (c, ia) };
                pairs[left * (left - 1) / 2 + right].apply(&distances, &mut products);
            }
            for pair in &pairs {
                if pair.left != ia && pair.right != ia {
                    pair.apply(&distances, &mut products);
                }
            }
            let z_sum: f64 = products.iter().sum();
            if z_sum == 0.0 || !z_sum.is_finite() || products[ia] == 0.0 {
                continue;
            }
            for (p_idx, pair) in pairs.iter().enumerate() {
                let (left, right) = (pair.left, pair.right);
                if products[left] == 0.0 && products[right] == 0.0 {
                    continue;
                }
                let delta = distances[left] - distances[right];
                if delta.abs() >= pair.centre_distance {
                    continue;
                }
                let mu = delta / pair.centre_distance;
                let nu = mu + pair.radius_adjustment * (1.0 - mu * mu);
                if nu.abs() >= 1.0 {
                    continue;
                }
                let x1 = h(nu);
                let x2 = h(x1);
                let s = h(x2);
                let ds_dnu = dh(nu) * dh(x1) * dh(x2);
                let dnu_dmu = 1.0 - 2.0 * pair.radius_adjustment * mu;
                let ds_dmu = ds_dnu * dnu_dmu;
                let f_l = 0.5 * (1.0 - s);
                let f_r = 0.5 * (1.0 + s);
                let term_l = if f_l > 1e-30 {
                    ((if ia == left { 1.0 } else { 0.0 }) - products[left] / z_sum)
                        * (-0.5 * ds_dmu / f_l)
                } else {
                    0.0
                };
                let term_r = if f_r > 1e-30 {
                    ((if ia == right { 1.0 } else { 0.0 }) - products[right] / z_sum)
                        * (0.5 * ds_dmu / f_r)
                } else {
                    0.0
                };
                let g_mu = dedw * wg * (term_l + term_r) / pair.centre_distance;
                if g_mu == 0.0 {
                    continue;
                }
                if left != ia {
                    let u = unit_vecs[left];
                    for d in 0..3 {
                        grad[[ia, d]] += g_mu * u[d];
                        grad[[left, d]] -= g_mu * u[d];
                    }
                }
                if right != ia {
                    let u = unit_vecs[right];
                    for d in 0..3 {
                        grad[[ia, d]] -= g_mu * u[d];
                        grad[[right, d]] += g_mu * u[d];
                    }
                }
                let u_lr = pair_unit[p_idx];
                let g_r = g_mu * mu;
                for d in 0..3 {
                    grad[[left, d]] -= g_r * u_lr[d];
                    grad[[right, d]] += g_r * u_lr[d];
                }
                if let Some(sigma) = strain.as_deref_mut() {
                    use super::deriv_integrals::add_strain;
                    add_strain(sigma, unit_vecs[left], point_image[left], g_mu);
                    add_strain(sigma, unit_vecs[right], point_image[right], -g_mu);
                    add_strain(sigma, u_lr, pair_image[p_idx], -g_r);
                }
            }
        }
        Ok(())
    }
}
