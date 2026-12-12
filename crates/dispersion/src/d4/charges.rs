//! EEQ charge model implementation.
//!
//! Reference: Fortran implementation in
//! `multicharge/src/multicharge/param/eeq2019.f90` and
//! `multicharge/src/multicharge/model/eeq.f90`.

use mctc::data::covalent_radius_full;
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::{distance, DMatrix, DVector, Matrix3, Vector3};
use std::f64::consts::PI;

pub(crate) mod coulomb3;
pub(crate) mod partial;
#[path = "charges/periodic.rs"]
pub(crate) mod periodic;
mod projected;
mod response;
mod schur;
pub(crate) use coulomb3::{
    build_coulomb_psi3_table, coulomb_grad3_shared_left_shared_zq, coulomb_psi3_pair_index,
};
pub use response::{Eeq2019State, EeqChargeResponse};

pub(crate) const EEQ_CUTOFF: f64 = 25.0;
pub(crate) const EEQ_KCN: f64 = 7.5;
pub(crate) const EEQ_CN_MAX: f64 = 8.0;
pub(crate) const EEQ_REG: f64 = 1.0e-14;
pub(crate) const SQRT_2_OVER_PI: f64 = 0.7978845608028654;

const EEQ_CHI: &[f64] = &[
    0.0, 1.23695041, 1.26590957, 0.54341808, 0.99666991, 1.26691604, 1.40028282, 1.55819364,
    1.56866440, 1.57540015, 1.15056627, 0.55936220, 0.72373742, 1.12910844, 1.12306840, 1.52672442,
    1.40768172, 1.48154584, 1.31062963, 0.40374140, 0.75442607, 0.76482096, 0.98457281, 0.96702598,
    1.05266584, 0.93274875, 1.04025281, 0.92738624, 1.07419210, 1.07900668, 1.04712861, 1.15018618,
    1.15388455, 1.36313743, 1.36485106, 1.39801837, 1.18695346, 0.36273870, 0.58797255, 0.71961946,
    0.96158233, 0.89585296, 0.81360499, 1.00794665, 0.92613682, 1.09152285, 1.14907070, 1.13508911,
    1.08853785, 1.11005982, 1.12452195, 1.21642129, 1.36507125, 1.40340000, 1.16653482, 0.34125098,
    0.58884173, 0.68441115, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999,
    0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999,
    0.87936784, 1.02761808, 0.93297476, 1.10172128, 0.97350071, 1.16695666, 1.23997927, 1.18464453,
    1.14191734, 1.12334192, 1.01485321, 1.12950808, 1.30804834, 1.33689961, 1.27465977, 1.06598299,
    0.68184178, 1.04581665, 1.09888688, 1.07206461, 1.09821942, 1.10900303, 1.01039812, 1.00095966,
    1.11003303, 1.16831853, 1.00887482, 1.05928842, 1.07672363, 1.11308426, 1.14340090, 1.13714110,
];

const EEQ_ETA: &[f64] = &[
    0.0,
    -0.35015861,
    1.04121227,
    0.09281243,
    0.09412380,
    0.26629137,
    0.19408787,
    0.05317918,
    0.03151644,
    0.32275132,
    1.30996037,
    0.24206510,
    0.04147733,
    0.11634126,
    0.13155266,
    0.15350650,
    0.15250997,
    0.17523529,
    0.28774450,
    0.42937314,
    0.01896455,
    0.07179178,
    -0.01121381,
    -0.03093370,
    0.02716319,
    -0.01843812,
    -0.15270393,
    -0.09192645,
    -0.13418723,
    -0.09861139,
    0.18338109,
    0.08299615,
    0.11370033,
    0.19005278,
    0.10980677,
    0.12327841,
    0.25345554,
    0.58615231,
    0.16093861,
    0.04548530,
    -0.02478645,
    0.01909943,
    0.01402541,
    -0.03595279,
    0.01137752,
    -0.03697213,
    0.08009416,
    0.02274892,
    0.12801822,
    -0.02078702,
    0.05284319,
    0.07581190,
    0.09663758,
    0.09547417,
    0.07803344,
    0.64913257,
    0.15348654,
    0.05054344,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    -0.02786741,
    0.01057858,
    -0.03892226,
    -0.04574364,
    -0.03874080,
    -0.03782372,
    -0.07046855,
    0.09546597,
    0.21953269,
    0.02522348,
    0.15263050,
    0.08042611,
    0.01878626,
    0.08715453,
    0.10500484,
    0.10034731,
    0.15801991,
    -0.00071039,
    -0.00170887,
    -0.00133327,
    -0.00104386,
    -0.00094936,
    -0.00111390,
    -0.00125257,
    -0.00095936,
    -0.00102814,
    -0.00104450,
    -0.00112666,
    -0.00101529,
    -0.00059592,
    -0.00012585,
    -0.00140896,
];

const EEQ_KCNCHI: &[f64] = &[
    0.0,
    0.04916110,
    0.10937243,
    -0.12349591,
    -0.02665108,
    -0.02631658,
    0.06005196,
    0.09279548,
    0.11689703,
    0.15704746,
    0.07987901,
    -0.10002962,
    -0.07712863,
    -0.02170561,
    -0.04964052,
    0.14250599,
    0.07126660,
    0.13682750,
    0.14877121,
    -0.10219289,
    -0.08979338,
    -0.08273597,
    -0.01754829,
    -0.02765460,
    -0.02558926,
    -0.08010286,
    -0.04163215,
    -0.09369631,
    -0.03774117,
    -0.05759708,
    0.02431998,
    -0.01056270,
    -0.02692862,
    0.07657769,
    0.06561608,
    0.08006749,
    0.14139200,
    -0.05351029,
    -0.06701705,
    -0.07377246,
    -0.02927768,
    -0.03867291,
    -0.06929825,
    -0.04485293,
    -0.04800824,
    -0.01484022,
    0.07917502,
    0.06619243,
    0.02434095,
    -0.01505548,
    -0.03030768,
    0.01418235,
    0.08953411,
    0.08967527,
    0.07277771,
    -0.02129476,
    -0.06188828,
    -0.06568203,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.03585873,
    -0.03132400,
    -0.05902379,
    -0.02827592,
    -0.07606260,
    -0.02123839,
    0.03814822,
    0.02146834,
    0.01580538,
    -0.00894298,
    -0.05864876,
    -0.01817842,
    0.07721851,
    0.07936083,
    0.05849285,
    0.00013506,
    -0.00020631,
    0.00473118,
    0.01590519,
    0.00369763,
    0.00417543,
    0.00706682,
    0.00488679,
    0.00505103,
    0.00710682,
    0.00463050,
    0.00387799,
    0.00296795,
    0.00400648,
    0.00548481,
    0.01350400,
    0.00675380,
];

const EEQ_RAD: &[f64] = &[
    0.0, 0.55159092, 0.66205886, 0.90529132, 1.51710827, 2.86070364, 1.88862966, 1.32250290,
    1.23166285, 1.77503721, 1.11955204, 1.28263182, 1.22344336, 1.70936266, 1.54075036, 1.38200579,
    2.18849322, 1.36779065, 1.27039703, 1.64466502, 1.58859404, 1.65357953, 1.50021521, 1.30104175,
    1.46301827, 1.32928147, 1.02766713, 1.02291377, 0.94343886, 1.14881311, 1.47080755, 1.76901636,
    1.98724061, 2.41244711, 2.26739524, 2.95378999, 1.20807752, 1.65941046, 1.62733880, 1.61344972,
    1.63220728, 1.60899928, 1.43501286, 1.54559205, 1.32663678, 1.37644152, 1.36051851, 1.23395526,
    1.65734544, 1.53895240, 1.97542736, 1.97636542, 2.05432381, 3.80138135, 1.43893803, 1.75505957,
    1.59815118, 1.76401732, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999,
    1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999,
    1.47055223, 1.81127084, 1.40189963, 1.54015481, 1.33721475, 1.57165422, 1.04815857, 1.78342098,
    2.79106396, 1.78160840, 2.47588882, 2.37670734, 1.76613217, 2.66172302, 2.82773085, 1.04059593,
    0.60550051, 1.22262145, 1.28736399, 1.44431317, 1.29032833, 1.41009404, 1.25501213, 1.15181468,
    1.42010424, 1.43955530, 1.28565237, 1.35017463, 1.33011749, 1.30745135, 1.26526071, 1.34071499,
];

/// Get EEQ electronegativity parameter for an element.
pub fn get_eeq_chi(atomic_number: u8) -> f64 {
    eeq_table_value(EEQ_CHI, atomic_number)
}

/// Get EEQ chemical hardness parameter for an element.
pub fn get_eeq_eta(atomic_number: u8) -> f64 {
    eeq_table_value(EEQ_ETA, atomic_number)
}

/// Get EEQ coordination-number electronegativity scaling for an element.
pub fn get_eeq_kcnchi(atomic_number: u8) -> f64 {
    eeq_table_value(EEQ_KCNCHI, atomic_number)
}

/// Get EEQ Gaussian charge width for an element.
pub fn get_eeq_rad(atomic_number: u8) -> f64 {
    eeq_table_value(EEQ_RAD, atomic_number)
}

fn eeq_table_value(table: &[f64], atomic_number: u8) -> f64 {
    assert!(
        atomic_number != 0,
        "D4 EEQ parameters require a positive atomic number"
    );
    *table.get(atomic_number as usize).unwrap_or_else(|| {
        panic!(
            "D4 EEQ has no parameter for atomic number {atomic_number} (maximum {})",
            table.len() - 1
        )
    })
}

/// EEQ charges for a structure.
#[derive(Debug, Clone)]
pub struct EEQCharges {
    /// Atomic charges.
    pub charges: Vec<f64>,
    /// Total molecular charge.
    pub total_charge: f64,
    /// Sum of absolute charges.
    pub asum: f64,
}

/// Solve the EEQ2019 linear system for atomic charges.
///
/// The `cn` argument is accepted for compatibility with the older Rust API.
/// EEQ2019 defines its own plain ERF coordination numbers, so the supplied D4
/// coordination numbers are intentionally not used.
pub fn solve_eeq_charges(
    structure: &Structure,
    _cn: &[f64],
    total_charge: f64,
) -> Option<EEQCharges> {
    solve_eeq2019_charges(structure, total_charge)
}

/// Solve the multicharge EEQ2019 model for atomic charges.
pub fn solve_eeq2019_charges(structure: &Structure, total_charge: f64) -> Option<EEQCharges> {
    let state = Eeq2019State::new(structure, total_charge)?;
    let charges = state.charges().to_vec();
    let asum = charges.iter().map(|q| q.abs()).sum();
    Some(EEQCharges {
        charges,
        total_charge,
        asum,
    })
}

/// Cached active pair derivatives for EEQ coordination numbers (`i >= j`).
pub(crate) struct EeqCnPairDeriv {
    pub(crate) i: usize,
    pub(crate) j: usize,
    pub(crate) grad: [f64; 3],
    pub(crate) virial: Option<[f64; 6]>,
}

/// Cached active coordination-number pair derivatives from the fused CN build.
pub(crate) struct EeqCnDerivs {
    pub(crate) pairs: Vec<EeqCnPairDeriv>,
    pub(crate) has_virial: bool,
}

#[allow(dead_code)]
fn eeq2019_system(
    structure: &Structure,
    total_charge: f64,
    ewald: Option<&periodic::Ewald>,
) -> Option<(DMatrix<f64>, DVector<f64>, Vec<f64>)> {
    let nat = structure.natoms;
    if nat == 0 || !total_charge.is_finite() {
        return None;
    }
    let cn = eeq_coordination_numbers(structure)?;
    let (a, b, _) = eeq2019_system_from_cn(structure, total_charge, ewald, &cn)?;
    Some((a, b, cn))
}

fn eeq2019_system_from_cn(
    structure: &Structure,
    total_charge: f64,
    ewald: Option<&periodic::Ewald>,
    cn: &[f64],
) -> Option<(DMatrix<f64>, DVector<f64>, Option<partial::Response>)> {
    let nat = structure.natoms;
    if nat == 0 || cn.len() != nat || !total_charge.is_finite() {
        return None;
    }

    let n = nat + 1;
    let mut a = DMatrix::<f64>::zeros(n, n);
    let mut b = DVector::<f64>::zeros(n);

    for i in 0..nat {
        let zi = structure.elements[i].atomic_number();
        let chi_i = get_eeq_chi(zi);
        let eta_i = get_eeq_eta(zi);
        let rad_i = get_eeq_rad(zi);
        let kcnchi_i = get_eeq_kcnchi(zi);

        b[i] = -chi_i + kcnchi_i * cn[i] / (cn[i] + EEQ_REG).sqrt();
        a[(i, i)] = eta_i + SQRT_2_OVER_PI / rad_i;

        if structure.periodic == PeriodicBoundary::None {
            for j in (i + 1)..nat {
                let zj = structure.elements[j].atomic_number();
                let rad_j = get_eeq_rad(zj);

                let r = distance(&structure.positions[i], &structure.positions[j]);
                let value = gaussian_coulomb_kernel(r, rad_i, rad_j);
                a[(i, j)] = value;
                a[(j, i)] = value;
            }
        }
    }

    let partial = match structure.periodic {
        PeriodicBoundary::None => None,
        PeriodicBoundary::Bulk => {
            periodic::fill_coulomb_matrix(structure, &mut a, ewald?)?;
            None
        }
        PeriodicBoundary::Chain | PeriodicBoundary::Slab => {
            if total_charge != 0. {
                return None;
            }
            Some(partial::fill(structure, &mut a)?)
        }
    };

    for i in 0..nat {
        a[(i, nat)] = 1.0;
        a[(nat, i)] = 1.0;
    }
    b[nat] = total_charge;

    Some((a, b, partial))
}

fn gaussian_coulomb_kernel(r: f64, rad_i: f64, rad_j: f64) -> f64 {
    if r < 1.0e-10 {
        0.0
    } else {
        libm::erf(r / (rad_i * rad_i + rad_j * rad_j).sqrt()) / r
    }
}

enum CnBoundary {
    None,
    Bulk {
        cell: Matrix3<f64>,
        inverse: Matrix3<f64>,
    },
    Translations(Vec<[f64; 3]>),
}

#[allow(dead_code)]
fn eeq_coordination_numbers(structure: &Structure) -> Option<Vec<f64>> {
    eeq_coordination_numbers_with_derivs(structure, false).map(|(cn, _)| cn)
}

pub(crate) fn eeq_coordination_numbers_with_derivs(
    structure: &Structure,
    need_virial: bool,
) -> Option<(Vec<f64>, EeqCnDerivs)> {
    let nat = structure.natoms;
    if nat == 0 {
        return Some((
            Vec::new(),
            EeqCnDerivs {
                pairs: Vec::new(),
                has_virial: need_virial,
            },
        ));
    }

    let boundary = match structure.periodic {
        PeriodicBoundary::None => CnBoundary::None,
        PeriodicBoundary::Bulk => {
            let cell = structure.lattice.as_ref()?.vectors;
            let inverse = cell.try_inverse()?;
            CnBoundary::Bulk { cell, inverse }
        }
        PeriodicBoundary::Chain | PeriodicBoundary::Slab => CnBoundary::Translations(
            mctc::lattice::lattice_translations_for_cutoff(structure, EEQ_CUTOFF).ok()?,
        ),
    };

    let rcov_atom: Vec<f64> = structure
        .elements
        .iter()
        .map(|e| (4.0 / 3.0) * covalent_radius_full(e.atomic_number() as usize))
        .collect();
    let positions: &[nalgebra::Point3<f64>] = &structure.positions;
    let inv_sqrt_pi = 1.0 / PI.sqrt();

    let eval_pair = |i: usize, j: usize| -> Option<(f64, Option<EeqCnPairDeriv>)> {
        let rcov = rcov_atom[i] + rcov_atom[j];
        // At r = 2.2 * rcov, arg = 7.5 * 1.2 = 9.0: erfc(9.0) ~ 4e-37 and exp(-81) ~ 7e-36.
        let pair_cutoff = if rcov > 0.0 {
            (2.2 * rcov).min(EEQ_CUTOFF)
        } else {
            EEQ_CUTOFF
        };
        let pair_cutoff2 = pair_cutoff * pair_cutoff;
        let mut pair_cn = 0.0;
        let mut pair_grad = [0.0; 3];
        let mut pair_vir = [0.0; 6];
        let mut active = false;

        let mut accum = |vector: Vector3<f64>, r: f64| {
            if r * r < 1.0e-12 {
                return;
            }
            pair_cn += erf_count(EEQ_KCN, r, rcov);
            let arg = EEQ_KCN * (r - rcov) / rcov;
            let slope = -EEQ_KCN * inv_sqrt_pi / rcov * (-(arg * arg)).exp();
            if slope != 0.0 {
                active = true;
                let factor = slope / r;
                if i != j {
                    pair_grad[0] += factor * vector.x;
                    pair_grad[1] += factor * vector.y;
                    pair_grad[2] += factor * vector.z;
                }
                if need_virial {
                    pair_vir[0] += factor * vector.x * vector.x;
                    pair_vir[1] += factor * vector.x * vector.y;
                    pair_vir[2] += factor * vector.x * vector.z;
                    pair_vir[3] += factor * vector.y * vector.y;
                    pair_vir[4] += factor * vector.y * vector.z;
                    pair_vir[5] += factor * vector.z * vector.z;
                }
            }
        };

        match &boundary {
            CnBoundary::None => {
                if i != j {
                    let vector = positions[i] - positions[j];
                    let r2 = vector.norm_squared();
                    if r2 <= pair_cutoff2 && r2 >= 1.0e-12 {
                        accum(vector, r2.sqrt());
                    }
                }
            }
            CnBoundary::Bulk { cell, inverse } => {
                let displacement = positions[i] - positions[j];
                periodic::visit_cell_images_indexed(
                    cell,
                    inverse,
                    pair_cutoff,
                    displacement,
                    |_, vector, r| accum(vector, r),
                )?;
            }
            CnBoundary::Translations(translations) => {
                let disp = positions[i] - positions[j];
                for translation in translations {
                    let vector = disp - Vector3::from(*translation);
                    let r2 = vector.norm_squared();
                    if r2 <= pair_cutoff2 && r2 >= 1.0e-12 {
                        accum(vector, r2.sqrt());
                    }
                }
            }
        }

        let deriv = (active && (i != j || need_virial)).then_some(EeqCnPairDeriv {
            i,
            j,
            grad: pair_grad,
            virial: need_virial.then_some(pair_vir),
        });
        Some((pair_cn, deriv))
    };

    let mut cn = vec![0.0; nat];
    let mut pairs = Vec::new();
    let n_threads = periodic::ewald_worker_count(nat, 48);

    if n_threads <= 1 {
        for i in 0..nat {
            for j in 0..=i {
                let (pair_cn, deriv) = eval_pair(i, j)?;
                cn[i] += pair_cn;
                if i != j {
                    cn[j] += pair_cn;
                }
                if let Some(d) = deriv {
                    pairs.push(d);
                }
            }
        }
    } else {
        let pairs_ij: Vec<(usize, usize)> = (0..nat)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .collect();
        let chunk_size = pairs_ij.len().div_ceil(n_threads);
        let chunks_res: Vec<Option<(Vec<f64>, Vec<EeqCnPairDeriv>)>> = std::thread::scope(|s| {
            let handles: Vec<_> = pairs_ij
                .chunks(chunk_size)
                .map(|chunk| {
                    let eval_pair = &eval_pair;
                    s.spawn(move || {
                        let mut local_cn = vec![0.0; nat];
                        let mut local_pairs = Vec::new();
                        for &(i, j) in chunk {
                            let (pair_cn, deriv) = eval_pair(i, j)?;
                            local_cn[i] += pair_cn;
                            if i != j {
                                local_cn[j] += pair_cn;
                            }
                            if let Some(d) = deriv {
                                local_pairs.push(d);
                            }
                        }
                        Some((local_cn, local_pairs))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().ok().flatten())
                .collect()
        });
        for chunk_out in chunks_res {
            let (local_cn, local_pairs) = chunk_out?;
            for (dst, src) in cn.iter_mut().zip(local_cn) {
                *dst += src;
            }
            pairs.extend(local_pairs);
        }
    }

    let cap_limit = EEQ_CN_MAX.exp().ln_1p();
    for value in &mut cn {
        // mctc/ncoord/type.f90 uses a smooth coordination-number cap.
        *value = cap_limit - (EEQ_CN_MAX - *value).exp().ln_1p();
    }
    Some((
        cn,
        EeqCnDerivs {
            pairs,
            has_virial: need_virial,
        },
    ))
}

fn erf_count(k: f64, r: f64, rcov: f64) -> f64 {
    0.5 * (1.0 + libm::erf(-k * (r - rcov) / rcov))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    #[test]
    fn lio_eeq2019_charges_are_bounded_and_neutral() {
        let structure = Structure::new(
            vec![
                Element::from_atomic_number(3).unwrap(),
                Element::from_atomic_number(8).unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, -1.50105302628963),
                Point3::new(0.0, 0.0, 1.50105302628963),
            ],
        )
        .unwrap();

        let result = solve_eeq2019_charges(&structure, 0.0).unwrap();
        assert!((result.charges.iter().sum::<f64>()).abs() < 1.0e-12);
        // Official DFT-D4 4.2.0 EEQ2019 capture for this geometry.
        assert!((result.charges[0] - 0.7921066363424322).abs() < 1.0e-12);
        assert!((result.charges[1] + 0.7921066363424327).abs() < 1.0e-12);
        assert!(
            result.charges.iter().all(|q| q.abs() < 2.0),
            "pathological EEQ charges: {:?}",
            result.charges
        );
    }
}
