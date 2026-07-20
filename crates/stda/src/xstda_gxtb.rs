//! Checked-in std2 `-wB97MV` XsTDA response on accepted g-xTB states.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use tb::error::{Error, Result};
use tb::properties::{ExcitationMethod, ExcitationRequest};

use super::tda::{
    atom_pair_charges, pair_contract_cached, response_gamma, AtomPairCharges, PairTransformCache,
};

const SPECTRAL_RANGE_EV: Real = 7.0;
const STD2_EV_PER_HARTREE: Real = 27.211_385_050;
const OCCUPIED_THRESHOLD: Real = 1.990;
const VIRTUAL_THRESHOLD: Real = 0.010;
const SINGLET_K_SCALE: f32 = 2.0;
const PT_GATE_HA: Real = 1.0e-4;
const PT_DENOMINATOR_EPS_HA: Real = 1.0e-10;

/// Exact response and configuration-screening constants selected by
/// `ref/stda/main.f` for `-wB97MV`.
///
/// These are response parameters. They are deliberately separate from the
/// accepted g-xTB ground-state MFX defaults, whose range separation is 0.20.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Std2Wb97MvParameters {
    pub(crate) alpha_sr: f32,
    pub(crate) omega: Real,
    pub(crate) beta_lr: f32,
    pub(crate) rsh_sub: bool,
    pub(crate) k_shift: bool,
    pub(crate) screening_ax: Real,
    pub(crate) screening_alpha: Real,
    pub(crate) screening_beta: Real,
}

pub(crate) const STD2_WB97MV: Std2Wb97MvParameters = Std2Wb97MvParameters {
    alpha_sr: 0.15,
    omega: 0.30,
    beta_lr: 0.85,
    rsh_sub: true,
    k_shift: false,
    screening_ax: 0.51,
    screening_alpha: 4.51,
    screening_beta: 8.0,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct XsTdaConfiguration {
    pub(crate) occ: usize,
    pub(crate) virt: usize,
    pub(crate) diagonal_ha: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct XsTdaSelection {
    pub(crate) occupied: Vec<usize>,
    pub(crate) virtuals: Vec<usize>,
    pub(crate) configurations: Vec<XsTdaConfiguration>,
    pub(crate) primary_count: usize,
    pub(crate) deps_ha: Real,
    pub(crate) occupied_cutoff_ha: Real,
    pub(crate) virtual_cutoff_ha: Real,
}

/// Translate the closed-shell configuration selection in `ref/stda/stda.f`.
///
/// `request.nstates` is deliberately not consulted here. std2 selects the
/// complete response space before its value-range eigensolve; the public root
/// request caps only the reported eigenpairs afterward.
pub(crate) fn select_configurations(
    structure: &Structure,
    ao_atom: &[usize],
    clow: &Array2<Real>,
    energies_ha: &Array1<Real>,
    occupations: &Array1<Real>,
    request: ExcitationRequest,
) -> Result<XsTdaSelection> {
    if request.method != ExcitationMethod::XsTdaGxtb {
        return Err(Error::InvalidInput(format!(
            "XsTDA configuration selection requires XsTdaGxtb, got {:?}",
            request.method
        )));
    }
    if clow.nrows() != ao_atom.len()
        || clow.ncols() != energies_ha.len()
        || energies_ha.len() != occupations.len()
        || ao_atom.iter().any(|&atom| atom >= structure.natoms)
    {
        return Err(Error::InvalidInput(
            "XsTDA configuration-selection dimensions are inconsistent".to_string(),
        ));
    }
    if clow.iter().any(|value| !value.is_finite())
        || energies_ha.iter().any(|value| !value.is_finite())
        || occupations.iter().any(|value| !value.is_finite())
    {
        return Err(Error::InvalidInput(
            "XsTDA configuration-selection boundary contains non-finite values".to_string(),
        ));
    }

    let homo = energies_ha
        .iter()
        .zip(occupations)
        .filter(|(_, occupation)| **occupation > OCCUPIED_THRESHOLD)
        .map(|(&energy, _)| energy)
        .max_by(Real::total_cmp)
        .ok_or_else(|| {
            Error::InvalidInput("XsTDA found no orbital with occupation > 1.990".to_string())
        })?;
    let lumo = energies_ha
        .iter()
        .zip(occupations)
        .filter(|(_, occupation)| **occupation < VIRTUAL_THRESHOLD)
        .map(|(&energy, _)| energy)
        .min_by(Real::total_cmp)
        .ok_or_else(|| {
            Error::InvalidInput("XsTDA found no orbital with occupation < 0.010".to_string())
        })?;
    let range_ha = SPECTRAL_RANGE_EV / STD2_EV_PER_HARTREE;
    let deps_ha = 2.0 * (1.0 + 0.8 * STD2_WB97MV.screening_ax) * range_ha;
    let occupied_cutoff_ha = lumo - deps_ha;
    let virtual_cutoff_ha = homo + deps_ha;

    let mut occupied = orbital_indices(energies_ha, occupations, |occupation, energy| {
        occupation > OCCUPIED_THRESHOLD && energy > occupied_cutoff_ha
    });
    let mut virtuals = orbital_indices(energies_ha, occupations, |occupation, energy| {
        occupation < VIRTUAL_THRESHOLD && energy < virtual_cutoff_ha
    });
    occupied.sort_by(|&left, &right| energies_ha[left].total_cmp(&energies_ha[right]));
    virtuals.sort_by(|&left, &right| energies_ha[left].total_cmp(&energies_ha[right]));
    if occupied.is_empty() || virtuals.is_empty() {
        return Err(Error::UnsupportedProperty(
            "XsTDA active energy window contains no occupied-to-virtual configurations".to_string(),
        ));
    }

    let mut active = Vec::with_capacity(occupied.len() + virtuals.len());
    active.extend(occupied.iter().copied());
    active.extend(virtuals.iter().copied());
    let charges = atom_pair_charges(ao_atom, structure.natoms, clow, &active);
    let gamma_j = response_gamma(
        structure,
        STD2_WB97MV.screening_ax,
        STD2_WB97MV.screening_beta,
    )?;
    let gamma_k = response_gamma(structure, 1.0, STD2_WB97MV.screening_alpha)?;
    let mut j_cache = PairTransformCache::new(&charges, &gamma_j);
    let mut k_cache = PairTransformCache::new(&charges, &gamma_k);

    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    for &occ in &occupied {
        for &virt in &virtuals {
            let diagonal_ha = configuration_diagonal(
                &charges,
                &mut j_cache,
                &mut k_cache,
                energies_ha,
                occ,
                virt,
            );
            let configuration = XsTdaConfiguration {
                occ,
                virt,
                diagonal_ha,
            };
            if diagonal_ha <= range_ha {
                primary.push(configuration);
            } else {
                // std2's default fthr is the largest finite f64, so every
                // higher active-space configuration enters PT selection.
                secondary.push(configuration);
            }
        }
    }
    if primary.is_empty() {
        return Err(Error::UnsupportedProperty(
            "XsTDA found no primary configurations in the 7 eV range".to_string(),
        ));
    }
    primary.sort_by(|left, right| left.diagonal_ha.total_cmp(&right.diagonal_ha));
    let primary_count = primary.len();

    let mut pt2 = vec![0.0; primary_count];
    let mut selected_secondary = Vec::new();
    for candidate in secondary {
        let mut terms = vec![0.0; primary_count];
        let mut perturbation = 0.0;
        for (index, included) in primary.iter().enumerate() {
            let coupling =
                configuration_coupling(&charges, &mut j_cache, &mut k_cache, candidate, *included);
            let lowering = (coupling as Real).powi(2)
                / (candidate.diagonal_ha - included.diagonal_ha + PT_DENOMINATOR_EPS_HA);
            terms[index] = lowering;
            perturbation += lowering;
        }
        if perturbation > PT_GATE_HA {
            selected_secondary.push(candidate);
        } else {
            for (total, lowering) in pt2.iter_mut().zip(terms) {
                *total += lowering;
            }
        }
    }
    for (configuration, lowering) in primary.iter_mut().zip(pt2) {
        configuration.diagonal_ha -= lowering;
    }
    primary.extend(selected_secondary);

    Ok(XsTdaSelection {
        occupied,
        virtuals,
        configurations: primary,
        primary_count,
        deps_ha,
        occupied_cutoff_ha,
        virtual_cutoff_ha,
    })
}

fn orbital_indices(
    energies_ha: &Array1<Real>,
    occupations: &Array1<Real>,
    keep: impl Fn(Real, Real) -> bool,
) -> Vec<usize> {
    energies_ha
        .iter()
        .zip(occupations)
        .enumerate()
        .filter_map(|(index, (&energy, &occupation))| keep(occupation, energy).then_some(index))
        .collect()
}

fn configuration_diagonal(
    charges: &AtomPairCharges,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
    energies_ha: &Array1<Real>,
    occ: usize,
    virt: usize,
) -> Real {
    let j = pair_contract_cached(charges, virt, virt, gamma_j, occ, occ) as f32;
    let k = pair_contract_cached(charges, occ, virt, gamma_k, occ, virt) as f32;
    energies_ha[virt] - energies_ha[occ] - j as Real + (SINGLET_K_SCALE * k) as Real
}

fn configuration_coupling(
    charges: &AtomPairCharges,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
    candidate: XsTdaConfiguration,
    primary: XsTdaConfiguration,
) -> f32 {
    // `ptselect` stores gamma_K*q_candidate in qk, then SDOTs with
    // q_primary. The J term stores gamma_J*q_ij and SDOTs with q_ab.
    let k = pair_contract_cached(
        charges,
        primary.occ,
        primary.virt,
        gamma_k,
        candidate.occ,
        candidate.virt,
    ) as f32;
    let j = pair_contract_cached(
        charges,
        candidate.virt,
        primary.virt,
        gamma_j,
        candidate.occ,
        primary.occ,
    ) as f32;
    SINGLET_K_SCALE * k - j
}

#[cfg(test)]
mod tests {
    use mctc::env::Real;
    use mctc::io::{Element, Structure};
    use ndarray::{Array1, Array2};
    use tb::properties::{ExcitationMethod, ExcitationRequest};

    use super::{select_configurations, STD2_WB97MV};

    const EV_PER_HARTREE: Real = 27.211_385_050;

    fn selection_fixture() -> (
        Structure,
        Vec<usize>,
        Array2<Real>,
        Array1<Real>,
        Array1<Real>,
    ) {
        let structure = Structure::new(
            vec![Element::C, Element::O, Element::H],
            vec![
                [0.0, 0.0, 0.0].into(),
                [2.1, 0.0, 0.0].into(),
                [5.0, 0.0, 0.0].into(),
            ],
        )
        .unwrap();
        let ao_atom = vec![0, 0, 1, 1, 2];
        let raw_columns = [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.75, 0.20, 0.55, 0.30, 0.0],
            [-0.25, 0.80, 0.35, 0.40, 0.0],
            [0.60, -0.40, 0.50, -0.45, 0.0],
            [0.10, 0.70, -0.55, 0.35, 0.0],
            [0.70, 0.10, -0.10, 0.70, 0.0],
            [0.005, 0.0, 0.0, 0.0, 1.0],
            [0.20, 0.20, 0.80, 0.50, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let mut clow = Array2::zeros((ao_atom.len(), raw_columns.len()));
        for (mo, column) in raw_columns.iter().enumerate() {
            let norm = column
                .iter()
                .map(|value| value * value)
                .sum::<Real>()
                .sqrt();
            if norm == 0.0 {
                continue;
            }
            for (ao, value) in column.iter().enumerate() {
                clow[[ao, mo]] = value / norm;
            }
        }
        let energies = Array1::from_vec(vec![
            -1.20, -0.25, -0.15, 0.02, 0.08, 0.20, 0.50, 0.80, -0.14, 0.10,
        ]);
        // The last two values pin the source's strict >1.990 and <0.010 tests.
        let occupations =
            Array1::from_vec(vec![2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.990, 0.010]);
        (structure, ao_atom, clow, energies, occupations)
    }

    fn request(nstates: usize) -> ExcitationRequest {
        ExcitationRequest {
            method: ExcitationMethod::XsTdaGxtb,
            nstates,
            include_transition_vectors: false,
        }
    }

    #[test]
    fn selection_window_and_strict_occupations_match_std2() {
        let (structure, ao_atom, clow, energies, occupations) = selection_fixture();
        let selection = select_configurations(
            &structure,
            &ao_atom,
            &clow,
            &energies,
            &occupations,
            request(1),
        )
        .unwrap();

        let deps = 2.0 * (1.0 + 0.8 * 0.51) * 7.0 / EV_PER_HARTREE;
        assert!((selection.deps_ha - deps).abs() < 1.0e-15);
        assert!((selection.occupied_cutoff_ha - (0.02 - deps)).abs() < 1.0e-15);
        assert!((selection.virtual_cutoff_ha - (-0.15 + deps)).abs() < 1.0e-15);
        assert_eq!(selection.occupied, vec![1, 2]);
        assert_eq!(selection.virtuals, vec![3, 4, 5, 6]);
    }

    #[test]
    fn selection_diagonal_pt_gate_and_request_cap_match_std2() {
        let (structure, ao_atom, clow, energies, occupations) = selection_fixture();
        let one = select_configurations(
            &structure,
            &ao_atom,
            &clow,
            &energies,
            &occupations,
            request(1),
        )
        .unwrap();
        let twenty = select_configurations(
            &structure,
            &ao_atom,
            &clow,
            &energies,
            &occupations,
            request(20),
        )
        .unwrap();

        assert_eq!(one, twenty, "nstates must be an output cap only");
        assert_eq!(one.primary_count, 5);
        assert_eq!(
            one.configurations
                .iter()
                .map(|configuration| (configuration.occ, configuration.virt))
                .collect::<Vec<_>>(),
            vec![(1, 4), (2, 3), (2, 5), (2, 4), (1, 3), (1, 5)]
        );

        // The two weakly coupled (i,6) candidates remain outside the space and
        // lower the sorted primary diagonals; (1,5) crosses thrp=1e-4 and is kept.
        let expected = [
            0.093_711_888_610_070_68,
            0.122_027_890_786_664_53,
            0.141_433_140_925_315_30,
            0.200_445_697_207_958_40,
            0.251_744_326_769_763_66,
            0.620_019_954_442_977_9,
        ];
        for (actual, expected) in one
            .configurations
            .iter()
            .map(|configuration| configuration.diagonal_ha)
            .zip(expected)
        {
            assert!(
                (actual - expected).abs() < 5.0e-10,
                "{actual} != {expected}"
            );
        }
        assert!(!one
            .configurations
            .iter()
            .any(|configuration| configuration.virt == 6));
        assert!(!STD2_WB97MV.k_shift);
    }
}
