//! Checked-in std2 `-wB97MV` XsTDA response on accepted g-xTB states.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use std::time::Instant;
use tb::error::{Error, Result};
use tb::properties::{ExcitationMethod, ExcitationRequest, ExcitationSpectrum};

use super::cartesian::source_cartesian_context;
use super::ground::{StdaGroundState, StdaSpinState};
use super::tda::{
    atom_pair_charges, closed_spectrum_from_solved_tda_f32, pair_contract_cached, response_gamma,
    AtomPairCharges, PairTransformCache,
};
use super::xstda_integrals::density_kernels;
use super::XsTdaGxtbTimings;

const SPECTRAL_RANGE_EV: Real = 7.0;
const STD2_EV_PER_HARTREE: Real = 27.211_385_050;
pub(crate) const OCCUPIED_THRESHOLD: Real = 1.990;
pub(crate) const VIRTUAL_THRESHOLD: Real = 0.010;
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

#[derive(Debug)]
struct MoPairDescriptors {
    pairs: Vec<(usize, usize)>,
    q: Array2<f32>,
}

impl MoPairDescriptors {
    fn new(clow: &Array2<Real>, pairs: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let mut pairs = pairs
            .into_iter()
            .map(|(left, right)| ordered_pair(left, right))
            .collect::<Vec<_>>();
        pairs.sort_unstable();
        pairs.dedup();
        let q = Array2::from_shape_fn((pairs.len(), clow.nrows()), |(pair, ao)| {
            let (left, right) = pairs[pair];
            // `ref/stda/xstd.f90::Xstda_mat_RSH2` lines 1551-1555,
            // 1579-1583, and 1609-1613: REAL*8 CLOW product assigned
            // immediately to a REAL*4 descriptor.
            (clow[[ao, left]] * clow[[ao, right]]) as f32
        });
        Self { pairs, q }
    }

    fn row(&self, left: usize, right: usize) -> ndarray::ArrayView1<'_, f32> {
        let pair = ordered_pair(left, right);
        let index = self
            .pairs
            .binary_search(&pair)
            .expect("requested MO-pair descriptor was precomputed");
        self.q.row(index)
    }
}

fn ordered_pair(left: usize, right: usize) -> (usize, usize) {
    if left >= right {
        (left, right)
    } else {
        (right, left)
    }
}

fn transform_descriptors(kernel: &Array2<f32>, descriptors: &Array2<f32>) -> Array2<f32> {
    let nao = kernel.nrows();
    let mut transformed = Array2::zeros((descriptors.nrows(), nao));
    for pair in 0..descriptors.nrows() {
        for column in 0..nao {
            let mut value = 0.0_f32;
            for row in 0..nao {
                // Source boundary: SGEMV('T', ..., AABB_integral, ..., Q,
                // ..., P, ...), evaluated in REAL*4.
                value += kernel[[row, column]] * descriptors[[pair, row]];
            }
            transformed[[pair, column]] = value;
        }
    }
    transformed
}

fn dot_f32(left: ndarray::ArrayView1<'_, f32>, right: ndarray::ArrayView1<'_, f32>) -> f32 {
    let mut value = 0.0_f32;
    for index in 0..left.len() {
        // Source boundary: BLAS SDOT, with both input arrays stored as REAL*4.
        value += left[index] * right[index];
    }
    value
}

/// Translate `ref/stda/xstd.f90::Xstda_mat_RSH2` (lines 1531-1673).
///
/// The independently captured, non-vacuous source boundary is pinned in
/// `tests/fixtures/gxtb/xstda_std2_boundary.json`. This is deliberately the
/// RSH2 expression: the exchange kernel is `.15 * U_full + .85 * U_LR`.
/// Neither an SR rewrite, K-shift, damping term, nor response correction is
/// present in the checked-in source route.
pub(crate) fn assemble_rsh2_matrix(
    clow: &Array2<Real>,
    energies_ha: &Array1<Real>,
    configurations: &[XsTdaConfiguration],
    u_full: &Array2<f32>,
    u_lr: &Array2<f32>,
) -> Result<Array2<f32>> {
    let nao = clow.nrows();
    if configurations.is_empty() {
        return Err(Error::InvalidInput(
            "XsTDA RSH2 matrix requires at least one configuration".to_string(),
        ));
    }
    if clow.ncols() != energies_ha.len()
        || u_full.dim() != (nao, nao)
        || u_lr.dim() != (nao, nao)
        || configurations.iter().any(|configuration| {
            configuration.occ >= clow.ncols() || configuration.virt >= clow.ncols()
        })
    {
        return Err(Error::InvalidInput(
            "XsTDA RSH2 matrix dimensions or MO indices are inconsistent".to_string(),
        ));
    }
    if clow.iter().any(|value| !value.is_finite())
        || energies_ha.iter().any(|value| !value.is_finite())
        || u_full.iter().any(|value| !value.is_finite())
        || u_lr.iter().any(|value| !value.is_finite())
    {
        return Err(Error::InvalidInput(
            "XsTDA RSH2 matrix boundary contains non-finite values".to_string(),
        ));
    }

    // Each source descriptor required by the selected response space is built
    // once. This is the sparse equivalent of std2's rectangular Q_ia and
    // packed Q_ij/Q_ab arrays, without changing any contraction arithmetic.
    let transitions = MoPairDescriptors::new(
        clow,
        configurations
            .iter()
            .map(|configuration| (configuration.occ, configuration.virt)),
    );
    let occupied_pairs = MoPairDescriptors::new(
        clow,
        configurations.iter().enumerate().flat_map(|(row, left)| {
            configurations[..=row]
                .iter()
                .map(move |right| (left.occ, right.occ))
        }),
    );
    let virtual_pairs = MoPairDescriptors::new(
        clow,
        configurations.iter().enumerate().flat_map(|(row, left)| {
            configurations[..=row]
                .iter()
                .map(move |right| (left.virt, right.virt))
        }),
    );
    let p_ia = transform_descriptors(u_full, &transitions.q);
    let p_ij_full = transform_descriptors(u_full, &occupied_pairs.q);
    let p_ij_lr = transform_descriptors(u_lr, &occupied_pairs.q);

    let mut matrix = Array2::zeros((configurations.len(), configurations.len()));
    for (row, left) in configurations.iter().enumerate() {
        let transition_index = transitions
            .pairs
            .binary_search(&ordered_pair(left.occ, left.virt))
            .expect("transition descriptor was precomputed");
        for (column, right) in configurations[..=row].iter().enumerate() {
            let direct = dot_f32(
                p_ia.row(transition_index),
                transitions.row(right.occ, right.virt),
            );
            let occupied_index = occupied_pairs
                .pairs
                .binary_search(&ordered_pair(left.occ, right.occ))
                .expect("occupied-pair descriptor was precomputed");
            let q_ab = virtual_pairs.row(left.virt, right.virt);
            let exchange = STD2_WB97MV.alpha_sr * dot_f32(p_ij_full.row(occupied_index), q_ab)
                + STD2_WB97MV.beta_lr * dot_f32(p_ij_lr.row(occupied_index), q_ab);
            let value = if row == column {
                let gap = (energies_ha[left.virt] - energies_ha[left.occ]) as f32;
                gap + SINGLET_K_SCALE * direct - exchange
            } else {
                SINGLET_K_SCALE * direct - exchange
            };
            matrix[[row, column]] = value;
            matrix[[column, row]] = value;
        }
    }
    Ok(matrix)
}

/// Run the checked-in std2 `-wB97MV` XsTDA response on an accepted g-xTB state.
///
/// The accepted ground-state orbitals, occupations, and spherical electric
/// dipoles remain owned by `ground`. This function creates one source
/// Cartesian/Lowdin context, translates the std2 selection and RSH2 matrix,
/// performs the source-precision value-range solve, and only then delegates
/// state/dipole reporting. No legacy or native g-xTB TDA fallback is present.
pub(crate) fn compute_spectrum_profiled(
    structure: &Structure,
    ground: &StdaGroundState,
    request: ExcitationRequest,
) -> Result<(ExcitationSpectrum, XsTdaGxtbTimings)> {
    if request.method != ExcitationMethod::XsTdaGxtb || ground.method != request.method {
        return Err(Error::InvalidInput(format!(
            "XsTDA/g-xTB method ownership mismatch: request={:?}, ground={:?}",
            request.method, ground.method,
        )));
    }
    let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
        return Err(Error::UnsupportedProperty(
            "XsTDA/g-xTB currently requires a restricted closed-shell state".to_string(),
        ));
    };

    let mut timings = XsTdaGxtbTimings::default();

    let started = Instant::now();
    let cartesian = source_cartesian_context(&ground.basis, structure)?;
    let clow = cartesian.lowdin_coefficients(&ground.basis, &orbitals.coeff)?;
    timings.cartesian_lowdin = started.elapsed();

    let started = Instant::now();
    let selection = select_configurations(
        structure,
        &cartesian.basis().ao_atom,
        &clow,
        &orbitals.energies_ha,
        &orbitals.occ,
        request,
    )?;
    timings.selection = started.elapsed();

    let started = Instant::now();
    let (u_full, u_lr) = density_kernels(
        &ground.basis,
        cartesian.basis(),
        structure,
        STD2_WB97MV.omega,
    )?;
    timings.density_integrals = started.elapsed();

    let started = Instant::now();
    let matrix = assemble_rsh2_matrix(
        &clow,
        &orbitals.energies_ha,
        &selection.configurations,
        &u_full,
        &u_lr,
    )?;
    timings.matrix_assembly = started.elapsed();

    let started = Instant::now();
    let upper_ha = (SPECTRAL_RANGE_EV / STD2_EV_PER_HARTREE) as f32;
    let (values, vectors) = algebra::lapack::symmetric_eigenpairs_upper_f32_in_value_range(
        &matrix, 0.0, upper_ha, 1.0e-6,
    )
    .map_err(|err| Error::Linalg(format!("XsTDA/g-xTB diagonalization failed: {err}")))?;
    let transition_pairs = selection
        .configurations
        .iter()
        .map(|configuration| {
            (
                configuration.occ,
                configuration.virt,
                configuration.diagonal_ha,
            )
        })
        .collect::<Vec<_>>();
    let spectrum = closed_spectrum_from_solved_tda_f32(
        ground,
        request,
        &transition_pairs,
        &values,
        &vectors,
        "XsTDA/g-xTB",
    )?;
    timings.solve_report = started.elapsed();
    Ok((spectrum, timings))
}

#[cfg(test)]
mod tests {
    use mctc::env::Real;
    use mctc::io::{Element, Structure};
    use ndarray::{Array1, Array2};
    use serde_json::Value;
    use tb::properties::{ExcitationMethod, ExcitationRequest};

    use super::{assemble_rsh2_matrix, select_configurations, XsTdaConfiguration, STD2_WB97MV};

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

    fn f32_from_hex(value: &Value) -> f32 {
        let bits = u32::from_str_radix(value.as_str().unwrap(), 16).unwrap();
        f32::from_bits(bits)
    }

    fn f32_matrix_from_hex(fixture: &Value, key: &str) -> Array2<f32> {
        let rows = fixture[key].as_array().unwrap();
        let nrows = rows.len();
        let ncols = rows[0].as_array().unwrap().len();
        Array2::from_shape_fn((nrows, ncols), |(row, column)| {
            f32_from_hex(&rows[row][column])
        })
    }

    fn std2_matrix_fixture() -> (
        Array2<Real>,
        Array1<Real>,
        Vec<XsTdaConfiguration>,
        Array2<f32>,
        Array2<f32>,
        Array2<f32>,
    ) {
        let fixture: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/gxtb/xstda_std2_boundary.json"
        ))
        .unwrap();
        let columns = fixture["clow_columns"].as_array().unwrap();
        let nao = columns[0].as_array().unwrap().len();
        let nmo = columns.len();
        let clow = Array2::from_shape_fn((nao, nmo), |(ao, mo)| columns[mo][ao].as_f64().unwrap());
        let energies = Array1::from_iter(
            fixture["energies_ha"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap()),
        );
        let configurations = fixture["configurations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|configuration| XsTdaConfiguration {
                occ: configuration["occ"].as_u64().unwrap() as usize,
                virt: configuration["virt"].as_u64().unwrap() as usize,
                diagonal_ha: configuration["selection_diagonal_ha"].as_f64().unwrap(),
            })
            .collect();
        (
            clow,
            energies,
            configurations,
            f32_matrix_from_hex(&fixture, "u_full_f32_bits"),
            f32_matrix_from_hex(&fixture, "u_lr_f32_bits"),
            f32_matrix_from_hex(&fixture, "hci_f32_bits"),
        )
    }

    fn literal_rsh2_matrix(
        clow: &Array2<Real>,
        energies: &Array1<Real>,
        configurations: &[XsTdaConfiguration],
        u_full: &Array2<f32>,
        u_lr: &Array2<f32>,
        use_incorrect_sr_rewrite: bool,
    ) -> Array2<f32> {
        fn descriptor(clow: &Array2<Real>, left: usize, right: usize) -> Vec<f32> {
            (0..clow.nrows())
                .map(|ao| (clow[[ao, left]] * clow[[ao, right]]) as f32)
                .collect()
        }

        fn transform_dot(kernel: &Array2<f32>, left: &[f32], right: &[f32]) -> f32 {
            let mut transformed = vec![0.0_f32; left.len()];
            for column in 0..left.len() {
                let mut value = 0.0_f32;
                for row in 0..left.len() {
                    value += kernel[[row, column]] * left[row];
                }
                transformed[column] = value;
            }
            let mut value = 0.0_f32;
            for index in 0..left.len() {
                value += transformed[index] * right[index];
            }
            value
        }

        let mut matrix = Array2::zeros((configurations.len(), configurations.len()));
        for (row, left) in configurations.iter().enumerate() {
            for (column, right) in configurations[..=row].iter().enumerate() {
                let q_ia_left = descriptor(clow, left.occ, left.virt);
                let q_ia_right = descriptor(clow, right.occ, right.virt);
                let q_ij = descriptor(clow, left.occ, right.occ);
                let q_ab = descriptor(clow, left.virt, right.virt);
                let direct = transform_dot(u_full, &q_ia_left, &q_ia_right);
                let exchange = if use_incorrect_sr_rewrite {
                    let u_sr = u_full - u_lr;
                    0.15_f32 * transform_dot(&u_sr, &q_ij, &q_ab)
                        + 0.85_f32 * transform_dot(u_lr, &q_ij, &q_ab)
                } else {
                    0.15_f32 * transform_dot(u_full, &q_ij, &q_ab)
                        + 0.85_f32 * transform_dot(u_lr, &q_ij, &q_ab)
                };
                let gap = if row == column {
                    (energies[left.virt] - energies[left.occ]) as f32
                } else {
                    0.0
                };
                let value = gap + 2.0_f32 * direct - exchange;
                matrix[[row, column]] = value;
                matrix[[column, row]] = value;
            }
        }
        matrix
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

    #[test]
    fn matrix_factorization_matches_literal_rsh2_equation() {
        let clow = Array2::from_shape_vec(
            (3, 4),
            vec![
                0.61, -0.23, 0.44, 0.71, 0.37, 0.82, -0.56, 0.19, -0.70, 0.31, 0.68, -0.49,
            ],
        )
        .unwrap();
        let energies = Array1::from_vec(vec![-0.81, -0.33, 0.17, 0.46]);
        let configurations = vec![
            XsTdaConfiguration {
                occ: 0,
                virt: 2,
                diagonal_ha: -9.0,
            },
            XsTdaConfiguration {
                occ: 1,
                virt: 3,
                diagonal_ha: -8.0,
            },
        ];
        let u_full = Array2::from_shape_vec(
            (3, 3),
            vec![1.20, 0.27, 0.18, 0.27, 0.93, 0.22, 0.18, 0.22, 1.08],
        )
        .unwrap();
        let u_lr = Array2::from_shape_vec(
            (3, 3),
            vec![0.31, 0.16, 0.12, 0.16, 0.28, 0.14, 0.12, 0.14, 0.34],
        )
        .unwrap();

        let actual =
            assemble_rsh2_matrix(&clow, &energies, &configurations, &u_full, &u_lr).unwrap();
        let expected =
            literal_rsh2_matrix(&clow, &energies, &configurations, &u_full, &u_lr, false);
        assert_eq!(actual, expected);

        let incorrect =
            literal_rsh2_matrix(&clow, &energies, &configurations, &u_full, &u_lr, true);
        assert!(actual
            .iter()
            .zip(incorrect.iter())
            .any(|(&left, &right)| (left - right).abs() > 1.0e-5));
    }

    #[test]
    fn matrix_matches_frozen_std2_rsh2_boundary() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/gxtb/xstda_std2_boundary.json"
        ))
        .unwrap();
        let tolerance = fixture["parameters"]["matrix_cross_blas_abs_tolerance_ha"]
            .as_f64()
            .unwrap() as f32;
        let (clow, energies, configurations, u_full, u_lr, expected) = std2_matrix_fixture();
        let actual =
            assemble_rsh2_matrix(&clow, &energies, &configurations, &u_full, &u_lr).unwrap();
        for ((row, column), &expected) in expected.indexed_iter() {
            let error = (actual[[row, column]] - expected).abs();
            assert!(
                error <= tolerance,
                "RSH2 matrix ({row},{column}) differs by {error:e}: {} != {expected}",
                actual[[row, column]],
            );
        }
    }

    #[test]
    fn matrix_is_reciprocal_and_covariant_to_mo_column_signs() {
        let (mut clow, energies, configurations, u_full, u_lr, _) = std2_matrix_fixture();
        let reference =
            assemble_rsh2_matrix(&clow, &energies, &configurations, &u_full, &u_lr).unwrap();
        let mo_signs = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0];
        for mo in 0..clow.ncols() {
            for ao in 0..clow.nrows() {
                clow[[ao, mo]] *= mo_signs[mo];
            }
        }
        let signed =
            assemble_rsh2_matrix(&clow, &energies, &configurations, &u_full, &u_lr).unwrap();

        for row in 0..configurations.len() {
            let left = configurations[row];
            let left_sign = (mo_signs[left.occ] * mo_signs[left.virt]) as f32;
            for column in 0..configurations.len() {
                let right = configurations[column];
                let right_sign = (mo_signs[right.occ] * mo_signs[right.virt]) as f32;
                assert_eq!(reference[[row, column]], reference[[column, row]]);
                assert_eq!(
                    signed[[row, column]],
                    left_sign * right_sign * reference[[row, column]]
                );
            }
        }
    }

    #[test]
    fn solve_matches_frozen_std2_ssyevr_value_range() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/gxtb/xstda_std2_boundary.json"
        ))
        .unwrap();
        let matrix = f32_matrix_from_hex(&fixture, "hci_f32_bits");
        let expected_values = fixture["eigenvalues_f32_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(f32_from_hex)
            .collect::<Vec<_>>();
        let expected_columns = fixture["eigenvector_columns_f32_bits"].as_array().unwrap();
        let expected_vectors =
            Array2::from_shape_fn((matrix.nrows(), expected_columns.len()), |(row, column)| {
                f32_from_hex(&expected_columns[column][row])
            });
        let upper_ha = 30.0_f32 / EV_PER_HARTREE as f32;

        let (values, vectors) = algebra::lapack::symmetric_eigenpairs_upper_f32_in_value_range(
            &matrix, 0.0, upper_ha, 1.0e-6,
        )
        .unwrap();

        assert_eq!(values.len(), expected_values.len());
        for (index, (&actual, &expected)) in values.iter().zip(&expected_values).enumerate() {
            assert!(
                (actual - expected).abs() < 2.0e-6,
                "SSYEVR root {index}: {actual} != {expected}"
            );
            let overlap = vectors.column(index).dot(&expected_vectors.column(index));
            assert!(
                overlap.abs() > 1.0 - 2.0e-5,
                "SSYEVR vector {index} overlap {overlap}"
            );
        }
    }
}
