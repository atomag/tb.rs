//! Source-derived finite-molecule g-xTB TDA response kernel.
//!
//! Production wiring is gated on complete response-owner coverage. This module
//! starts with the shell-resolved symmetrized Mulliken MO-pair descriptor used
//! by the paper MFX response (g-xTB SI Eq. 153).

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array3};

use tb::calculator::SinglePointResult;
use tb::error::{Error, Result};
use tb::xtb::calculator::XtbCalculator;
use tb::xtb::singlepoint::{
    xtb_gxtb_fixed_density_full_ledger_from_density,
    xtb_gxtb_fixed_density_released_exchange_fock_from_density, AccuracySettings,
};

#[derive(Debug, Clone)]
pub(crate) struct GxtbFullFockResponse {
    pub(crate) before_dense_exchange: Array2<Real>,
    pub(crate) released_exchange: Array2<Real>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbTdaTransition {
    pub(crate) occupied: usize,
    pub(crate) virtual_orbital: usize,
    pub(crate) gap_ha: Real,
}

#[derive(Debug, Clone)]
pub(crate) struct NumericalGxtbTdaMatrix {
    pub(crate) transitions: Vec<GxtbTdaTransition>,
    pub(crate) direct: Array2<Real>,
    pub(crate) released_exchange: Array2<Real>,
    pub(crate) released_exchange_apb: Array2<Real>,
    pub(crate) matrix: Array2<Real>,
}

/// Central directional derivative of the complete released fixed-density Fock.
///
/// This is a correctness oracle, not the final production TDA implementation.
/// It rebuilds all density-derived charge/multipole fields and invokes the
/// normal g-xTB Fock owners without an SCF iteration or TRAH. The returned split
/// isolates the active released KFOCK owner from all preceding response terms.
pub(crate) fn finite_difference_full_fock_response(
    structure: &Structure,
    calculator: &XtbCalculator,
    base_density: &Array2<Real>,
    direction: &Array2<Real>,
    epsilon: Real,
) -> Result<GxtbFullFockResponse> {
    let nao = calculator.basis.nao();
    if base_density.dim() != (nao, nao) || direction.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB Fock response needs ({nao},{nao}) base/direction matrices, got {:?} and {:?}",
            base_density.dim(),
            direction.dim(),
        )));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB Fock response step must be finite and positive, got {epsilon}"
        )));
    }
    if base_density
        .iter()
        .chain(direction.iter())
        .any(|value| !value.is_finite())
    {
        return Err(Error::InvalidInput(
            "g-xTB Fock response density inputs must be finite".to_string(),
        ));
    }

    let plus_density = base_density + &(epsilon * direction);
    let minus_density = base_density - &(epsilon * direction);
    let plus = xtb_gxtb_fixed_density_full_ledger_from_density(
        structure,
        calculator,
        plus_density.view(),
        AccuracySettings::default(),
    )?;
    let minus = xtb_gxtb_fixed_density_full_ledger_from_density(
        structure,
        calculator,
        minus_density.view(),
        AccuracySettings::default(),
    )?;
    let plus_exchange = xtb_gxtb_fixed_density_released_exchange_fock_from_density(
        structure,
        calculator,
        plus_density.view(),
    )?;
    let minus_exchange = xtb_gxtb_fixed_density_released_exchange_fock_from_density(
        structure,
        calculator,
        minus_density.view(),
    )?;
    let plus_before = plus.fock_before_dense_exchange.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB response oracle returned no pre-exchange Fock".to_string())
    })?;
    let minus_before = minus.fock_before_dense_exchange.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB response oracle returned no pre-exchange Fock".to_string())
    })?;
    let scale = 0.5 / epsilon;
    let before_dense_exchange = scale * (plus_before - minus_before);
    // The final full-ledger matrices mirror their upper triangles because
    // physical SCF densities produce symmetric Focks. Use the isolated KFOCK
    // boundary above for oriented response probes; its lower triangle has not
    // been overwritten by that finalizer.
    let released_exchange = scale * (plus_exchange - minus_exchange);
    Ok(GxtbFullFockResponse {
        before_dense_exchange,
        released_exchange,
    })
}

/// Assemble a correctness-oracle TDA matrix by differentiating the complete
/// released fixed-density g-xTB Fock.
///
/// For restricted total density `P`, the pre-exchange response to the symmetric
/// direction `C_j C_b^T + C_b C_j^T` is the closed-shell singlet direct TDA
/// element. Released KFOCK applies the checked-in restricted same-spin scale
/// `1/2` (`gxtb_get_kfock_spin_scale(1)`), so twice its response to the oriented
/// direction `C_j C_b^T` is the exchange `A_(ia,jb)` element. This keeps the
/// TDA `A` permutation distinct from the transpose contribution in `B`.
pub(crate) fn numerical_gxtb_tda_matrix(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
) -> Result<NumericalGxtbTdaMatrix> {
    if !ground_state.converged || ground_state.wfn.nspin != 1 {
        return Err(Error::UnsupportedProperty(
            "numerical g-xTB TDA oracle requires a converged restricted state".to_string(),
        ));
    }
    let coefficients = ground_state.wfn.coeff.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA oracle is missing MO coefficients".to_string())
    })?;
    let energies = ground_state.wfn.emo.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA oracle is missing MO energies".to_string())
    })?;
    let occupation = ground_state.wfn.logical_occupation(0).ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA oracle is missing occupations".to_string())
    })?;
    let base_density = ground_state.wfn.density.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA oracle is missing the accepted density".to_string())
    })?;
    let nao = calculator.basis.nao();
    if coefficients.dim() != (nao, nao)
        || energies.len() != nao
        || occupation.len() != nao
        || base_density.dim() != (nao, nao)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB TDA oracle orbital boundary dimensions disagree with nao={nao}"
        )));
    }

    let occupied = occupation
        .iter()
        .enumerate()
        .filter_map(|(index, value)| ((*value - 2.0).abs() <= 1.0e-10).then_some(index))
        .collect::<Vec<_>>();
    let virtuals = occupation
        .iter()
        .enumerate()
        .filter_map(|(index, value)| (value.abs() <= 1.0e-10).then_some(index))
        .collect::<Vec<_>>();
    let mut transitions = Vec::with_capacity(occupied.len() * virtuals.len());
    for &i in &occupied {
        for &a in &virtuals {
            let gap_ha = energies[a] - energies[i];
            if gap_ha > 0.0 && gap_ha.is_finite() {
                transitions.push(GxtbTdaTransition {
                    occupied: i,
                    virtual_orbital: a,
                    gap_ha,
                });
            }
        }
    }
    if transitions.is_empty() {
        return Err(Error::UnsupportedProperty(
            "g-xTB TDA oracle found no positive occupied-virtual gaps".to_string(),
        ));
    }

    let ntransitions = transitions.len();
    let mut direct = Array2::zeros((ntransitions, ntransitions));
    let mut released_exchange = Array2::zeros((ntransitions, ntransitions));
    let mut released_exchange_apb = Array2::zeros((ntransitions, ntransitions));
    const RESPONSE_STEP: Real = 2.0e-5;
    for (column, right) in transitions.iter().enumerate() {
        let oriented = Array2::from_shape_fn((nao, nao), |(mu, nu)| {
            coefficients[[mu, right.occupied]] * coefficients[[nu, right.virtual_orbital]]
        });
        let symmetric = &oriented + &oriented.t();
        let direct_response = finite_difference_full_fock_response(
            structure,
            calculator,
            base_density,
            &symmetric,
            RESPONSE_STEP,
        )?;
        let exchange_response = finite_difference_full_fock_response(
            structure,
            calculator,
            base_density,
            &oriented,
            RESPONSE_STEP,
        )?;
        for (row, left) in transitions.iter().enumerate() {
            direct[[row, column]] = mo_matrix_element(
                coefficients,
                &direct_response.before_dense_exchange,
                left.occupied,
                left.virtual_orbital,
            );
            released_exchange[[row, column]] = 2.0
                * mo_matrix_element(
                    coefficients,
                    &exchange_response.released_exchange,
                    left.occupied,
                    left.virtual_orbital,
                );
            released_exchange_apb[[row, column]] = 2.0
                * mo_matrix_element(
                    coefficients,
                    &direct_response.released_exchange,
                    left.occupied,
                    left.virtual_orbital,
                );
        }
    }
    let mut matrix = &direct + &released_exchange;
    for (index, transition) in transitions.iter().enumerate() {
        matrix[[index, index]] += transition.gap_ha;
    }
    Ok(NumericalGxtbTdaMatrix {
        transitions,
        direct,
        released_exchange,
        released_exchange_apb,
        matrix,
    })
}

fn mo_matrix_element(
    coefficients: &Array2<Real>,
    matrix: &Array2<Real>,
    left: usize,
    right: usize,
) -> Real {
    coefficients
        .column(left)
        .dot(&matrix.dot(&coefficients.column(right)))
}

/// Build symmetrized shell Mulliken descriptors for two MO subspaces.
///
/// For left orbitals `p` and right orbitals `q`, this returns
///
/// `q[p,q,s] = sum(mu in s) { C(mu,p) (S Cq)(mu) + C(mu,q) (S Cp)(mu) }`.
///
/// Source: rendered `papers/gxtb-supporting-information.pdf`, PDF page 77,
/// Eq. 153. Projecting its four symmetric AO Fock terms onto MO pairs groups
/// the two left/right overlap populations into this shell descriptor. The
/// independent dense Eq. 153 projection test below pins that reduction before
/// it is used by the response operator.
pub(crate) fn shell_pair_descriptors(
    left: &Array2<Real>,
    right: &Array2<Real>,
    overlap: &Array2<Real>,
    ao_to_shell: &[usize],
    nsh: usize,
) -> Result<Array3<Real>> {
    let nao = left.nrows();
    if nao == 0 || left.ncols() == 0 || right.ncols() == 0 || nsh == 0 {
        return Err(Error::InvalidInput(
            "g-xTB response descriptors require non-empty AO, MO, and shell spaces".to_string(),
        ));
    }
    if right.nrows() != nao || overlap.dim() != (nao, nao) || ao_to_shell.len() != nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB response descriptor dimensions disagree: left={:?}, right={:?}, overlap={:?}, ao-shell map={}, expected AO dimension {nao}",
            left.dim(),
            right.dim(),
            overlap.dim(),
            ao_to_shell.len(),
        )));
    }
    if let Some((ao, &shell)) = ao_to_shell
        .iter()
        .enumerate()
        .find(|(_, shell)| **shell >= nsh)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB response AO {ao} maps to shell {shell}, outside 0..{nsh}"
        )));
    }
    if left
        .iter()
        .chain(right.iter())
        .chain(overlap.iter())
        .any(|x| !x.is_finite())
    {
        return Err(Error::InvalidInput(
            "g-xTB response descriptor inputs must be finite".to_string(),
        ));
    }

    let overlap_left = overlap.dot(left);
    let overlap_right = overlap.dot(right);
    let mut values = Array3::zeros((left.ncols(), right.ncols(), nsh));
    for mu in 0..nao {
        let shell = ao_to_shell[mu];
        for p in 0..left.ncols() {
            let left_mu_p = left[[mu, p]];
            let overlap_left_mu_p = overlap_left[[mu, p]];
            for q in 0..right.ncols() {
                values[[p, q, shell]] +=
                    left_mu_p * overlap_right[[mu, q]] + right[[mu, q]] * overlap_left_mu_p;
            }
        }
    }
    Ok(values)
}

/// Contract the paper MFX exchange response in a closed-shell particle-hole basis.
///
/// The returned transition ordering is `row = i * nvirt + a`. Its raw
/// single-spin matrix element is
/// `-1/8 q(i,j)^T gamma_MFX q(a,b)`.
///
/// Source: rendered `papers/gxtb-supporting-information.pdf`, PDF page 77,
/// Eq. 153. The four-term dense AO projection is an independent test oracle;
/// this implementation performs only the algebraically equivalent shell-space
/// contraction.
pub(crate) fn mfx_exchange_block(
    occupied_pairs: &Array3<Real>,
    virtual_pairs: &Array3<Real>,
    shell_gamma: &Array2<Real>,
) -> Result<Array2<Real>> {
    let (nocc_left, nocc_right, nsh) = occupied_pairs.dim();
    let (nvirt_left, nvirt_right, virtual_nsh) = virtual_pairs.dim();
    if nocc_left == 0
        || nocc_left != nocc_right
        || nvirt_left == 0
        || nvirt_left != nvirt_right
        || virtual_nsh != nsh
        || shell_gamma.dim() != (nsh, nsh)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX response dimensions disagree: occupied={:?}, virtual={:?}, gamma={:?}",
            occupied_pairs.dim(),
            virtual_pairs.dim(),
            shell_gamma.dim(),
        )));
    }
    if occupied_pairs
        .iter()
        .chain(virtual_pairs.iter())
        .chain(shell_gamma.iter())
        .any(|value| !value.is_finite())
    {
        return Err(Error::InvalidInput(
            "g-xTB MFX response inputs must be finite".to_string(),
        ));
    }

    let occupied_flat = Array2::from_shape_fn((nocc_left * nocc_left, nsh), |(pair, shell)| {
        let i = pair / nocc_left;
        let j = pair % nocc_left;
        occupied_pairs[[i, j, shell]]
    });
    let virtual_flat = Array2::from_shape_fn((nvirt_left * nvirt_left, nsh), |(pair, shell)| {
        let a = pair / nvirt_left;
        let b = pair % nvirt_left;
        virtual_pairs[[a, b, shell]]
    });
    let pair_contractions = occupied_flat.dot(shell_gamma).dot(&virtual_flat.t());
    let ntransitions = nocc_left * nvirt_left;
    let mut block = Array2::zeros((ntransitions, ntransitions));
    for i in 0..nocc_left {
        for a in 0..nvirt_left {
            let row = i * nvirt_left + a;
            for j in 0..nocc_left {
                for b in 0..nvirt_left {
                    let column = j * nvirt_left + b;
                    block[[row, column]] =
                        -0.125 * pair_contractions[[i * nocc_left + j, a * nvirt_left + b]];
                }
            }
        }
    }
    Ok(block)
}

#[cfg(test)]
mod tests {
    use mctc::io::{Element, Structure};
    use ndarray::{array, s, Array1, Array2, Array3, Axis};
    use tb::calculator::Calculator;
    use tb::xtb::calculator::XtbCalculator;

    use super::{
        finite_difference_full_fock_response, mfx_exchange_block, numerical_gxtb_tda_matrix,
        shell_pair_descriptors,
    };

    const TOL: f64 = 2.0e-13;

    fn assert_array3_close(actual: &Array3<f64>, expected: &Array3<f64>) {
        assert_eq!(actual.dim(), expected.dim());
        let max_error = actual
            .iter()
            .zip(expected.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_error <= TOL,
            "shell descriptor max error {max_error:.3e} exceeds {TOL:.3e}\nactual={actual:?}\nexpected={expected:?}"
        );
    }

    fn explicit_shell_pair_descriptors(
        left: &Array2<f64>,
        right: &Array2<f64>,
        overlap: &Array2<f64>,
        ao_to_shell: &[usize],
        nsh: usize,
    ) -> Array3<f64> {
        let mut values = Array3::zeros((left.ncols(), right.ncols(), nsh));
        for p in 0..left.ncols() {
            for q in 0..right.ncols() {
                for mu in 0..left.nrows() {
                    let shell = ao_to_shell[mu];
                    for nu in 0..left.nrows() {
                        values[[p, q, shell]] += overlap[[mu, nu]]
                            * (left[[mu, p]] * right[[nu, q]] + right[[mu, q]] * left[[nu, p]]);
                    }
                }
            }
        }
        values
    }

    fn fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>, Vec<usize>) {
        let overlap = array![
            [1.00, 0.08, -0.03, 0.02],
            [0.08, 1.10, 0.05, -0.01],
            [-0.03, 0.05, 0.95, 0.07],
            [0.02, -0.01, 0.07, 1.05],
        ];
        let left = array![[0.7, -0.2], [0.1, 0.8], [-0.5, 0.3], [0.4, 0.1]];
        let right = array![[0.2, 0.6], [-0.7, 0.2], [0.4, -0.1], [0.3, 0.5]];
        (overlap, left, right, vec![0, 0, 1, 2])
    }

    #[test]
    fn shell_pair_descriptors_match_the_explicit_ao_definition_and_conserve_overlap() {
        let (overlap, left, right, ao_to_shell) = fixture();
        let actual = shell_pair_descriptors(&left, &right, &overlap, &ao_to_shell, 3).unwrap();
        let expected = explicit_shell_pair_descriptors(&left, &right, &overlap, &ao_to_shell, 3);
        assert_array3_close(&actual, &expected);

        let overlap_pairs = left.t().dot(&overlap).dot(&right);
        for p in 0..left.ncols() {
            for q in 0..right.ncols() {
                let shell_sum = actual.slice(s![p, q, ..]).sum();
                assert!((shell_sum - 2.0 * overlap_pairs[[p, q]]).abs() <= TOL);
            }
        }
    }

    #[test]
    fn shell_pair_descriptors_are_symmetric_and_gauge_covariant() {
        let (overlap, left, right, ao_to_shell) = fixture();
        let square = shell_pair_descriptors(&left, &left, &overlap, &ao_to_shell, 3).unwrap();
        for p in 0..left.ncols() {
            for q in 0..left.ncols() {
                for shell in 0..3 {
                    assert!((square[[p, q, shell]] - square[[q, p, shell]]).abs() <= TOL);
                }
            }
        }

        let left_rotation = array![[0.8, -0.6], [0.6, 0.8]];
        let right_rotation = array![[0.6, -0.8], [0.8, 0.6]];
        let original = shell_pair_descriptors(&left, &right, &overlap, &ao_to_shell, 3).unwrap();
        let rotated = shell_pair_descriptors(
            &left.dot(&left_rotation),
            &right.dot(&right_rotation),
            &overlap,
            &ao_to_shell,
            3,
        )
        .unwrap();

        let mut expected = Array3::zeros(rotated.dim());
        for shell in 0..3 {
            let shell_values: Array2<f64> = original.slice(s![.., .., shell]).to_owned();
            let transformed: Array2<f64> =
                left_rotation.t().dot(&shell_values).dot(&right_rotation);
            expected.slice_mut(s![.., .., shell]).assign(&transformed);
        }
        assert_array3_close(&rotated, &expected);
    }

    fn shell_constant_ao_gamma(shell_gamma: &Array2<f64>, ao_to_shell: &[usize]) -> Array2<f64> {
        Array2::from_shape_fn((ao_to_shell.len(), ao_to_shell.len()), |(mu, nu)| {
            shell_gamma[[ao_to_shell[mu], ao_to_shell[nu]]]
        })
    }

    fn outer(left: &Array1<f64>, right: &Array1<f64>) -> Array2<f64> {
        left.view()
            .insert_axis(Axis(1))
            .dot(&right.view().insert_axis(Axis(0)))
    }

    fn explicit_eq153_fock(
        density: &Array2<f64>,
        overlap: &Array2<f64>,
        gamma_ao: &Array2<f64>,
    ) -> Array2<f64> {
        let overlap_density = overlap.dot(density);
        let density_overlap = density.dot(overlap);
        let term_1 = (gamma_ao * &overlap_density).dot(overlap);
        let term_2 = gamma_ao * &overlap_density.dot(overlap);
        let term_3 = overlap.dot(&(gamma_ao * density)).dot(overlap);
        let term_4 = overlap.dot(&(density_overlap * gamma_ao));
        (-0.125) * (term_1 + term_2 + term_3 + term_4)
    }

    #[test]
    fn mfx_factorization_matches_all_four_dense_eq153_ao_terms() {
        let overlap = array![
            [1.00, 0.08, -0.03, 0.02],
            [0.08, 1.10, 0.05, -0.01],
            [-0.03, 0.05, 0.95, 0.07],
            [0.02, -0.01, 0.07, 1.05],
        ];
        let coefficients = array![
            [0.72, -0.18, 0.21, 0.59],
            [0.09, 0.81, -0.69, 0.16],
            [-0.51, 0.28, 0.43, -0.08],
            [0.37, 0.14, 0.32, 0.54],
        ];
        let ao_to_shell = vec![0, 0, 1, 2];
        let shell_gamma = array![[0.91, 0.27, 0.18], [0.27, 0.74, 0.31], [0.18, 0.31, 0.63]];
        let gamma_ao = shell_constant_ao_gamma(&shell_gamma, &ao_to_shell);
        let occupied = coefficients.slice(s![.., 0..2]).to_owned();
        let virtuals = coefficients.slice(s![.., 2..4]).to_owned();
        let occupied_pairs =
            shell_pair_descriptors(&occupied, &occupied, &overlap, &ao_to_shell, 3).unwrap();
        let virtual_pairs =
            shell_pair_descriptors(&virtuals, &virtuals, &overlap, &ao_to_shell, 3).unwrap();

        let factorized = mfx_exchange_block(&occupied_pairs, &virtual_pairs, &shell_gamma).unwrap();
        for i in 0..2 {
            for a in 0..2 {
                for j in 0..2 {
                    for b in 0..2 {
                        // Eq. 153 is linear in P. Its (i,a) projection for the
                        // oriented response density P = C_j C_b^T groups into
                        // q_ij^T gamma q_ba, exactly the exchange ordering.
                        let density = outer(
                            &occupied.column(j).to_owned(),
                            &virtuals.column(b).to_owned(),
                        );
                        let fock = explicit_eq153_fock(&density, &overlap, &gamma_ao);
                        let projected = occupied.column(i).dot(&fock.dot(&virtuals.column(a)));
                        let row = i * 2 + a;
                        let col = j * 2 + b;
                        assert!(
                            (factorized[[row, col]] - projected).abs() <= TOL,
                            "Eq. 153 mismatch at ({i},{a}; {j},{b}): factorized={:.16e}, dense={projected:.16e}",
                            factorized[[row, col]],
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn released_fock_oriented_response_adds_to_the_symmetric_density_response() {
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.000000, 0.000000, 0.000000].into(),
                [0.000000, 1.432336, 1.107152].into(),
                [0.000000, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let single_point = calculator.single_point(&structure, None).unwrap();
        let occupation = single_point.wfn.logical_occupation(0).unwrap();
        let occupied = occupation
            .iter()
            .rposition(|value| (*value - 2.0).abs() <= 1.0e-10)
            .unwrap();
        let virtual_orbital = occupied + 1;
        let coefficients = &single_point.wfn.coeff[0];
        let oriented = outer(
            &coefficients.column(occupied).to_owned(),
            &coefficients.column(virtual_orbital).to_owned(),
        );
        let transpose = oriented.t().to_owned();
        let symmetric = &oriented + &transpose;
        let epsilon = 2.0e-5;

        let oriented_response = finite_difference_full_fock_response(
            &structure,
            &calculator,
            &single_point.wfn.density[0],
            &oriented,
            epsilon,
        )
        .unwrap();
        let transpose_response = finite_difference_full_fock_response(
            &structure,
            &calculator,
            &single_point.wfn.density[0],
            &transpose,
            epsilon,
        )
        .unwrap();
        let symmetric_response = finite_difference_full_fock_response(
            &structure,
            &calculator,
            &single_point.wfn.density[0],
            &symmetric,
            epsilon,
        )
        .unwrap();

        for (label, lhs, rhs) in [
            (
                "pre-exchange",
                &oriented_response.before_dense_exchange
                    + &transpose_response.before_dense_exchange,
                &symmetric_response.before_dense_exchange,
            ),
            (
                "released exchange",
                &oriented_response.released_exchange + &transpose_response.released_exchange,
                &symmetric_response.released_exchange,
            ),
        ] {
            let max_error = lhs
                .iter()
                .zip(rhs.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_error <= 2.0e-7,
                "{label} directional response is not additive: max error {max_error:.3e}"
            );
            assert!(
                rhs.iter().map(|value| value * value).sum::<f64>().sqrt() > 1.0e-7,
                "{label} response oracle is vacuous"
            );
        }
    }

    #[test]
    fn released_gxtb_exchange_has_a_symmetric_apb_response_but_no_oriented_tda_split() {
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.000000, 0.000000, 0.000000].into(),
                [0.000000, 1.432336, 1.107152].into(),
                [0.000000, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let single_point = calculator.single_point(&structure, None).unwrap();
        let oracle = numerical_gxtb_tda_matrix(&structure, &calculator, &single_point).unwrap();

        assert!(!oracle.transitions.is_empty());
        assert_eq!(oracle.matrix.nrows(), oracle.transitions.len());
        assert_eq!(oracle.matrix.ncols(), oracle.transitions.len());
        let max_asymmetry_with_index = |matrix: &Array2<f64>| {
            matrix
                .indexed_iter()
                .map(|((row, column), value)| ((value - matrix[[column, row]]).abs(), row, column))
                .max_by(|left, right| left.0.total_cmp(&right.0))
                .unwrap()
        };
        let (max_asymmetry, row, column) = max_asymmetry_with_index(&oracle.matrix);
        let direct_asymmetry = max_asymmetry_with_index(&oracle.direct);
        let exchange_asymmetry = max_asymmetry_with_index(&oracle.released_exchange);
        let exchange_apb_asymmetry = max_asymmetry_with_index(&oracle.released_exchange_apb);
        eprintln!(
            "g-xTB TDA asymmetry: total={max_asymmetry:.6e}@({row},{column}), direct={:.6e}@({},{}) exchange-A-candidate={:.6e}@({},{}) exchange-A+B={:.6e}@({},{})",
            direct_asymmetry.0,
            direct_asymmetry.1,
            direct_asymmetry.2,
            exchange_asymmetry.0,
            exchange_asymmetry.1,
            exchange_asymmetry.2,
            exchange_apb_asymmetry.0,
            exchange_apb_asymmetry.1,
            exchange_apb_asymmetry.2,
        );
        assert!(
            direct_asymmetry.0 <= 2.0e-6,
            "released direct response is asymmetric by {:.3e}",
            direct_asymmetry.0,
        );
        assert!(
            exchange_apb_asymmetry.0 <= 2.0e-6,
            "released exchange A+B response is asymmetric by {:.3e}",
            exchange_apb_asymmetry.0,
        );
        assert!(
            exchange_asymmetry.0 > 1.0e-4,
            "oriented released exchange unexpectedly defines a symmetric TDA A block; update the source-lowering contract"
        );
        for (index, transition) in oracle.transitions.iter().enumerate() {
            assert!(transition.gap_ha > 0.0);
            assert!(oracle.matrix[[index, index]].is_finite());
            assert!(
                oracle.matrix[[index, index]] > -0.5,
                "water TDA diagonal {}->{} is unphysical: {:.8} Ha",
                transition.occupied,
                transition.virtual_orbital,
                oracle.matrix[[index, index]],
            );
        }
    }
}
