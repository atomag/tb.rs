//! Source-derived finite-molecule g-xTB TDA response kernel.
//!
//! Production wiring is gated on complete response-owner coverage. This module
//! starts with the shell-resolved symmetrized Mulliken MO-pair descriptor used
//! by the unsymmetrized paper MFX response (g-xTB SI Eqs. 148b, 149, and 152).

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array3, Axis};

use tb::calculator::SinglePointResult;
use tb::error::{Error, Result};
use tb::properties::{ExcitationRequest, ExcitationSpectrum};
use tb::xtb::calculator::XtbCalculator;
use tb::xtb::gxtb_exchange::{
    gxtb_mfx_ao_gamma_from_tables, gxtb_mfx_reference_distances_from_tables,
    gxtb_ofx_lambda_from_onecenter_table, mfx_fock_matrix_compact, ofx_dual_density,
    ofx_fock_from_dual_density, ofx_fock_from_oriented_dual_density_eq155, GxtbMfxKernelParameters,
};
use tb::xtb::singlepoint::{
    xtb_gxtb_fixed_density_before_exchange_focks_from_densities,
    xtb_gxtb_fixed_density_full_ledger, xtb_gxtb_fixed_density_full_ledger_from_density,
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
pub(crate) struct ReleasedGxtbResponseDiagnostic {
    pub(crate) transitions: Vec<GxtbTdaTransition>,
    pub(crate) direct: Array2<Real>,
    pub(crate) oriented_exchange_candidate: Array2<Real>,
    pub(crate) released_exchange_apb: Array2<Real>,
    pub(crate) candidate_matrix: Array2<Real>,
}

#[derive(Debug, Clone)]
pub(crate) struct PaperExchangeTdaBlocks {
    pub(crate) a: Array2<Real>,
    pub(crate) b: Array2<Real>,
    pub(crate) apb: Array2<Real>,
}

#[derive(Debug, Clone)]
struct PaperExchangeTdaBuild {
    a: Array2<Real>,
    b: Option<Array2<Real>>,
    apb: Option<Array2<Real>>,
}

#[derive(Debug, Clone)]
pub(crate) struct PaperGxtbTdaMatrix {
    pub(crate) transitions: Vec<GxtbTdaTransition>,
    pub(crate) direct: Array2<Real>,
    pub(crate) exchange: Array2<Real>,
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
    // The released KFOCK boundary has already passed through its captured
    // internal symmetric worker. Keeping it separate from the outer ledger
    // still isolates the owner, but does not recover a TDA A/B split.
    let released_exchange = scale * (plus_exchange - minus_exchange);
    Ok(GxtbFullFockResponse {
        before_dense_exchange,
        released_exchange,
    })
}

/// Diagnose the released fixed-density response and the missing TDA split.
///
/// For restricted total density `P`, the pre-exchange response to the symmetric
/// direction `C_j C_b^T + C_b C_j^T` is the closed-shell singlet direct TDA
/// element. The symmetric KFOCK response gives a reciprocal physical `A+B`.
/// Applying that same final worker to an oriented density does not define a
/// reciprocal TDA `A`; the returned candidate is retained only as a negative
/// test and must never be wired into a solver.
pub(crate) fn released_gxtb_response_diagnostic(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
) -> Result<ReleasedGxtbResponseDiagnostic> {
    if !ground_state.converged || ground_state.wfn.nspin != 1 {
        return Err(Error::UnsupportedProperty(
            "numerical g-xTB TDA oracle requires a converged restricted state".to_string(),
        ));
    }
    let coefficients = ground_state.wfn.coeff.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA oracle is missing MO coefficients".to_string())
    })?;
    let base_density = ground_state.wfn.density.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA oracle is missing the accepted density".to_string())
    })?;
    let nao = calculator.basis.nao();
    if coefficients.dim() != (nao, nao) || base_density.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB TDA oracle orbital boundary dimensions disagree with nao={nao}"
        )));
    }

    let transitions = collect_gxtb_tda_transitions(ground_state, nao)?;

    let ntransitions = transitions.len();
    let mut direct = Array2::zeros((ntransitions, ntransitions));
    let mut oriented_exchange_candidate = Array2::zeros((ntransitions, ntransitions));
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
            oriented_exchange_candidate[[row, column]] = 2.0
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
    let mut candidate_matrix = &direct + &oriented_exchange_candidate;
    for (index, transition) in transitions.iter().enumerate() {
        candidate_matrix[[index, index]] += transition.gap_ha;
    }
    Ok(ReleasedGxtbResponseDiagnostic {
        transitions,
        direct,
        oriented_exchange_candidate,
        released_exchange_apb,
        candidate_matrix,
    })
}

fn collect_gxtb_tda_transitions(
    ground_state: &SinglePointResult,
    nao: usize,
) -> Result<Vec<GxtbTdaTransition>> {
    let energies = ground_state.wfn.emo.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA response is missing MO energies".to_string())
    })?;
    let occupation = ground_state.wfn.logical_occupation(0).ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA response is missing occupations".to_string())
    })?;
    if energies.len() != nao || occupation.len() != nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB TDA response orbital dimensions disagree with nao={nao}"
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
    for &occupied in &occupied {
        for &virtual_orbital in &virtuals {
            let gap_ha = energies[virtual_orbital] - energies[occupied];
            if gap_ha > 0.0 && gap_ha.is_finite() {
                transitions.push(GxtbTdaTransition {
                    occupied,
                    virtual_orbital,
                    gap_ha,
                });
            }
        }
    }
    if transitions.is_empty() {
        return Err(Error::UnsupportedProperty(
            "g-xTB TDA response found no positive occupied-virtual gaps".to_string(),
        ));
    }
    Ok(transitions)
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

/// Build the separately named paper MFX+OFX exchange control for TDA.
///
/// Sources: rendered g-xTB SI pages 74-77 (Eqs. 145-153) and 79-82
/// (Eqs. 155-159), together with the checked-in recovered MFX/one-center
/// tables. This is not the released KFOCK owner and must not be substituted for
/// it in normal runtime. `a` and `b` use the two independently oriented paper
/// exchange permutations. `apb` is the restricted physical symmetric-density
/// response and must equal `a + b`.
pub(crate) fn paper_exchange_tda_blocks(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    transitions: &[GxtbTdaTransition],
) -> Result<PaperExchangeTdaBlocks> {
    let build =
        build_paper_exchange_tda_blocks(structure, calculator, ground_state, transitions, true)?;
    Ok(PaperExchangeTdaBlocks {
        a: build.a,
        b: build
            .b
            .expect("validation exchange build must include the B block"),
        apb: build
            .apb
            .expect("validation exchange build must include the A+B block"),
    })
}

fn paper_exchange_tda_a_block(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    transitions: &[GxtbTdaTransition],
) -> Result<Array2<Real>> {
    Ok(build_paper_exchange_tda_blocks(structure, calculator, ground_state, transitions, false)?.a)
}

fn build_paper_exchange_tda_blocks(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    transitions: &[GxtbTdaTransition],
    include_validation_blocks: bool,
) -> Result<PaperExchangeTdaBuild> {
    if transitions.is_empty() {
        return Err(Error::InvalidInput(
            "paper g-xTB exchange control needs at least one transition".to_string(),
        ));
    }
    let coefficients = ground_state.wfn.coeff.first().ok_or_else(|| {
        Error::InvalidInput("paper g-xTB exchange control is missing coefficients".to_string())
    })?;
    let accepted = xtb_gxtb_fixed_density_full_ledger(
        structure,
        calculator,
        &ground_state.wfn,
        AccuracySettings::default(),
    )?;
    let overlap = accepted.matrices.overlap;
    let basis = &calculator.basis;
    let reference_distances = gxtb_mfx_reference_distances_from_tables(structure)?;
    let gamma_ao = gxtb_mfx_ao_gamma_from_tables(
        structure,
        basis,
        reference_distances.view(),
        GxtbMfxKernelParameters::gxtb_2025_defaults(),
    )?;
    let mut shell_gamma = Array2::zeros((basis.nsh, basis.nsh));
    for left_shell in 0..basis.nsh {
        for right_shell in 0..basis.nsh {
            let value = gamma_ao[[basis.iao_sh[left_shell], basis.iao_sh[right_shell]]];
            for mu in basis.iao_sh[left_shell]..basis.iao_sh[left_shell] + basis.nao_sh[left_shell]
            {
                for nu in
                    basis.iao_sh[right_shell]..basis.iao_sh[right_shell] + basis.nao_sh[right_shell]
                {
                    if (gamma_ao[[mu, nu]] - value).abs() > 1.0e-14 {
                        return Err(Error::InvalidInput(format!(
                            "paper MFX gamma is not shell-constant for shells {left_shell},{right_shell}"
                        )));
                    }
                }
            }
            shell_gamma[[left_shell, right_shell]] = value;
        }
    }

    let mut occupied = Vec::new();
    let mut virtuals = Vec::new();
    for transition in transitions {
        if !occupied.contains(&transition.occupied) {
            occupied.push(transition.occupied);
        }
        if !virtuals.contains(&transition.virtual_orbital) {
            virtuals.push(transition.virtual_orbital);
        }
    }
    let occupied_coefficients = coefficients.select(Axis(1), &occupied);
    let virtual_coefficients = coefficients.select(Axis(1), &virtuals);
    let occupied_pairs = shell_pair_descriptors(
        &occupied_coefficients,
        &occupied_coefficients,
        &overlap,
        &basis.ao2sh,
        basis.nsh,
    )?;
    let virtual_pairs = shell_pair_descriptors(
        &virtual_coefficients,
        &virtual_coefficients,
        &overlap,
        &basis.ao2sh,
        basis.nsh,
    )?;
    let mfx_a = mfx_exchange_block(&occupied_pairs, &virtual_pairs, &shell_gamma)?;
    let mfx_b = if include_validation_blocks {
        let transition_pairs = shell_pair_descriptors(
            &occupied_coefficients,
            &virtual_coefficients,
            &overlap,
            &basis.ao2sh,
            basis.nsh,
        )?;
        Some(mfx_exchange_b_block(&transition_pairs, &shell_gamma)?)
    } else {
        None
    };
    let lambda = gxtb_ofx_lambda_from_onecenter_table(structure, basis, 0.15)?;
    let ntransitions = transitions.len();
    let mut a = Array2::zeros((ntransitions, ntransitions));
    let mut b = include_validation_blocks.then(|| Array2::zeros((ntransitions, ntransitions)));
    let mut apb = include_validation_blocks.then(|| Array2::zeros((ntransitions, ntransitions)));
    for (column, right) in transitions.iter().enumerate() {
        let oriented = Array2::from_shape_fn((basis.nao, basis.nao), |(mu, nu)| {
            coefficients[[mu, right.occupied]] * coefficients[[nu, right.virtual_orbital]]
        });
        let oriented_dual = ofx_dual_density(overlap.view(), oriented.view())?;
        let oriented_ofx = ofx_fock_from_oriented_dual_density_eq155(
            basis,
            overlap.view(),
            oriented_dual.view(),
            lambda.view(),
        )?;
        let validation_responses = if include_validation_blocks {
            let transposed = oriented.t().to_owned();
            let symmetric = &oriented + &oriented.t();
            let transposed_dual = ofx_dual_density(overlap.view(), transposed.view())?;
            let transposed_ofx = ofx_fock_from_oriented_dual_density_eq155(
                basis,
                overlap.view(),
                transposed_dual.view(),
                lambda.view(),
            )?;
            let symmetric_mfx =
                mfx_fock_matrix_compact(overlap.view(), symmetric.view(), gamma_ao.view())?;
            let symmetric_dual = ofx_dual_density(overlap.view(), symmetric.view())?;
            let symmetric_ofx = ofx_fock_from_dual_density(
                basis,
                overlap.view(),
                symmetric_dual.view(),
                lambda.view(),
            )?;
            Some((transposed_ofx, symmetric_mfx + symmetric_ofx))
        } else {
            None
        };
        let right_occ = occupied
            .iter()
            .position(|orbital| *orbital == right.occupied)
            .expect("transition occupied orbital was collected");
        let right_virt = virtuals
            .iter()
            .position(|orbital| *orbital == right.virtual_orbital)
            .expect("transition virtual orbital was collected");
        for (row, left) in transitions.iter().enumerate() {
            let left_occ = occupied
                .iter()
                .position(|orbital| *orbital == left.occupied)
                .expect("transition occupied orbital was collected");
            let left_virt = virtuals
                .iter()
                .position(|orbital| *orbital == left.virtual_orbital)
                .expect("transition virtual orbital was collected");
            let mfx_row = left_occ * virtuals.len() + left_virt;
            let mfx_column = right_occ * virtuals.len() + right_virt;
            a[[row, column]] = mfx_a[[mfx_row, mfx_column]]
                + 2.0
                    * mo_matrix_element(
                        coefficients,
                        &oriented_ofx,
                        left.occupied,
                        left.virtual_orbital,
                    );
            if let (Some(mfx_b), Some(b), Some(apb), Some((transposed_ofx, symmetric_exchange))) = (
                mfx_b.as_ref(),
                b.as_mut(),
                apb.as_mut(),
                validation_responses.as_ref(),
            ) {
                b[[row, column]] = mfx_b[[mfx_row, mfx_column]]
                    + 2.0
                        * mo_matrix_element(
                            coefficients,
                            transposed_ofx,
                            left.occupied,
                            left.virtual_orbital,
                        );
                // The converged restricted density is spin-summed. Its physical
                // orbital-rotation direction is twice the single-spin symmetric
                // direction, so the restricted A+B response is twice the raw
                // Eq. 153/159 F[D+D^T] projection.
                apb[[row, column]] = 2.0
                    * mo_matrix_element(
                        coefficients,
                        symmetric_exchange,
                        left.occupied,
                        left.virtual_orbital,
                    );
            }
        }
    }
    Ok(PaperExchangeTdaBuild { a, b, apb })
}

/// Assemble the finite-molecule paper-theory g-xTB TDA correctness oracle.
///
/// The direct block is the exact central response of every non-exchange owner
/// in the accepted fixed-density g-xTB Fock. Exchange is the separately named
/// SI Eq. 152/155 MFX+OFX `A` block. The symmetric Eqs. 153/159 are used only
/// to validate `A+B`. The released binary KFOCK owner is not
/// substituted or residual-corrected here because its physical `A+B` boundary
/// does not determine a reciprocal TDA `A` permutation.
pub(crate) fn paper_gxtb_tda_matrix(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
) -> Result<PaperGxtbTdaMatrix> {
    if !ground_state.converged || ground_state.wfn.nspin != 1 {
        return Err(Error::UnsupportedProperty(
            "paper g-xTB TDA requires a converged restricted state".to_string(),
        ));
    }
    let coefficients = ground_state.wfn.coeff.first().ok_or_else(|| {
        Error::InvalidInput("paper g-xTB TDA is missing MO coefficients".to_string())
    })?;
    let base_density = ground_state.wfn.density.first().ok_or_else(|| {
        Error::InvalidInput("paper g-xTB TDA is missing the accepted density".to_string())
    })?;
    let nao = calculator.basis.nao();
    if coefficients.dim() != (nao, nao) || base_density.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "paper g-xTB TDA orbital boundary dimensions disagree with nao={nao}"
        )));
    }
    let transitions = collect_gxtb_tda_transitions(ground_state, nao)?;
    const RESPONSE_STEP: Real = 2.0e-5;
    let mut perturbed_densities = Vec::with_capacity(2 * transitions.len());
    for transition in &transitions {
        let oriented = Array2::from_shape_fn((nao, nao), |(mu, nu)| {
            coefficients[[mu, transition.occupied]] * coefficients[[nu, transition.virtual_orbital]]
        });
        let symmetric = &oriented + &oriented.t();
        perturbed_densities.push(base_density + &(RESPONSE_STEP * &symmetric));
        perturbed_densities.push(base_density - &(RESPONSE_STEP * symmetric));
    }
    let response_focks = xtb_gxtb_fixed_density_before_exchange_focks_from_densities(
        structure,
        calculator,
        &perturbed_densities,
        AccuracySettings::default(),
    )?;
    if response_focks.len() != perturbed_densities.len() {
        return Err(Error::InvalidInput(format!(
            "paper g-xTB TDA batched response returned {} Focks for {} densities",
            response_focks.len(),
            perturbed_densities.len(),
        )));
    }
    let mut direct = Array2::zeros((transitions.len(), transitions.len()));
    let scale = 0.5 / RESPONSE_STEP;
    for (column, fock_pair) in response_focks.chunks_exact(2).enumerate() {
        let response = scale * (&fock_pair[0] - &fock_pair[1]);
        for (row, transition) in transitions.iter().enumerate() {
            // The symmetric direction already adds the two equal singlet
            // direct permutations. Unlike exchange A, no additional
            // closed-shell factor belongs on this projection.
            direct[[row, column]] = mo_matrix_element(
                coefficients,
                &response,
                transition.occupied,
                transition.virtual_orbital,
            );
        }
    }
    let exchange = paper_exchange_tda_a_block(structure, calculator, ground_state, &transitions)?;
    let mut matrix = &direct + &exchange;
    for (index, transition) in transitions.iter().enumerate() {
        matrix[[index, index]] += transition.gap_ha;
    }
    Ok(PaperGxtbTdaMatrix {
        transitions,
        direct,
        exchange,
        matrix,
    })
}

pub(crate) fn paper_gxtb_tda_spectrum(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
) -> Result<ExcitationSpectrum> {
    let oracle = paper_gxtb_tda_matrix(structure, calculator, ground_state)?;
    let imported = crate::gxtb::ground_state_from_gxtb(structure, calculator, ground_state)?;
    let transition_pairs = oracle
        .transitions
        .iter()
        .map(|transition| {
            (
                transition.occupied,
                transition.virtual_orbital,
                transition.gap_ha,
            )
        })
        .collect::<Vec<_>>();
    crate::tda::closed_spectrum_from_external_tda(
        &imported,
        request,
        &transition_pairs,
        &oracle.matrix,
        "paper g-xTB TDA",
    )
}

/// Build symmetrized shell Mulliken descriptors for two MO subspaces.
///
/// For left orbitals `p` and right orbitals `q`, this returns
///
/// `q[p,q,s] = sum(mu in s) { C(mu,p) (S Cq)(mu) + C(mu,q) (S Cp)(mu) }`.
///
/// Source: rendered `papers/gxtb-supporting-information.pdf`, PDF pages 74-76,
/// Eqs. 148b, 149, and 152. Projecting the four Mulliken terms onto MO pairs
/// groups the two left/right overlap populations into this shell descriptor.
/// Independent dense Eq. 152 A/B projection tests below pin that reduction
/// before it is used by the response operator.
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
/// `-1/4 q(i,j)^T gamma_MFX q(a,b)`.
///
/// Source: rendered `papers/gxtb-supporting-information.pdf`, PDF page 76,
/// Eq. 152. Eq. 153 is introduced only after imposing a symmetric density and
/// cannot be applied to the oriented TDA density `P = C_j C_b^T`. The dense
/// Eq. 152 AO projection is an independent test oracle; this implementation
/// performs only the algebraically equivalent shell-space contraction.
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
                        -0.25 * pair_contractions[[i * nocc_left + j, a * nvirt_left + b]];
                }
            }
        }
    }
    Ok(block)
}

/// Contract the paper MFX exchange `B` response in a closed-shell
/// particle-hole basis.
///
/// For `row = (i,a)` and `column = (j,b)`, SI Eq. 152 applied to the
/// transposed oriented density `P = C_b C_j^T` gives
/// `-1/4 q(i,b)^T gamma_MFX q(j,a)`. This is the independent exchange
/// permutation required to reconstruct the physical symmetric response.
pub(crate) fn mfx_exchange_b_block(
    transition_pairs: &Array3<Real>,
    shell_gamma: &Array2<Real>,
) -> Result<Array2<Real>> {
    let (nocc, nvirt, nsh) = transition_pairs.dim();
    if nocc == 0
        || nvirt == 0
        || shell_gamma.dim() != (nsh, nsh)
        || transition_pairs
            .iter()
            .chain(shell_gamma.iter())
            .any(|value| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX B-response dimensions or values are invalid: transitions={:?}, gamma={:?}",
            transition_pairs.dim(),
            shell_gamma.dim(),
        )));
    }

    let transition_flat = Array2::from_shape_fn((nocc * nvirt, nsh), |(pair, shell)| {
        transition_pairs[[pair / nvirt, pair % nvirt, shell]]
    });
    let contracted = transition_flat.dot(shell_gamma).dot(&transition_flat.t());
    let ntransitions = nocc * nvirt;
    let mut block = Array2::zeros((ntransitions, ntransitions));
    for i in 0..nocc {
        for a in 0..nvirt {
            let row = i * nvirt + a;
            for j in 0..nocc {
                for b in 0..nvirt {
                    let column = j * nvirt + b;
                    block[[row, column]] = -0.25 * contracted[[i * nvirt + b, j * nvirt + a]];
                }
            }
        }
    }
    Ok(block)
}

#[cfg(test)]
mod tests {
    use algebra::lapack::eigenvalues_eigenvectors;
    use mctc::io::{Element, Structure};
    use ndarray::{array, s, Array1, Array2, Array3, Axis};
    use tb::calculator::Calculator;
    use tb::properties::{ExcitationMethod, ExcitationRequest, ExcitationSpectrum};
    use tb::xtb::calculator::XtbCalculator;

    use super::{
        finite_difference_full_fock_response, mfx_exchange_b_block, mfx_exchange_block,
        paper_exchange_tda_blocks, paper_gxtb_tda_matrix, paper_gxtb_tda_spectrum,
        released_gxtb_response_diagnostic, shell_pair_descriptors,
        xtb_gxtb_fixed_density_before_exchange_focks_from_densities,
        xtb_gxtb_fixed_density_full_ledger_from_density, AccuracySettings,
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

    fn explicit_eq152_fock(
        density: &Array2<f64>,
        overlap: &Array2<f64>,
        gamma_ao: &Array2<f64>,
    ) -> Array2<f64> {
        let nao = overlap.nrows();
        Array2::from_shape_fn((nao, nao), |(mu, nu)| {
            let mut value = 0.0;
            for kappa in 0..nao {
                for lambda in 0..nao {
                    value += overlap[[mu, lambda]]
                        * density[[lambda, kappa]]
                        * overlap[[kappa, nu]]
                        * (gamma_ao[[mu, kappa]]
                            + gamma_ao[[mu, nu]]
                            + gamma_ao[[lambda, kappa]]
                            + gamma_ao[[lambda, nu]]);
                }
            }
            -0.25 * value
        })
    }

    fn explicit_eq153_symmetric_fock(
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
    fn mfx_factorization_matches_unsymmetrized_eq152_ao_projection() {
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
                        // SI Eq. 152 is the unsymmetrized Fock equation and is
                        // therefore the source equation for the oriented TDA
                        // density P = C_j C_b^T. Eq. 153 is only valid after
                        // imposing P = P^T and cannot define this A block.
                        let density = outer(
                            &occupied.column(j).to_owned(),
                            &virtuals.column(b).to_owned(),
                        );
                        let fock = explicit_eq152_fock(&density, &overlap, &gamma_ao);
                        let projected = occupied.column(i).dot(&fock.dot(&virtuals.column(a)));
                        let row = i * 2 + a;
                        let col = j * 2 + b;
                        assert!(
                            (factorized[[row, col]] - projected).abs() <= TOL,
                            "Eq. 152 mismatch at ({i},{a}; {j},{b}): factorized={:.16e}, dense={projected:.16e}",
                            factorized[[row, col]],
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mfx_b_factorization_matches_transposed_eq152_ao_projection() {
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
        let transition_pairs =
            shell_pair_descriptors(&occupied, &virtuals, &overlap, &ao_to_shell, 3).unwrap();

        let occupied_pairs =
            shell_pair_descriptors(&occupied, &occupied, &overlap, &ao_to_shell, 3).unwrap();
        let virtual_pairs =
            shell_pair_descriptors(&virtuals, &virtuals, &overlap, &ao_to_shell, 3).unwrap();
        let factorized_a =
            mfx_exchange_block(&occupied_pairs, &virtual_pairs, &shell_gamma).unwrap();
        let factorized_b = mfx_exchange_b_block(&transition_pairs, &shell_gamma).unwrap();
        for i in 0..2 {
            for a in 0..2 {
                for j in 0..2 {
                    for b in 0..2 {
                        let density = outer(
                            &virtuals.column(b).to_owned(),
                            &occupied.column(j).to_owned(),
                        );
                        let fock = explicit_eq152_fock(&density, &overlap, &gamma_ao);
                        let projected = occupied.column(i).dot(&fock.dot(&virtuals.column(a)));
                        let row = i * 2 + a;
                        let col = j * 2 + b;
                        assert!(
                            (factorized_b[[row, col]] - projected).abs() <= TOL,
                            "Eq. 152 B mismatch at ({i},{a}; {j},{b}): factorized={:.16e}, dense={projected:.16e}",
                            factorized_b[[row, col]],
                        );

                        let symmetric_density = &density + &density.t();
                        let symmetric_fock =
                            explicit_eq153_symmetric_fock(&symmetric_density, &overlap, &gamma_ao);
                        let restricted_apb = 2.0
                            * occupied
                                .column(i)
                                .dot(&symmetric_fock.dot(&virtuals.column(a)));
                        assert!(
                            (factorized_a[[row, col]] + factorized_b[[row, col]] - restricted_apb)
                                .abs()
                                <= TOL,
                            "restricted Eq. 153 A+B mismatch at ({i},{a}; {j},{b})",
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
    fn batched_pre_exchange_response_matches_independent_full_ledgers() {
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
        let coefficients = &single_point.wfn.coeff[0];
        let base_density = &single_point.wfn.density[0];
        let occupation = single_point.wfn.logical_occupation(0).unwrap();
        let occupied = occupation
            .iter()
            .rposition(|value| (*value - 2.0).abs() <= 1.0e-10)
            .unwrap();
        let virtual_orbital = occupied + 1;
        let oriented = outer(
            &coefficients.column(occupied).to_owned(),
            &coefficients.column(virtual_orbital).to_owned(),
        );
        let direction = &oriented + &oriented.t();
        let densities = vec![
            base_density + &(2.0e-5 * &direction),
            base_density - &(2.0e-5 * direction),
        ];
        let batch = xtb_gxtb_fixed_density_before_exchange_focks_from_densities(
            &structure,
            &calculator,
            &densities,
            AccuracySettings::default(),
        )
        .unwrap();
        assert_eq!(batch.len(), densities.len());
        for (index, density) in densities.iter().enumerate() {
            let scalar = xtb_gxtb_fixed_density_full_ledger_from_density(
                &structure,
                &calculator,
                density.view(),
                AccuracySettings::default(),
            )
            .unwrap();
            let expected = &scalar.fock_before_dense_exchange[0];
            let max_error = batch[index]
                .iter()
                .zip(expected.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_error <= 2.0e-12,
                "batched pre-exchange Fock {index} differs from scalar ledger by {max_error:.3e}"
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
        let oracle =
            released_gxtb_response_diagnostic(&structure, &calculator, &single_point).unwrap();
        let paper =
            paper_exchange_tda_blocks(&structure, &calculator, &single_point, &oracle.transitions)
                .unwrap();
        let paper_a_only = super::paper_exchange_tda_a_block(
            &structure,
            &calculator,
            &single_point,
            &oracle.transitions,
        )
        .unwrap();

        assert!(!oracle.transitions.is_empty());
        assert_eq!(oracle.candidate_matrix.nrows(), oracle.transitions.len());
        assert_eq!(oracle.candidate_matrix.ncols(), oracle.transitions.len());
        let max_asymmetry_with_index = |matrix: &Array2<f64>| {
            matrix
                .indexed_iter()
                .map(|((row, column), value)| ((value - matrix[[column, row]]).abs(), row, column))
                .max_by(|left, right| left.0.total_cmp(&right.0))
                .unwrap()
        };
        let (max_asymmetry, row, column) = max_asymmetry_with_index(&oracle.candidate_matrix);
        let direct_asymmetry = max_asymmetry_with_index(&oracle.direct);
        let exchange_asymmetry = max_asymmetry_with_index(&oracle.oriented_exchange_candidate);
        let exchange_apb_asymmetry = max_asymmetry_with_index(&oracle.released_exchange_apb);
        let paper_a_asymmetry = max_asymmetry_with_index(&paper.a);
        let paper_apb_asymmetry = max_asymmetry_with_index(&paper.apb);
        let paper_reconstruction_error = (&paper.a + &paper.b - &paper.apb)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let paper_a_build_error = paper_a_only
            .iter()
            .zip(paper.a.iter())
            .map(|(a_only, validated)| (a_only - validated).abs())
            .fold(0.0_f64, f64::max);
        let released_paper_apb_difference = oracle
            .released_exchange_apb
            .iter()
            .zip(paper.apb.iter())
            .map(|(released, paper)| (released - paper).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "g-xTB TDA asymmetry: total={max_asymmetry:.6e}@({row},{column}), direct={:.6e}@({},{}) exchange-A-candidate={:.6e}@({},{}) exchange-A+B={:.6e}@({},{}) paper-A={:.6e} paper-A+B={:.6e} released-vs-paper-A+B={released_paper_apb_difference:.6e}",
            direct_asymmetry.0,
            direct_asymmetry.1,
            direct_asymmetry.2,
            exchange_asymmetry.0,
            exchange_asymmetry.1,
            exchange_asymmetry.2,
            exchange_apb_asymmetry.0,
            exchange_apb_asymmetry.1,
            exchange_apb_asymmetry.2,
            paper_a_asymmetry.0,
            paper_apb_asymmetry.0,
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
        assert!(
            paper_a_asymmetry.0 <= 2.0e-12,
            "paper MFX+OFX TDA A block is asymmetric by {:.3e}",
            paper_a_asymmetry.0,
        );
        assert!(
            paper_apb_asymmetry.0 <= 2.0e-12,
            "paper MFX+OFX A+B block is asymmetric by {:.3e}",
            paper_apb_asymmetry.0,
        );
        assert!(
            paper_reconstruction_error <= 2.0e-12,
            "paper MFX+OFX oriented A/B blocks do not reconstruct the restricted symmetric response: {paper_reconstruction_error:.3e}",
        );
        assert!(
            paper_a_build_error <= 2.0e-15,
            "paper MFX+OFX A-only and validation builds diverge: {paper_a_build_error:.3e}",
        );
        assert!(
            released_paper_apb_difference > 1.0e-6,
            "released and paper exchange controls are accidentally identical; separation test is vacuous"
        );
        for (index, transition) in oracle.transitions.iter().enumerate() {
            assert!(transition.gap_ha > 0.0);
            assert!(oracle.candidate_matrix[[index, index]].is_finite());
            assert!(
                oracle.candidate_matrix[[index, index]] > -0.5,
                "water TDA diagonal {}->{} is unphysical: {:.8} Ha",
                transition.occupied,
                transition.virtual_orbital,
                oracle.candidate_matrix[[index, index]],
            );
        }
    }

    #[test]
    fn paper_gxtb_tda_water_has_a_reciprocal_matrix_and_positive_low_roots() {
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
        let oracle = paper_gxtb_tda_matrix(&structure, &calculator, &single_point).unwrap();
        let max_asymmetry = oracle
            .matrix
            .indexed_iter()
            .map(|((row, column), value)| (value - oracle.matrix[[column, row]]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_asymmetry <= 2.0e-6,
            "paper g-xTB TDA matrix is asymmetric by {max_asymmetry:.3e}"
        );
        assert!(
            oracle.direct.iter().any(|value| value.abs() > 1.0e-7),
            "paper g-xTB TDA direct block is vacuous"
        );
        assert!(
            oracle.exchange.iter().any(|value| value.abs() > 1.0e-7),
            "paper g-xTB TDA exchange block is vacuous"
        );
        let (values, _) = eigenvalues_eigenvectors(&oracle.matrix).unwrap();
        let gap_matrix = Array2::from_diag(&Array1::from_iter(
            oracle
                .transitions
                .iter()
                .map(|transition| transition.gap_ha),
        ));
        let (gap_values, _) = eigenvalues_eigenvectors(&gap_matrix).unwrap();
        let (gap_direct_values, _) =
            eigenvalues_eigenvectors(&(&gap_matrix + &oracle.direct)).unwrap();
        let (gap_exchange_values, _) =
            eigenvalues_eigenvectors(&(&gap_matrix + &oracle.exchange)).unwrap();
        let roots_ev = values
            .iter()
            .take(6)
            .map(|value| value * 27.211_386_245_988)
            .collect::<Vec<_>>();
        eprintln!(
            "paper g-xTB TDA water decomposition first root (eV): gap={:.6} gap+direct={:.6} gap+exchange={:.6} full={:.6}",
            gap_values[0] * 27.211_386_245_988,
            gap_direct_values[0] * 27.211_386_245_988,
            gap_exchange_values[0] * 27.211_386_245_988,
            values[0] * 27.211_386_245_988,
        );
        eprintln!("paper g-xTB TDA water roots (eV): {roots_ev:?}");
        assert!(
            values.iter().take(3).all(|value| *value > 0.0),
            "paper g-xTB TDA produced non-positive low roots: {roots_ev:?}"
        );
        let spectrum = paper_gxtb_tda_spectrum(
            &structure,
            &calculator,
            &single_point,
            ExcitationRequest {
                method: ExcitationMethod::GxtbTda,
                nstates: 3,
                include_transition_vectors: true,
            },
        )
        .unwrap();
        let reported = spectrum
            .states
            .iter()
            .map(|state| (state.energy_ev, state.oscillator_strength.unwrap()))
            .collect::<Vec<_>>();
        eprintln!("paper g-xTB TDA water spectrum (eV,f): {reported:?}");
        assert_eq!(spectrum.method, ExcitationMethod::GxtbTda);
        assert_eq!(spectrum.states.len(), 3);
        assert!(spectrum.states.iter().all(|state| {
            state.energy_ev.is_finite()
                && state.energy_ev > 0.0
                && state
                    .oscillator_strength
                    .is_some_and(|value| value.is_finite() && value >= 0.0)
        }));
    }

    fn run_paper_gxtb_tda_color_case(case_id: &str, experimental_peak_nm: f64) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../validation/stda_gxtb_color/structures/{case_id}.xyz"
        ));
        let structure =
            mctc::io::read_structure(&path, None, mctc::io::CoordinateUnit::Angstrom).unwrap();
        let ground_started = std::time::Instant::now();
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let single_point = calculator.single_point(&structure, None).unwrap();
        eprintln!(
            "{case_id} g-xTB ground seconds: {:.3}",
            ground_started.elapsed().as_secs_f64()
        );
        let matrix_started = std::time::Instant::now();
        let paper_matrix = paper_gxtb_tda_matrix(&structure, &calculator, &single_point).unwrap();
        eprintln!(
            "{case_id} paper matrix transitions={} seconds={:.3}",
            paper_matrix.transitions.len(),
            matrix_started.elapsed().as_secs_f64(),
        );
        let gap_matrix = Array2::from_diag(&Array1::from_iter(
            paper_matrix
                .transitions
                .iter()
                .map(|transition| transition.gap_ha),
        ));
        let (gap_values, _) = eigenvalues_eigenvectors(&gap_matrix).unwrap();
        let (gap_direct_values, _) =
            eigenvalues_eigenvectors(&(&gap_matrix + &paper_matrix.direct)).unwrap();
        let (gap_exchange_values, _) =
            eigenvalues_eigenvectors(&(&gap_matrix + &paper_matrix.exchange)).unwrap();
        let (full_values, _) = eigenvalues_eigenvectors(&paper_matrix.matrix).unwrap();
        eprintln!(
            "{case_id} decomposition first root (eV): gap={:.6} gap+direct={:.6} gap+exchange={:.6} full={:.6}",
            gap_values[0] * 27.211_386_245_988,
            gap_direct_values[0] * 27.211_386_245_988,
            gap_exchange_values[0] * 27.211_386_245_988,
            full_values[0] * 27.211_386_245_988,
        );
        let solve_started = std::time::Instant::now();
        let imported =
            crate::gxtb::ground_state_from_gxtb(&structure, &calculator, &single_point).unwrap();
        let pairs = paper_matrix
            .transitions
            .iter()
            .map(|transition| {
                (
                    transition.occupied,
                    transition.virtual_orbital,
                    transition.gap_ha,
                )
            })
            .collect::<Vec<_>>();
        let paper_request = ExcitationRequest {
            method: ExcitationMethod::GxtbTda,
            nstates: 12,
            include_transition_vectors: false,
        };
        let paper = crate::tda::closed_spectrum_from_external_tda(
            &imported,
            paper_request,
            &pairs,
            &paper_matrix.matrix,
            "paper g-xTB TDA color experiment",
        )
        .unwrap();
        eprintln!(
            "{case_id} paper solve seconds: {:.3}",
            solve_started.elapsed().as_secs_f64()
        );
        let legacy_started = std::time::Instant::now();
        let legacy = crate::compute_gxtb_spectrum(
            &structure,
            &calculator,
            &single_point,
            ExcitationRequest {
                method: ExcitationMethod::StdaGxtb,
                nstates: 12,
                include_transition_vectors: false,
            },
        )
        .unwrap();
        let tb::properties::PropertyResult::Excitations(legacy) = legacy else {
            panic!("expected legacy excitation spectrum")
        };
        eprintln!(
            "{case_id} legacy sTDA/g-xTB seconds: {:.3}",
            legacy_started.elapsed().as_secs_f64()
        );
        let summarize = |spectrum: &ExcitationSpectrum| {
            spectrum
                .states
                .iter()
                .map(|state| {
                    (
                        state.energy_ev,
                        1239.841_984_332_002_6 / state.energy_ev,
                        state.oscillator_strength.unwrap_or(0.0),
                    )
                })
                .collect::<Vec<_>>()
        };
        eprintln!("{case_id} experimental dominant peak: {experimental_peak_nm} nm");
        eprintln!(
            "{case_id} paper g-xTB TDA (eV,nm,f): {:?}",
            summarize(&paper)
        );
        eprintln!(
            "{case_id} legacy sTDA/g-xTB (eV,nm,f): {:?}",
            summarize(&legacy)
        );
    }

    #[test]
    #[ignore = "report-only color-panel experiment"]
    fn paper_gxtb_tda_color_smoke_c01_naphthalene() {
        run_paper_gxtb_tda_color_case("C01", 275.0);
    }

    #[test]
    #[ignore = "report-only color-panel experiment"]
    fn paper_gxtb_tda_color_smoke_c03_tetracene() {
        run_paper_gxtb_tda_color_case("C03", 475.0);
    }

    #[test]
    #[ignore = "report-only color-panel experiment"]
    fn paper_gxtb_tda_color_smoke_h07_coumarin_6() {
        run_paper_gxtb_tda_color_case("H07", 459.25);
    }

    #[test]
    #[ignore = "report-only color-panel experiment"]
    fn paper_gxtb_tda_color_smoke_h01_coumarin() {
        run_paper_gxtb_tda_color_case("H01", 275.0);
    }
}
