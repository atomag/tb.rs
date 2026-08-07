/// Build the OFX dual-density matrix from g-xTB SI Eq. 156.
///
/// With `P` as the valence density matrix and `S` as the AO overlap matrix,
/// the onsite exchange correction uses
/// `P_tilde = 1/2 * (P S + S P)`. This helper is the paper-level input for the
/// SI Eq. 155 onsite Fock-exchange correction and the decompiled
/// `onsite_fx_*` / `onsite_ri_*` paths in `get_kfock`.
pub fn ofx_dual_density(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let shape = overlap.dim();
    if shape.0 != shape.1 || density.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "OFX dual density needs square overlap/density matrices with the same shape, got {:?} and {:?}",
            overlap.dim(),
            density.dim()
        )));
    }
    Ok((density.dot(&overlap) + overlap.dot(&density)) * 0.5)
}

/// Directional derivative of the OFX dual-density matrix from SI Eq. 156.
///
/// With fixed density `P`, `dP_tilde = 1/2 * (P dS + dS P)`.
pub fn ofx_dual_density_derivative(
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let shape = density.dim();
    if shape.0 != shape.1 || overlap_derivative.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "OFX dual-density derivative needs square density/dS matrices with the same shape, got {:?} and {:?}",
            density.dim(),
            overlap_derivative.dim()
        )));
    }
    Ok((density.dot(&overlap_derivative) + overlap_derivative.dot(&density)) * 0.5)
}

/// Dense SI Eq. 155 onsite-correction energy assembly.
///
/// The first matrix stores the off-diagonal same-atom correction
/// `P_tilde[kappa,lambda] * Lambda[kappa,lambda] * P_tilde[kappa,lambda]`.
/// The second matrix stores the rotational-invariance shell correction
/// `((2l+1) delta[kappa,lambda] - 1)/(2l+1)`
/// `* P_tilde[kappa,kappa] * Lambda[kappa,lambda] * P_tilde[lambda,lambda]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOfxEq155EnergyAssembly {
    pub offdiagonal_pair_energy_density: Array2<Real>,
    pub rotational_shell_energy_density: Array2<Real>,
    pub offdiagonal_pair_energy: Real,
    pub rotational_shell_energy: Real,
    pub total: Real,
}

/// Dense SI Eq. 159 Fock-matrix assembly for the OFX onsite correction.
///
/// The six term matrices are already scaled exactly as they appear in Eq. 159.
/// `offdiagonal_mu_center_term` and `offdiagonal_nu_center_term` are the two
/// surviving off-diagonal contractions after the duplicated scalar products in
/// the first Eq. 159 bracket are combined. The four rotational fields keep the
/// printed `1/4` bracket split explicit for auditability.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOfxEq159FockAssembly {
    pub offdiagonal_mu_center_term: Array2<Real>,
    pub offdiagonal_nu_center_term: Array2<Real>,
    pub rotational_mu_lambda_term: Array2<Real>,
    pub rotational_mu_kappa_term: Array2<Real>,
    pub rotational_nu_lambda_term: Array2<Real>,
    pub rotational_nu_kappa_term: Array2<Real>,
    pub offdiagonal_sum: Array2<Real>,
    pub rotational_sum: Array2<Real>,
    pub fock: Array2<Real>,
}

/// Static paper-to-code map for SI Eqs. 155-159.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbOfxEq155Eq159TermMapping {
    pub equation: &'static str,
    pub si_expression: &'static str,
    pub rust_field_or_function: &'static str,
    pub binary_parameter_source: &'static str,
}

/// Recovered OFX parameter metadata from the closed g-xTB binary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbOfxParameterDefaults {
    pub fock_exchange_fraction: Real,
    pub max_element: usize,
    pub max_angular: usize,
    pub onecenter_integral_channels: usize,
}

impl GxtbOfxParameterDefaults {
    /// Defaults recovered from `add_exchange` and `tblite_data_onecxints`.
    pub fn gxtb_2025_defaults() -> Self {
        Self {
            fock_exchange_fraction: GXTB_MFX_FOCK_EXCHANGE_FRACTION,
            max_element: gxtb_onecxints_data::MAX_ELEM,
            max_angular: gxtb_onecxints_data::MAX_ANGULAR,
            onecenter_integral_channels: gxtb_onecxints_data::N_CHANNELS,
        }
    }
}

/// Channel index selected by the binary `lidx` shell-pair map.
pub fn gxtb_ofx_onecenter_channel_index(lhs_angular: usize, rhs_angular: usize) -> Option<usize> {
    if lhs_angular >= gxtb_onecxints_data::MAX_ANGULAR
        || rhs_angular >= gxtb_onecxints_data::MAX_ANGULAR
    {
        return None;
    }
    let (lower, upper) = if lhs_angular <= rhs_angular {
        (lhs_angular, rhs_angular)
    } else {
        (rhs_angular, lhs_angular)
    };
    Some(gxtb_onecxints_data::LIDX[lower + gxtb_onecxints_data::MAX_ANGULAR * upper])
}

pub fn gxtb_ofx_eq155_eq159_term_mappings() -> &'static [GxtbOfxEq155Eq159TermMapping] {
    const MAPPINGS: [GxtbOfxEq155Eq159TermMapping; 6] = [
        GxtbOfxEq155Eq159TermMapping {
            equation: "SI Eq. 155",
            si_expression: "P_tilde[kappa,lambda] Lambda[kappa,lambda] P_tilde[kappa,lambda], kappa != lambda, kappa/lambda on same atom",
            rust_field_or_function: "GxtbOfxEq155EnergyAssembly::offdiagonal_pair_energy_density",
            binary_parameter_source: "Lambda = alpha * onecxints[lidx(l_kappa,l_lambda), Z]",
        },
        GxtbOfxEq155Eq159TermMapping {
            equation: "SI Eq. 155",
            si_expression: "((2l+1) delta[kappa,lambda] - 1)/(2l+1) P_tilde[kappa,kappa] Lambda[kappa,lambda] P_tilde[lambda,lambda]",
            rust_field_or_function: "GxtbOfxEq155EnergyAssembly::rotational_shell_energy_density",
            binary_parameter_source: "same one-center Lambda table; only p/d/f same-shell blocks contribute",
        },
        GxtbOfxEq155Eq159TermMapping {
            equation: "SI Eq. 156",
            si_expression: "P_tilde = 1/2 * (P S + S P)",
            rust_field_or_function: "ofx_dual_density",
            binary_parameter_source: "runtime density and AO overlap",
        },
        GxtbOfxEq155Eq159TermMapping {
            equation: "SI Eq. 159",
            si_expression: "same-atom off-diagonal mu-center contraction",
            rust_field_or_function: "GxtbOfxEq159FockAssembly::offdiagonal_mu_center_term",
            binary_parameter_source: "Lambda AO matrix expanded from onecxints and scaled by alpha",
        },
        GxtbOfxEq155Eq159TermMapping {
            equation: "SI Eq. 159",
            si_expression: "same-atom off-diagonal nu-center contraction",
            rust_field_or_function: "GxtbOfxEq159FockAssembly::offdiagonal_nu_center_term",
            binary_parameter_source: "Lambda AO matrix expanded from onecxints and scaled by alpha",
        },
        GxtbOfxEq155Eq159TermMapping {
            equation: "SI Eq. 159",
            si_expression: "rotational-invariance p/d/f shell bracket",
            rust_field_or_function: "GxtbOfxEq159FockAssembly::{rotational_mu_lambda_term, rotational_mu_kappa_term, rotational_nu_lambda_term, rotational_nu_kappa_term}",
            binary_parameter_source: "same one-center Lambda table; shell degeneracy 2l+1",
        },
    ];
    &MAPPINGS
}

/// Assemble the g-xTB OFX onsite energy from SI Eq. 155.
pub fn ofx_energy_eq155_assembly(
    basis: &BasisSet,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<GxtbOfxEq155EnergyAssembly> {
    validate_ofx_matrix_inputs(basis, "OFX Eq. 155 energy", dual_density, lambda)?;

    let shape = (basis.nao, basis.nao);
    let mut offdiagonal_pair_energy_density = Array2::zeros(shape);
    let mut rotational_shell_energy_density = Array2::zeros(shape);
    let mut offdiagonal_pair_energy = 0.0;
    let mut rotational_shell_energy = 0.0;

    for kappa in 0..basis.nao {
        for lambda_ao in 0..basis.nao {
            if kappa == lambda_ao || basis.ao2at[kappa] != basis.ao2at[lambda_ao] {
                continue;
            }
            let value = dual_density[[kappa, lambda_ao]]
                * lambda[[kappa, lambda_ao]]
                * dual_density[[kappa, lambda_ao]];
            offdiagonal_pair_energy_density[[kappa, lambda_ao]] = value;
            offdiagonal_pair_energy += value;
        }
    }

    for iat in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start + basis.nsh_at[iat];
        for ish in shell_start..shell_end {
            let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
            if angular == 0 {
                continue;
            }
            let ao_start = basis.iao_sh[ish];
            let ao_end = ao_start + basis.nao_sh[ish];
            let degeneracy = (2 * angular + 1) as Real;
            for kappa in ao_start..ao_end {
                for lambda_ao in ao_start..ao_end {
                    let delta = if kappa == lambda_ao { 1.0 } else { 0.0 };
                    let factor = (degeneracy * delta - 1.0) / degeneracy;
                    let value = factor
                        * dual_density[[kappa, kappa]]
                        * lambda[[kappa, lambda_ao]]
                        * dual_density[[lambda_ao, lambda_ao]];
                    rotational_shell_energy_density[[kappa, lambda_ao]] = value;
                    rotational_shell_energy += value;
                }
            }
        }
    }

    Ok(GxtbOfxEq155EnergyAssembly {
        offdiagonal_pair_energy_density,
        rotational_shell_energy_density,
        offdiagonal_pair_energy,
        rotational_shell_energy,
        total: offdiagonal_pair_energy + rotational_shell_energy,
    })
}

/// Directional derivative of the g-xTB OFX onsite energy from SI Eq.155.
///
/// This is the Eq.23/24 coordinate-gradient energy assembly for the OFX block
/// at fixed MO coefficients. `dual_density_derivative` contains the Eq.156
/// descriptor derivative, and `lambda_derivative` contains the coordinate
/// derivative of the one-center exchange integrals, including q-vSZP contraction
/// effects when present.
pub fn ofx_energy_eq155_directional_derivative(
    basis: &BasisSet,
    dual_density: ArrayView2<'_, Real>,
    dual_density_derivative: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
    lambda_derivative: ArrayView2<'_, Real>,
) -> Result<Real> {
    validate_ofx_matrix_inputs(basis, "OFX Eq. 155 energy derivative", dual_density, lambda)?;
    if dual_density_derivative.dim() != dual_density.dim()
        || lambda_derivative.dim() != lambda.dim()
    {
        return Err(Error::InvalidInput(format!(
            "OFX Eq.155 energy derivative needs matching shapes dual={:?} ddual={:?} lambda={:?} dlambda={:?}",
            dual_density.dim(),
            dual_density_derivative.dim(),
            lambda.dim(),
            lambda_derivative.dim()
        )));
    }

    let mut derivative = 0.0;
    for kappa in 0..basis.nao {
        for lambda_ao in 0..basis.nao {
            if kappa == lambda_ao || basis.ao2at[kappa] != basis.ao2at[lambda_ao] {
                continue;
            }
            let p = dual_density[[kappa, lambda_ao]];
            let dp = dual_density_derivative[[kappa, lambda_ao]];
            let lam = lambda[[kappa, lambda_ao]];
            let dlam = lambda_derivative[[kappa, lambda_ao]];
            if !p.is_finite() || !dp.is_finite() || !lam.is_finite() || !dlam.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "OFX Eq.155 offdiagonal derivative invalid at ({kappa},{lambda_ao}): p={p}, dp={dp}, lambda={lam}, dlambda={dlam}"
                )));
            }
            derivative += 2.0 * p * dp * lam + p * p * dlam;
        }
    }

    for iat in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start + basis.nsh_at[iat];
        for ish in shell_start..shell_end {
            let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
            if angular == 0 {
                continue;
            }
            let ao_start = basis.iao_sh[ish];
            let ao_end = ao_start + basis.nao_sh[ish];
            let degeneracy = (2 * angular + 1) as Real;
            for kappa in ao_start..ao_end {
                for lambda_ao in ao_start..ao_end {
                    let delta = if kappa == lambda_ao { 1.0 } else { 0.0 };
                    let factor = (degeneracy * delta - 1.0) / degeneracy;
                    let pk = dual_density[[kappa, kappa]];
                    let dpk = dual_density_derivative[[kappa, kappa]];
                    let pl = dual_density[[lambda_ao, lambda_ao]];
                    let dpl = dual_density_derivative[[lambda_ao, lambda_ao]];
                    let lam = lambda[[kappa, lambda_ao]];
                    let dlam = lambda_derivative[[kappa, lambda_ao]];
                    if !pk.is_finite()
                        || !dpk.is_finite()
                        || !pl.is_finite()
                        || !dpl.is_finite()
                        || !lam.is_finite()
                        || !dlam.is_finite()
                    {
                        return Err(Error::InvalidInput(format!(
                            "OFX Eq.155 rotational derivative invalid at ({kappa},{lambda_ao}): pk={pk}, dpk={dpk}, pl={pl}, dpl={dpl}, lambda={lam}, dlambda={dlam}"
                        )));
                    }
                    derivative += factor * (dpk * lam * pl + pk * dlam * pl + pk * lam * dpl);
                }
            }
        }
    }

    Ok(derivative)
}

/// Evaluate the g-xTB OFX onsite energy from SI Eq. 155.
///
/// `dual_density` is `P_tilde` from SI Eq. 156. `lambda` is the AO-resolved
/// onsite exchange integral matrix
/// `Lambda_A,kappa,lambda = alpha * (kappa lambda | f_FX | kappa lambda)`;
/// callers are expected to provide values only for atom-local AO pairs. This
/// helper deliberately keeps integral generation separate from the energy
/// assembly, because the binary `get_kfock` path stores the one-center
/// integrals in constructor-owned data recovered separately from the paper
/// expression.
pub fn ofx_energy_from_dual_density(
    basis: &BasisSet,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<Real> {
    Ok(ofx_energy_eq155_assembly(basis, dual_density, lambda)?.total)
}

/// One-center exchange integral `Lambda0` from the recovered x64 table.
///
/// g-xTB SI Sec. 1.16 defines `Lambda_A,kappa,lambda =
/// alpha * (kappa lambda | f_FX | kappa lambda)`. The unscaled integral table
/// comes from the closed `tblite_data_onecxints::onecxints` object; the
/// accompanying `lidx` map selects one of ten shell-pair channels for angular
/// momenta `s,p,d,f`.
pub fn gxtb_onecenter_exchange_integral(
    atomic_number: usize,
    lhs_angular: usize,
    rhs_angular: usize,
) -> Option<Real> {
    if atomic_number == 0
        || atomic_number > gxtb_onecxints_data::MAX_ELEM
        || lhs_angular >= gxtb_onecxints_data::MAX_ANGULAR
        || rhs_angular >= gxtb_onecxints_data::MAX_ANGULAR
    {
        return None;
    }
    let (lower, upper) = if lhs_angular <= rhs_angular {
        (lhs_angular, rhs_angular)
    } else {
        (rhs_angular, lhs_angular)
    };
    let channel = gxtb_onecxints_data::LIDX[lower + gxtb_onecxints_data::MAX_ANGULAR * upper];
    gxtb_onecxints_data::ONECENTER_EXCHANGE_INTEGRALS
        .get(atomic_number - 1)
        .and_then(|row| row.get(channel))
        .copied()
}

/// Build `new_exchange_fock` one-center exchange tensor slot `0x208`.
///
/// The x86_64 `add_exchange` path calls `get_onecenter_exchange_ints` before
/// `new_exchange_fock`; the constructor then copies that rank-3 descriptor into
/// object slot `0x208`. The recovered descriptor layout is
/// `(local inner shell, local outer shell, atom)`, and the values are the raw
/// unscaled one-center exchange integrals `Lambda0[Z,l_inner,l_outer]`. The
/// later AO `Lambda` builder applies the SI Eq. 155 Fock-exchange fraction
/// separately.
pub fn gxtb_fock_onecenter_exchange_tensor_from_tables(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Array3<Real>> {
    let (max_shells, nat) = validate_gxtb_fock_onecenter_tensor_inputs(structure, basis)?;

    let mut shell_angular = Vec::with_capacity(basis.nsh);
    for ish in 0..basis.nsh {
        shell_angular.push(shell_angular_from_ao_count(basis.nao_sh[ish], ish)?);
    }

    let mut tensor = Array3::zeros((max_shells, max_shells, nat));
    for atom in 0..nat {
        let z = structure.elements[atom].atomic_number() as usize;
        let shell_start = basis.ish_at[atom];
        for local_outer in 0..basis.nsh_at[atom] {
            let outer_shell = shell_start + local_outer;
            let outer_l = shell_angular[outer_shell];
            for local_inner in 0..basis.nsh_at[atom] {
                let inner_shell = shell_start + local_inner;
                let inner_l = shell_angular[inner_shell];
                let value = gxtb_onecenter_exchange_integral(z, inner_l, outer_l).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB one-center exchange slot 0x208 table does not cover atom {atom} with Z={z}, l_inner={inner_l}, l_outer={outer_l}"
                    ))
                })?;
                tensor[[local_inner, local_outer, atom]] = value;
            }
        }
    }

    Ok(tensor)
}

/// Build the AO-resolved OFX `Lambda` matrix from the recovered one-center table.
///
/// The returned matrix is already scaled by the base Fock-exchange fraction
/// `alpha`, matching SI Eq. 155. Values are filled only for AO pairs on the
/// same atom; off-atom entries remain zero.
pub fn gxtb_ofx_lambda_from_onecenter_table(
    structure: &Structure,
    basis: &BasisSet,
    fock_exchange_fraction: Real,
) -> Result<Array2<Real>> {
    validate_gxtb_ofx_lambda_inputs(structure, basis, fock_exchange_fraction)?;

    let mut shell_angular = Vec::with_capacity(basis.nsh);
    for ish in 0..basis.nsh {
        shell_angular.push(shell_angular_from_ao_count(basis.nao_sh[ish], ish)?);
    }

    let mut lambda = Array2::zeros((basis.nao, basis.nao));
    for mu in 0..basis.nao {
        let atom_mu = basis.ao2at[mu];
        let shell_mu = basis.ao2sh[mu];
        let z = structure.elements[atom_mu].atomic_number() as usize;
        for nu in 0..basis.nao {
            if basis.ao2at[nu] != atom_mu {
                continue;
            }
            let shell_nu = basis.ao2sh[nu];
            let value = gxtb_onecenter_exchange_integral(
                z,
                shell_angular[shell_mu],
                shell_angular[shell_nu],
            )
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB OFX one-center exchange table does not cover Z={z}, l={} and l={}",
                    shell_angular[shell_mu], shell_angular[shell_nu]
                ))
            })?;
            lambda[[mu, nu]] = fock_exchange_fraction * value;
        }
    }

    Ok(lambda)
}

/// Assemble the g-xTB OFX Fock matrix from SI Eq. 159.
pub fn ofx_fock_matrix_eq159_assembly(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<GxtbOfxEq159FockAssembly> {
    validate_ofx_matrix_inputs(basis, "OFX Eq. 159 Fock", dual_density, lambda)?;
    let shape = (basis.nao, basis.nao);
    if overlap.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "OFX Eq. 159 Fock needs overlap matrix with shape {:?}, got {:?}",
            shape,
            overlap.dim()
        )));
    }

    let mut offdiagonal_mu_center_term = Array2::zeros(shape);
    let mut offdiagonal_nu_center_term = Array2::zeros(shape);
    let mut rotational_mu_lambda_term = Array2::zeros(shape);
    let mut rotational_mu_kappa_term = Array2::zeros(shape);
    let mut rotational_nu_lambda_term = Array2::zeros(shape);
    let mut rotational_nu_kappa_term = Array2::zeros(shape);

    for mu in 0..basis.nao {
        for nu in 0..basis.nao {
            for lambda_ao in 0..basis.nao {
                if lambda_ao == mu || basis.ao2at[lambda_ao] != basis.ao2at[mu] {
                    continue;
                }
                offdiagonal_mu_center_term[[mu, nu]] += overlap[[nu, lambda_ao]]
                    * lambda[[mu, lambda_ao]]
                    * dual_density[[mu, lambda_ao]];
            }

            for kappa in 0..basis.nao {
                if kappa == nu || basis.ao2at[kappa] != basis.ao2at[nu] {
                    continue;
                }
                offdiagonal_nu_center_term[[mu, nu]] += overlap[[kappa, mu]]
                    * lambda[[kappa, nu]]
                    * dual_density[[kappa, nu]];
            }

            for iat in 0..basis.nsh_at.len() {
                let shell_start = basis.ish_at[iat];
                let shell_end = shell_start + basis.nsh_at[iat];
                for ish in shell_start..shell_end {
                    let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
                    if angular == 0 {
                        continue;
                    }
                    let ao_start = basis.iao_sh[ish];
                    let ao_end = ao_start + basis.nao_sh[ish];

                    if (ao_start..ao_end).contains(&mu) {
                        for lambda_ao in ao_start..ao_end {
                            rotational_mu_lambda_term[[mu, nu]] += 0.5
                                * overlap[[nu, mu]]
                                * ofx_rotational_factor(angular, mu, lambda_ao)
                                * lambda[[mu, lambda_ao]]
                                * dual_density[[lambda_ao, lambda_ao]];
                        }
                        for kappa in ao_start..ao_end {
                            rotational_mu_kappa_term[[mu, nu]] += 0.5
                                * dual_density[[kappa, kappa]]
                                * ofx_rotational_factor(angular, kappa, mu)
                                * lambda[[kappa, mu]]
                                * overlap[[nu, mu]];
                        }
                    }

                    if (ao_start..ao_end).contains(&nu) {
                        for lambda_ao in ao_start..ao_end {
                            rotational_nu_lambda_term[[mu, nu]] += 0.5
                                * overlap[[nu, mu]]
                                * ofx_rotational_factor(angular, nu, lambda_ao)
                                * lambda[[nu, lambda_ao]]
                                * dual_density[[lambda_ao, lambda_ao]];
                        }
                        for kappa in ao_start..ao_end {
                            rotational_nu_kappa_term[[mu, nu]] += 0.5
                                * dual_density[[kappa, kappa]]
                                * ofx_rotational_factor(angular, kappa, nu)
                                * lambda[[kappa, nu]]
                                * overlap[[nu, mu]];
                        }
                    }
                }
            }
        }
    }

    let offdiagonal_sum = &offdiagonal_mu_center_term + &offdiagonal_nu_center_term;
    let rotational_sum = &(&rotational_mu_lambda_term + &rotational_mu_kappa_term)
        + &(&rotational_nu_lambda_term + &rotational_nu_kappa_term);
    let fock = &offdiagonal_sum + &rotational_sum;

    Ok(GxtbOfxEq159FockAssembly {
        offdiagonal_mu_center_term,
        offdiagonal_nu_center_term,
        rotational_mu_lambda_term,
        rotational_mu_kappa_term,
        rotational_nu_lambda_term,
        rotational_nu_kappa_term,
        offdiagonal_sum,
        rotational_sum,
        fock,
    })
}

/// Build the g-xTB OFX Fock matrix from SI Eq. 159.
///
/// `dual_density` is `P_tilde` from SI Eq. 156, and `lambda` is the
/// AO-resolved onsite exchange integral matrix from SI Eq. 155. This routine
/// assembles only the paper-level OFX contribution; construction of the
/// one-center exchange-integral `Lambda` matrix remains a separate
/// decompile/source-backed step.
pub fn ofx_fock_from_dual_density(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    Ok(ofx_fock_matrix_eq159_assembly(basis, overlap, dual_density, lambda)?.fock)
}

/// Build the exchange-oriented OFX Fock response implied by SI Eq. 155.
///
/// For the TDA `A` and `B` permutations the trial density is not symmetric.
/// Differentiating the literal off-diagonal Eq. 155 product
/// `sum P_tilde[k,l] Lambda[k,l] P_tilde[k,l]` keeps the same dual-density
/// index order. `A` evaluates this derivative on `C_j C_b^T`; `B` evaluates it
/// independently on `C_b C_j^T`. Their sum recovers Eq. 159 on the symmetric
/// physical direction.
///
/// Source: rendered g-xTB SI page 79, Eq. 155, together with the onsite
/// exchange-integral construction in Dominguez et al., arXiv:1302.3362,
/// Appendix A, Eqs. A5-A9. This separately named helper pins the response
/// interpretation; it deliberately shares the Eq. 159 assembly because the
/// latter is the algebraic derivative of Eq. 155 before imposing symmetry.
pub fn ofx_fock_from_oriented_dual_density_eq155(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    ofx_fock_from_dual_density(basis, overlap, dual_density, lambda)
}

/// AO-space onsite Fock-exchange correction for the SCF dense-Fock hook.
///
/// This is the production boundary for SI Eqs. 155, 156, and 159. `Lambda`
/// comes from the recovered one-center exchange table and is already scaled by
/// the g-xTB Fock-exchange fraction `alpha`. The separate onsite-RI/BO branch
/// visible in decompiled `get_kfock` is not part of this object.
#[derive(Debug, Clone)]
pub struct GxtbOfxDenseFock {
    lambda: Array2<Real>,
}

impl GxtbOfxDenseFock {
    pub fn from_lambda(lambda: Array2<Real>) -> Result<Self> {
        if lambda.nrows() == 0 || lambda.nrows() != lambda.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda must be non-empty and square, got {:?}",
                lambda.dim()
            )));
        }
        Ok(Self { lambda })
    }

    /// Build dense onsite Fock exchange from the recovered one-center table.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        fock_exchange_fraction: Real,
    ) -> Result<Self> {
        let lambda =
            gxtb_ofx_lambda_from_onecenter_table(structure, basis, fock_exchange_fraction)?;
        Self::from_lambda(lambda)
    }

    /// Build dense onsite Fock exchange with recovered g-xTB defaults.
    ///
    /// The x64 `add_exchange` constructor passes `alpha = 0.15`; the same
    /// scalar scales the SI Eq. 155 one-center `Lambda` table.
    pub fn from_gxtb_tables_with_gxtb_defaults(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        Self::from_gxtb_tables(structure, basis, GXTB_MFX_FOCK_EXCHANGE_FRACTION)
    }

    pub fn lambda(&self) -> ArrayView2<'_, Real> {
        self.lambda.view()
    }

    fn validate_input(&self, input: DenseFockInput<'_>, fock_len: Option<usize>) -> Result<()> {
        let nao = self.lambda.nrows();
        if input.basis.nao() != nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda has {nao} AOs but basis has {}",
                input.basis.nao()
            )));
        }
        if input.structure.natoms != input.basis.nsh_at.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
                input.structure.natoms,
                input.basis.nsh_at.len()
            )));
        }
        if input.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX overlap shape {:?} does not match Lambda shape {:?}",
                input.overlap.dim(),
                self.lambda.dim()
            )));
        }
        if input.nspin > input.density.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX input requests {} spin channels but only {} density matrices are available",
                input.nspin,
                input.density.len()
            )));
        }
        if let Some(fock_len) = fock_len {
            if input.nspin > fock_len {
                return Err(Error::InvalidInput(format!(
                    "g-xTB OFX input requests {} spin channels but only {fock_len} Fock matrices are available",
                    input.nspin
                )));
            }
        }
        for spin in 0..input.nspin {
            if input.density[spin].dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB OFX density channel {spin} shape {:?} does not match Lambda shape {:?}",
                    input.density[spin].dim(),
                    self.lambda.dim()
                )));
            }
        }
        Ok(())
    }
}

impl DenseFockContribution for GxtbOfxDenseFock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.validate_input(input, Some(fock.len()))?;
        for spin in 0..input.nspin {
            if fock[spin].dim() != self.lambda.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB OFX Fock channel {spin} shape {:?} does not match Lambda shape {:?}",
                    fock[spin].dim(),
                    self.lambda.dim()
                )));
            }
        }

        for spin in 0..input.nspin {
            let dual_density = ofx_dual_density(input.overlap.view(), input.density[spin].view())?;
            let delta = ofx_fock_from_dual_density(
                input.basis,
                input.overlap.view(),
                dual_density.view(),
                self.lambda.view(),
            )?;
            fock[spin] += &delta;
        }
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.validate_input(input, None)?;
        let mut energy = 0.0;
        for spin in 0..input.nspin {
            let dual_density = ofx_dual_density(input.overlap.view(), input.density[spin].view())?;
            energy +=
                ofx_energy_from_dual_density(input.basis, dual_density.view(), self.lambda.view())?;
        }
        Ok(energy)
    }
}
