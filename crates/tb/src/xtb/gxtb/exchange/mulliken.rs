use super::*;
use crate::xtb::gxtb::support::shell_hardness_from_table;

/// Mulliken-approximated exchange Fock contribution.
pub use super::dense_fock::MullikenFock as Fock;

/// Global parameters for the g-xTB range-separated Mulliken Fock kernel.
///
/// SI Eq. 149 uses the base Fock fraction `alpha`, range-separation steepness
/// `omega`, and exponential screening constants `k_MFX,1` and `k_MFX,2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kernel {
    pub fock_exchange_fraction: Real,
    pub range_separation: Real,
    pub screening_intercept: Real,
    pub screening_reference_distance_slope: Real,
    pub radial_power: Real,
}

/// Atom-ordered Fock-exchange constructor tables recovered from `add_exchange`.
///
/// The x86_64 and ARM64 constructor slices copy `pa_fock_cscale[Z]` and
/// `pa_fock_crad[Z]` for the structure's atom order immediately before calling
/// `new_exchange_fock`. These arrays are part of the dense exchange object
/// state used by the MFX/OFX implementation. Their exact downstream role in
/// `R0_AB`, screening, and onsite exchange remains decompile-gated, so this
/// type deliberately only materializes the binary-observed atom arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbMfxAtomParameters {
    coefficient_scale: Vec<Real>,
    coefficient_radius: Vec<Real>,
}

impl GxtbMfxAtomParameters {
    pub fn len(&self) -> usize {
        self.coefficient_scale.len()
    }

    pub fn is_empty(&self) -> bool {
        self.coefficient_scale.is_empty()
    }

    pub fn coefficient_scale(&self) -> &[Real] {
        &self.coefficient_scale
    }

    pub fn coefficient_radius(&self) -> &[Real] {
        &self.coefficient_radius
    }
}

impl Kernel {
    /// Use the recovered finite g-xTB kernel defaults in the SI Eq. 149 form.
    ///
    /// The pinned x86_64 executable (SHA-256
    /// `1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26`)
    /// supplies intercept `-0.2960502355`, slope `0.018511538388678535`,
    /// and radial power `1.0`. `new_exchange_fock` stores these in object
    /// slots `0x318`, `0x320`, and `0x328`, respectively. The finite
    /// `get_gmulliken_0d` evaluates `exp(-(intercept + slope * R0_AB) * R_AB)`.
    /// The last slot is the radial power, not a second screening coefficient.
    ///
    /// For the recovered Li/C tables the exponent coefficient is negative,
    /// so this finite binary kernel has an exponential tail. Its bulk lattice
    /// extension is owned by `exchange::periodic`; molecular binary parity
    /// does not establish parity of that extension with the released 3D writer.
    pub fn gxtb_2025_defaults() -> Self {
        Self::with_gxtb_2025_range_defaults(
            GXTB_MFX_SCREENING_INTERCEPT,
            GXTB_MFX_SCREENING_REFERENCE_DISTANCE_SLOPE,
            GXTB_MFX_RADIAL_POWER,
        )
    }

    /// Use the recovered g-xTB range defaults and explicit SI Eq. 149 screening constants.
    ///
    /// The x86_64 `add_exchange` constructor passes three final scalar
    /// arguments at `.rodata+0x1440`, `.rodata+0x1448`, and `.rodata+0x1450`
    /// with values `0.15`, `0.2`, and `0.85`. `new_exchange_fock` stores them
    /// in object slots `0x30`, `0x38`, and `0x40`; the scalar
    /// `get_gmulliken_0d` path then evaluates
    /// `alpha + (1 - alpha) * erf(omega * R_AB)`, matching SI Eq. 149.
    pub fn with_gxtb_2025_range_defaults(
        screening_intercept: Real,
        screening_reference_distance_slope: Real,
        radial_power: Real,
    ) -> Self {
        Self {
            fock_exchange_fraction: GXTB_MFX_FOCK_EXCHANGE_FRACTION,
            range_separation: GXTB_MFX_RANGE_SEPARATION,
            screening_intercept,
            screening_reference_distance_slope,
            radial_power,
        }
    }

    fn validate(self) -> Result<()> {
        if !self.fock_exchange_fraction.is_finite()
            || self.fock_exchange_fraction < 0.0
            || self.fock_exchange_fraction > 1.0
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX alpha must be finite and in [0, 1], got {}",
                self.fock_exchange_fraction
            )));
        }
        if !self.range_separation.is_finite() || self.range_separation < 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX omega must be finite and non-negative, got {}",
                self.range_separation
            )));
        }
        if !self.screening_intercept.is_finite()
            || !self.screening_reference_distance_slope.is_finite()
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX screening constants must be finite, got intercept={} and reference-distance slope={}",
                self.screening_intercept, self.screening_reference_distance_slope
            )));
        }
        if !self.radial_power.is_finite() || self.radial_power <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX radial power must be finite and positive, got {}",
                self.radial_power
            )));
        }
        Ok(())
    }
}

/// Universal interpolation formula from g-xTB SI Eq. 150.
pub fn mfx_average(x: Real, y: Real, xi: Real) -> Real {
    2.0_f64.powf(xi - 1.0) * (x * y).powf(0.5 * xi) / (x + y).powf(xi - 1.0)
}

/// Fock-exchange shell Hubbard accessor recovered from
/// `get_shell_hardness_exchange`.
///
/// The x86_64 object shows this helper returning
/// `pa_hubbard_parameter[Z] * ps_fock_shell_hubbard[Z,l]`.
pub fn gxtb_mfx_shell_hardness(atomic_number: usize, shell: usize) -> Option<Real> {
    shell_hardness_from_table(
        atomic_number,
        shell,
        &gxtb_xtb_param_data::FOCK_SHELL_HUBBARD,
    )
}

/// Fock-exchange generalized-average exponent accessor recovered from
/// `get_exchange_averaging_exponents`.
pub fn gxtb_mfx_average_exponent(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_mfx_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::FOCK_AVERAGE_EXPONENT[z0][shell])
}

/// Atom-wise `pa_fock_cscale` accessor recovered from `add_exchange`.
pub fn gxtb_mfx_coefficient_scale(atomic_number: usize) -> Option<Real> {
    let z0 = gxtb_mfx_element_index(atomic_number)?;
    Some(gxtb_xtb_param_data::FOCK_COEFFICIENT_SCALE[z0])
}

/// Atom-wise `pa_fock_crad` accessor recovered from `add_exchange`.
pub fn gxtb_mfx_coefficient_radius(atomic_number: usize) -> Option<Real> {
    let z0 = gxtb_mfx_element_index(atomic_number)?;
    Some(gxtb_xtb_param_data::FOCK_COEFFICIENT_RADIUS[z0])
}

/// Materialize the atom-ordered `pa_fock_cscale`/`pa_fock_crad` arrays.
///
/// In the closed `add_exchange` constructor these arrays are copied in structure
/// atom order and passed to `new_exchange_fock` alongside the shell Hubbard,
/// shell averaging exponent, off-diagonal angular, and charge-exchange scale
/// tables. Keeping this as a typed Rust object lets the next field-trace step
/// attach the arrays to the exact MFX/OFX object slots without raw pointer
/// translation entering production code.
pub fn gxtb_mfx_atom_parameters_from_tables(
    structure: &Structure,
) -> Result<GxtbMfxAtomParameters> {
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX atom table materialization needs {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }

    let mut coefficient_scale = Vec::with_capacity(structure.natoms);
    let mut coefficient_radius = Vec::with_capacity(structure.natoms);
    for (iat, element) in structure.elements.iter().enumerate() {
        let z = element.atomic_number() as usize;
        let scale = gxtb_mfx_coefficient_scale(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX coefficient scale table does not cover atom {iat} with Z={z}"
            ))
        })?;
        let radius = gxtb_mfx_coefficient_radius(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX coefficient radius table does not cover atom {iat} with Z={z}"
            ))
        })?;
        coefficient_scale.push(scale);
        coefficient_radius.push(radius);
    }

    Ok(GxtbMfxAtomParameters {
        coefficient_scale,
        coefficient_radius,
    })
}

/// Build the x64 `get_offdiagonal_exchange_scaling` atom-shell descriptor.
///
/// `add_exchange` calls `get_offdiagonal_exchange_scaling` immediately before
/// `new_exchange_fock`. The decompiled helper allocates a rank-2 descriptor
/// with first index = local shell on the atom and second index = atom, fills it
/// from the global `pg_fock_offdiag_l[l]` table, and leaves unused local-shell
/// slots at zero. `new_exchange_fock` later combines this descriptor with a
/// geometric average callback while constructing the onsite-RI exchange tensor.
pub fn gxtb_fock_offdiagonal_scaling_by_atom_shell(basis: &BasisSet) -> Result<Array2<Real>> {
    gxtb_fock_shell_scaling_by_atom_shell(
        basis,
        &gxtb_xtb_param_data::FOCK_OFFDIAGONAL_ANGULAR_SCALE,
        "pg_fock_offdiag_l",
    )
}

/// Build the x64 `get_charge_exchange_fraction_scaling` atom-shell descriptor.
///
/// This is the same local-shell-by-atom descriptor layout as
/// `get_offdiagonal_exchange_scaling`, but populated from `pg_fock_kq[l]`. The
/// descriptor is passed through `new_exchange_fock` and becomes part of the
/// decompiled onsite exchange / bond-order correction `get_kfock` state.
pub fn gxtb_fock_charge_exchange_scaling_by_atom_shell(basis: &BasisSet) -> Result<Array2<Real>> {
    gxtb_fock_shell_scaling_by_atom_shell(
        basis,
        &gxtb_xtb_param_data::FOCK_CHARGE_EXCHANGE_SCALE,
        "pg_fock_kq",
    )
}

/// Build `new_exchange_fock` onsite-RI tensor slot `0x288` from x64 tables.
///
/// The constructor allocates a rank-4 tensor with extents
/// `(max_local_shells, max_local_shells, nat, nat)`. Its write strides show
/// indices ordered as `(local shell on atom B, local shell on atom A, atom B,
/// atom A)`. The values are the geometric average of the
/// `get_offdiagonal_exchange_scaling` descriptor entries built from
/// `pg_fock_offdiag_l`; unused atom-local shell slots remain zero because the
/// decompiled constructor zeroes the whole descriptor before filling only
/// active local-shell ranges.
pub fn gxtb_fock_onsite_ri_scaling_tensor_from_tables(basis: &BasisSet) -> Result<Array4<Real>> {
    let offdiagonal = gxtb_fock_offdiagonal_scaling_by_atom_shell(basis)?;
    gxtb_fock_onsite_ri_scaling_tensor(basis, offdiagonal.view())
}

/// Build `new_exchange_fock` onsite-FX tensor slot `0x178` from x64 tables.
///
/// The recovered constructor fills this rank-4 tensor with the generalized
/// average from SI Eq. 150 over the shell hardness descriptor produced by
/// `get_shell_hardness_exchange`. The averaging exponent for each shell pair is
/// the `max` of the two `get_exchange_averaging_exponents` entries. The layout
/// matches slot `0x288`: `(local shell on atom B, local shell on atom A,
/// atom B, atom A)`, with unused atom-local shell slots left at zero.
pub fn gxtb_fock_onsite_fx_scaling_tensor_from_tables(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Array4<Real>> {
    let (shell_hardness, average_exponent) = gxtb_fock_shell_hardness_tables(structure, basis)?;
    gxtb_fock_onsite_fx_scaling_tensor(basis, shell_hardness.view(), average_exponent.view())
}

/// Build the onsite-FX scaling tensor from explicit atom-shell descriptors.
pub fn gxtb_fock_onsite_fx_scaling_tensor(
    basis: &BasisSet,
    shell_hardness: ArrayView2<'_, Real>,
    average_exponent: ArrayView2<'_, Real>,
) -> Result<Array4<Real>> {
    let (max_shells, nat) =
        validate_gxtb_fock_atom_shell_descriptor(basis, shell_hardness, "slot 0x178 hardness")?;
    validate_gxtb_fock_atom_shell_descriptor(basis, average_exponent, "slot 0x178 exponent")?;
    let mut tensor = Array4::zeros((max_shells, max_shells, nat, nat));

    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            let hardness_a = shell_hardness[[local_a, atom_a]];
            validate_positive_fock_hardness(hardness_a, "atom A", atom_a, local_a)?;
            let xi_a = average_exponent[[local_a, atom_a]];
            validate_fock_average_exponent(xi_a, "atom A", atom_a, local_a)?;
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    let hardness_b = shell_hardness[[local_b, atom_b]];
                    validate_positive_fock_hardness(hardness_b, "atom B", atom_b, local_b)?;
                    let xi_b = average_exponent[[local_b, atom_b]];
                    validate_fock_average_exponent(xi_b, "atom B", atom_b, local_b)?;
                    let xi = mfx_pair_average_exponent(xi_b, xi_a)?;
                    let value = mfx_average(hardness_b, hardness_a, xi);
                    if !value.is_finite() || value <= 0.0 {
                        return Err(Error::Numerical(format!(
                            "g-xTB onsite-FX slot 0x178 generalized average ({local_b}, {local_a}, {atom_b}, {atom_a}) is invalid: {value}"
                        )));
                    }
                    tensor[[local_b, local_a, atom_b, atom_a]] = value;
                }
            }
        }
    }

    Ok(tensor)
}

/// Build the onsite-RI scaling tensor from an explicit atom-shell descriptor.
pub fn gxtb_fock_onsite_ri_scaling_tensor(
    basis: &BasisSet,
    offdiagonal_scaling: ArrayView2<'_, Real>,
) -> Result<Array4<Real>> {
    let (max_shells, nat) =
        validate_gxtb_fock_atom_shell_descriptor(basis, offdiagonal_scaling, "slot 0x288")?;
    let mut tensor = Array4::zeros((max_shells, max_shells, nat, nat));

    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            let scale_a = offdiagonal_scaling[[local_a, atom_a]];
            validate_nonnegative_fock_scale(scale_a, "atom A", atom_a, local_a)?;
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    let scale_b = offdiagonal_scaling[[local_b, atom_b]];
                    validate_nonnegative_fock_scale(scale_b, "atom B", atom_b, local_b)?;
                    tensor[[local_b, local_a, atom_b, atom_a]] =
                        geometric_average(scale_b, scale_a);
                }
            }
        }
    }

    Ok(tensor)
}

/// Materialize the g-xTB MFX reference-distance matrix for SI Eq. 149.
///
/// SI Eq. 149 defines `R0_AB` as the pairwise reference interatomic distances
/// originally used for D3 damping. The x86_64 `add_exchange` constructor fills
/// the matrix from `mctc_data_vdwrad::get_vdw_rad_pair_num`, then multiplies
/// the returned pair radius by the `aatoau` literal
/// `1.8897261246204404` and by an arithmetic average of `pa_rvdw_scale`:
/// `R0_AB = vdwrad_pair(Z_A,Z_B) * aatoau * (s_A + s_B) / 2`.
pub fn gxtb_mfx_reference_distances_from_tables(structure: &Structure) -> Result<Array2<Real>> {
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX reference distances need {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }

    let atomic_numbers: Vec<usize> =
        structure.elements.iter().map(|element| element.atomic_number() as usize).collect();
    let scales = atomic_numbers
        .iter()
        .map(|&z| gxtb_mfx_rvdw_scale(z))
        .collect::<Result<Vec<_>>>()?;
    let mut reference_distances = Array2::zeros((structure.natoms, structure.natoms));
    // Entry (A, B) is evaluated as (max, min), the order of the serial
    // lower-triangle sweep that mirrored it.
    crate::parallel::fill_rows::<Error>(&mut reference_distances, PAIR_TABLE_ELEMENTS_PER_WORKER, |row, values| {
        for (col, value) in values.iter_mut().enumerate() {
            let (iat, jat) = if col <= row { (row, col) } else { (col, row) };
            let pair_radius = gxtb_mfx_vdw_pair_radius(atomic_numbers[iat], atomic_numbers[jat])?;
            *value = pair_radius * MCTC_BOHR_PER_ANGSTROM * arithmetic_average(scales[iat], scales[jat]);
        }
        Ok(())
    })?;

    Ok(reference_distances)
}

/// Pair-table entries (table lookups, a few ns each) per worker.
const PAIR_TABLE_ELEMENTS_PER_WORKER: usize = 16_384;
/// MFX shell-pair kernels (erf, exp and three powf each) per worker.
const MFX_PAIR_KERNELS_PER_WORKER: usize = 1_024;

fn gxtb_bocorr_pair_matrix(
    atom_parameters: &GxtbMfxAtomParameters,
    values: &[Real],
    combine: impl Fn(Real, Real) -> Real + Sync,
) -> Result<Array2<Real>> {
    validate_bocorr_atom_parameters(atom_parameters)?;
    let nat = atom_parameters.len();
    debug_assert_eq!(values.len(), nat);
    let mut matrix = Array2::zeros((nat, nat));
    // (max, min) order, as the serial lower-triangle sweep combined them.
    crate::parallel::fill_rows::<Error>(&mut matrix, PAIR_TABLE_ELEMENTS_PER_WORKER, |row, out| {
        for (col, value) in out.iter_mut().enumerate() {
            *value = if col <= row {
                combine(values[row], values[col])
            } else {
                combine(values[col], values[row])
            };
        }
        Ok(())
    })?;
    Ok(matrix)
}

/// Build the BO-correction pair-strength matrix from recovered constructor tables.
///
/// The x86_64 `add_exchange` constructor copies atom-ordered
/// `pa_fock_cscale` into the `arg_50h` descriptor and passes an average selector
/// created from `__NLITPACK_39 = 0`. The decompiled
/// `tblite_utils_average::new_average` maps selector `0` to the arithmetic
/// average, and `new_exchange_fock` stores the resulting nat x nat matrix in
/// slot `0x3f0`, which `get_gbocorr_0d` later multiplies by `0.5*(1+erf(...))`.
pub fn gxtb_bocorr_pair_strength_from_atom_parameters(
    atom_parameters: &GxtbMfxAtomParameters,
) -> Result<Array2<Real>> {
    gxtb_bocorr_pair_matrix(
        atom_parameters,
        atom_parameters.coefficient_scale(),
        arithmetic_average,
    )
}

/// Build the BO-correction pair-radius matrix from recovered constructor tables.
///
/// The x86_64 `add_exchange` constructor copies atom-ordered `pa_fock_crad`
/// into the `arg_68h` descriptor and passes an average selector created from
/// `__NLITPACK_41 = 1`. `tblite_utils_average::new_average` maps selector `1`
/// to the geometric average, and `new_exchange_fock` stores the nat x nat matrix
/// in slot `0x458`. The optimized finite BO worker uses this matrix as the
/// reference radius in `crad_AB - R_AB`; the D3/MFX `R0_AB` matrix is the
/// damping divisor.
pub fn gxtb_bocorr_pair_radius_from_atom_parameters(
    atom_parameters: &GxtbMfxAtomParameters,
) -> Result<Array2<Real>> {
    gxtb_bocorr_pair_matrix(
        atom_parameters,
        atom_parameters.coefficient_radius(),
        geometric_average,
    )
}

/// Compatibility alias for earlier recovery code that called `pa_fock_crad` a width.
pub fn gxtb_bocorr_pair_width_from_atom_parameters(
    atom_parameters: &GxtbMfxAtomParameters,
) -> Result<Array2<Real>> {
    gxtb_bocorr_pair_radius_from_atom_parameters(atom_parameters)
}

/// Build the finite-system g-xTB BO-correction damping matrix from recovered tables.
///
/// This is the table-backed wrapper around the decompiled `get_gbocorr_0d`
/// branch: `strength_AB` is arithmetic-averaged `pa_fock_cscale`, `crad_AB` is
/// geometric-averaged `pa_fock_crad`, `R0_AB` comes from the SI Eq. 149 D3/MFX
/// reference-distance construction, and the erf scalar is the constructor
/// payload stored in `new_exchange_fock` slot `0x450` on x64 (`+0x3e0` in the
/// ARM64 fixture).
pub fn gxtb_bocorr_damping_matrix_from_tables(structure: &Structure) -> Result<Array2<Real>> {
    if structure.positions.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction needs {} positions, got {}",
            structure.natoms,
            structure.positions.len()
        )));
    }

    let mut positions = Array2::zeros((structure.natoms, 3));
    for (iat, position) in structure.positions.iter().enumerate() {
        positions[[iat, 0]] = position.x;
        positions[[iat, 1]] = position.y;
        positions[[iat, 2]] = position.z;
    }

    let damping_widths = gxtb_mfx_reference_distances_from_tables(structure)?;
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(structure)?;
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?;
    let pair_radius = gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)?;

    gxtb_bocorr_damping_matrix(
        positions.view(),
        pair_radius.view(),
        pair_strength.view(),
        damping_widths.view(),
        GXTB_BOCORR_DAMPING_STEEPNESS,
    )
}

/// Build the periodic-image g-xTB BO-correction damping matrix from recovered tables.
///
/// This is an explicit-image pair-kernel building block, not the current x64
/// periodic branch. The reviewed x64 `get_bocorr_kmatrix_.a` dispatches to
/// `get_gbocorr_3d_` for periodic flags, but the optimized callee currently
/// zeroes the output descriptor.
pub fn gxtb_bocorr_damping_matrix_periodic_images_from_tables(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if structure.positions.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction needs {} positions, got {}",
            structure.natoms,
            structure.positions.len()
        )));
    }

    let mut positions = Array2::zeros((structure.natoms, 3));
    for (iat, position) in structure.positions.iter().enumerate() {
        positions[[iat, 0]] = position.x;
        positions[[iat, 1]] = position.y;
        positions[[iat, 2]] = position.z;
    }

    let damping_widths = gxtb_mfx_reference_distances_from_tables(structure)?;
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(structure)?;
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?;
    let pair_radius = gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)?;

    gxtb_bocorr_damping_matrix_periodic_images(
        positions.view(),
        translations,
        pair_radius.view(),
        pair_strength.view(),
        damping_widths.view(),
        GXTB_BOCORR_DAMPING_STEEPNESS,
    )
}

/// Current-binary periodic g-xTB BO-correction scale matrix.
///
/// The reviewed x64 periodic branch of `get_bocorr_kmatrix` dispatches to
/// `get_gbocorr_3d_`, whose optimized body zeroes the result descriptor instead
/// of evaluating the finite `get_gbocorr_0d` damping formula. Address-level
/// provenance remains under `gxtb::audit::binary::exchange`; production owns
/// only the validated zero-matrix semantics.
pub fn gxtb_bocorr_periodic_kmatrix(structure: &Structure) -> Result<Array2<Real>> {
    if structure.positions.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction binary branch needs {} positions, got {}",
            structure.natoms,
            structure.positions.len()
        )));
    }

    Ok(Array2::zeros((structure.natoms, structure.natoms)))
}

/// Build the decompiled g-xTB BO-correction damping matrix.
///
/// The x64 `get_bocorr_kmatrix` path dispatches to `get_gbocorr_0d` for finite
/// systems. The outlined loop computes, for each off-diagonal atom pair,
/// `0.5 * strength_AB * (1 + erf(-kq * (R_AB - radius_AB) / damping_width_AB))`
/// and writes both symmetric atom-pair slots. In the g-xTB constructor-backed
/// call, `radius_AB` is the geometric `pa_fock_crad` pair matrix and
/// `damping_width_AB` is the SI Eq. 149 D3/MFX `R0_AB` matrix. This branch is
/// not printed as a separate equation in SI Secs. 1.15-1.16, so this helper
/// keeps all pair matrices explicit.
pub fn gxtb_bocorr_damping_matrix(
    positions: ArrayView2<'_, Real>,
    reference_radii: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    damping_widths: ArrayView2<'_, Real>,
    kq: Real,
) -> Result<Array2<Real>> {
    let nat = positions.nrows();
    if positions.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction positions must have shape nat x 3, got {:?}",
            positions.dim()
        )));
    }
    validate_bocorr_pair_matrix("reference radii", reference_radii, nat)?;
    validate_bocorr_pair_matrix("pair strength", pair_strength, nat)?;
    validate_bocorr_pair_matrix("damping widths", damping_widths, nat)?;
    if !kq.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction kq must be finite, got {kq}"
        )));
    }
    for iat in 0..nat {
        for axis in 0..3 {
            let value = positions[[iat, axis]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB BO correction position ({iat},{axis}) must be finite, got {value}"
                )));
            }
        }
    }

    let mut damping = Array2::zeros((nat, nat));
    // The lower triangle is evaluated once per pair and reflected, the value
    // the serial sweep wrote to both mirror entries; the diagonal stays zero.
    crate::parallel::fill_rows::<Error>(&mut damping, PAIR_TABLE_ELEMENTS_PER_WORKER, |iat, values| {
        for (jat, value) in values.iter_mut().enumerate().take(iat) {
            let distance = ((positions[[iat, 0]] - positions[[jat, 0]]).powi(2)
                + (positions[[iat, 1]] - positions[[jat, 1]]).powi(2)
                + (positions[[iat, 2]] - positions[[jat, 2]]).powi(2))
            .sqrt();
            let reference_radius = reference_radii[[iat, jat]];
            let strength = pair_strength[[iat, jat]];
            let damping_width = damping_widths[[iat, jat]];
            if damping_width <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "g-xTB BO correction damping width ({iat},{jat}) must be positive, got {damping_width}"
                )));
            }
            let argument = -kq * (distance - reference_radius) / damping_width;
            *value = 0.5 * strength * (1.0 + libm::erf(argument));
        }
        Ok(())
    })?;
    crate::parallel::reflect_lower_to_upper(&mut damping);

    Ok(damping)
}

/// Build the periodic-image g-xTB BO-correction damping matrix.
///
/// This explicit-image helper follows the recovered `get_gbocorr_0d` damping
/// form over caller-provided lattice translations and skips only the central
/// self image (`iat == jat`, translation zero). It deliberately remains a
/// candidate building block: the current x64 `get_gbocorr_3d_` callee is a
/// zero-output stub.
pub fn gxtb_bocorr_damping_matrix_periodic_images(
    positions: ArrayView2<'_, Real>,
    translations: ArrayView2<'_, Real>,
    reference_radii: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    damping_widths: ArrayView2<'_, Real>,
    kq: Real,
) -> Result<Array2<Real>> {
    let nat = positions.nrows();
    if positions.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction positions must have shape nat x 3, got {:?}",
            positions.dim()
        )));
    }
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction translations must have shape nimg x 3, got {:?}",
            translations.dim()
        )));
    }
    validate_bocorr_pair_matrix("reference radii", reference_radii, nat)?;
    validate_bocorr_pair_matrix("pair strength", pair_strength, nat)?;
    validate_bocorr_pair_matrix("damping widths", damping_widths, nat)?;
    if !kq.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction kq must be finite, got {kq}"
        )));
    }
    for iat in 0..nat {
        for axis in 0..3 {
            let value = positions[[iat, axis]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB periodic BO correction position ({iat},{axis}) must be finite, got {value}"
                )));
            }
        }
    }
    for itrans in 0..translations.nrows() {
        for axis in 0..3 {
            let value = translations[[itrans, axis]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB periodic BO correction translation ({itrans},{axis}) must be finite, got {value}"
                )));
            }
        }
    }

    let mut damping = Array2::zeros((nat, nat));
    for iat in 0..nat {
        for jat in 0..nat {
            let reference_radius = reference_radii[[iat, jat]];
            let strength = pair_strength[[iat, jat]];
            let damping_width = damping_widths[[iat, jat]];
            if damping_width <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "g-xTB periodic BO correction damping width ({iat},{jat}) must be positive, got {damping_width}"
                )));
            }

            let mut value = 0.0;
            for itrans in 0..translations.nrows() {
                let tx = translations[[itrans, 0]];
                let ty = translations[[itrans, 1]];
                let tz = translations[[itrans, 2]];
                if iat == jat && tx == 0.0 && ty == 0.0 && tz == 0.0 {
                    continue;
                }
                let dx = positions[[iat, 0]] - positions[[jat, 0]] + tx;
                let dy = positions[[iat, 1]] - positions[[jat, 1]] + ty;
                let dz = positions[[iat, 2]] - positions[[jat, 2]] + tz;
                let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                let argument = -kq * (distance - reference_radius) / damping_width;
                value += 0.5 * strength * (1.0 + libm::erf(argument));
            }
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB periodic BO correction damping({iat},{jat}) is invalid: {value}"
                )));
            }
            damping[[iat, jat]] = value;
        }
    }

    Ok(damping)
}

/// Effective shell-pair hardness used by the released `get_gmulliken_0d` scalar producer.
///
/// The constructor has a central-image same-atom/same-shell branch and a general
/// angularly scaled branch. `local_shell_i` and `local_shell_j` are zero-based
/// s/p/d/f shell indices. The diagonal branch is selected only for the central
/// image of the same physical shell.
pub fn gxtb_mfx_effective_pair_hardness(
    shell_hubbard_i: Real,
    shell_hubbard_j: Real,
    xi: Real,
    local_shell_i: usize,
    local_shell_j: usize,
    same_atom_same_shell_central_image: bool,
) -> Result<Real> {
    if !shell_hubbard_i.is_finite() || shell_hubbard_i <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX shell Hubbard U_i must be finite and positive, got {shell_hubbard_i}"
        )));
    }
    if !shell_hubbard_j.is_finite() || shell_hubbard_j <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX shell Hubbard U_j must be finite and positive, got {shell_hubbard_j}"
        )));
    }
    if !xi.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX averaging exponent must be finite, got {xi}"
        )));
    }
    let angular_i = *GXTB_MFX_ANGULAR_HARDNESS_SCALE
        .get(local_shell_i)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX local shell index {local_shell_i} exceeds the recovered s/p/d/f angular scale table"
            ))
        })?;
    let angular_j = *GXTB_MFX_ANGULAR_HARDNESS_SCALE
        .get(local_shell_j)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX local shell index {local_shell_j} exceeds the recovered s/p/d/f angular scale table"
            ))
        })?;

    let effective = if same_atom_same_shell_central_image {
        GXTB_MFX_SAME_ATOM_SAME_SHELL_SCALE * shell_hubbard_i
    } else {
        let average = mfx_average(shell_hubbard_i, shell_hubbard_j, xi);
        average * (angular_i * angular_j).sqrt()
    };
    if !effective.is_finite() || effective <= 0.0 {
        return Err(Error::Numerical(format!(
            "g-xTB MFX effective shell-pair hardness is invalid: {effective}"
        )));
    }
    Ok(effective)
}

/// Evaluate the recovered range-separated scalar kernel from an effective pair hardness.
pub fn mfx_screened_gamma_from_effective_hardness(
    distance: Real,
    reference_distance: Real,
    effective_hardness: Real,
    parameters: Kernel,
) -> Result<Real> {
    parameters.validate()?;
    mfx_screened_gamma_with_valid_kernel(distance, reference_distance, effective_hardness, parameters)
}

/// [`mfx_screened_gamma_from_effective_hardness`] for a validated `parameters`.
fn mfx_screened_gamma_with_valid_kernel(
    distance: Real,
    reference_distance: Real,
    effective_hardness: Real,
    parameters: Kernel,
) -> Result<Real> {
    if !distance.is_finite() || distance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX distance must be finite and non-negative, got {distance}"
        )));
    }
    if !reference_distance.is_finite() || reference_distance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX reference distance must be finite and non-negative, got {reference_distance}"
        )));
    }
    if !effective_hardness.is_finite() || effective_hardness <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX effective hardness must be finite and positive, got {effective_hardness}"
        )));
    }

    let numerator = parameters.fock_exchange_fraction
        + (1.0 - parameters.fock_exchange_fraction)
            * libm::erf(parameters.range_separation * distance);
    let beta = parameters.screening_intercept
        + parameters.screening_reference_distance_slope * reference_distance;
    let screened_inverse_hardness = (-beta * distance).exp() / effective_hardness;
    let denominator = if parameters.radial_power == 1.0 {
        distance + screened_inverse_hardness
    } else {
        (distance.powf(parameters.radial_power)
            + screened_inverse_hardness.powf(parameters.radial_power))
        .powf(1.0 / parameters.radial_power)
    };
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(Error::Numerical(format!(
            "g-xTB MFX recovered radial denominator is invalid: {denominator}"
        )));
    }
    Ok(numerator / denominator)
}

fn mfx_validated_average_hardness(
    shell_hubbard_i: Real,
    shell_hubbard_j: Real,
    xi: Real,
) -> Result<Real> {
    if !shell_hubbard_i.is_finite() || shell_hubbard_i <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX shell Hubbard U_i must be finite and positive, got {shell_hubbard_i}"
        )));
    }
    if !shell_hubbard_j.is_finite() || shell_hubbard_j <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX shell Hubbard U_j must be finite and positive, got {shell_hubbard_j}"
        )));
    }
    if !xi.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX averaging exponent must be finite, got {xi}"
        )));
    }
    Ok(mfx_average(shell_hubbard_i, shell_hubbard_j, xi))
}

/// Screened range-separated Mulliken Fock kernel using the paper SI Eq. 150 pair average.
///
/// This compatibility surface treats the generalized average as the effective
/// pair hardness. Production table construction additionally applies the
/// released constructor's angular and central-shell transformations through
/// [`gxtb_mfx_effective_pair_hardness`].
pub fn mfx_screened_gamma(
    distance: Real,
    reference_distance: Real,
    shell_hubbard_i: Real,
    shell_hubbard_j: Real,
    xi: Real,
    parameters: Kernel,
) -> Result<Real> {
    let averaged_hubbard = mfx_validated_average_hardness(shell_hubbard_i, shell_hubbard_j, xi)?;
    mfx_screened_gamma_from_effective_hardness(
        distance,
        reference_distance,
        averaged_hubbard,
        parameters,
    )
}

/// Radial derivative of the recovered scalar kernel for an effective pair hardness.
pub fn mfx_screened_gamma_radial_derivative_from_effective_hardness(
    distance: Real,
    reference_distance: Real,
    effective_hardness: Real,
    parameters: Kernel,
) -> Result<Real> {
    parameters.validate()?;
    if !distance.is_finite() || distance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX distance must be finite and non-negative, got {distance}"
        )));
    }
    if !reference_distance.is_finite() || reference_distance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX reference distance must be finite and non-negative, got {reference_distance}"
        )));
    }
    if !effective_hardness.is_finite() || effective_hardness <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX effective hardness must be finite and positive, got {effective_hardness}"
        )));
    }

    let omega_r = parameters.range_separation * distance;
    let numerator = parameters.fock_exchange_fraction
        + (1.0 - parameters.fock_exchange_fraction) * libm::erf(omega_r);
    let dnumerator = (1.0 - parameters.fock_exchange_fraction) * 2.0 * parameters.range_separation
        / std::f64::consts::PI.sqrt()
        * (-(omega_r * omega_r)).exp();

    let beta = parameters.screening_intercept
        + parameters.screening_reference_distance_slope * reference_distance;
    let q = (-beta * distance).exp() / effective_hardness;
    let (denominator, ddenominator) = if parameters.radial_power == 1.0 {
        (distance + q, 1.0 - beta * q)
    } else {
        let p = parameters.radial_power;
        let sum = distance.powf(p) + q.powf(p);
        if distance == 0.0 && p < 1.0 {
            return Err(Error::InvalidInput(
                "g-xTB MFX radial derivative at R=0 requires radial power >= 1".to_string(),
            ));
        }
        let radial_term = if distance == 0.0 && p > 1.0 {
            0.0
        } else {
            distance.powf(p - 1.0)
        };
        let derivative_sum_term = radial_term - beta * q.powf(p);
        (
            sum.powf(1.0 / p),
            sum.powf(1.0 / p - 1.0) * derivative_sum_term,
        )
    };
    if !denominator.is_finite() || denominator <= 0.0 || !ddenominator.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB MFX recovered radial derivative denominator is invalid: D={denominator}, dD={ddenominator}"
        )));
    }
    Ok((dnumerator * denominator - numerator * ddenominator) / (denominator * denominator))
}

/// Second radial derivative of SI149 for the recovered radial power of one.
///
/// With gamma = A/D, differentiation gives
/// gamma'' = A''/D - 2(D'/D) gamma' - (D''/D) gamma.
/// The periodic Hermite boundary uses this derivative at its fixed inner radius.
pub(crate) fn mfx_screened_gamma_radial_second_derivative_from_effective_hardness(
    distance: Real,
    reference_distance: Real,
    effective_hardness: Real,
    parameters: Kernel,
) -> Result<Real> {
    if parameters.radial_power != 1.0 {
        return Err(Error::InvalidInput(
            "MFX second radial derivative requires radial power one".into(),
        ));
    }
    let value = mfx_screened_gamma_from_effective_hardness(
        distance,
        reference_distance,
        effective_hardness,
        parameters,
    )?;
    let derivative = mfx_screened_gamma_radial_derivative_from_effective_hardness(
        distance,
        reference_distance,
        effective_hardness,
        parameters,
    )?;
    let omega = parameters.range_separation;
    let numerator_derivative = (1.0 - parameters.fock_exchange_fraction) * 2.0 * omega
        / std::f64::consts::PI.sqrt()
        * (-(omega * distance).powi(2)).exp();
    let numerator_second = -2.0 * omega * omega * distance * numerator_derivative;
    let beta = parameters.screening_intercept
        + parameters.screening_reference_distance_slope * reference_distance;
    let q = (-beta * distance).exp() / effective_hardness;
    let denominator = distance + q;
    let second = (numerator_second - 2.0 * (1.0 - beta * q) * derivative - beta * beta * q * value)
        / denominator;
    if !second.is_finite() {
        return Err(Error::Numerical(
            "MFX second radial derivative is nonfinite".into(),
        ));
    }
    Ok(second)
}

/// Radial derivative of the paper-average compatibility kernel.
pub fn mfx_screened_gamma_radial_derivative(
    distance: Real,
    reference_distance: Real,
    shell_hubbard_i: Real,
    shell_hubbard_j: Real,
    xi: Real,
    parameters: Kernel,
) -> Result<Real> {
    let averaged_hubbard = mfx_validated_average_hardness(shell_hubbard_i, shell_hubbard_j, xi)?;
    mfx_screened_gamma_radial_derivative_from_effective_hardness(
        distance,
        reference_distance,
        averaged_hubbard,
        parameters,
    )
}

/// Build an AO-expanded `gamma^MFX` matrix from the real g-xTB shell tables.
///
/// The shell Hubbard values and averaging exponents come from the decompiled
/// x86_64 accessors, while the kernel itself follows SI Eq. 149. `R0_AB` is
/// supplied explicitly so the caller can use the same pair reference distances
/// as the repulsion/D3-derived g-xTB pre-SCF state.
pub fn gxtb_mfx_ao_gamma_from_tables(
    structure: &Structure,
    basis: &BasisSet,
    reference_distances: ArrayView2<'_, Real>,
    parameters: Kernel,
) -> Result<Array2<Real>> {
    let shell_gamma =
        gxtb_mfx_shell_gamma_from_tables(structure, basis, reference_distances, parameters)?;
    let mut gamma = Array2::zeros((basis.nao, basis.nao));
    for ((ish, jsh), &value) in shell_gamma.indexed_iter() {
        let rows = basis.iao_sh[ish]..basis.iao_sh[ish] + basis.nao_sh[ish];
        let cols = basis.iao_sh[jsh]..basis.iao_sh[jsh] + basis.nao_sh[jsh];
        gamma.slice_mut(ndarray::s![rows, cols]).fill(value);
    }
    Ok(gamma)
}

/// Shell-pair `gamma^MFX` (SI Eq. 149) from the g-xTB shell tables: entry
/// `(ish, jsh)` is the value of every AO pair of the two shells in
/// [`gxtb_mfx_ao_gamma_from_tables`]. Every entry is finite.
pub fn gxtb_mfx_shell_gamma_from_tables(
    structure: &Structure,
    basis: &BasisSet,
    reference_distances: ArrayView2<'_, Real>,
    parameters: Kernel,
) -> Result<Array2<Real>> {
    parameters.validate()?;
    validate_gxtb_mfx_gamma_inputs(structure, basis, reference_distances)?;

    let mut shell_hubbard = Vec::with_capacity(basis.nsh);
    let mut average_exponent = Vec::with_capacity(basis.nsh);
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let local_shell = ish - basis.ish_at[iat];
        let z = structure.elements[iat].atomic_number() as usize;
        let shell_u = gxtb_mfx_shell_hardness(z, local_shell).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX has no shell Hubbard parameter for atomic number {z} shell {local_shell}"
            ))
        })?;
        let shell_xi = gxtb_mfx_average_exponent(z, local_shell).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX has no averaging exponent for atomic number {z} shell {local_shell}"
            ))
        })?;
        shell_hubbard.push(shell_u);
        average_exponent.push(shell_xi);
    }

    // The effective hardness depends only on the two shells' (element, local
    // shell) types, except for a shell with itself. Evaluate it once per type
    // pair with the same function the per-pair loop used.
    let mut type_ids = Vec::with_capacity(basis.nsh);
    let mut types: Vec<(usize, usize, usize)> = Vec::new();
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let local = ish - basis.ish_at[iat];
        let z = structure.elements[iat].atomic_number() as usize;
        let id = types.iter().position(|&(tz, tl, _)| tz == z && tl == local).unwrap_or_else(|| {
            types.push((z, local, ish));
            types.len() - 1
        });
        type_ids.push(id);
    }
    let ntypes = types.len();
    let mut type_hardness = Array2::<Real>::zeros((ntypes, ntypes));
    for (a, &(_, local_a, ish)) in types.iter().enumerate() {
        for (b, &(_, local_b, jsh)) in types.iter().enumerate() {
            let xi = mfx_pair_average_exponent(average_exponent[ish], average_exponent[jsh])?;
            type_hardness[[a, b]] = gxtb_mfx_effective_pair_hardness(
                shell_hubbard[ish],
                shell_hubbard[jsh],
                xi,
                local_a,
                local_b,
                false,
            )?;
        }
    }

    let mut gamma = Array2::zeros((basis.nsh, basis.nsh));
    crate::parallel::fill_rows::<Error>(&mut gamma, MFX_PAIR_KERNELS_PER_WORKER, |ish, row| {
        let iat = basis.sh2at[ish];
        let local_i = ish - basis.ish_at[iat];
        for (jsh, value) in row.iter_mut().enumerate() {
            let jat = basis.sh2at[jsh];
            let distance = atom_distance(structure, iat, jat)?;
            let effective_hardness = if jsh == ish {
                let xi = mfx_pair_average_exponent(average_exponent[ish], average_exponent[jsh])?;
                gxtb_mfx_effective_pair_hardness(
                    shell_hubbard[ish],
                    shell_hubbard[jsh],
                    xi,
                    local_i,
                    local_i,
                    true,
                )?
            } else {
                type_hardness[[type_ids[ish], type_ids[jsh]]]
            };
            *value = mfx_screened_gamma_with_valid_kernel(
                distance,
                reference_distances[[iat, jat]],
                effective_hardness,
                parameters,
            )?;
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB MFX shell gamma ({ish},{jsh}) is not finite: {value}"
                )));
            }
        }
        Ok(())
    })?;
    Ok(gamma)
}

/// Build an AO-expanded periodic-image `gamma^MFX` matrix.
///
/// The finite helper evaluates one interatomic distance for each atom pair.  This
/// PBC helper sums the same SI Eq. 149 kernel over caller-provided Cartesian
/// translations.  A single zero translation is therefore exactly parity with the
/// finite helper, while non-zero translations exercise the image-source path
/// needed by PBC `get_kfock` tests.
pub fn gxtb_mfx_ao_gamma_from_tables_periodic_images(
    structure: &Structure,
    basis: &BasisSet,
    reference_distances: ArrayView2<'_, Real>,
    parameters: Kernel,
    translations: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    parameters.validate()?;
    validate_gxtb_mfx_gamma_inputs(structure, basis, reference_distances)?;
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic MFX gamma translations must have shape nimg x 3, got {:?}",
            translations.dim()
        )));
    }
    if translations.nrows() == 0 {
        return Err(Error::InvalidInput(
            "g-xTB periodic MFX gamma needs at least one translation".to_string(),
        ));
    }
    for ((itrans, axis), &value) in translations.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB periodic MFX gamma translation ({itrans},{axis}) must be finite, got {value}"
            )));
        }
    }

    let mut shell_hubbard = Vec::with_capacity(basis.nsh);
    let mut average_exponent = Vec::with_capacity(basis.nsh);
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let local_shell = ish - basis.ish_at[iat];
        let z = structure.elements[iat].atomic_number() as usize;
        let shell_u = gxtb_mfx_shell_hardness(z, local_shell).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB periodic MFX has no shell Hubbard parameter for atomic number {z} shell {local_shell}"
            ))
        })?;
        let shell_xi = gxtb_mfx_average_exponent(z, local_shell).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB periodic MFX has no averaging exponent for atomic number {z} shell {local_shell}"
            ))
        })?;
        shell_hubbard.push(shell_u);
        average_exponent.push(shell_xi);
    }

    let mut gamma = Array2::zeros((basis.nao, basis.nao));
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let iao_start = basis.iao_sh[ish];
        let iao_end = iao_start + basis.nao_sh[ish];
        let ri = structure.positions[iat];
        for jsh in 0..basis.nsh {
            let jat = basis.sh2at[jsh];
            let jao_start = basis.iao_sh[jsh];
            let jao_end = jao_start + basis.nao_sh[jsh];
            let rj = structure.positions[jat];
            let local_i = ish - basis.ish_at[iat];
            let local_j = jsh - basis.ish_at[jat];
            let xi = mfx_pair_average_exponent(average_exponent[ish], average_exponent[jsh])?;
            let mut value = 0.0;
            for itrans in 0..translations.nrows() {
                let tx = translations[[itrans, 0]];
                let ty = translations[[itrans, 1]];
                let tz = translations[[itrans, 2]];
                let dx = ri.x - (rj.x + tx);
                let dy = ri.y - (rj.y + ty);
                let dz = ri.z - (rj.z + tz);
                let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                if !distance.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB periodic MFX atom-pair/image distance ({iat},{jat},{itrans}) is not finite"
                    )));
                }
                let central_same_shell =
                    iat == jat && local_i == local_j && tx == 0.0 && ty == 0.0 && tz == 0.0;
                let effective_hardness = gxtb_mfx_effective_pair_hardness(
                    shell_hubbard[ish],
                    shell_hubbard[jsh],
                    xi,
                    local_i,
                    local_j,
                    central_same_shell,
                )?;
                value += mfx_screened_gamma_from_effective_hardness(
                    distance,
                    reference_distances[[iat, jat]],
                    effective_hardness,
                    parameters,
                )?;
            }
            for iao in iao_start..iao_end {
                for jao in jao_start..jao_end {
                    gamma[[iao, jao]] = value;
                }
            }
        }
    }

    Ok(gamma)
}

/// Build the range-separated Mulliken Fock-exchange matrix from SI Eq. 153.
///
/// `gamma` is the AO-resolved `gamma^MFX` kernel after shell/atom parameters
/// have been expanded to AO indices. SI Eq. 153 is the dense matrix form of
/// the four-index contraction and carries the rendered coefficient `-1/8`.
pub fn mfx_fock_matrix(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    mfx_fock_matrix_compact(overlap, density, gamma)
}

/// Dense SI Eq. 153 term assembly, kept explicit for the recovered get_kfock
/// AO-cache handoff audit.
///
/// The `*_source` fields are the dense products feeding the four gamma
/// placements in SI Eq. 153.  The `*_term` fields are the unscaled Eq. 153
/// addends; `unscaled_sum` is their sum, and `fock` applies the common `-1/8`
/// factor.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbMfxFockComponents {
    /// `S × P`, feeding `[gamma ◦ (S × P)] × S`.
    pub overlap_density_source: Array2<Real>,
    /// `P × S`, feeding `S × [(P × S) ◦ gamma]`.
    pub density_overlap_source: Array2<Real>,
    /// `S × P × S`, feeding `gamma ◦ (S × P × S)`.
    pub overlap_density_overlap_source: Array2<Real>,
    /// SI Eq. 153 `gamma_mu_kappa` addend: `[gamma ◦ (S × P)] × S`.
    pub mu_kappa_term: Array2<Real>,
    /// SI Eq. 153 `gamma_mu_nu` addend: `gamma ◦ (S × P × S)`.
    pub mu_nu_term: Array2<Real>,
    /// SI Eq. 153 `gamma_lambda_kappa` addend: `S × (gamma ◦ P) × S`.
    pub lambda_kappa_term: Array2<Real>,
    /// SI Eq. 153 `gamma_lambda_nu` addend: `S × [(P × S) ◦ gamma]`.
    pub lambda_nu_term: Array2<Real>,
    /// Sum of the four unscaled SI Eq. 153 addends.
    pub unscaled_sum: Array2<Real>,
    /// Final MFX Fock matrix contribution, `-1/8 * unscaled_sum`.
    pub fock: Array2<Real>,
}

/// First overlap differential of the SI Eq.153 MFX Fock construction.
///
/// This is the gradient-side descriptor producer for the matrix part of the
/// recovered exchange path.  It keeps `P` and `gamma` fixed and differentiates
/// the explicit overlap factors in Eq.153, which is the part contracted with
/// actual AO overlap derivatives in the SI Lagrangian framework.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbMfxFockOverlapDerivative {
    pub overlap_density_source_derivative: Array2<Real>,
    pub density_overlap_source_derivative: Array2<Real>,
    pub overlap_density_overlap_source_derivative: Array2<Real>,
    pub mu_kappa_term_derivative: Array2<Real>,
    pub mu_nu_term_derivative: Array2<Real>,
    pub lambda_kappa_term_derivative: Array2<Real>,
    pub lambda_nu_term_derivative: Array2<Real>,
    pub unscaled_sum_derivative: Array2<Real>,
    pub fock_derivative: Array2<Real>,
}

/// First differential of SI Eq.153 with respect to the range-separated kernel `gamma`.
///
/// This is the `d gamma / dR` side of the coordinate-gradient descriptor.  It is
/// separate from [`GxtbMfxFockOverlapDerivative`] because the paper's Eq.23/24
/// Lagrangian assembly contracts every explicit coordinate dependency at fixed
/// MO coefficients, and `gamma(R)` is not an overlap derivative.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbMfxFockGammaDerivative {
    pub mu_kappa_term_derivative: Array2<Real>,
    pub mu_nu_term_derivative: Array2<Real>,
    pub lambda_kappa_term_derivative: Array2<Real>,
    pub lambda_nu_term_derivative: Array2<Real>,
    pub unscaled_sum_derivative: Array2<Real>,
    pub fock_derivative: Array2<Real>,
}

/// Combined coordinate-direction differential of SI Eq.153.
///
/// The q-vSZP contraction/breathing contribution enters through `dS`; the
/// range-separated kernel contribution enters through `d gamma`.  Keeping both
/// fields explicit prevents a passing `dS` test from hiding an unrecovered
/// kernel descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbMfxFockCoordinateDerivative {
    pub overlap_derivative: GxtbMfxFockOverlapDerivative,
    pub gamma_derivative: GxtbMfxFockGammaDerivative,
    pub fock_derivative: Array2<Real>,
}

/// Static paper-to-code map for SI Eq. 153 terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbMfxTermReference {
    /// Gamma index placement in Eq. 152 / Eq. 153.
    pub gamma_placement: &'static str,
    /// Dense matrix expression in the SI Eq. 153 notation.
    pub mfx_fock_expression: &'static str,
    /// Field in [`GxtbMfxFockComponents`].
    pub dense_assembly_field: &'static str,
    /// Current compact Rust expression.
    pub compact_rust_path: &'static str,
    /// Relation to the recovered post-density_terms AO-cache handoff.
    pub cache_assembly_role: &'static str,
}

const GXTB_MFX_TERM_REFERENCES: [GxtbMfxTermReference; 4] = [
    GxtbMfxTermReference {
        gamma_placement: "gamma_{mu,kappa}",
        mfx_fock_expression: "[gamma ◦ (S × P)] × S",
        dense_assembly_field: "mu_kappa_term",
        compact_rust_path: "hadamard(gamma, overlap.dot(density)).dot(overlap)",
        cache_assembly_role:
            "compact-left SP source; not the line-3220/3244 S×X×S product-source slot",
    },
    GxtbMfxTermReference {
        gamma_placement: "gamma_{mu,nu}",
        mfx_fock_expression: "gamma ◦ (S × P × S)",
        dense_assembly_field: "mu_nu_term",
        compact_rust_path: "hadamard(gamma, overlap.dot(density).dot(overlap))",
        cache_assembly_role:
            "compact center SPS source; not the line-3220/3244 S×X×S product-source slot",
    },
    GxtbMfxTermReference {
        gamma_placement: "gamma_{lambda,kappa}",
        mfx_fock_expression: "S × (gamma ◦ P) × S",
        dense_assembly_field: "lambda_kappa_term",
        compact_rust_path: "overlap.dot(hadamard(gamma, density)).dot(overlap)",
        cache_assembly_role: "handoff-compatible: line 3220/3244 with product source X = gamma ◦ P",
    },
    GxtbMfxTermReference {
        gamma_placement: "gamma_{lambda,nu}",
        mfx_fock_expression: "S × [(P × S) ◦ gamma]",
        dense_assembly_field: "lambda_nu_term",
        compact_rust_path: "overlap.dot(hadamard(density.dot(overlap), gamma))",
        cache_assembly_role:
            "compact-right PS source; not the line-3220/3244 S×X×S product-source slot",
    },
];

/// Return the recovered SI Eq. 153 dense-term map used by
/// [`mfx_fock_matrix_compact`].
pub fn gxtb_mfx_dense_assembly_term_mappings() -> &'static [GxtbMfxTermReference] {
    &GXTB_MFX_TERM_REFERENCES
}

/// Build the line-3220/3244 product source for the SI Eq. 153
/// `gamma_{lambda,kappa}` addend.
///
/// For symmetric AO overlap `S`, this source `X = gamma ◦ P` gives the raw
/// handoff product `S × X × S`, i.e. the unscaled Eq. 153
/// `lambda_kappa_term`.  The global MFX factor `-1/8` is intentionally not
/// applied here because the recovered get_kfock handoff stores raw dense
/// products.
pub fn mfx_fock_matrix_lambda_kappa_product_source(
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if density.dim() != gamma.dim() || density.nrows() != density.ncols() {
        return Err(Error::InvalidInput(format!(
            "MFX Eq. 153 lambda-kappa source needs same square density/gamma shapes, got {:?} and {:?}",
            density.dim(),
            gamma.dim()
        )));
    }
    Ok(hadamard(gamma, density))
}

/// Replay the recovered post-density_terms line-3220/3244 AO-cache handoff for the
/// SI Eq. 153 `gamma_{lambda,kappa}` dense addend.
pub fn mfx_fock_matrix_lambda_kappa_handoff(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    validate_square_same_shape("MFX Eq. 153 lambda-kappa handoff", overlap, density, gamma)?;
    let product_source = mfx_fock_matrix_lambda_kappa_product_source(density, gamma)?;
    let zero_workspace = Array2::<Real>::zeros(overlap.dim());
    let zero_scratch = Array2::<Real>::zeros(overlap.dim());
    Ok(gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap,
        product_source.view(),
        zero_workspace.view(),
        zero_scratch.view(),
    )?
    .two_sided_overlap_product)
}

/// Dense matrix contraction for SI Eq. 153.
///
/// With `S` as overlap, `P` as density, and `gamma` as the AO-resolved MFX
/// kernel, this evaluates the four Eq. 152 gamma placements as
/// `(gamma o SP)S`, `gamma o SPS`, `S(gamma o P)S`, and `S((PS) o gamma)`.
pub fn mfx_fock_matrix_assembly(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<GxtbMfxFockComponents> {
    validate_square_same_shape("MFX overlap", overlap, density, gamma)?;
    let overlap_density_source = overlap.dot(&density);
    let density_overlap_source = density.dot(&overlap);
    let overlap_density_overlap_source = overlap_density_source.dot(&overlap);

    let mu_kappa_term = hadamard(gamma, overlap_density_source.view()).dot(&overlap);
    let mu_nu_term = hadamard(gamma, overlap_density_overlap_source.view());
    let lambda_kappa_term = overlap.dot(&hadamard(gamma, density)).dot(&overlap);
    let lambda_nu_term = overlap.dot(&hadamard(density_overlap_source.view(), gamma));

    let unscaled_sum = &mu_kappa_term + &mu_nu_term + &lambda_kappa_term + &lambda_nu_term;
    let fock = unscaled_sum.mapv(|value| -0.125 * value);

    Ok(GxtbMfxFockComponents {
        overlap_density_source,
        density_overlap_source,
        overlap_density_overlap_source,
        mu_kappa_term,
        mu_nu_term,
        lambda_kappa_term,
        lambda_nu_term,
        unscaled_sum,
        fock,
    })
}

pub fn mfx_fock_matrix_compact(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    Ok(mfx_fock_matrix_assembly(overlap, density, gamma)?.fock)
}

/// Differentiate the SI Eq.153 MFX Fock matrix with respect to `dS`.
///
/// With fixed density `P` and fixed kernel `gamma`,
///
/// `dF = -1/8 * (dA + dB + dC + dD)`,
///
/// where Eq.153 has
/// `A=(gamma o (S*P))*S`, `B=gamma o (S*P*S)`,
/// `C=S*(gamma o P)*S`, and `D=S*((P*S) o gamma)`.
pub fn mfx_fock_matrix_overlap_derivative(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
) -> Result<GxtbMfxFockOverlapDerivative> {
    validate_square_same_shape("MFX overlap derivative", overlap, density, gamma)?;
    if overlap_derivative.dim() != overlap.dim() {
        return Err(Error::InvalidInput(format!(
            "MFX Eq.153 overlap derivative shape {:?} does not match overlap shape {:?}",
            overlap_derivative.dim(),
            overlap.dim()
        )));
    }
    for ((row, col), &value) in overlap_derivative.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "MFX Eq.153 overlap derivative ({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let overlap_density_source = overlap.dot(&density);
    let density_overlap_source = density.dot(&overlap);
    let overlap_density_source_derivative = overlap_derivative.dot(&density);
    let density_overlap_source_derivative = density.dot(&overlap_derivative);
    let overlap_density_overlap_source_derivative = overlap_density_source_derivative.dot(&overlap)
        + overlap_density_source.dot(&overlap_derivative);

    let mu_kappa_term_derivative = hadamard(gamma, overlap_density_source_derivative.view())
        .dot(&overlap)
        + hadamard(gamma, overlap_density_source.view()).dot(&overlap_derivative);
    let mu_nu_term_derivative = hadamard(gamma, overlap_density_overlap_source_derivative.view());
    let gamma_density = hadamard(gamma, density);
    let lambda_kappa_term_derivative = overlap_derivative.dot(&gamma_density).dot(&overlap)
        + overlap.dot(&gamma_density).dot(&overlap_derivative);
    let lambda_nu_term_derivative = overlap_derivative
        .dot(&hadamard(density_overlap_source.view(), gamma))
        + overlap.dot(&hadamard(density_overlap_source_derivative.view(), gamma));

    let unscaled_sum_derivative = &mu_kappa_term_derivative
        + &mu_nu_term_derivative
        + &lambda_kappa_term_derivative
        + &lambda_nu_term_derivative;
    let fock_derivative = unscaled_sum_derivative.mapv(|value| -0.125 * value);

    Ok(GxtbMfxFockOverlapDerivative {
        overlap_density_source_derivative,
        density_overlap_source_derivative,
        overlap_density_overlap_source_derivative,
        mu_kappa_term_derivative,
        mu_nu_term_derivative,
        lambda_kappa_term_derivative,
        lambda_nu_term_derivative,
        unscaled_sum_derivative,
        fock_derivative,
    })
}

/// Differentiate the SI Eq.153 MFX Fock matrix with respect to `d gamma`.
///
/// With fixed density `P` and fixed overlap `S`, the four Eq.153 products give
///
/// `dF = -1/8 * ([dγ o (S*P)]*S + dγ o (S*P*S) + S*(dγ o P)*S
///              + S*((P*S) o dγ))`.
pub fn mfx_fock_matrix_gamma_derivative(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
) -> Result<GxtbMfxFockGammaDerivative> {
    validate_square_same_shape("MFX gamma derivative", overlap, density, gamma)?;
    if gamma_derivative.dim() != gamma.dim() {
        return Err(Error::InvalidInput(format!(
            "MFX Eq.153 gamma derivative shape {:?} does not match gamma shape {:?}",
            gamma_derivative.dim(),
            gamma.dim()
        )));
    }
    for ((row, col), &value) in gamma_derivative.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "MFX Eq.153 gamma derivative ({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let overlap_density_source = overlap.dot(&density);
    let density_overlap_source = density.dot(&overlap);
    let overlap_density_overlap_source = overlap_density_source.dot(&overlap);

    let mu_kappa_term_derivative =
        hadamard(gamma_derivative, overlap_density_source.view()).dot(&overlap);
    let mu_nu_term_derivative = hadamard(gamma_derivative, overlap_density_overlap_source.view());
    let lambda_kappa_term_derivative = overlap
        .dot(&hadamard(gamma_derivative, density))
        .dot(&overlap);
    let lambda_nu_term_derivative =
        overlap.dot(&hadamard(density_overlap_source.view(), gamma_derivative));

    let unscaled_sum_derivative = &mu_kappa_term_derivative
        + &mu_nu_term_derivative
        + &lambda_kappa_term_derivative
        + &lambda_nu_term_derivative;
    let fock_derivative = unscaled_sum_derivative.mapv(|value| -0.125 * value);

    Ok(GxtbMfxFockGammaDerivative {
        mu_kappa_term_derivative,
        mu_nu_term_derivative,
        lambda_kappa_term_derivative,
        lambda_nu_term_derivative,
        unscaled_sum_derivative,
        fock_derivative,
    })
}

/// Differentiate SI Eq.153 along a full coordinate descriptor direction.
///
/// `overlap_derivative` includes direct AO-overlap motion plus the q-vSZP
/// contraction contribution. `gamma_derivative` is the coordinate derivative of
/// the screened range-separated kernel from SI Eq.149.
pub fn mfx_fock_matrix_coordinate_derivative(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
) -> Result<GxtbMfxFockCoordinateDerivative> {
    let overlap_part =
        mfx_fock_matrix_overlap_derivative(overlap, density, gamma, overlap_derivative)?;
    let gamma_part = mfx_fock_matrix_gamma_derivative(overlap, density, gamma, gamma_derivative)?;
    let fock_derivative = &overlap_part.fock_derivative + &gamma_part.fock_derivative;

    Ok(GxtbMfxFockCoordinateDerivative {
        overlap_derivative: overlap_part,
        gamma_derivative: gamma_part,
        fock_derivative,
    })
}

/// Same-center/offsite split of the SI Eq. 152 MFX scalar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbMfxSameCenterEnergyPartition {
    pub same_center: Real,
    pub offsite: Real,
    pub total: Real,
}

/// Evaluate `1/2 Tr(F_MFX o P)` from SI Eq. 152.
pub fn mfx_energy_from_fock(
    fock: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Real> {
    if fock.dim() != density.dim() || fock.nrows() != fock.ncols() {
        return Err(Error::InvalidInput(format!(
            "MFX energy needs same square Fock/density shapes, got {:?} and {:?}",
            fock.dim(),
            density.dim()
        )));
    }
    Ok(0.5
        * fock
            .iter()
            .zip(density.iter())
            .map(|(f, p)| f * p)
            .sum::<Real>())
}

/// Partition the SI Eq. 152 MFX scalar into same-atom and inter-atom AO blocks.
///
/// The released dense exchange handoff has two one-center surfaces: the
/// Mulliken-approximated same-center block already present in SI Eq. 153 and the
/// SI Eq. 155/159 onsite correction.  This helper keeps that boundary explicit
/// without changing the underlying MFX matrix.
pub fn mfx_energy_from_fock_partitioned_by_atom(
    basis: &BasisSet,
    fock: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<GxtbMfxSameCenterEnergyPartition> {
    let shape = fock.dim();
    if shape.0 != shape.1 || density.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "MFX same-center split needs same square Fock/density shapes, got {:?} and {:?}",
            fock.dim(),
            density.dim()
        )));
    }
    if basis.nao != shape.0 || basis.ao2at.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "MFX same-center split needs basis AO mapping for {} AOs, got nao={} and ao2at={}",
            shape.0,
            basis.nao,
            basis.ao2at.len()
        )));
    }

    let mut same_center = 0.0;
    let mut offsite = 0.0;
    for mu in 0..basis.nao {
        for nu in 0..basis.nao {
            let contribution = 0.5 * fock[[mu, nu]] * density[[mu, nu]];
            if basis.ao2at[mu] == basis.ao2at[nu] {
                same_center += contribution;
            } else {
                offsite += contribution;
            }
        }
    }
    Ok(GxtbMfxSameCenterEnergyPartition {
        same_center,
        offsite,
        total: same_center + offsite,
    })
}
