// Recovered finite/periodic g-xTB H0 anisotropy fields and adjoint derivatives.
// Included into xtb::h0 to retain private, allocation-free boundaries.

/// Binary H0 anisotropy steepness written by `gxtb::get_anisotropy`.
///
/// Static recovery of `tblite_xtb_gxtb_mp_get_anisotropy_` shows that the
/// constructor stores `1.5` into the scalar argument consumed by
/// `tblite_xtb_h0_mp_get_anisotropy_`.  This is a binary-parity descriptor,
/// separate from the paper-level internal CN steepness used for Eq. 47 CN.
pub(crate) const GXTB_H0_ANISOTROPY_STEEPNESS: Real = 1.5;
/// Pair cutoff used by the H0 anisotropy recovery helper when only an explicit
/// translation list is supplied instead of the binary adjacency list.
pub(crate) const GXTB_H0_ANISOTROPY_CUTOFF: Real = 30.0;

#[inline]
fn gxtb_table_element_index(atomic_number: usize) -> Result<usize> {
    atomic_number.checked_sub(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB binary H0 table lookup requires one-based atomic numbers, got {atomic_number}"
        ))
    })
}

/// Recovered `get_anisotropy` pair scale.
///
/// The closed binary constructs an atom-type pair matrix by calling
/// `new_average(id=0)`, i.e. the arithmetic average helper, on
/// `pa_h0_dip_scale(Z_A)` and `pa_h0_dip_scale(Z_B)`.
pub fn gxtb_h0_anisotropy_pair_scale(
    atomic_number_i: usize,
    atomic_number_j: usize,
) -> Result<Real> {
    let zi = gxtb_table_element_index(atomic_number_i)?;
    let zj = gxtb_table_element_index(atomic_number_j)?;
    let si = gxtb_xtb_param_data::H0_DIPOLE_SCALE
        .get(zi)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy pa_h0_dip_scale table does not cover Z={atomic_number_i}"
            ))
        })?;
    let sj = gxtb_xtb_param_data::H0_DIPOLE_SCALE
        .get(zj)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy pa_h0_dip_scale table does not cover Z={atomic_number_j}"
            ))
        })?;
    Ok(0.5 * (si + sj))
}

#[inline]
fn gxtb_vdw_pair_table_index(zi: usize, zj: usize) -> Option<usize> {
    if zi == 0 || zj == 0 || zi > gxtb_param_data::MAX_ELEM || zj > gxtb_param_data::MAX_ELEM {
        return None;
    }
    let (large, small) = if zi > zj { (zi, zj) } else { (zj, zi) };
    Some(small + large * (large - 1) / 2 - 1)
}

/// Recovered H0 anisotropy reference distance.
///
/// `new_hamiltonian` calls `get_anisotropy` followed by `get_rvdw`; the runtime
/// H0 anisotropy producer consumes the former as the scale matrix and the latter
/// as the `R0_AB` matrix in
/// `0.5 * scale_AB * (1 + erf(-1.5 * (R_AB - R0_AB)))`.
pub fn gxtb_h0_anisotropy_reference_distance(
    atomic_number_i: usize,
    atomic_number_j: usize,
) -> Result<Real> {
    let zi0 = gxtb_table_element_index(atomic_number_i)?;
    let zj0 = gxtb_table_element_index(atomic_number_j)?;
    let pair_index = gxtb_vdw_pair_table_index(atomic_number_i, atomic_number_j).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB H0 anisotropy vdW pair radius is not tabulated for Z={atomic_number_i}, Z={atomic_number_j}"
        ))
    })?;
    let pair_radius = gxtb_param_data::VDW_RAD_PAIR
        .get(pair_index)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy vdW pair table index {pair_index} is out of bounds"
            ))
        })?;
    let si = gxtb_xtb_param_data::REP_RVDW_SCALE
        .get(zi0)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy pa_rvdw_scale table does not cover Z={atomic_number_i}"
            ))
        })?;
    let sj = gxtb_xtb_param_data::REP_RVDW_SCALE
        .get(zj0)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy pa_rvdw_scale table does not cover Z={atomic_number_j}"
            ))
        })?;
    Ok(pair_radius * 0.5 * (si + sj))
}

/// Released-binary H0 vector callback.
///
/// This callback is not present in the rendered SI Eq. 64 H0 expression.  It
/// is retained as separately named binary behavior because the released x86
/// `get_hamiltonian` entry consumes its `(3,nat)` output.
///
/// Static recovery of `tblite_xtb_h0_mp_get_anisotropy_.A` gives the scale
/// construction
///
/// `scale_AB = arithmetic_average(pa_h0_dip_scale[A], pa_h0_dip_scale[B])`.
///
/// The H0-side producer then applies the damped pair vector
///
/// `F_A += scale_AB * 0.5 * (1 + erf(-1.5 * (R_AB - R0_AB))) * R_AB`,
///
/// with `R0_AB` supplied by `get_rvdw`.  The recovered producer visits each
/// distinct central-cell atom pair once (`jat < iat`) and receives neither a
/// lattice nor an image list — the released binary's field is molecular-only.
///
/// For periodic structures that molecular-only sum is simply wrong: an atom at
/// a cell corner sees partners in one octant only, so every atom in a perfect
/// crystal acquires a large spurious field along its cell-diagonal direction
/// (±15–20 eV/Å forces on rocksalt MgO), polarizing the SCF density and
/// breaking inversion symmetry the lattice demands.  This producer therefore
/// extends the recovered pair kernel over the full bounded lattice-image set:
/// each unordered pair {A, B} contributes once per image translation `T` with
/// `R_AB = r_A - r_B - T`.  Same-atom image pairs (A == B, T != 0) cancel
/// exactly over ±T and are skipped.  For molecules the translation list is the
/// single zero vector, reproducing the released binary bit-for-bit.
pub fn gxtb_h0_anisotropy_field(structure: &Structure) -> Result<Array2<Real>> {
    if structure.natoms != structure.elements.len() || structure.natoms != structure.positions.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 anisotropy field needs matching atom/element/position counts: natoms={}, elements={}, positions={}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    let atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect::<Vec<_>>();
    for (iat, position) in structure.positions.iter().enumerate() {
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 anisotropy field position for atom {iat} contains a non-finite value"
            )));
        }
    }

    let cutoff2 = GXTB_H0_ANISOTROPY_CUTOFF * GXTB_H0_ANISOTROPY_CUTOFF;
    let translations =
        crate::xtb::gxtb::gxtb_lattice_translations(structure, GXTB_H0_ANISOTROPY_CUTOFF)
            .map_err(|error| Error::InvalidInput(error.to_string()))?;
    let mut field = Array2::zeros((structure.natoms, 3));

    for iat in 0..structure.natoms {
        let position_i = structure.positions[iat];
        for jat in 0..iat {
            let position_j = structure.positions[jat];
            let pair_scale =
                gxtb_h0_anisotropy_pair_scale(atomic_numbers[iat], atomic_numbers[jat])?;
            let reference_distance =
                gxtb_h0_anisotropy_reference_distance(atomic_numbers[iat], atomic_numbers[jat])?;
            for itr in 0..translations.nrows() {
                let rvec = [
                    position_i.x - position_j.x - translations[[itr, 0]],
                    position_i.y - position_j.y - translations[[itr, 1]],
                    position_i.z - position_j.z - translations[[itr, 2]],
                ];
                let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
                if r2 <= Real::EPSILON || r2 > cutoff2 {
                    continue;
                }
                let distance = r2.sqrt();
                let count = 0.5
                    * (1.0
                        + libm::erf(
                            -GXTB_H0_ANISOTROPY_STEEPNESS * (distance - reference_distance),
                        ));
                let prefactor = pair_scale * count;
                for component in 0..3 {
                    let contribution = prefactor * rvec[component];
                    // x86 `.A` worker 0x136e739..0x136e868 accumulates
                    // `-prefactor*rvec` for iat and atomically adds
                    // `+prefactor*rvec` for jat, with `rvec = r_i - r_j` (here
                    // per lattice image, `rvec = r_i - r_j - T`).
                    field[[iat, component]] -= contribution;
                    field[[jat, component]] += contribution;
                }
            }
        }
    }

    Ok(field)
}

/// Differentiate the released H0 anisotropy vector field. The first
/// derivative has field components in rows and nuclear coordinates in columns.
pub(crate) fn gxtb_h0_anisotropy_field_curvature(
    structure: &Structure,
    adjoint: Option<ArrayView2<'_, Real>>,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let n = structure.natoms;
    let mut first = Array2::zeros((3 * n, 3 * n));
    let mut second = Array2::zeros(if adjoint.is_some() { first.dim() } else { (0, 0) });
    let cutoff2 = GXTB_H0_ANISOTROPY_CUTOFF.powi(2);
    let k = GXTB_H0_ANISOTROPY_STEEPNESS;
    let translations =
        crate::xtb::gxtb::gxtb_lattice_translations(structure, GXTB_H0_ANISOTROPY_CUTOFF)
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
    for (i, &ei) in structure.elements.iter().enumerate() {
        for (j, &ej) in structure.elements[..i].iter().enumerate() {
            let zi = usize::from(ei.atomic_number());
            let zj = usize::from(ej.atomic_number());
            let scale = gxtb_h0_anisotropy_pair_scale(zi, zj)?;
            let reference = gxtb_h0_anisotropy_reference_distance(zi, zj)?;
            let adjoint_delta = adjoint.map(|w| &w.row(j) - &w.row(i));
            for translation in translations.rows() {
                let mut v = structure.positions[i] - structure.positions[j];
                for a in 0..3 {
                    v[a] -= translation[a];
                }
                let r2 = v.norm_squared();
                if r2 == cutoff2 || r2 == Real::EPSILON {
                    return Err(Error::InvalidInput(
                        "H0 anisotropy curvature at a radial cutoff".into(),
                    ));
                }
                if r2 > cutoff2 || r2 < Real::EPSILON {
                    continue;
                }
                let r = r2.sqrt();
                let unit = v / r;
                let t = k * (r - reference);
                let g = 0.5 * scale * (1.0 + libm::erf(-t));
                let g1 = -scale * k / std::f64::consts::PI.sqrt() * (-t * t).exp();
                let g2 = -2.0 * k * t * g1;
                let dot = adjoint_delta.as_ref().map(|w| w.iter().zip(v.iter()).map(|(a,b)| a*b).sum::<Real>());
                let tangent = g1 / r;
                for a in 0..3 {
                    for b in 0..3 {
                        let identity = Real::from(a == b);
                        let uv = unit[a] * unit[b];
                        let d = g * identity + g1 * r * uv;
                        first[[3 * i + a, 3 * i + b]] -= d;
                        first[[3 * j + a, 3 * j + b]] -= d;
                        first[[3 * i + a, 3 * j + b]] += d;
                        first[[3 * j + a, 3 * i + b]] += d;
                        let (Some(w), Some(dot)) = (&adjoint_delta, dot) else { continue };
                        let h = dot * ((g2 - tangent) * uv + tangent * identity)
                            + g1 * (w[a] * unit[b] + w[b] * unit[a]);
                        second[[3 * i + a, 3 * i + b]] += h;
                        second[[3 * j + a, 3 * j + b]] += h;
                        second[[3 * i + a, 3 * j + b]] -= h;
                        second[[3 * j + a, 3 * i + b]] -= h;
                    }
                }
            }
        }
    }
    Ok((first, second))
}

fn h0_ao_atom_map(basis: &BasisSet, natoms: usize) -> Result<Vec<usize>> {
    let nao = basis.nao();
    let mut ao_atom = vec![usize::MAX; nao];
    for atom in 0..natoms {
        let shell_start = basis.ish_at[atom];
        let shell_count = basis.nsh_at[atom];
        for local_shell in 0..shell_count {
            let shell = shell_start + local_shell;
            let ao_start = basis.iao_sh[shell];
            let ao_count = basis.nao_sh[shell];
            for local_ao in 0..ao_count {
                let ao = ao_start + local_ao;
                if ao >= nao {
                    return Err(Error::InvalidInput(format!(
                        "AO index {ao} for atom {atom} exceeds basis AO count {nao}"
                    )));
                }
                ao_atom[ao] = atom;
            }
        }
    }
    if let Some((ao, _)) = ao_atom
        .iter()
        .enumerate()
        .find(|(_, atom)| **atom == usize::MAX)
    {
        return Err(Error::InvalidInput(format!(
            "basis AO {ao} was not assigned to any atom"
        )));
    }
    Ok(ao_atom)
}

/// Matrix sources for the recovered scalar/vector/tensor H1 lowering contract.
///
/// Binary recovery note. The current released tblite SCF path constructs
/// scalar, dipole/vector, and quadrupole/tensor atom potentials, lowers the
/// scalar path separately, then calls `add_vmp_to_h1` once for dipoles and once
/// for quadrupoles. The recovered AO-pair contract uses the same symmetric
/// half-sum rule for every component:
///
/// `H_ij += 0.5 * (V_A + V_B) * I_ij`, `i in A`, `j in B`.
///
/// The vector and quadrupole loops apply this component-wise with three dipole
/// and six quadrupole integral matrices. The static H0 vector writer uses a
/// different local-centered convention and is not represented by the two
/// dynamic rank call sites.
#[derive(Clone, Copy)]
pub struct GxtbAddAnisotropicH1MatrixSources<'a> {
    pub scalar_potential: Option<ArrayView1<'a, Real>>,
    pub scalar_integral: Option<ArrayView2<'a, Real>>,
    pub vector_potential: Option<ArrayView2<'a, Real>>,
    pub vector_integrals: Option<&'a [Array2<Real>; 3]>,
    pub quadrupole_potential: Option<ArrayView2<'a, Real>>,
    pub quadrupole_integrals: Option<&'a [Array2<Real>; 6]>,
}

impl<'a> Default for GxtbAddAnisotropicH1MatrixSources<'a> {
    fn default() -> Self {
        Self {
            scalar_potential: None,
            scalar_integral: None,
            vector_potential: None,
            vector_integrals: None,
            quadrupole_potential: None,
            quadrupole_integrals: None,
        }
    }
}

#[cfg(any(test, feature = "gxtb-audit"))]
pub const GXTB_ADD_VMP_TO_H1_CALL_DIPOLE: u64 = 0x100151258;
#[cfg(any(test, feature = "gxtb-audit"))]
pub const GXTB_ADD_VMP_TO_H1_CALL_QUADRUPOLE: u64 = 0x100151280;

#[cfg(any(test, feature = "gxtb-audit"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbAddVmpToH1Rank {
    Dipole,
    Quadrupole,
}

#[cfg(any(test, feature = "gxtb-audit"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbAddVmpToH1CallSite {
    pub call_address: u64,
    pub add_pot_to_h1_symbol_offset: u64,
    pub rank: GxtbAddVmpToH1Rank,
    pub components: usize,
    pub integral_descriptor_offset: u64,
    pub potential_descriptor_offset: u64,
    pub packed_target: &'static str,
}

/// Return the released `add_pot_to_h1` call-site order for multipole lowering.
///
/// ARM64 disassembly of `tblite_scf_potential::add_pot_to_h1` shows two calls
/// to the same `add_vmp_to_h1` lowerer.  The first passes the three-component
/// dipole descriptors; the second passes the six-component quadrupole
/// descriptors.  Both pass the same packed H1 target descriptor.  These are
/// multipole-rank calls, not per-spin calls; spin traversal lives inside the
/// lowerer and must not be inferred from the number of call sites.
#[cfg(any(test, feature = "gxtb-audit"))]
pub fn gxtb_add_vmp_to_h1_released_rank_call_sites() -> [GxtbAddVmpToH1CallSite; 2] {
    [
        GxtbAddVmpToH1CallSite {
            call_address: GXTB_ADD_VMP_TO_H1_CALL_DIPOLE,
            add_pot_to_h1_symbol_offset: 0x410,
            rank: GxtbAddVmpToH1Rank::Dipole,
            components: 3,
            integral_descriptor_offset: 0xb0,
            potential_descriptor_offset: 0x110,
            packed_target: "shared packed H1 descriptor",
        },
        GxtbAddVmpToH1CallSite {
            call_address: GXTB_ADD_VMP_TO_H1_CALL_QUADRUPOLE,
            add_pot_to_h1_symbol_offset: 0x438,
            rank: GxtbAddVmpToH1Rank::Quadrupole,
            components: 6,
            integral_descriptor_offset: 0x120,
            potential_descriptor_offset: 0x180,
            packed_target: "shared packed H1 descriptor",
        },
    ]
}

/// Apply the recovered closed-binary `addanisotropich1_` scalar/vector/tensor AO loop.
///
/// This is intentionally source-neutral: the caller decides whether the scalar,
/// vector, or quadrupole potentials are H0, AES, ACP-response, or another
/// one-electron source.  The binary operator itself only sees atom-indexed
/// potentials and AO-pair integral blocks and applies the half-sum contraction.
pub fn apply_gxtb_addanisotropich1_matrix(
    hamiltonian: &mut Array2<Real>,
    basis: &BasisSet,
    sources: GxtbAddAnisotropicH1MatrixSources<'_>,
) -> Result<()> {
    let nao = basis.nao();
    if hamiltonian.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB addanisotropich1 expected Hamiltonian dimensions ({nao}, {nao}), got {:?}",
            hamiltonian.dim()
        )));
    }

    let inferred_natoms = sources
        .scalar_potential
        .as_ref()
        .map(|potential| potential.len())
        .or_else(|| {
            sources
                .vector_potential
                .as_ref()
                .map(|potential| potential.nrows())
        })
        .or_else(|| {
            sources
                .quadrupole_potential
                .as_ref()
                .map(|potential| potential.nrows())
        })
        .unwrap_or_else(|| basis.nsh_at.len());

    if let Some(potential) = sources.scalar_potential.as_ref() {
        if potential.len() != inferred_natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB addanisotropich1 scalar potential has {} atoms but expected {inferred_natoms}",
                potential.len()
            )));
        }
        if !potential.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 scalar potential contains non-finite values".to_string(),
            ));
        }
    }
    match (
        sources.scalar_potential.as_ref(),
        sources.scalar_integral.as_ref(),
    ) {
        (Some(_), Some(integral)) => {
            if integral.dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB addanisotropich1 scalar integral expected dimensions ({nao}, {nao}), got {:?}",
                    integral.dim()
                )));
            }
        }
        (None, None) => {}
        _ => {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 scalar potential and scalar integral must be supplied together"
                    .to_string(),
            ));
        }
    }

    if let Some(potential) = sources.vector_potential.as_ref() {
        if potential.dim() != (inferred_natoms, 3) {
            return Err(Error::InvalidInput(format!(
                "g-xTB addanisotropich1 vector potential expected dimensions ({inferred_natoms}, 3), got {:?}",
                potential.dim()
            )));
        }
        if !potential.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 vector potential contains non-finite values".to_string(),
            ));
        }
    }
    match (
        sources.vector_potential.as_ref(),
        sources.vector_integrals.as_ref(),
    ) {
        (Some(_), Some(integrals)) => {
            for (component, matrix) in integrals.iter().enumerate() {
                if matrix.dim() != (nao, nao) {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB addanisotropich1 vector integral[{component}] expected dimensions ({nao}, {nao}), got {:?}",
                        matrix.dim()
                    )));
                }
            }
        }
        (None, None) => {}
        _ => {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 vector potential and vector integrals must be supplied together"
                    .to_string(),
            ));
        }
    }

    if let Some(potential) = sources.quadrupole_potential.as_ref() {
        if potential.dim() != (inferred_natoms, 6) {
            return Err(Error::InvalidInput(format!(
                "g-xTB addanisotropich1 quadrupole potential expected dimensions ({inferred_natoms}, 6), got {:?}",
                potential.dim()
            )));
        }
        if !potential.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 quadrupole potential contains non-finite values"
                    .to_string(),
            ));
        }
    }
    match (
        sources.quadrupole_potential.as_ref(),
        sources.quadrupole_integrals.as_ref(),
    ) {
        (Some(_), Some(integrals)) => {
            for (component, matrix) in integrals.iter().enumerate() {
                if matrix.dim() != (nao, nao) {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB addanisotropich1 quadrupole integral[{component}] expected dimensions ({nao}, {nao}), got {:?}",
                        matrix.dim()
                    )));
                }
            }
        }
        (None, None) => {}
        _ => {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 quadrupole potential and quadrupole integrals must be supplied together"
                    .to_string(),
            ));
        }
    }

    let ao_atom = h0_ao_atom_map(basis, inferred_natoms)?;
    for row in 0..nao {
        let row_atom = ao_atom[row];
        for col in 0..nao {
            let col_atom = ao_atom[col];
            let mut correction = 0.0;

            if let (Some(potential), Some(integral)) = (
                sources.scalar_potential.as_ref(),
                sources.scalar_integral.as_ref(),
            ) {
                correction +=
                    0.5 * (potential[row_atom] + potential[col_atom]) * integral[[row, col]];
            }

            if let (Some(potential), Some(integrals)) = (
                sources.vector_potential.as_ref(),
                sources.vector_integrals.as_ref(),
            ) {
                for component in 0..3 {
                    correction += 0.5
                        * (potential[[row_atom, component]] + potential[[col_atom, component]])
                        * integrals[component][[row, col]];
                }
            }

            if let (Some(potential), Some(integrals)) = (
                sources.quadrupole_potential.as_ref(),
                sources.quadrupole_integrals.as_ref(),
            ) {
                for component in 0..6 {
                    correction += 0.5
                        * (potential[[row_atom, component]] + potential[[col_atom, component]])
                        * integrals[component][[row, col]];
                }
            }

            hamiltonian[[row, col]] += correction;
        }
    }

    // The Fortran code writes through a packed/symmetric AO-pair index.  We run
    // over dense row/column matrices in Rust and explicitly restore symmetry.
    let symmetrized = (&*hamiltonian + &hamiltonian.t()) * 0.5;
    *hamiltonian = symmetrized;
    Ok(())
}

/// Apply one released density-dependent AES multipole rank to the AO Fock matrix.
///
/// Unlike the static `addanisotropich1` half-sum helper, the live
/// `add_vmp_to_h1` rank calls consume directed atom-centered integrals.  The
/// transpose-paired contraction is
/// `-0.5 * (V_B I_{mu,nu} + V_A I_{nu,mu})` for AO centers `A` and `B`.
pub fn apply_gxtb_dynamic_multipole_rank_matrix(
    hamiltonian: &mut Array2<Real>,
    basis: &BasisSet,
    potential: ArrayView2<'_, Real>,
    integrals: &[Array2<Real>],
) -> Result<()> {
    let nao = basis.nao();
    let nat = basis.nsh_at.len();
    let components = integrals.len();
    if hamiltonian.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB dynamic multipole rank expected Hamiltonian dimensions ({nao}, {nao}), got {:?}",
            hamiltonian.dim()
        )));
    }
    if potential.dim() != (nat, components) {
        return Err(Error::InvalidInput(format!(
            "g-xTB dynamic multipole potential expected dimensions ({nat}, {components}), got {:?}",
            potential.dim()
        )));
    }
    if !potential.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB dynamic multipole potential contains non-finite values".to_string(),
        ));
    }
    for (component, integral) in integrals.iter().enumerate() {
        if integral.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB dynamic multipole integral[{component}] expected dimensions ({nao}, {nao}), got {:?}",
                integral.dim()
            )));
        }
    }

    let ao_atom = h0_ao_atom_map(basis, nat)?;
    for row in 0..nao {
        let row_atom = ao_atom[row];
        for col in 0..nao {
            let col_atom = ao_atom[col];
            let mut correction = 0.0;
            for component in 0..components {
                correction -= 0.5
                    * (potential[[col_atom, component]] * integrals[component][[row, col]]
                        + potential[[row_atom, component]] * integrals[component][[col, row]]);
            }
            hamiltonian[[row, col]] += correction;
        }
    }
    Ok(())
}

/// Apply a recovered binary vector-loop specialization to an H0 matrix.
///
/// This is retained as an audit/probe route for the H0 CN-gradient dipole field.
/// The later `scf_` rank calls use the generic directed multipole lowering;
/// they are separate from this static H0 half-sum field.
pub fn apply_gxtb_h0_anisotropy_field(
    hamiltonian: &mut Array2<Real>,
    basis: &BasisSet,
    field: ArrayView2<'_, Real>,
    dipole: &[Array2<Real>; 3],
) -> Result<()> {
    apply_gxtb_addanisotropich1_matrix(
        hamiltonian,
        basis,
        GxtbAddAnisotropicH1MatrixSources {
            vector_potential: Some(field),
            vector_integrals: Some(dipole),
            ..Default::default()
        },
    )
}

/// Apply the static H0 vector field in the local-center convention used by
/// `tblite_xtb_h0::get_hamiltonian`.
///
/// The binary contracts the dipole descriptor once about the column AO atom
/// and once after shifting its origin to the row AO atom:
///
/// `H[row,col] -= 0.5 * (F_col . D_col + F_row . D_row)`
///
/// with `D_row = D_col + (R_col - R_row) * S`.  This is not the global-origin
/// directed convention used by the later AES `add_vmp_to_h1` rank calls.
/// Keeping the two operators separate is required for both same-center and
/// offsite parity.  The subtraction is explicit in the released x86 offsite
/// worker (`get_hamiltonian_.A`, `local_a0 = -0.5*(...)`) and in the separate
/// onsite worker; it is not inferred from the matrix residual.
pub fn apply_gxtb_h0_local_centered_anisotropy_field(
    hamiltonian: &mut Array2<Real>,
    basis: &BasisSet,
    structure: &Structure,
    field: ArrayView2<'_, Real>,
    integrals: &HamiltonianIntegrals,
) -> Result<()> {
    let nao = basis.nao();
    if hamiltonian.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB local-centered H0 anisotropy expected Hamiltonian dimensions ({nao}, {nao}), got {:?}",
            hamiltonian.dim()
        )));
    }
    if field.dim() != (structure.natoms, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB local-centered H0 anisotropy field expected dimensions ({}, 3), got {:?}",
            structure.natoms,
            field.dim()
        )));
    }
    if !field.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB local-centered H0 anisotropy field contains non-finite values".to_string(),
        ));
    }
    if integrals.overlap.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB local-centered H0 anisotropy overlap expected dimensions ({nao}, {nao}), got {:?}",
            integrals.overlap.dim()
        )));
    }

    let ao_atom = h0_ao_atom_map(basis, structure.natoms)?;
    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let ncols = basis.nao_sh[col_shell];
        let overlap_spans = integrals.overlap_blocks(col_shell);
        let multipole_ids = integrals.multipole_block_ids(col_shell);
        let mut s_idx = 0usize;
        let mut m_idx = 0usize;
        while s_idx < overlap_spans.len() || m_idx < multipole_ids.len() {
            let s_row_start = overlap_spans
                .get(s_idx)
                .map(|span| span.row_start)
                .unwrap_or(usize::MAX);
            let m_block = multipole_ids
                .get(m_idx)
                .map(|&id| &integrals.multipole_blocks[id]);
            let m_row_start = m_block
                .map(|block| block.span.row_start)
                .unwrap_or(usize::MAX);

            let (row_start, nrows, block_opt) = if m_row_start <= s_row_start {
                let block = m_block.expect("multipole block present");
                if s_row_start == m_row_start {
                    s_idx += 1;
                }
                m_idx += 1;
                (block.span.row_start, block.span.nrows, Some(block))
            } else {
                let span = &overlap_spans[s_idx];
                s_idx += 1;
                (span.row_start, span.nrows, None)
            };

            for row_offset in 0..nrows {
                let row = row_start + row_offset;
                let row_atom = ao_atom[row];
                let row_position = structure.positions[row_atom];
                let f_row = [
                    field[[row_atom, 0]],
                    field[[row_atom, 1]],
                    field[[row_atom, 2]],
                ];
                for col_offset in 0..ncols {
                    let col = col_start + col_offset;
                    let col_atom = ao_atom[col];
                    let col_position = structure.positions[col_atom];
                    let shift = [
                        col_position.x - row_position.x,
                        col_position.y - row_position.y,
                        col_position.z - row_position.z,
                    ];
                    let overlap = integrals.overlap[[row, col]];
                    let dipole_col = match block_opt {
                        Some(block) => [
                            integrals.dipole_value(block, 0, row_offset, col_offset),
                            integrals.dipole_value(block, 1, row_offset, col_offset),
                            integrals.dipole_value(block, 2, row_offset, col_offset),
                        ],
                        None => [0.0; 3],
                    };
                    let mut correction = 0.0;
                    for component in 0..3 {
                        let d_col = dipole_col[component];
                        let d_row = d_col + shift[component] * overlap;
                        correction -= 0.5
                            * (field[[col_atom, component]] * d_col + f_row[component] * d_row);
                    }
                    hamiltonian[[row, col]] += correction;
                }
            }
        }
    }

    for row in 0..nao {
        for col in (row + 1)..nao {
            let avg = 0.5 * (hamiltonian[[row, col]] + hamiltonian[[col, row]]);
            hamiltonian[[row, col]] = avg;
            hamiltonian[[col, row]] = avg;
        }
    }
    Ok(())
}

/// Contract the fixed AO density into the atom-local dipole coefficients that
/// multiply the recovered static H0 anisotropy field.
///
/// This is the adjoint of `apply_gxtb_h0_local_centered_anisotropy_field` with
/// respect to its `field` input. Keeping it explicit mirrors the released
/// separation between the H0 Hamiltonian writer and the later anisotropy-field
/// writer.
pub fn gxtb_h0_local_centered_anisotropy_field_adjoint(
    basis: &BasisSet,
    structure: &Structure,
    integrals: &HamiltonianIntegrals,
    density: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let nao = basis.nao();
    if density.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 anisotropy density expected ({nao}, {nao}), got {:?}",
            density.dim()
        )));
    }
    let ao_atom = h0_ao_atom_map(basis, structure.natoms)?;
    let mut adjoint = Array2::<Real>::zeros((structure.natoms, 3));
    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let ncols = basis.nao_sh[col_shell];
        let overlap_spans = integrals.overlap_blocks(col_shell);
        let multipole_ids = integrals.multipole_block_ids(col_shell);
        let mut s_idx = 0usize;
        let mut m_idx = 0usize;
        while s_idx < overlap_spans.len() || m_idx < multipole_ids.len() {
            let s_row_start = overlap_spans
                .get(s_idx)
                .map(|span| span.row_start)
                .unwrap_or(usize::MAX);
            let m_block = multipole_ids
                .get(m_idx)
                .map(|&id| &integrals.multipole_blocks[id]);
            let m_row_start = m_block
                .map(|block| block.span.row_start)
                .unwrap_or(usize::MAX);

            let (row_start, nrows, block_opt) = if m_row_start <= s_row_start {
                let block = m_block.expect("multipole block present");
                if s_row_start == m_row_start {
                    s_idx += 1;
                }
                m_idx += 1;
                (block.span.row_start, block.span.nrows, Some(block))
            } else {
                let span = &overlap_spans[s_idx];
                s_idx += 1;
                (span.row_start, span.nrows, None)
            };

            for row_offset in 0..nrows {
                let row = row_start + row_offset;
                let row_atom = ao_atom[row];
                let row_position = structure.positions[row_atom];
                for col_offset in 0..ncols {
                    let col = col_start + col_offset;
                    let col_atom = ao_atom[col];
                    let col_position = structure.positions[col_atom];
                    let shift = [
                        col_position.x - row_position.x,
                        col_position.y - row_position.y,
                        col_position.z - row_position.z,
                    ];
                    let weight = 0.5 * density[[row, col]];
                    let overlap = integrals.overlap[[row, col]];
                    let dipole_col = match block_opt {
                        Some(block) => [
                            integrals.dipole_value(block, 0, row_offset, col_offset),
                            integrals.dipole_value(block, 1, row_offset, col_offset),
                            integrals.dipole_value(block, 2, row_offset, col_offset),
                        ],
                        None => [0.0; 3],
                    };
                    for component in 0..3 {
                        let d_col = dipole_col[component];
                        let d_row = d_col + shift[component] * overlap;
                        adjoint[[col_atom, component]] -= weight * d_col;
                        adjoint[[row_atom, component]] -= weight * d_row;
                    }
                }
            }
        }
    }
    Ok(adjoint)
}

/// Derivative of the local-centered static H0 anisotropy operator with the
/// anisotropy field and AO density held fixed.
///
/// The released H0 gradient writer consumes this response before the distinct
/// `get_anisotropy_gradient` field-coordinate writer.  `multipole_grad_cgto`
/// supplies both local-origin dipole derivatives: `ddtmpi` about the column
/// atom and `ddtmpj` about the row atom.  The latter already contains the
/// product rule for `D_row = D_col + (R_col - R_row) S`, including the explicit
/// center-shift and overlap terms.
pub fn gxtb_h0_local_centered_anisotropy_fixed_field_derivative(
    basis: &BasisSet,
    structure: &Structure,
    context: &HamiltonianDerivativeContext,
    field: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<GxtbCartesianDerivativeComponent> {
    let nat = structure.natoms;
    let nao = basis.nao();
    if basis.nsh_at.len() != nat || basis.ish_at.len() != nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-field H0 anisotropy basis atom map does not match atom count {nat}"
        )));
    }
    if field.dim() != (nat, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-field H0 anisotropy field expected ({nat}, 3), got {:?}",
            field.dim()
        )));
    }
    if density.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-field H0 anisotropy density expected ({nao}, {nao}), got {:?}",
            density.dim()
        )));
    }
    if !field
        .iter()
        .chain(density.iter())
        .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "g-xTB fixed-field H0 anisotropy inputs contain non-finite values".to_string(),
        ));
    }

    let mut shell_cgto_indices = Vec::new();
    prepare_shell_cgto_indices(basis, &mut shell_cgto_indices)?;
    let mut result = GxtbCartesianDerivativeComponent::zeros(nat);

    for iat in 0..nat {
        let is = basis.ish_at[iat];
        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let js = basis.ish_at[jat];
            let r2 = vec.iter().map(|value| value * value).sum::<Real>();

            for local_ish in 0..basis.nsh_at[iat] {
                let ish = is + local_ish;
                let ii = basis.iao_sh[ish];
                let cgto_i = basis
                    .cgtos
                    .get(shell_cgto_indices[ish])
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing column CGTO for fixed-field H0 anisotropy shell {ish}"
                        ))
                    })?;
                for local_jsh in 0..basis.nsh_at[jat] {
                    let jsh = js + local_jsh;
                    let jj = basis.iao_sh[jsh];
                    let cgto_j = basis
                        .cgtos
                        .get(shell_cgto_indices[jsh])
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing row CGTO for fixed-field H0 anisotropy shell {jsh}"
                            ))
                        })?;
                    let (_overlap, _dipole, _quadrupole, _doverlap, ddtmpi, ddtmpj, _, _) =
                        multipole_grad_cgto_gxtb_ordered(cgto_j, cgto_i, r2, &vec, basis.intcut);
                    let nao_i = basis.nao_sh[ish];
                    let nao_j = basis.nao_sh[jsh];
                    debug_assert_eq!(ddtmpi[0][0].dim(), (nao_j, nao_i));

                    let mut pair_gradient = [0.0; 3];
                    for mu in 0..nao_i {
                        let col = ii + mu;
                        for nu in 0..nao_j {
                            let row = jj + nu;
                            // Preserve the directed density contraction from
                            // ref/tblite/src/tblite/xtb/h0.f90:
                            // `pij = pmat(jj+jao, ii+iao, 1)`. The released
                            // traversal owns the reverse atom/image direction
                            // separately; pre-symmetrizing this AO weight halves
                            // an isolated directed boundary capture.
                            let weight = density[[row, col]];
                            if weight == 0.0 {
                                continue;
                            }
                            for dir in 0..3 {
                                for component in 0..3 {
                                    pair_gradient[dir] -= weight
                                        * (field[[iat, component]]
                                            * ddtmpi[dir][component][[nu, mu]]
                                            + field[[jat, component]]
                                                * ddtmpj[dir][component][[nu, mu]]);
                                }
                            }
                        }
                    }

                    for dir in 0..3 {
                        result.gradient[[iat, dir]] += pair_gradient[dir];
                        result.gradient[[jat, dir]] -= pair_gradient[dir];
                    }
                    for row in 0..3 {
                        for col in 0..3 {
                            result.sigma[[row, col]] += 0.5
                                * (vec[row] * pair_gradient[col] + pair_gradient[row] * vec[col]);
                        }
                    }
                }
            }
        }
    }

    Ok(result)
}

/// Derivative of the recovered static H0 anisotropy field at fixed AO dipole
/// adjoint.
///
/// The released molecular writer has no sigma mutation. Periodic structures
/// additionally require the strain derivative of the same translated-pair
/// field: its virial is `pair_gradient[row] * translated_vector[col]`.
/// Integral/shift response at fixed field is a separate contribution owned
/// by the preceding H0 Hamiltonian writer.
pub fn gxtb_h0_anisotropy_field_gradient(
    structure: &Structure,
    field_adjoint: ArrayView2<'_, Real>,
) -> Result<GxtbCartesianDerivativeComponent> {
    if field_adjoint.dim() != (structure.natoms, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 anisotropy field adjoint expected ({}, 3), got {:?}",
            structure.natoms,
            field_adjoint.dim()
        )));
    }
    let atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect::<Vec<_>>();
    let cutoff2 = GXTB_H0_ANISOTROPY_CUTOFF * GXTB_H0_ANISOTROPY_CUTOFF;
    let translations =
        crate::xtb::gxtb::gxtb_lattice_translations(structure, GXTB_H0_ANISOTROPY_CUTOFF)
            .map_err(|error| Error::InvalidInput(error.to_string()))?;
    let mut result = GxtbCartesianDerivativeComponent::zeros(structure.natoms);
    for iat in 0..structure.natoms {
        let position_i = structure.positions[iat];
        for jat in 0..iat {
            let position_j = structure.positions[jat];
            let pair_scale =
                gxtb_h0_anisotropy_pair_scale(atomic_numbers[iat], atomic_numbers[jat])?;
            let reference_distance =
                gxtb_h0_anisotropy_reference_distance(atomic_numbers[iat], atomic_numbers[jat])?;
            // The released x86 `get_anisotropy_gradient` outlined worker
            // (FUN_01371eb1) traverses only the central-cell lower triangle
            // (`jat < iat`) with no translation list; like the field producer
            // above, the pair kernel is extended over the bounded lattice-image
            // set so the derivative matches the periodic-corrected field
            // (molecules keep the single zero translation and the released
            // behavior).  Same-atom image pairs contribute no position
            // derivative (`rvec = -T` is position-independent) and stay
            // excluded.  Its scalar contraction uses field[j]-field[i] and
            // accumulates the resulting pair vector into i while subtracting
            // it from j.
            let adjoint_difference = [
                field_adjoint[[jat, 0]] - field_adjoint[[iat, 0]],
                field_adjoint[[jat, 1]] - field_adjoint[[iat, 1]],
                field_adjoint[[jat, 2]] - field_adjoint[[iat, 2]],
            ];
            for itr in 0..translations.nrows() {
                let rvec = [
                    position_i.x - position_j.x - translations[[itr, 0]],
                    position_i.y - position_j.y - translations[[itr, 1]],
                    position_i.z - position_j.z - translations[[itr, 2]],
                ];
                let r2 = rvec.iter().map(|value| value * value).sum::<Real>();
                if r2 <= Real::EPSILON || r2 > cutoff2 {
                    continue;
                }
                let distance = r2.sqrt();
                let argument = GXTB_H0_ANISOTROPY_STEEPNESS * (distance - reference_distance);
                let count = 0.5 * (1.0 + libm::erf(-argument));
                let count_derivative = -GXTB_H0_ANISOTROPY_STEEPNESS / std::f64::consts::PI.sqrt()
                    * (-argument * argument).exp();
                let dot = adjoint_difference[0] * rvec[0]
                    + adjoint_difference[1] * rvec[1]
                    + adjoint_difference[2] * rvec[2];
                for component in 0..3 {
                    let pair_gradient = pair_scale
                        * (count * adjoint_difference[component]
                            + count_derivative * dot * rvec[component] / distance);
                    result.gradient[[iat, component]] += pair_gradient;
                    result.gradient[[jat, component]] -= pair_gradient;
                    if structure.periodic != mctc::io::PeriodicBoundary::None {
                        for col in 0..3 {
                            result.sigma[[component, col]] += pair_gradient * rvec[col];
                        }
                    }
                }
            }
        }
    }
    Ok(result)
}
