#[cfg(test)]
#[path = "resident_response_tests.rs"]
mod resident_response_tests;

include!("resident_anisotropy_response.rs");

// Geometry-only lowering of the exact dual-basis H0 derivative traversal.
// No density, weighted density, or live potential is accepted by this producer.
use crate::xtb::gxtb::response::resident::{Builder as ResponseBuilder, Rows as ResponseRows, Sources as ResponseSources};

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_gxtb_resident_h0_response(
    h0: &CoreHamiltonian, structure: &Structure, basis: &BasisSet,
    normal: &BasisSet, context: &HamiltonianDerivativeContext,
    selfenergy: &[Real], selfenergy_cn: &[Real],
    h0_qeff: &[Real], normal_qeff: &[Real],
    sources: ResponseSources, rows: ResponseRows, builder: &mut ResponseBuilder,
) -> crate::error::Result<()> {
    let nat = structure.natoms;
    if !h0.is_gxtb() || basis.nao != normal.nao || basis.nsh != normal.nsh
        || basis.iao_sh != normal.iao_sh || basis.nao_sh != normal.nao_sh
        || sources.nao != basis.nao || sources.nsh != basis.nsh || sources.nat != nat
        || rows.nat != nat || selfenergy.len() != basis.nsh || selfenergy_cn.len() != basis.nsh
    { return Err(crate::error::Error::InvalidInput("resident H0 response requires matching g-xTB dual bases".into())); }
    let mut metadata = H0PreparedMetadata::default();
    metadata.ensure(structure, basis, h0)?;
    ensure_h0_derivative_recurrence_support(basis, metadata.shell_meta())?;
    let mut normal_indices = Vec::new();
    let mut normal_cutoffs = Vec::new();
    prepare_shell_cgto_indices(normal, &mut normal_indices)?;
    prepare_shell_pair_screening_cutoffs(normal, &normal_indices, normal.intcut, &mut normal_cutoffs)?;
    let h0_derivatives = crate::xtb::qvszp::qvszp_descriptor_derivative_cgtos(structure, h0_qeff, true)?;
    let normal_derivatives = crate::xtb::qvszp::qvszp_descriptor_derivative_cgtos(structure, normal_qeff, false)?;
    let field = gxtb_h0_anisotropy_field(structure)?;
    let mut coefficient_workspace = MultipoleCgtoWorkspace::default();
    for iat in 0..nat {
        let type_i = metadata.atom_type_indices()[iat];
        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let type_j = metadata.atom_type_indices()[jat];
            let r2 = vec.iter().map(|v| v * v).sum::<Real>();
            let distance = r2.sqrt();
            if distance <= 1.0e-14 { continue; }
            let m = pair.multiplicity;
            let rad = (h0.rad[type_i] + h0.rad[type_j]).max(1.0e-12);
            let root = (distance / rad).sqrt();
            let droot = if root.abs() > 1.0e-16 { 0.5 / (rad * root) } else { 0.0 };
            let block = gxtb_diatomic_scaled_overlap_block_with_raw_gradient_and_basis_derivatives(
                basis, iat, jat, type_i, type_j, r2, &vec, h0, Some(&h0_derivatives),
            )?;
            for li in 0..basis.nsh_at[iat] {
                let ish = basis.ish_at[iat] + li;
                let cgto_i = &normal.cgtos[normal_indices[ish]][0];
                for lj in 0..basis.nsh_at[jat] {
                    let jsh = basis.ish_at[jat] + lj;
                    let key = shell_pair_key(basis.nsh, jsh, ish);
                    let normal_active = r2 <= normal_cutoffs[key];
                    if r2 > metadata.shell_pair_screening_cutoff2()[key] && !normal_active { continue; }
                    let cgto_j = &normal.cgtos[normal_indices[jsh]][0];
                    let pi = h0.shell_polynomial_value(type_i, li, root, distance / rad, r2 / rad);
                    let pj = h0.shell_polynomial_value(type_j, lj, root, distance / rad, r2 / rad);
                    let dpi = h0.shell_polynomial_radial_derivative(type_i, li, droot, 1.0 / rad, 2.0 * distance / rad);
                    let dpj = h0.shell_polynomial_radial_derivative(type_j, lj, droot, 1.0 / rad, 2.0 * distance / rad);
                    let scale = h0.hscale[[lj, li, type_j, type_i]];
                    let hs = scale * pi * pj;
                    let hij = 0.5 * (selfenergy[ish] + selfenergy[jsh]) * hs;
                    let dhij = 0.5 * (selfenergy[ish] + selfenergy[jsh]) * scale * (dpi * pj + pi * dpj);
                    let (_, _, _, ds, ddi, ddj, dqi, dqj) =
                        multipole_grad_cgto_gxtb_ordered(cgto_j, cgto_i, r2, &vec, normal.intcut);
                    for mu in 0..basis.nao_sh[ish] {
                        for nu in 0..basis.nao_sh[jsh] {
                            let col = basis.iao_sh[ish] + mu;
                            let row = basis.iao_sh[jsh] + nu;
                            let p = sources.p(row, col);
                            let w = sources.w(row, col);
                            let bi = SMAP[li] + mu;
                            let bj = SMAP[lj] + nu;
                            let overlap = block.scaled_overlap[[bj, bi]];
                            for axis in 0..3 {
                                let eht = m * (hij * block.scaled_doverlap[[axis, bj, bi]]
                                    + overlap * dhij * vec[axis] / distance);
                                add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, 0, p, eht)?;
                                let overlap_coefficient = -0.5 * m * ds[axis][[nu, mu]];
                                add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, p,
                                    sources.scalar_potential + ish, overlap_coefficient)?;
                                add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, p,
                                    sources.scalar_potential + jsh, overlap_coefficient)?;
                                add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, 0, w, 2.0 * overlap_coefficient)?;
                                let mut static_field = 0.0;
                                for component in 0..3 {
                                    let ci = -0.5 * m * ddi[axis][component][[nu, mu]];
                                    let cj = -0.5 * m * ddj[axis][component][[nu, mu]];
                                    add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, p,
                                        sources.dipole_potential + 3 * iat + component, ci)?;
                                    add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, p,
                                        sources.dipole_potential + 3 * jat + component, cj)?;
                                    static_field += ci * field[[iat, component]] + cj * field[[jat, component]];
                                }
                                add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, 0, p, static_field)?;
                                for component in 0..6 {
                                    add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, p,
                                        sources.quadrupole_potential + 6 * iat + component,
                                        -0.5 * m * dqi[axis][component][[nu, mu]])?;
                                    add_resident_pair_axis(builder, rows, iat, jat, &vec, axis, p,
                                        sources.quadrupole_potential + 6 * jat + component,
                                        -0.5 * m * dqj[axis][component][[nu, mu]])?;
                                }
                            }
                            builder.linear(rows.post_cn + iat, p, m * overlap * 0.5 * selfenergy_cn[ish] * hs)?;
                            builder.linear(rows.post_cn + jat, p, m * overlap * 0.5 * selfenergy_cn[jsh] * hs)?;
                            for (atom, derivative) in [(iat, block.h0_basis_derivative_i.as_ref()), (jat, block.h0_basis_derivative_j.as_ref())] {
                                let value = hij * derivative.ok_or_else(|| Error::InvalidInput("missing H0 basis response block".into()))?[[bj, bi]];
                                builder.linear(rows.h0_qeff + atom, p, value)?;
                                if !pair.is_same_atom() { builder.linear(rows.h0_qeff + atom, sources.p(col, row), value)?; }
                            }
                        }
                    }
                    if normal_active {
                        for (atom, row_cgto, col_cgto) in [
                            (iat, cgto_j, &normal_derivatives[iat][li]),
                            (jat, &normal_derivatives[jat][lj], cgto_i),
                        ] {
                            multipole_cgto_into(row_cgto, col_cgto, r2, &vec, normal.intcut, &mut coefficient_workspace);
                            add_resident_normal_coefficient_block(builder, sources, rows.normal_qeff + atom,
                                normal, iat, jat, ish, jsh, 0.5 * m, &vec, false, &field, &coefficient_workspace)?;
                        }
                    }
                }
            }
        }
        for li in 0..basis.nsh_at[iat] {
            let ish = basis.ish_at[iat] + li;
            for mu in 0..basis.nao_sh[ish] {
                let ao = basis.iao_sh[ish] + mu;
                builder.linear(rows.post_cn + iat, sources.p(ao, ao), selfenergy_cn[ish])?;
            }
            // The central onsite coefficient callback is a separate owner,
            // with one local multipole endpoint and both scalar AO endpoints.
            for lj in 0..normal.nsh_at[iat] {
                let jsh = normal.ish_at[iat] + lj;
                if normal_cutoffs[shell_pair_key(normal.nsh, jsh, ish)] < 0.0 { continue; }
                let cgto_i = &normal.cgtos[normal_indices[ish]][0];
                let cgto_j = &normal.cgtos[normal_indices[jsh]][0];
                for (row_cgto, col_cgto) in [
                    (cgto_j, &normal_derivatives[iat][li]),
                    (&normal_derivatives[iat][lj], cgto_i),
                ] {
                    multipole_cgto_into(row_cgto, col_cgto, 0.0, &[0.0; 3], normal.intcut, &mut coefficient_workspace);
                    add_resident_normal_coefficient_block(builder, sources, rows.normal_qeff + iat,
                        normal, iat, iat, ish, jsh, 1.0, &[0.0; 3], true, &field, &coefficient_workspace)?;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_resident_pair_axis(
    builder: &mut ResponseBuilder, rows: ResponseRows, iat: usize, jat: usize,
    vec: &[Real; 3], axis: usize, left: usize, right: usize, value: Real,
) -> crate::error::Result<()> {
    builder.add(rows.post_gradient + 3 * iat + axis, left, right, value)?;
    builder.add(rows.post_gradient + 3 * jat + axis, left, right, -value)?;
    for other in 0..3 {
        builder.add(rows.post_sigma + 3 * axis + other, left, right, 0.5 * value * vec[other])?;
        builder.add(rows.post_sigma + 3 * other + axis, left, right, 0.5 * value * vec[other])?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_resident_normal_coefficient_block(
    builder: &mut ResponseBuilder, sources: ResponseSources, target: usize,
    basis: &BasisSet, iat: usize, jat: usize, ish: usize, jsh: usize, scale: Real,
    vec: &[Real; 3], onsite: bool, field: &Array2<Real>, workspace: &MultipoleCgtoWorkspace,
) -> crate::error::Result<()> {
    for mu in 0..basis.nao_sh[ish] {
        for nu in 0..basis.nao_sh[jsh] {
            let col = basis.iao_sh[ish] + mu;
            let row = basis.iao_sh[jsh] + nu;
            let p = sources.p(row, col);
            let overlap = workspace.overlap[[nu, mu]];
            builder.add(target, p, sources.scalar_potential + ish, -scale * overlap)?;
            builder.add(target, p, sources.scalar_potential + jsh, -scale * overlap)?;
            builder.linear(target, sources.w(row, col), -2.0 * scale * overlap)?;
            let di = std::array::from_fn(|c| workspace.dipole[c][[nu, mu]]);
            let qi = std::array::from_fn(|c| workspace.quadrupole[c][[nu, mu]]);
            let (dj, qj) = if onsite { ([0.0; 3], [0.0; 6]) }
                else { shift_multipole_operator_values(vec, overlap, &di, &qi) };
            let mut static_field = 0.0;
            for component in 0..3 {
                builder.add(target, p, sources.dipole_potential + 3 * iat + component, -scale * di[component])?;
                builder.add(target, p, sources.dipole_potential + 3 * jat + component, -scale * dj[component])?;
                static_field -= scale * (di[component] * field[[iat, component]] + dj[component] * field[[jat, component]]);
            }
            builder.linear(target, p, static_field)?;
            for component in 0..6 {
                builder.add(target, p, sources.quadrupole_potential + 6 * iat + component, -scale * qi[component])?;
                builder.add(target, p, sources.quadrupole_potential + 6 * jat + component, -scale * qj[component])?;
            }
        }
    }
    Ok(())
}
