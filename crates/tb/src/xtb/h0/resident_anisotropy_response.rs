// The periodic post-H0 anisotropy owner uses image-local dipole integrals.
// Translated self images contribute one AO block, distinct atoms contribute
// both transpose-related blocks, and the central onsite pass remains separate.
pub(crate) fn add_gxtb_resident_anisotropy_response(
    structure: &Structure, basis: &BasisSet, sources: ResponseSources,
    rows: ResponseRows, builder: &mut ResponseBuilder, jacobian: &mut ResponseBuilder,
) -> crate::error::Result<()> {
    let context = build_hamiltonian_derivative_context_with_cutoff(structure, basis, basis.realspace_cutoff(None))?;
    let mut indices = Vec::new();
    prepare_shell_cgto_indices(basis, &mut indices)?;
    let mut workspace = MultipoleCgtoWorkspace::default();
    for iat in 0..structure.natoms {
        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let r2 = vec.iter().map(|v| v * v).sum::<Real>();
            if r2 <= Real::EPSILON { continue; }
            for li in 0..basis.nsh_at[iat] {
                let ish = basis.ish_at[iat] + li;
                let cgto_i = &basis.cgtos[indices[ish]][0];
                for lj in 0..basis.nsh_at[jat] {
                    let jsh = basis.ish_at[jat] + lj;
                    let cgto_j = &basis.cgtos[indices[jsh]][0];
                    multipole_cgto_into(cgto_j, cgto_i, r2, &vec, basis.intcut, &mut workspace);
                    for mu in 0..basis.nao_sh[ish] { for nu in 0..basis.nao_sh[jsh] {
                        let col = basis.iao_sh[ish] + mu;
                        let row = basis.iao_sh[jsh] + nu;
                        let di = std::array::from_fn(|c| workspace.dipole[c][[nu, mu]]);
                        let (dj, _) = shift_multipole_operator_values(&vec, workspace.overlap[[nu, mu]], &di, &[0.0; 6]);
                        for axis in 0..3 {
                            let density_sources = [sources.p(row, col), sources.p(col, row)];
                            let count = if iat == jat { 1 } else { 2 };
                            for &p in &density_sources[..count] {
                                builder.linear(rows.anisotropy_adjoint + 3 * iat + axis, p, -0.5 * di[axis])?;
                                builder.linear(rows.anisotropy_adjoint + 3 * jat + axis, p, -0.5 * dj[axis])?;
                            }
                        }
                    }}
                }
            }
        }
        for li in 0..basis.nsh_at[iat] {
            let ish = basis.ish_at[iat] + li;
            for lj in 0..=li {
                let jsh = basis.ish_at[iat] + lj;
                multipole_cgto_into(&basis.cgtos[indices[jsh]][0], &basis.cgtos[indices[ish]][0],
                    0.0, &[0.0; 3], basis.intcut, &mut workspace);
                for mu in 0..basis.nao_sh[ish] { for nu in 0..basis.nao_sh[jsh] {
                    let col = basis.iao_sh[ish] + mu;
                    let row = basis.iao_sh[jsh] + nu;
                    for axis in 0..3 {
                        let target = rows.anisotropy_adjoint + 3 * iat + axis;
                        let coefficient = -workspace.dipole[axis][[nu, mu]];
                        builder.linear(target, sources.p(row, col), coefficient)?;
                        if li != lj { builder.linear(target, sources.p(col, row), coefficient)?; }
                    }
                }}
            }
        }
    }
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(structure, GXTB_H0_ANISOTROPY_CUTOFF)?;
    for iat in 0..structure.natoms {
        let zi = structure.elements[iat].atomic_number() as usize;
        for jat in 0..iat {
            let zj = structure.elements[jat].atomic_number() as usize;
            let scale = gxtb_h0_anisotropy_pair_scale(zi, zj)?;
            let reference = gxtb_h0_anisotropy_reference_distance(zi, zj)?;
            let mut derivative = [[0.0; 3]; 3];
            for image in translations.rows() {
                let vec = std::array::from_fn::<_, 3, _>(|c| structure.positions[iat][c] - structure.positions[jat][c] - image[c]);
                let r2 = vec.iter().map(|v| v * v).sum::<Real>();
                if r2 <= Real::EPSILON || r2 > GXTB_H0_ANISOTROPY_CUTOFF.powi(2) { continue; }
                let distance = r2.sqrt();
                let argument = GXTB_H0_ANISOTROPY_STEEPNESS * (distance - reference);
                let count = 0.5 * (1.0 + libm::erf(-argument));
                let radial = -GXTB_H0_ANISOTROPY_STEEPNESS / std::f64::consts::PI.sqrt() * (-argument * argument).exp();
                for axis in 0..3 { for component in 0..3 {
                    derivative[axis][component] += scale * (if axis == component { count } else { 0.0 }
                        + radial * vec[axis] * vec[component] / distance);
                }}
            }
            for axis in 0..3 { for component in 0..3 {
                for (moved, sign) in [(iat, 1.0), (jat, -1.0)] {
                    jacobian.linear(1 + 3 * moved + axis, rows.anisotropy_adjoint + 3 * jat + component,
                        sign * derivative[axis][component])?;
                    jacobian.linear(1 + 3 * moved + axis, rows.anisotropy_adjoint + 3 * iat + component,
                        -sign * derivative[axis][component])?;
                }
            }}
        }
    }
    // The maintained periodic post-H0 owner does not assign a strain term.
    Ok(())
}
