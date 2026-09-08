use super::{portable_erf_f32, GxtbAesAtomF32, GxtbAesDampingF32, GxtbAesWeightsF32};
use crate::error::{Error, Result};

/// Finite g-xTB AES potential in SCF storage order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbAesPotentialF32 {
    pub(crate) atom_scalar: Vec<f32>,
    pub(crate) atom_dipole: Vec<[f32; 3]>,
    /// Internal integral order `[xx, xy, xz, yy, yz, zz]`.
    pub(crate) atom_quadrupole: Vec<[f32; 6]>,
}

/// Borrowed geometry-static inputs for resident AO-density Mulliken projection.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbMullikenInputF32<'a> {
    pub(crate) overlap: &'a [f32],
    pub(crate) dipole_integrals: &'a [f32],
    /// Already-traceless native integrals `[xx, xy, xz, yy, yz, zz]`.
    pub(crate) quadrupole_integrals: &'a [f32],
    pub(crate) ao_to_shell: &'a [u32],
    pub(crate) ao_to_atom: &'a [u32],
    pub(crate) reference_shell: &'a [f32],
    pub(crate) reference_atom: &'a [f32],
}

/// AO ownership and neutral populations; integral buffers have a separate owner.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbMullikenReferenceF32<'a> {
    pub(crate) ao_to_shell: &'a [u32],
    pub(crate) ao_to_atom: &'a [u32],
    pub(crate) reference_shell: &'a [f32],
    pub(crate) reference_atom: &'a [f32],
}

impl<'a> GxtbMullikenInputF32<'a> {
    pub(crate) fn reference(self) -> GxtbMullikenReferenceF32<'a> {
        GxtbMullikenReferenceF32 {
            ao_to_shell: self.ao_to_shell,
            ao_to_atom: self.ao_to_atom,
            reference_shell: self.reference_shell,
            reference_atom: self.reference_atom,
        }
    }
}

/// Compact charge/magnetization and atomic multipole state projected from AO densities.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbMullikenStateF32 {
    pub(crate) shell: Vec<[f32; 2]>,
    pub(crate) atom: Vec<[f32; 2]>,
    pub(crate) dipole: Vec<[[f32; 3]; 2]>,
    /// Fortran atomic-state order `[xx, xy, yy, xz, yz, zz]`.
    pub(crate) quadrupole: Vec<[[f32; 6]; 2]>,
}

/// Released finite KFOCK AO cache and shell-charge response for one spin channel.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbKfockOutputF32 {
    pub(crate) cache: Vec<f32>,
    pub(crate) scalar_response: Vec<f32>,
}

/// Exact dense shell/multipole Fock output in the exposed solver convention.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbScfFockOutputF32 {
    pub(crate) alpha: Vec<f32>,
    pub(crate) beta: Option<Vec<f32>>,
}

#[inline]
fn dot3(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    lhs[0].mul_add(rhs[0], lhs[1].mul_add(rhs[1], lhs[2] * rhs[2]))
}

#[inline]
fn quadrupole_vector(q: [f32; 6], v: [f32; 3]) -> [f32; 3] {
    [
        q[0].mul_add(v[0], q[1].mul_add(v[1], q[3] * v[2])),
        q[1].mul_add(v[0], q[2].mul_add(v[1], q[4] * v[2])),
        q[3].mul_add(v[0], q[4].mul_add(v[1], q[5] * v[2])),
    ]
}

#[inline]
fn quadrupole_scalar(q: [f32; 6], v: [f32; 3]) -> f32 {
    dot3(v, quadrupole_vector(q, v))
}

#[inline]
fn scalar_shape(v: [f32; 3]) -> [f32; 6] {
    [
        v[0] * v[0],
        2.0 * v[0] * v[1],
        v[1] * v[1],
        2.0 * v[0] * v[2],
        2.0 * v[1] * v[2],
        v[2] * v[2],
    ]
}

#[inline]
fn vector_dot_shape(v: [f32; 3], w: [f32; 3]) -> [f32; 6] {
    [
        v[0] * w[0],
        v[1] * w[0] + v[0] * w[1],
        v[1] * w[1],
        v[2] * w[0] + v[0] * w[2],
        v[2] * w[1] + v[1] * w[2],
        v[2] * w[2],
    ]
}

#[inline]
fn trace_shape(q: [f32; 6]) -> [f32; 6] {
    [q[0], 2.0 * q[1], q[2], 2.0 * q[3], 2.0 * q[4], q[5]]
}

#[inline]
fn damping(amplitude: f32, slope: f32, distance: f32, reference: f32) -> f32 {
    0.5 * amplitude * (1.0 - portable_erf_f32(-slope * (distance - reference)))
}

/// Evaluate the finite SI Eq. 116/117 AES potential with deterministic pair reduction.
pub(crate) fn gxtb_aes_atom_potential_f32(
    positions: &[[f32; 3]],
    atoms: &[GxtbAesAtomF32],
    reference_distances: &[f32],
    damping_parameters: GxtbAesDampingF32,
    weights: GxtbAesWeightsF32,
) -> Result<GxtbAesPotentialF32> {
    const MAP: [usize; 6] = [0, 1, 3, 2, 4, 5];
    let nat = positions.len();
    if nat == 0
        || atoms.len() != nat
        || reference_distances.len() != nat * nat
        || !positions.iter().flatten().all(|value| value.is_finite())
        || !reference_distances.iter().all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "native-f32 AES potential requires equal nonempty finite atom arrays and an n×n reference matrix"
                .to_string(),
        ));
    }
    let parameter_values = damping_parameters
        .amplitudes
        .into_iter()
        .chain(damping_parameters.slopes)
        .chain([
            weights.charge_dipole,
            weights.dipole_dipole,
            weights.charge_quadrupole,
            weights.dipole_quadrupole,
            weights.quadrupole_quadrupole,
        ]);
    if !parameter_values.clone().all(f32::is_finite)
        || !atoms.iter().all(|atom| {
            atom.charge.is_finite()
                && atom.dipole_response.is_finite()
                && atom
                    .dipole
                    .iter()
                    .chain(&atom.quadrupole)
                    .all(|value| value.is_finite())
        })
    {
        return Err(Error::InvalidInput(
            "native-f32 AES potential contains non-finite model data".to_string(),
        ));
    }

    let mut output = GxtbAesPotentialF32 {
        atom_scalar: vec![0.0; nat],
        atom_dipole: vec![[0.0; 3]; nat],
        atom_quadrupole: vec![[0.0; 6]; nat],
    };
    for i in 0..nat {
        for j in i + 1..nat {
            let rvec = [
                positions[j][0] - positions[i][0],
                positions[j][1] - positions[i][1],
                positions[j][2] - positions[i][2],
            ];
            let r2 = dot3(rvec, rvec);
            if r2 <= 1.0e-20 {
                return Err(Error::InvalidInput(format!(
                    "native-f32 AES atoms {i}/{j} are coincident"
                )));
            }
            let r = r2.sqrt();
            let r3 = r * r2;
            let r5 = r3 * r2;
            let r7 = r5 * r2;
            let r9 = r7 * r2;
            let reference = reference_distances[i * nat + j];
            let f3 = damping(
                damping_parameters.amplitudes[0],
                damping_parameters.slopes[0],
                r,
                reference,
            );
            let f5 = damping(
                damping_parameters.amplitudes[1],
                damping_parameters.slopes[1],
                r,
                reference,
            );
            let f7 = damping(
                damping_parameters.amplitudes[2],
                damping_parameters.slopes[2],
                r,
                reference,
            );
            let f9 = damping(
                damping_parameters.amplitudes[3],
                damping_parameters.slopes[3],
                r,
                reference,
            );
            let sd = weights.charge_dipole * f3 / r3;
            let dd = weights.dipole_dipole * f5 / r5;
            let sq = weights.charge_quadrupole * f5 / r5;
            let dq = weights.dipole_quadrupole * f7 / r7;
            let qq = weights.quadrupole_quadrupole * f9 / (3.0 * r9);
            let ai = atoms[i];
            let aj = atoms[j];
            let r_mui = dot3(rvec, ai.dipole);
            let r_muj = dot3(rvec, aj.dipole);
            let ti_rr = quadrupole_scalar(ai.quadrupole, rvec);
            let tj_rr = quadrupole_scalar(aj.quadrupole, rvec);
            let ti_r = quadrupole_vector(ai.quadrupole, rvec);
            let tj_r = quadrupole_vector(aj.quadrupole, rvec);

            output.atom_scalar[i] -= aj.dipole_response * sd * r_muj;
            output.atom_scalar[j] += ai.dipole_response * sd * r_mui;
            output.atom_scalar[i] += sq * tj_rr;
            output.atom_scalar[j] += sq * ti_rr;
            for axis in 0..3 {
                output.atom_dipole[i][axis] += ai.dipole_response * sd * aj.charge * rvec[axis];
                output.atom_dipole[j][axis] -= aj.dipole_response * sd * ai.charge * rvec[axis];
                let response = ai.dipole_response * aj.dipole_response;
                output.atom_dipole[i][axis] +=
                    response * dd * (r2 * aj.dipole[axis] - 3.0 * r_muj * rvec[axis]);
                output.atom_dipole[j][axis] +=
                    response * dd * (r2 * ai.dipole[axis] - 3.0 * r_mui * rvec[axis]);
                output.atom_dipole[i][axis] +=
                    ai.dipole_response * dq * (5.0 * tj_rr * rvec[axis] - 2.0 * r2 * tj_r[axis]);
                output.atom_dipole[j][axis] -=
                    aj.dipole_response * dq * (5.0 * ti_rr * rvec[axis] - 2.0 * r2 * ti_r[axis]);
            }

            let shape = scalar_shape(rvec);
            let ti_muj_shape = vector_dot_shape(rvec, aj.dipole);
            let tj_mui_shape = vector_dot_shape(rvec, ai.dipole);
            let ti_tj_rr_shape_i = vector_dot_shape(rvec, tj_r);
            let ti_tj_rr_shape_j = vector_dot_shape(rvec, ti_r);
            let trace_shape_i = trace_shape(aj.quadrupole);
            let trace_shape_j = trace_shape(ai.quadrupole);
            let trace_i = ai.quadrupole[0] + ai.quadrupole[2] + ai.quadrupole[5];
            let trace_j = aj.quadrupole[0] + aj.quadrupole[2] + aj.quadrupole[5];
            let r4 = r2 * r2;
            for component in 0..6 {
                let mapped = MAP[component];
                let diagonal = matches!(component, 0 | 2 | 5) as u8 as f32;
                let dq_i_shape = 5.0 * r_muj * shape[component]
                    - 2.0 * r2 * ti_muj_shape[component]
                    - diagonal * r2 * r_muj;
                let dq_j_shape = 5.0 * r_mui * shape[component]
                    - 2.0 * r2 * tj_mui_shape[component]
                    - diagonal * r2 * r_mui;
                let qq_i_shape = 35.0 * shape[component] * tj_rr
                    - 20.0 * r2 * ti_tj_rr_shape_i[component]
                    + 3.0 * r4 * trace_shape_i[component]
                    - diagonal * (5.0 * r2 * tj_rr + r4 * trace_j);
                let qq_j_shape = 35.0 * ti_rr * shape[component]
                    - 20.0 * r2 * ti_tj_rr_shape_j[component]
                    + 3.0 * r4 * trace_shape_j[component]
                    - diagonal * (5.0 * r2 * ti_rr + r4 * trace_i);
                output.atom_quadrupole[i][mapped] += aj.charge * sq * shape[component]
                    - aj.dipole_response * dq * dq_i_shape
                    + qq * qq_i_shape;
                output.atom_quadrupole[j][mapped] += ai.charge * sq * shape[component]
                    + ai.dipole_response * dq * dq_j_shape
                    + qq * qq_j_shape;
            }
        }
    }
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gxtb_scf_fock_f32(
    h0: &[f32],
    overlap: &[f32],
    dipole_integrals: &[f32],
    quadrupole_integrals: &[f32],
    ao_to_atom: &[u32],
    ao_to_shell: &[u32],
    shell_potential: &[[f32; 2]],
    atom_dipole_potential: &[[[f32; 3]; 2]],
    atom_quadrupole_potential: &[[[f32; 6]; 2]],
    nspin: usize,
    n: usize,
) -> Result<GxtbScfFockOutputF32> {
    let square = n
        .checked_mul(n)
        .ok_or_else(|| Error::InvalidInput("native-f32 SCF Fock extent overflows".to_string()))?;
    if n == 0
        || !(1..=2).contains(&nspin)
        || h0.len() != square
        || overlap.len() != square
        || dipole_integrals.len() != 3 * square
        || quadrupole_integrals.len() != 6 * square
        || ao_to_atom.len() != n
        || ao_to_shell.len() != n
        || shell_potential.is_empty()
        || atom_dipole_potential.len() != atom_quadrupole_potential.len()
        || atom_dipole_potential.is_empty()
    {
        return Err(Error::InvalidInput(
            "native-f32 SCF Fock input shapes are inconsistent".to_string(),
        ));
    }
    if !h0
        .iter()
        .chain(overlap)
        .chain(dipole_integrals)
        .chain(quadrupole_integrals)
        .all(|value| value.is_finite())
        || !shell_potential
            .iter()
            .flatten()
            .all(|value| value.is_finite())
        || !atom_dipole_potential
            .iter()
            .flatten()
            .flatten()
            .chain(atom_quadrupole_potential.iter().flatten().flatten())
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "native-f32 SCF Fock contains non-finite data".to_string(),
        ));
    }
    for ao in 0..n {
        if ao_to_atom[ao] as usize >= atom_dipole_potential.len()
            || ao_to_shell[ao] as usize >= shell_potential.len()
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 SCF Fock AO {ao} owner is out of bounds"
            )));
        }
    }

    let mut alpha = vec![0.0; square];
    let mut beta = (nspin == 2).then(|| vec![0.0; square]);
    for row in 0..n {
        let atom_row = ao_to_atom[row] as usize;
        let shell_row = ao_to_shell[row] as usize;
        for col in 0..n {
            let atom_col = ao_to_atom[col] as usize;
            let shell_col = ao_to_shell[col] as usize;
            let index = row * n + col;
            let reverse = col * n + row;
            let channel_shift = |channel: usize| {
                let scalar = 0.5
                    * overlap[index]
                    * (shell_potential[shell_row][channel] + shell_potential[shell_col][channel]);
                let mut dipole = 0.0;
                for component in 0..3 {
                    dipole += 0.5
                        * (dipole_integrals[component * square + index]
                            * atom_dipole_potential[atom_col][channel][component]
                            + dipole_integrals[component * square + reverse]
                                * atom_dipole_potential[atom_row][channel][component]);
                }
                let mut quadrupole = 0.0;
                for component in 0..6 {
                    quadrupole += 0.5
                        * (quadrupole_integrals[component * square + index]
                            * atom_quadrupole_potential[atom_col][channel][component]
                            + quadrupole_integrals[component * square + reverse]
                                * atom_quadrupole_potential[atom_row][channel][component]);
                }
                scalar + dipole + quadrupole
            };
            let charge = h0[index] - channel_shift(0);
            if let Some(beta_values) = beta.as_mut() {
                let magnet = -channel_shift(1);
                alpha[index] = charge + magnet;
                beta_values[index] = charge - magnet;
            } else {
                alpha[index] = charge;
            }
        }
    }
    Ok(GxtbScfFockOutputF32 { alpha, beta })
}
