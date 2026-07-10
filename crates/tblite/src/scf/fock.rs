use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::scf::potential::{Potential, ScfPotentialScratch};
use crate::scf::scc_potential::build_scc_potential;
use crate::wavefunction::Wavefunction;
use crate::xtb::h0::{
    apply_gxtb_addanisotropich1_matrix, gxtb_addanisotropich1_recovered_scf_call_sites,
    CoreHamiltonian, GxtbAddAnisotropicH1MatrixSources, GxtbAddAnisotropicH1SpinTarget,
    HamiltonianIntegrals, SparseIntegralKernelCache,
};
use mctc::io::Structure;
use ndarray::Array2;

const TB_GXTB_AES_ADDANISOTROPICH1_SCALE: &str = "TB_GXTB_AES_ADDANISOTROPICH1_SCALE";

#[cfg(test)]
pub(crate) fn build_fock_matrix(
    hamiltonian: &CoreHamiltonian,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
) -> Result<Array2<f64>> {
    let mut fock = Array2::zeros(h0.dim());
    build_fock_matrix_into(
        &mut fock,
        hamiltonian,
        h0,
        wfn,
        overlap,
        structure,
        basis,
        integrals,
    )?;
    Ok(fock)
}

pub(crate) fn build_fock_matrix_into(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
) -> Result<()> {
    if fock.dim() != h0.dim() {
        return Err(Error::InvalidInput(format!(
            "Fock buffer shape mismatch: got {:?}, expected {:?}",
            fock.dim(),
            h0.dim()
        )));
    }

    // 1. Start with preassembled core Hamiltonian.
    fock.assign(h0);

    // 2. Add density-dependent potential shifts in Fortran add_pot_to_h1 form.
    let potential = build_scc_potential(hamiltonian, wfn, structure, basis, None);
    apply_prepared_density_dependent_potential_from_integrals(
        fock, overlap, &potential, basis, 0, 1.0, integrals,
    );

    Ok(())
}

/// Apply the two recovered `scf_` call sites of the closed-binary
/// `addanisotropich1_` operator for g-xTB AES.
///
/// Binary recovery ledger.  The real call sites do not consume the static H0
/// anisotropy probe field.  `scf_` calls `xtb_aespot_mp_setvsdq_`, receives
/// three atom-indexed buffers (`VS`, `VD`, `VQ`), and then calls
/// `addanisotropich1_` twice immediately before DIIS/solve.  For unrestricted
/// runs the conditional call writes the second packed spin block first; the
/// unconditional call then writes the first packed spin block.  Both calls use
/// the same charge-channel `VS/VD/VQ` buffers, so this helper deliberately
/// applies the same correction to every live spin Fock block and ignores any
/// magnetization channel in `ScfPotentialScratch`.
///
/// The live replay is default-on because the `setvsdq_` source and the
/// three-loop AO half-sum insertion have binary parity.  Set
/// `TB_GXTB_AES_ADDANISOTROPICH1_SCALE=0` to disable the replay for diagnostic
/// ablation, or to any other finite value for binary-origin scale scans.
pub(crate) fn apply_gxtb_aes_addanisotropich1_call_sites(
    focks: &mut [Array2<f64>],
    potential: &ScfPotentialScratch,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
) -> Result<usize> {
    let replay_scale = gxtb_aes_addanisotropich1_scale_from_env();
    if replay_scale == 0.0 {
        return Ok(0);
    }
    if focks.is_empty() || potential.nspin == 0 || potential.vat.ncols() == 0 {
        return Ok(0);
    }

    let nao = basis.nao();
    let nat = basis.nsh_at.len().min(potential.nat);
    if nat == 0 {
        return Ok(0);
    }
    for (idx, fock) in focks.iter().enumerate() {
        if fock.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES addanisotropich1 call-site Fock block {idx} has dimensions {:?}, expected ({nao}, {nao})",
                fock.dim()
            )));
        }
    }

    let scalar = potential.vat.column(0);
    let vector = Array2::from_shape_fn((nat, 3), |(iat, component)| {
        potential.vdp[[component, iat, 0]]
    });
    let quadrupole = Array2::from_shape_fn((nat, 6), |(iat, component)| {
        potential.vqp[[component, iat, 0]]
    });
    let (dipole, quadrupole_integrals) =
        integrals.materialize_global_origin_multipoles_dense(basis, structure)?;

    let mut correction = Array2::zeros((nao, nao));
    apply_gxtb_addanisotropich1_matrix(
        &mut correction,
        basis,
        GxtbAddAnisotropicH1MatrixSources {
            scalar_potential: Some(scalar),
            scalar_integral: Some(integrals.overlap.view()),
            vector_potential: Some(vector.view()),
            vector_integrals: Some(&dipole),
            quadrupole_potential: Some(quadrupole.view()),
            quadrupole_integrals: Some(&quadrupole_integrals),
        },
    )?;

    let active_nspin = focks.len().min(potential.nspin.max(1));
    let call_sites = gxtb_addanisotropich1_recovered_scf_call_sites(active_nspin);
    for call_site in &call_sites {
        let spin_index = match call_site.spin_target {
            GxtbAddAnisotropicH1SpinTarget::FirstSpinBlock => 0usize,
            GxtbAddAnisotropicH1SpinTarget::SecondSpinBlock => 1usize,
        };
        if let Some(fock) = focks.get_mut(spin_index) {
            for row in 0..nao {
                for col in row..nao {
                    fock[[row, col]] += replay_scale * correction[[row, col]];
                }
            }
        }
    }

    Ok(call_sites.len())
}

pub(crate) fn gxtb_aes_addanisotropich1_scale_from_env() -> f64 {
    gxtb_aes_addanisotropich1_scale_from_value(
        std::env::var(TB_GXTB_AES_ADDANISOTROPICH1_SCALE)
            .ok()
            .as_deref(),
    )
}

fn gxtb_aes_addanisotropich1_scale_from_value(value: Option<&str>) -> f64 {
    value
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite())
        .unwrap_or(1.0)
}

/// Apply Coulomb potential from atomic charges
#[cfg(test)]
pub(crate) fn apply_density_dependent_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &mut Potential,
    basis: &BasisSet,
    structure: &Structure,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    prepare_potential_for_fock(potential, basis, structure);
    apply_prepared_density_dependent_potential(
        fock,
        overlap,
        potential,
        basis,
        0,
        1.0,
        dipole_integrals,
        quadrupole_integrals,
    );
}

pub(crate) fn prepare_shell_potential_for_fock(
    potential: &mut ScfPotentialScratch,
    basis: &BasisSet,
    structure: &Structure,
) {
    if potential.nspin == 0 {
        return;
    }
    let nspin_vsh = potential
        .nspin
        .min(potential.vat.ncols())
        .min(potential.vsh.ncols());
    let shell_rows = basis.nsh.min(potential.vsh.nrows());
    let nat = structure.natoms.min(potential.vat.nrows());
    for spin in 0..nspin_vsh {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            if iat < nat {
                potential.vsh[[ish, spin]] += potential.vat[[iat, spin]];
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn prepare_potential_for_fock(
    potential: &mut Potential,
    basis: &BasisSet,
    structure: &Structure,
) {
    if potential.nspin == 0 {
        return;
    }
    let nspin_vsh = potential
        .nspin
        .min(potential.vat.ncols())
        .min(potential.vsh.ncols());
    let shell_rows = basis.nsh.min(potential.vsh.nrows());
    let nat = structure.natoms.min(potential.vat.nrows());
    let nspin_vao = nspin_vsh.min(potential.vao.ncols());

    for spin in 0..nspin_vao {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            let phi = if iat < nat {
                potential.vat[[iat, spin]]
            } else {
                0.0
            };
            let v_shell = potential.vsh[[ish, spin]] + phi;
            potential.vsh[[ish, spin]] = v_shell;

            let iao = basis.iao_sh[ish];
            let nbf = basis.nao_sh[ish];
            for iao_local in 0..nbf {
                potential.vao[[iao + iao_local, spin]] += v_shell;
            }
        }
    }

    for spin in nspin_vao..nspin_vsh {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            if iat < nat {
                potential.vsh[[ish, spin]] += potential.vat[[iat, spin]];
            }
        }
    }
}

/// Shared kernel for applying density-dependent potential to Fock matrix.
/// Uses a single AOxAO traversal while preserving the per-entry subtraction
/// order of overlap, then dipole, then quadrupole shifts.
pub fn apply_prepared_density_dependent_potential_kernel(
    mut fock_a: Option<&mut Array2<f64>>,
    scale_a: f64,
    mut fock_b: Option<&mut Array2<f64>>,
    scale_b: f64,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    let nao = basis.nao();

    match (dipole_integrals, quadrupole_integrals) {
        (Some(dip), Some(quad)) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        dip_shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * dip_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * dip_shift;
                    }

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        quad_shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * quad_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * quad_shift;
                    }
                }
            }
        }
        (Some(dip), None) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        dip_shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * dip_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * dip_shift;
                    }
                }
            }
        }
        (None, Some(quad)) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        quad_shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * quad_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * quad_shift;
                    }
                }
            }
        }
        (None, None) => {
            for mu in 0..nao {
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }
                }
            }
        }
    }
}

/// Apply density-dependent potential to a single Fock matrix.
pub fn apply_prepared_density_dependent_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    apply_prepared_density_dependent_potential_kernel(
        Some(fock),
        scale,
        None::<&mut Array2<f64>>,
        0.0,
        overlap,
        potential,
        basis,
        ispin,
        dipole_integrals,
        quadrupole_integrals,
    );
}

/// Apply density-dependent potential to two Fock matrices with different scales.
/// Avoids recomputing shifts when both matrices need the same potential.
pub fn apply_prepared_density_dependent_potential_pair(
    fock_a: &mut Array2<f64>,
    scale_a: f64,
    fock_b: &mut Array2<f64>,
    scale_b: f64,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    apply_prepared_density_dependent_potential_kernel(
        Some(fock_a),
        scale_a,
        Some(fock_b),
        scale_b,
        overlap,
        potential,
        basis,
        ispin,
        dipole_integrals,
        quadrupole_integrals,
    );
}

pub(crate) fn apply_prepared_density_dependent_potential_from_integrals(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
) {
    let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
    apply_prepared_density_dependent_potential_from_integrals_cached(
        fock,
        overlap,
        potential,
        basis,
        ispin,
        scale,
        integrals,
        &sparse_cache,
    );
}

trait SparseMultipolePotentialAccess {
    fn vdp(&self, component: usize, atom: usize, ispin: usize) -> f64;
    fn vqp(&self, component: usize, atom: usize, ispin: usize) -> f64;
}

impl SparseMultipolePotentialAccess for Potential {
    #[inline]
    fn vdp(&self, component: usize, atom: usize, ispin: usize) -> f64 {
        self.vdp[[component, atom, ispin]]
    }

    #[inline]
    fn vqp(&self, component: usize, atom: usize, ispin: usize) -> f64 {
        self.vqp[[component, atom, ispin]]
    }
}

impl SparseMultipolePotentialAccess for ScfPotentialScratch {
    #[inline]
    fn vdp(&self, component: usize, atom: usize, ispin: usize) -> f64 {
        self.vdp[[component, atom, ispin]]
    }

    #[inline]
    fn vqp(&self, component: usize, atom: usize, ispin: usize) -> f64 {
        self.vqp[[component, atom, ispin]]
    }
}

fn apply_sparse_multipole_shifts<P, F>(
    basis: &BasisSet,
    ispin: usize,
    integrals: &HamiltonianIntegrals,
    potential: &P,
    apply_shift: F,
) where
    P: SparseMultipolePotentialAccess,
    F: FnMut(usize, usize, f64, f64),
{
    apply_sparse_multipole_shifts_impl(basis, ispin, integrals, potential, false, apply_shift);
}

fn apply_sparse_multipole_shifts_upper<P, F>(
    basis: &BasisSet,
    ispin: usize,
    integrals: &HamiltonianIntegrals,
    potential: &P,
    apply_shift: F,
) where
    P: SparseMultipolePotentialAccess,
    F: FnMut(usize, usize, f64, f64),
{
    apply_sparse_multipole_shifts_impl(basis, ispin, integrals, potential, true, apply_shift);
}

fn apply_sparse_multipole_shifts_impl<P, F>(
    basis: &BasisSet,
    ispin: usize,
    integrals: &HamiltonianIntegrals,
    potential: &P,
    upper_only: bool,
    mut apply_shift: F,
) where
    P: SparseMultipolePotentialAccess,
    F: FnMut(usize, usize, f64, f64),
{
    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let Some(entry) = integrals.multipole_fock_descriptor(*fock_ref) else {
                continue;
            };
            let block = &integrals.multipole_blocks[entry.block_idx];
            let reverse = if entry.reverse_idx.is_some() {
                block.reverse(integrals)
            } else {
                None
            };

            let mu_at = basis.sh2at[entry.col_shell];
            let nu_at = basis.sh2at[entry.row_shell];
            let vdp_mu = [
                potential.vdp(0, mu_at, ispin),
                potential.vdp(1, mu_at, ispin),
                potential.vdp(2, mu_at, ispin),
            ];
            let vdp_nu = [
                potential.vdp(0, nu_at, ispin),
                potential.vdp(1, nu_at, ispin),
                potential.vdp(2, nu_at, ispin),
            ];
            let vqp_mu = [
                potential.vqp(0, mu_at, ispin),
                potential.vqp(1, mu_at, ispin),
                potential.vqp(2, mu_at, ispin),
                potential.vqp(3, mu_at, ispin),
                potential.vqp(4, mu_at, ispin),
                potential.vqp(5, mu_at, ispin),
            ];
            let vqp_nu = [
                potential.vqp(0, nu_at, ispin),
                potential.vqp(1, nu_at, ispin),
                potential.vqp(2, nu_at, ispin),
                potential.vqp(3, nu_at, ispin),
                potential.vqp(4, nu_at, ispin),
                potential.vqp(5, nu_at, ispin),
            ];

            for col_offset in 0..entry.col_len {
                let mu = entry.col_start + col_offset;
                for row_offset in 0..entry.row_len {
                    let nu = entry.row_start + row_offset;
                    if upper_only && mu > nu {
                        continue;
                    }

                    let mut dip_shift = 0.0;
                    let mut quad_shift = 0.0;

                    match (entry.transposed, reverse) {
                        (true, Some(reverse_block)) => {
                            for ic in 0..3 {
                                let d_mu_nu =
                                    integrals.dipole_value(block, ic, col_offset, row_offset);
                                let d_nu_mu = integrals.dipole_value(
                                    reverse_block,
                                    ic,
                                    col_offset,
                                    row_offset,
                                );
                                dip_shift +=
                                    0.5 * d_mu_nu * vdp_nu[ic] + 0.5 * d_nu_mu * vdp_mu[ic];
                            }
                            for ic in 0..6 {
                                let q_mu_nu =
                                    integrals.quadrupole_value(block, ic, col_offset, row_offset);
                                let q_nu_mu = integrals.quadrupole_value(
                                    reverse_block,
                                    ic,
                                    col_offset,
                                    row_offset,
                                );
                                quad_shift +=
                                    0.5 * q_mu_nu * vqp_nu[ic] + 0.5 * q_nu_mu * vqp_mu[ic];
                            }
                        }
                        (true, None) => {
                            for ic in 0..3 {
                                let d_mu_nu =
                                    integrals.dipole_value(block, ic, col_offset, row_offset);
                                dip_shift += 0.5 * d_mu_nu * vdp_nu[ic];
                            }
                            for ic in 0..6 {
                                let q_mu_nu =
                                    integrals.quadrupole_value(block, ic, col_offset, row_offset);
                                quad_shift += 0.5 * q_mu_nu * vqp_nu[ic];
                            }
                        }
                        (false, Some(reverse_block)) => {
                            for ic in 0..3 {
                                let d_nu_mu =
                                    integrals.dipole_value(block, ic, row_offset, col_offset);
                                let d_mu_nu = integrals.dipole_value(
                                    reverse_block,
                                    ic,
                                    col_offset,
                                    row_offset,
                                );
                                dip_shift +=
                                    0.5 * d_mu_nu * vdp_nu[ic] + 0.5 * d_nu_mu * vdp_mu[ic];
                            }
                            for ic in 0..6 {
                                let q_nu_mu =
                                    integrals.quadrupole_value(block, ic, row_offset, col_offset);
                                let q_mu_nu = integrals.quadrupole_value(
                                    reverse_block,
                                    ic,
                                    col_offset,
                                    row_offset,
                                );
                                quad_shift +=
                                    0.5 * q_mu_nu * vqp_nu[ic] + 0.5 * q_nu_mu * vqp_mu[ic];
                            }
                        }
                        (false, None) => {
                            for ic in 0..3 {
                                let d_nu_mu =
                                    integrals.dipole_value(block, ic, row_offset, col_offset);
                                dip_shift += 0.5 * d_nu_mu * vdp_mu[ic];
                            }
                            for ic in 0..6 {
                                let q_nu_mu =
                                    integrals.quadrupole_value(block, ic, row_offset, col_offset);
                                quad_shift += 0.5 * q_nu_mu * vqp_mu[ic];
                            }
                        }
                    }

                    apply_shift(mu, nu, dip_shift, quad_shift);
                }
            }
        }
    }
}

fn apply_sparse_overlap_shifts<F>(
    overlap: &Array2<f64>,
    integrals: &HamiltonianIntegrals,
    apply_shift: F,
) where
    F: FnMut(usize, usize, usize, usize, f64),
{
    apply_sparse_overlap_shifts_impl(overlap, integrals, false, apply_shift);
}

fn apply_sparse_overlap_shifts_upper<F>(
    overlap: &Array2<f64>,
    integrals: &HamiltonianIntegrals,
    apply_shift: F,
) where
    F: FnMut(usize, usize, usize, usize, f64),
{
    apply_sparse_overlap_shifts_impl(overlap, integrals, true, apply_shift);
}

fn apply_sparse_overlap_shifts_impl<F>(
    overlap: &Array2<f64>,
    integrals: &HamiltonianIntegrals,
    upper_only: bool,
    mut apply_shift: F,
) where
    F: FnMut(usize, usize, usize, usize, f64),
{
    for col_shell in 0..integrals.overlap_shells.len() {
        for span in integrals.overlap_blocks(col_shell) {
            for col_offset in 0..span.ncols {
                let mu = span.col_start + col_offset;
                for row_offset in 0..span.nrows {
                    let nu = span.row_start + row_offset;
                    if upper_only && mu > nu {
                        continue;
                    }
                    apply_shift(col_shell, span.row_shell, mu, nu, overlap[[mu, nu]]);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum UnitMultipoleComponent {
    Dipole(usize),
    Quadrupole(usize),
}

struct UnitMultipolePotential {
    atom: usize,
    component: UnitMultipoleComponent,
}

impl SparseMultipolePotentialAccess for UnitMultipolePotential {
    #[inline]
    fn vdp(&self, component: usize, atom: usize, _ispin: usize) -> f64 {
        match self.component {
            UnitMultipoleComponent::Dipole(target) if target == component && self.atom == atom => {
                1.0
            }
            _ => 0.0,
        }
    }

    #[inline]
    fn vqp(&self, component: usize, atom: usize, _ispin: usize) -> f64 {
        match self.component {
            UnitMultipoleComponent::Quadrupole(target)
                if target == component && self.atom == atom =>
            {
                1.0
            }
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct PackedUpperMatrix {
    n: usize,
    data: Vec<f64>,
}

impl PackedUpperMatrix {
    fn from_upper(matrix: &Array2<f64>) -> Self {
        let n = matrix.nrows().min(matrix.ncols());
        let mut data = Vec::with_capacity(packed_upper_len(n));
        for row in 0..n {
            for col in row..n {
                data.push(matrix[[row, col]]);
            }
        }
        Self { n, data }
    }
}

pub(crate) struct OrthogonalFockCache {
    h0: PackedUpperMatrix,
    shell_terms: Vec<PackedUpperMatrix>,
    dipole_terms: Vec<PackedUpperMatrix>,
    quadrupole_terms: Vec<PackedUpperMatrix>,
    scratch_up: Vec<f64>,
    scratch_down: Vec<f64>,
    nat: usize,
}

impl OrthogonalFockCache {
    pub(crate) fn new_with_transform<F>(
        h0: &Array2<f64>,
        overlap: &Array2<f64>,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        mut transform: F,
    ) -> Result<Self>
    where
        F: FnMut(&mut Array2<f64>) -> Result<()>,
    {
        let nao = h0.nrows();
        let nat = basis.nsh_at.len();
        let mut h0_standard = h0.clone();
        transform(&mut h0_standard)?;
        let h0_standard = PackedUpperMatrix::from_upper(&h0_standard);

        let mut shell_terms = Vec::with_capacity(basis.nsh);
        for shell in 0..basis.nsh {
            let mut term = Array2::zeros((nao, nao));
            apply_sparse_overlap_shifts(
                overlap,
                integrals,
                |col_shell, row_shell, mu, nu, value| {
                    if col_shell == shell {
                        term[[mu, nu]] -= 0.5 * value;
                    }
                    if row_shell == shell {
                        term[[mu, nu]] -= 0.5 * value;
                    }
                },
            );
            transform(&mut term)?;
            shell_terms.push(PackedUpperMatrix::from_upper(&term));
        }

        let mut dipole_terms = Vec::with_capacity(3 * nat);
        for component in 0..3 {
            for atom in 0..nat {
                let mut term = Array2::zeros((nao, nao));
                let unit = UnitMultipolePotential {
                    atom,
                    component: UnitMultipoleComponent::Dipole(component),
                };
                apply_sparse_multipole_shifts(basis, 0, integrals, &unit, |mu, nu, dip, quad| {
                    term[[mu, nu]] -= dip + quad;
                });
                transform(&mut term)?;
                dipole_terms.push(PackedUpperMatrix::from_upper(&term));
            }
        }

        let mut quadrupole_terms = Vec::with_capacity(6 * nat);
        for component in 0..6 {
            for atom in 0..nat {
                let mut term = Array2::zeros((nao, nao));
                let unit = UnitMultipolePotential {
                    atom,
                    component: UnitMultipoleComponent::Quadrupole(component),
                };
                apply_sparse_multipole_shifts(basis, 0, integrals, &unit, |mu, nu, dip, quad| {
                    term[[mu, nu]] -= dip + quad;
                });
                transform(&mut term)?;
                quadrupole_terms.push(PackedUpperMatrix::from_upper(&term));
            }
        }

        Ok(Self {
            h0: h0_standard,
            shell_terms,
            dipole_terms,
            quadrupole_terms,
            scratch_up: Vec::new(),
            scratch_down: Vec::new(),
            nat,
        })
    }

    pub(crate) fn build_restricted_into(
        &mut self,
        fock: &mut Array2<f64>,
        potential: &ScfPotentialScratch,
        ispin: usize,
    ) {
        self.scratch_up.resize(self.h0.data.len(), 0.0);
        self.scratch_up.copy_from_slice(&self.h0.data);
        add_orthogonal_potential_channel_packed(
            &mut self.scratch_up,
            potential,
            ispin,
            self.nat,
            &self.shell_terms,
            &self.dipole_terms,
            &self.quadrupole_terms,
        );
        scatter_packed_upper(fock, self.h0.n, &self.scratch_up);
    }

    pub(crate) fn build_spin_polarized_updown_pair_into(
        &mut self,
        fock_up: &mut Array2<f64>,
        fock_down: &mut Array2<f64>,
        potential: &ScfPotentialScratch,
    ) -> Result<()> {
        self.build_spin_polarized_updown_pair_fused_into(fock_up, fock_down, potential)
    }

    pub(crate) fn build_spin_polarized_updown_pair_fused_into(
        &mut self,
        fock_up: &mut Array2<f64>,
        fock_down: &mut Array2<f64>,
        potential: &ScfPotentialScratch,
    ) -> Result<()> {
        if potential.nspin < 2 {
            return Err(Error::InvalidInput(
                "spin-polarized orthogonal Fock build requires two SCC potential channels"
                    .to_string(),
            ));
        }
        if fock_up.dim() != (self.h0.n, self.h0.n) || fock_down.dim() != (self.h0.n, self.h0.n) {
            return Err(Error::InvalidInput(format!(
                "spin-polarized orthogonal Fock buffer shape mismatch: up {:?}, down {:?}, expected {:?}",
                fock_up.dim(),
                fock_down.dim(),
                (self.h0.n, self.h0.n)
            )));
        }

        self.scratch_up.resize(self.h0.data.len(), 0.0);
        self.scratch_down.resize(self.h0.data.len(), 0.0);
        for ((up, down), h0) in self
            .scratch_up
            .iter_mut()
            .zip(self.scratch_down.iter_mut())
            .zip(self.h0.data.iter())
        {
            let value = 0.5 * *h0;
            *up = value;
            *down = value;
        }
        add_orthogonal_potential_updown_pair_packed(
            &mut self.scratch_up,
            &mut self.scratch_down,
            potential,
            self.nat,
            &self.shell_terms,
            &self.dipole_terms,
            &self.quadrupole_terms,
        );
        scatter_packed_upper(fock_up, self.h0.n, &self.scratch_up);
        scatter_packed_upper(fock_down, self.h0.n, &self.scratch_down);

        Ok(())
    }
}

#[inline]
fn packed_upper_len(n: usize) -> usize {
    n * (n + 1) / 2
}

#[inline]
fn packed_upper_row_offset(row: usize, n: usize) -> usize {
    row * n - row * row.saturating_sub(1) / 2
}

fn scatter_packed_upper(target: &mut Array2<f64>, n: usize, packed: &[f64]) {
    debug_assert_eq!(packed.len(), packed_upper_len(n));
    let rows = n.min(target.nrows()).min(target.ncols());
    let cols = target.ncols();
    if let Some(target_slice) = target.as_slice_mut() {
        for row in 0..rows {
            let len = rows - row;
            let packed_start = packed_upper_row_offset(row, n);
            let target_start = row * cols + row;
            target_slice[target_start..target_start + len]
                .copy_from_slice(&packed[packed_start..packed_start + len]);
        }
        return;
    }

    for row in 0..rows {
        let packed_start = packed_upper_row_offset(row, n);
        for (offset, col) in (row..rows).enumerate() {
            target[[row, col]] = packed[packed_start + offset];
        }
    }
}

fn add_orthogonal_potential_channel_packed(
    target: &mut [f64],
    potential: &ScfPotentialScratch,
    ispin: usize,
    nat: usize,
    shell_terms: &[PackedUpperMatrix],
    dipole_terms: &[PackedUpperMatrix],
    quadrupole_terms: &[PackedUpperMatrix],
) {
    for (shell, term) in shell_terms.iter().enumerate() {
        if shell < potential.vsh.nrows() && ispin < potential.vsh.ncols() {
            add_scaled_slice(target, potential.vsh[[shell, ispin]], &term.data);
        }
    }
    for component in 0..3 {
        for atom in 0..nat.min(potential.nat) {
            let idx = component * nat + atom;
            add_scaled_slice(
                target,
                potential.vdp[[component, atom, ispin]],
                &dipole_terms[idx].data,
            );
        }
    }
    for component in 0..6 {
        for atom in 0..nat.min(potential.nat) {
            let idx = component * nat + atom;
            add_scaled_slice(
                target,
                potential.vqp[[component, atom, ispin]],
                &quadrupole_terms[idx].data,
            );
        }
    }
}

fn add_orthogonal_potential_updown_pair_packed(
    fock_up: &mut [f64],
    fock_down: &mut [f64],
    potential: &ScfPotentialScratch,
    nat: usize,
    shell_terms: &[PackedUpperMatrix],
    dipole_terms: &[PackedUpperMatrix],
    quadrupole_terms: &[PackedUpperMatrix],
) {
    debug_assert_eq!(fock_up.len(), fock_down.len());
    for (shell, term) in shell_terms.iter().enumerate() {
        if shell < potential.vsh.nrows() && potential.vsh.ncols() >= 2 {
            let charge = potential.vsh[[shell, 0]];
            let magnet = potential.vsh[[shell, 1]];
            add_scaled_pair_slice(
                fock_up,
                fock_down,
                0.5 * (charge + magnet),
                0.5 * (charge - magnet),
                &term.data,
            );
        }
    }
    for component in 0..3 {
        for atom in 0..nat.min(potential.nat) {
            let idx = component * nat + atom;
            let charge = potential.vdp[[component, atom, 0]];
            let magnet = potential.vdp[[component, atom, 1]];
            add_scaled_pair_slice(
                fock_up,
                fock_down,
                0.5 * (charge + magnet),
                0.5 * (charge - magnet),
                &dipole_terms[idx].data,
            );
        }
    }
    for component in 0..6 {
        for atom in 0..nat.min(potential.nat) {
            let idx = component * nat + atom;
            let charge = potential.vqp[[component, atom, 0]];
            let magnet = potential.vqp[[component, atom, 1]];
            add_scaled_pair_slice(
                fock_up,
                fock_down,
                0.5 * (charge + magnet),
                0.5 * (charge - magnet),
                &quadrupole_terms[idx].data,
            );
        }
    }
}

fn add_scaled_slice(target: &mut [f64], scale: f64, term: &[f64]) {
    if scale == 0.0 {
        return;
    }
    for (dst, src) in target.iter_mut().zip(term.iter()) {
        *dst += scale * src;
    }
}

fn add_scaled_pair_slice(
    fock_up: &mut [f64],
    fock_down: &mut [f64],
    up_scale: f64,
    down_scale: f64,
    term: &[f64],
) {
    if up_scale == 0.0 && down_scale == 0.0 {
        return;
    }
    for ((up, down), src) in fock_up
        .iter_mut()
        .zip(fock_down.iter_mut())
        .zip(term.iter())
    {
        *up += up_scale * src;
        *down += down_scale * src;
    }
}

#[inline]
fn assign_upper_from(target: &mut Array2<f64>, source: &Array2<f64>) {
    debug_assert_eq!(target.dim(), source.dim());
    let target_cols = target.ncols();
    let source_cols = source.ncols();
    let nrows = target.nrows().min(source.nrows());
    let ncols = target_cols.min(source_cols);
    if let (Some(dst), Some(src)) = (target.as_slice_mut(), source.as_slice()) {
        let dst_cols = target_cols;
        let src_cols = source_cols;
        for row in 0..nrows {
            let start_col = row;
            if start_col >= ncols {
                break;
            }
            let len = ncols - start_col;
            let dst_start = row * dst_cols + start_col;
            let src_start = row * src_cols + start_col;
            dst[dst_start..dst_start + len].copy_from_slice(&src[src_start..src_start + len]);
        }
        return;
    }

    for row in 0..nrows {
        for col in row..ncols {
            target[[row, col]] = source[[row, col]];
        }
    }
}

pub(crate) fn build_restricted_fock_upper_from_scratch_integrals_cached(
    fock: &mut Array2<f64>,
    h0: &Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
    _sparse_cache: &SparseIntegralKernelCache,
) {
    assign_upper_from(fock, h0);

    apply_sparse_overlap_shifts_upper(
        overlap,
        integrals,
        |col_shell, row_shell, mu, nu, overlap_value| {
            let shell_scale =
                0.5 * (potential.vsh[[col_shell, ispin]] + potential.vsh[[row_shell, ispin]]);
            fock[[mu, nu]] -= scale * overlap_value * shell_scale;
        },
    );

    apply_sparse_multipole_shifts_upper(
        basis,
        ispin,
        integrals,
        potential,
        |mu, nu, dip_shift, quad_shift| {
            fock[[mu, nu]] -= scale * (dip_shift + quad_shift);
        },
    );
}

pub(crate) fn apply_prepared_density_dependent_potential_from_integrals_cached(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
    _sparse_cache: &SparseIntegralKernelCache,
) {
    apply_sparse_overlap_shifts(overlap, integrals, |_, _, mu, nu, overlap_value| {
        let base = overlap_value * 0.5 * (potential.vao[[mu, ispin]] + potential.vao[[nu, ispin]]);
        fock[[mu, nu]] -= scale * base;
    });

    apply_sparse_multipole_shifts(
        basis,
        ispin,
        integrals,
        potential,
        |mu, nu, dip_shift, quad_shift| {
            fock[[mu, nu]] -= scale * dip_shift;
            fock[[mu, nu]] -= scale * quad_shift;
        },
    );
}

#[cfg(test)]
pub(crate) fn apply_prepared_density_dependent_potential_from_scratch_integrals(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
) {
    let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
    apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
        fock,
        overlap,
        potential,
        basis,
        ispin,
        scale,
        integrals,
        &sparse_cache,
    );
}

#[cfg(test)]
pub(crate) fn apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
    _sparse_cache: &SparseIntegralKernelCache,
) {
    apply_sparse_overlap_shifts(
        overlap,
        integrals,
        |col_shell, row_shell, mu, nu, overlap_value| {
            let shell_scale =
                0.5 * (potential.vsh[[col_shell, ispin]] + potential.vsh[[row_shell, ispin]]);
            fock[[mu, nu]] -= scale * overlap_value * shell_scale;
        },
    );

    apply_sparse_multipole_shifts(
        basis,
        ispin,
        integrals,
        potential,
        |mu, nu, dip_shift, quad_shift| {
            fock[[mu, nu]] -= scale * dip_shift;
            fock[[mu, nu]] -= scale * quad_shift;
        },
    );
}

fn apply_prepared_density_dependent_potential_dual_channel_from_scratch_integrals_cached(
    charge_fock: &mut Array2<f64>,
    charge_scale: f64,
    magnet_fock: &mut Array2<f64>,
    magnet_scale: f64,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    _sparse_cache: &SparseIntegralKernelCache,
) -> Result<()> {
    if potential.nspin < 2 {
        return Err(Error::InvalidInput(
            "dual-channel Fock build requires two SCC potential channels".to_string(),
        ));
    }
    if charge_fock.dim() != overlap.dim()
        || magnet_fock.dim() != overlap.dim()
        || charge_fock.dim() != magnet_fock.dim()
    {
        return Err(Error::InvalidInput(format!(
            "dual-channel Fock buffer shape mismatch: charge={:?} magnet={:?} overlap={:?}",
            charge_fock.dim(),
            magnet_fock.dim(),
            overlap.dim()
        )));
    }

    apply_sparse_overlap_shifts(
        overlap,
        integrals,
        |col_shell, row_shell, mu, nu, overlap_value| {
            let charge_shell_scale =
                0.5 * (potential.vsh[[col_shell, 0]] + potential.vsh[[row_shell, 0]]);
            let magnet_shell_scale =
                0.5 * (potential.vsh[[col_shell, 1]] + potential.vsh[[row_shell, 1]]);
            charge_fock[[mu, nu]] -= charge_scale * overlap_value * charge_shell_scale;
            magnet_fock[[mu, nu]] -= magnet_scale * overlap_value * magnet_shell_scale;
        },
    );

    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let Some(entry) = integrals.multipole_fock_descriptor(*fock_ref) else {
                continue;
            };
            let block = &integrals.multipole_blocks[entry.block_idx];
            let reverse = if entry.reverse_idx.is_some() {
                block.reverse(integrals)
            } else {
                None
            };

            let mu_at = basis.sh2at[entry.col_shell];
            let nu_at = basis.sh2at[entry.row_shell];
            let vdp_mu_charge = [
                potential.vdp[[0, mu_at, 0]],
                potential.vdp[[1, mu_at, 0]],
                potential.vdp[[2, mu_at, 0]],
            ];
            let vdp_nu_charge = [
                potential.vdp[[0, nu_at, 0]],
                potential.vdp[[1, nu_at, 0]],
                potential.vdp[[2, nu_at, 0]],
            ];
            let vdp_mu_magnet = [
                potential.vdp[[0, mu_at, 1]],
                potential.vdp[[1, mu_at, 1]],
                potential.vdp[[2, mu_at, 1]],
            ];
            let vdp_nu_magnet = [
                potential.vdp[[0, nu_at, 1]],
                potential.vdp[[1, nu_at, 1]],
                potential.vdp[[2, nu_at, 1]],
            ];
            let vqp_mu_charge = [
                potential.vqp[[0, mu_at, 0]],
                potential.vqp[[1, mu_at, 0]],
                potential.vqp[[2, mu_at, 0]],
                potential.vqp[[3, mu_at, 0]],
                potential.vqp[[4, mu_at, 0]],
                potential.vqp[[5, mu_at, 0]],
            ];
            let vqp_nu_charge = [
                potential.vqp[[0, nu_at, 0]],
                potential.vqp[[1, nu_at, 0]],
                potential.vqp[[2, nu_at, 0]],
                potential.vqp[[3, nu_at, 0]],
                potential.vqp[[4, nu_at, 0]],
                potential.vqp[[5, nu_at, 0]],
            ];
            let vqp_mu_magnet = [
                potential.vqp[[0, mu_at, 1]],
                potential.vqp[[1, mu_at, 1]],
                potential.vqp[[2, mu_at, 1]],
                potential.vqp[[3, mu_at, 1]],
                potential.vqp[[4, mu_at, 1]],
                potential.vqp[[5, mu_at, 1]],
            ];
            let vqp_nu_magnet = [
                potential.vqp[[0, nu_at, 1]],
                potential.vqp[[1, nu_at, 1]],
                potential.vqp[[2, nu_at, 1]],
                potential.vqp[[3, nu_at, 1]],
                potential.vqp[[4, nu_at, 1]],
                potential.vqp[[5, nu_at, 1]],
            ];
            let mu_start = entry.col_start;
            let nu_start = entry.row_start;
            for col_offset in 0..entry.col_len {
                let mu = mu_start + col_offset;
                for row_offset in 0..entry.row_len {
                    let nu = nu_start + row_offset;

                    let mut dip_shift_charge = 0.0;
                    let mut dip_shift_magnet = 0.0;
                    let mut quad_shift_charge = 0.0;
                    let mut quad_shift_magnet = 0.0;

                    match (entry.transposed, reverse) {
                        (true, Some(reverse_block)) => {
                            for ic in 0..3 {
                                let d_mu_nu =
                                    integrals.dipole_value(block, ic, col_offset, row_offset);
                                let d_nu_mu = integrals.dipole_value(
                                    reverse_block,
                                    ic,
                                    col_offset,
                                    row_offset,
                                );
                                dip_shift_charge += 0.5 * d_mu_nu * vdp_nu_charge[ic]
                                    + 0.5 * d_nu_mu * vdp_mu_charge[ic];
                                dip_shift_magnet += 0.5 * d_mu_nu * vdp_nu_magnet[ic]
                                    + 0.5 * d_nu_mu * vdp_mu_magnet[ic];
                            }
                            for ic in 0..6 {
                                let q_mu_nu =
                                    integrals.quadrupole_value(block, ic, col_offset, row_offset);
                                let q_nu_mu = integrals.quadrupole_value(
                                    reverse_block,
                                    ic,
                                    col_offset,
                                    row_offset,
                                );
                                quad_shift_charge += 0.5 * q_mu_nu * vqp_nu_charge[ic]
                                    + 0.5 * q_nu_mu * vqp_mu_charge[ic];
                                quad_shift_magnet += 0.5 * q_mu_nu * vqp_nu_magnet[ic]
                                    + 0.5 * q_nu_mu * vqp_mu_magnet[ic];
                            }
                        }
                        (true, None) => {
                            for ic in 0..3 {
                                let d_mu_nu =
                                    integrals.dipole_value(block, ic, col_offset, row_offset);
                                dip_shift_charge += 0.5 * d_mu_nu * vdp_nu_charge[ic];
                                dip_shift_magnet += 0.5 * d_mu_nu * vdp_nu_magnet[ic];
                            }
                            for ic in 0..6 {
                                let q_mu_nu =
                                    integrals.quadrupole_value(block, ic, col_offset, row_offset);
                                quad_shift_charge += 0.5 * q_mu_nu * vqp_nu_charge[ic];
                                quad_shift_magnet += 0.5 * q_mu_nu * vqp_nu_magnet[ic];
                            }
                        }
                        (false, Some(reverse_block)) => {
                            for ic in 0..3 {
                                let d_nu_mu =
                                    integrals.dipole_value(block, ic, row_offset, col_offset);
                                let d_mu_nu = integrals.dipole_value(
                                    reverse_block,
                                    ic,
                                    col_offset,
                                    row_offset,
                                );
                                dip_shift_charge += 0.5 * d_mu_nu * vdp_nu_charge[ic]
                                    + 0.5 * d_nu_mu * vdp_mu_charge[ic];
                                dip_shift_magnet += 0.5 * d_mu_nu * vdp_nu_magnet[ic]
                                    + 0.5 * d_nu_mu * vdp_mu_magnet[ic];
                            }
                            for ic in 0..6 {
                                let q_nu_mu =
                                    integrals.quadrupole_value(block, ic, row_offset, col_offset);
                                let q_mu_nu = integrals.quadrupole_value(
                                    reverse_block,
                                    ic,
                                    col_offset,
                                    row_offset,
                                );
                                quad_shift_charge += 0.5 * q_mu_nu * vqp_nu_charge[ic]
                                    + 0.5 * q_nu_mu * vqp_mu_charge[ic];
                                quad_shift_magnet += 0.5 * q_mu_nu * vqp_nu_magnet[ic]
                                    + 0.5 * q_nu_mu * vqp_mu_magnet[ic];
                            }
                        }
                        (false, None) => {
                            for ic in 0..3 {
                                let d_nu_mu =
                                    integrals.dipole_value(block, ic, row_offset, col_offset);
                                dip_shift_charge += 0.5 * d_nu_mu * vdp_mu_charge[ic];
                                dip_shift_magnet += 0.5 * d_nu_mu * vdp_mu_magnet[ic];
                            }
                            for ic in 0..6 {
                                let q_nu_mu =
                                    integrals.quadrupole_value(block, ic, row_offset, col_offset);
                                quad_shift_charge += 0.5 * q_nu_mu * vqp_mu_charge[ic];
                                quad_shift_magnet += 0.5 * q_nu_mu * vqp_mu_magnet[ic];
                            }
                        }
                    }
                    charge_fock[[mu, nu]] -= charge_scale * (dip_shift_charge + quad_shift_charge);
                    magnet_fock[[mu, nu]] -= magnet_scale * (dip_shift_magnet + quad_shift_magnet);
                }
            }
        }
    }
    Ok(())
}

/// Build unrestricted Fock matrices from SCC channels stored in
/// charge/magnetization representation.
///
/// The reference Fortran path builds intermediate charge/magnetization
/// Hamiltonians, converts them to up/down, and only then doubles those
/// matrices at the diagonalization boundary. This helper stops at the
/// pre-diagonalization up/down representation so debug parity can match the
/// Fortran iterator-stage Fock snapshot directly.
pub(crate) fn build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch(
    fock_up: &mut Array2<f64>,
    fock_down: &mut Array2<f64>,
    h0: &Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    sparse_cache: &SparseIntegralKernelCache,
) -> Result<()> {
    if potential.nspin < 2 {
        return Err(Error::InvalidInput(
            "spin-polarized Fock build requires two SCC potential channels".to_string(),
        ));
    }
    if fock_up.dim() != h0.dim() || fock_down.dim() != h0.dim() {
        return Err(Error::InvalidInput(format!(
            "spin-polarized Fock buffer shape mismatch: up={:?} down={:?} h0={:?}",
            fock_up.dim(),
            fock_down.dim(),
            h0.dim()
        )));
    }

    // Charge channel: H_charge = H0 + V_charge.
    fock_up.assign(h0);
    fock_down.fill(0.0);
    apply_prepared_density_dependent_potential_dual_channel_from_scratch_integrals_cached(
        fock_up,
        1.0,
        fock_down,
        1.0,
        overlap,
        potential,
        basis,
        integrals,
        sparse_cache,
    )?;

    // Match the Fortran `magnet_to_updown` staging exactly:
    // H_up = 0.5 * (H_charge + H_magnet)
    // H_down = 0.5 * (H_charge - H_magnet)
    for mu in 0..fock_up.nrows() {
        for nu in 0..fock_up.ncols() {
            let charge = fock_up[[mu, nu]];
            let magnet = fock_down[[mu, nu]];
            fock_up[[mu, nu]] = 0.5 * (charge + magnet);
            fock_down[[mu, nu]] = 0.5 * (charge - magnet);
        }
    }

    Ok(())
}

pub(crate) fn build_final_fock_matrices_from_scratch_integrals_cached(
    nspin: usize,
    h0: &Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    sparse_cache: &SparseIntegralKernelCache,
) -> Result<Vec<Array2<f64>>> {
    match nspin {
        0 | 1 => {
            let mut fock = Array2::zeros(h0.dim());
            build_restricted_fock_upper_from_scratch_integrals_cached(
                &mut fock,
                h0,
                overlap,
                potential,
                basis,
                0,
                1.0,
                integrals,
                sparse_cache,
            );
            mirror_upper_to_lower(&mut fock);
            Ok(vec![fock])
        }
        2 => {
            let mut charge = h0.clone();
            let mut magnet = Array2::zeros(h0.dim());
            apply_prepared_density_dependent_potential_dual_channel_from_scratch_integrals_cached(
                &mut charge,
                1.0,
                &mut magnet,
                1.0,
                overlap,
                potential,
                basis,
                integrals,
                sparse_cache,
            )?;
            charge_magnetization_to_exposed_updown_in_place(&mut charge, &mut magnet);
            Ok(vec![charge, magnet])
        }
        other => Err(Error::InvalidInput(format!(
            "unsupported final Fock spin channel count: {other}"
        ))),
    }
}

fn charge_magnetization_to_exposed_updown_in_place(
    charge: &mut Array2<f64>,
    magnet: &mut Array2<f64>,
) {
    debug_assert_eq!(charge.dim(), magnet.dim());
    if let (Some(charge_slice), Some(magnet_slice)) = (charge.as_slice_mut(), magnet.as_slice_mut())
    {
        for (charge_value, magnet_value) in charge_slice.iter_mut().zip(magnet_slice.iter_mut()) {
            let charge = *charge_value;
            let magnet = *magnet_value;
            *charge_value = charge + magnet;
            *magnet_value = charge - magnet;
        }
        return;
    }

    for row in 0..charge.nrows() {
        for col in 0..charge.ncols() {
            let charge_value = charge[[row, col]];
            let magnet_value = magnet[[row, col]];
            charge[[row, col]] = charge_value + magnet_value;
            magnet[[row, col]] = charge_value - magnet_value;
        }
    }
}

fn mirror_upper_to_lower(matrix: &mut Array2<f64>) {
    let n = matrix.nrows().min(matrix.ncols());
    for row in 0..n {
        for col in row + 1..n {
            matrix[[col, row]] = matrix[[row, col]];
        }
    }
}

#[cfg(test)]
pub(crate) fn apply_coulomb_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &[f64],
    basis: &BasisSet,
    structure: &Structure,
) {
    let mut pot = Potential::new(structure, basis, 1, false);
    for (iat, val) in potential.iter().enumerate().take(structure.natoms) {
        pot.vat[[iat, 0]] = *val;
    }
    apply_density_dependent_potential(fock, overlap, &mut pot, basis, structure, None, None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::scf::geometry::{
        build_core_hamiltonian, build_integral_bundle_for_structure, build_scf_geometry_cache,
        prepare_gfn2_scf_runtime,
    };
    use crate::scf::guess::{initial_guess_sad, reference_electron_count};
    use crate::scf::potential::materialize_ao_overlap_potential;
    use crate::scf::runtime::ScfScratch;
    use crate::scf::scc_potential::update_scc_potential_for_fock;
    use crate::scf::solver::{GeneralizedEigenSolver, ScfEigensolver};
    use crate::scf::spin::validate_spin_occupation_model;
    use crate::wavefunction::magnet_to_updown_3;
    use crate::wavefunction::Wavefunction;
    use crate::xtb::h0::{
        apply_gxtb_addanisotropich1_matrix, CoreHamiltonian, GxtbAddAnisotropicH1MatrixSources,
        HamiltonianIntegrals, SparseIntegralKernelCache,
    };
    use mctc::io::{read_structure, CoordinateUnit, Element, Structure};
    use nalgebra::Point3;
    use ndarray::{arr2, s, Array2, Array3};
    use std::path::PathBuf;

    #[test]
    fn gxtb_aes_addanisotropich1_scale_parser_defaults_to_binary_replay() {
        assert_eq!(gxtb_aes_addanisotropich1_scale_from_value(None), 1.0);
        assert_eq!(gxtb_aes_addanisotropich1_scale_from_value(Some("")), 1.0);
        assert_eq!(gxtb_aes_addanisotropich1_scale_from_value(Some("nan")), 1.0);
        assert_eq!(gxtb_aes_addanisotropich1_scale_from_value(Some("0")), 0.0);
        assert_eq!(
            gxtb_aes_addanisotropich1_scale_from_value(Some("0.25")),
            0.25
        );
    }

    #[test]
    fn gxtb_aes_addanisotropich1_callsite_replays_same_charge_source_into_spin_blocks_by_default() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Helium],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let nao = basis.nao();

        let mut potential = ScfPotentialScratch::new(&structure, &basis, 2);
        potential.vat[[0, 0]] = 0.20;
        potential.vat[[1, 0]] = -0.15;
        potential.vdp[[0, 0, 0]] = 0.03;
        potential.vdp[[1, 0, 0]] = -0.04;
        potential.vdp[[2, 0, 0]] = 0.05;
        potential.vdp[[0, 1, 0]] = -0.02;
        potential.vdp[[1, 1, 0]] = 0.07;
        potential.vdp[[2, 1, 0]] = -0.06;
        for component in 0..6 {
            potential.vqp[[component, 0, 0]] = 0.01 * (component as f64 + 1.0);
            potential.vqp[[component, 1, 0]] = -0.006 * (component as f64 + 1.0);
        }

        // The recovered binary call sites use the charge-channel setvsdq buffers
        // for both spin blocks.  Deliberately poison channel 1 to catch any
        // accidental magnetization/source-spin replay.
        for iat in 0..structure.natoms {
            potential.vat[[iat, 1]] = 1.0e6 + iat as f64;
            for component in 0..3 {
                potential.vdp[[component, iat, 1]] = -1.0e6 - component as f64;
            }
            for component in 0..6 {
                potential.vqp[[component, iat, 1]] = 2.0e6 + component as f64;
            }
        }

        let mut focks = vec![
            Array2::from_elem((nao, nao), 0.5),
            Array2::from_elem((nao, nao), -0.25),
        ];
        let before = focks.clone();
        let applied = apply_gxtb_aes_addanisotropich1_call_sites(
            &mut focks, &potential, &structure, &basis, &integrals,
        )
        .unwrap();
        assert_eq!(applied, 2, "open-shell binary replay has two call sites");

        let scalar = potential.vat.column(0);
        let vector = Array2::from_shape_fn((structure.natoms, 3), |(iat, component)| {
            potential.vdp[[component, iat, 0]]
        });
        let quadrupole = Array2::from_shape_fn((structure.natoms, 6), |(iat, component)| {
            potential.vqp[[component, iat, 0]]
        });
        let (dipole, quadrupole_integrals) = integrals
            .materialize_global_origin_multipoles_dense(&basis, &structure)
            .unwrap();
        let mut expected_correction = Array2::zeros((nao, nao));
        apply_gxtb_addanisotropich1_matrix(
            &mut expected_correction,
            &basis,
            GxtbAddAnisotropicH1MatrixSources {
                scalar_potential: Some(scalar),
                scalar_integral: Some(integrals.overlap.view()),
                vector_potential: Some(vector.view()),
                vector_integrals: Some(&dipole),
                quadrupole_potential: Some(quadrupole.view()),
                quadrupole_integrals: Some(&quadrupole_integrals),
            },
        )
        .unwrap();

        for ispin in 0..2 {
            for row in 0..nao {
                for col in row..nao {
                    let delta = focks[ispin][[row, col]] - before[ispin][[row, col]];
                    assert!(
                        (delta - expected_correction[[row, col]]).abs() < 1.0e-12,
                        "spin {ispin} upper call-site correction mismatch at ({row}, {col})"
                    );
                }
                for col in 0..row {
                    assert_eq!(
                        focks[ispin][[row, col]],
                        before[ispin][[row, col]],
                        "packed call-site replay must not mutate lower triangle"
                    );
                }
            }
        }
    }

    fn assert_upper_restricted_builder_matches_sparse_fock(
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<f64>,
        integrals: &HamiltonianIntegrals,
        potential: &Potential,
        sparse_fock: &Array2<f64>,
    ) {
        let mut scratch = ScfPotentialScratch::new(structure, basis, 1);
        scratch.vsh.assign(&potential.vsh);
        for ish in 0..basis.nsh {
            let iao = basis.iao_sh[ish];
            if iao < potential.vao.nrows() {
                scratch.vsh[[ish, 0]] = potential.vao[[iao, 0]];
            }
        }
        scratch.vdp.assign(&potential.vdp);
        scratch.vqp.assign(&potential.vqp);
        let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
        let h0 = Array2::zeros(sparse_fock.dim());
        let mut upper_only = Array2::from_elem(sparse_fock.dim(), 123.0);

        build_restricted_fock_upper_from_scratch_integrals_cached(
            &mut upper_only,
            &h0,
            overlap,
            &scratch,
            basis,
            0,
            1.0,
            integrals,
            &sparse_cache,
        );

        for row in 0..upper_only.nrows() {
            for col in 0..upper_only.ncols() {
                if row <= col {
                    assert!((upper_only[[row, col]] - sparse_fock[[row, col]]).abs() < 1.0e-12);
                } else {
                    assert_eq!(upper_only[[row, col]], 123.0);
                }
            }
        }
    }

    #[test]
    fn test_sparse_fock_matches_dense_with_asymmetric_reverse_only_multipoles() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.25, 0.25, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 1.5, 0.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, -2.0, 0.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut potential = Potential::new(&structure, &basis, 1, false);
        potential.vao[[0, 0]] = 0.4;
        potential.vao[[1, 0]] = -0.3;
        potential.vdp[[0, 0, 0]] = 0.7;
        potential.vdp[[0, 1, 0]] = -0.2;
        potential.vqp[[0, 0, 0]] = -0.5;
        potential.vqp[[0, 1, 0]] = 0.25;

        let mut dense_fock = Array2::zeros((2, 2));
        let mut sparse_fock = Array2::zeros((2, 2));
        apply_prepared_density_dependent_potential(
            &mut dense_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            Some(&dipole_integrals),
            Some(&quadrupole_integrals),
        );
        apply_prepared_density_dependent_potential_from_integrals(
            &mut sparse_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        for (lhs, rhs) in dense_fock.iter().zip(sparse_fock.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
        assert_upper_restricted_builder_matches_sparse_fock(
            &structure,
            &basis,
            &overlap,
            &integrals,
            &potential,
            &sparse_fock,
        );
    }

    #[test]
    fn test_sparse_fock_matches_dense_with_asymmetric_forward_only_multipoles() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.25, 0.25, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 1.5, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 0.0, -2.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut potential = Potential::new(&structure, &basis, 1, false);
        potential.vao[[0, 0]] = 0.4;
        potential.vao[[1, 0]] = -0.3;
        potential.vdp[[0, 0, 0]] = 0.7;
        potential.vdp[[0, 1, 0]] = -0.2;
        potential.vqp[[0, 0, 0]] = -0.5;
        potential.vqp[[0, 1, 0]] = 0.25;

        let mut dense_fock = Array2::zeros((2, 2));
        let mut sparse_fock = Array2::zeros((2, 2));
        apply_prepared_density_dependent_potential(
            &mut dense_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            Some(&dipole_integrals),
            Some(&quadrupole_integrals),
        );
        apply_prepared_density_dependent_potential_from_integrals(
            &mut sparse_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        for (lhs, rhs) in dense_fock.iter().zip(sparse_fock.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
        assert_upper_restricted_builder_matches_sparse_fock(
            &structure,
            &basis,
            &overlap,
            &integrals,
            &potential,
            &sparse_fock,
        );
    }

    #[test]
    fn test_tio2_first_step_prepared_fock_matches_legacy_builder() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let legacy = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let prepared_runtime = prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).unwrap();
        let mut scratch = ScfScratch::new(&structure, &basis, basis.nao(), wfn.nspin);
        update_scc_potential_for_fock(
            &h0,
            &wfn,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(prepared_runtime.third_order()),
            Some(prepared_runtime.multipole()),
            None,
            true,
            None,
            None,
            None,
            None,
            &mut scratch,
        )
        .unwrap();
        let mut prepared = geometry.h0_matrix.clone();
        apply_prepared_density_dependent_potential_from_scratch_integrals(
            &mut prepared,
            &geometry.integrals.overlap,
            &scratch.scc_potential,
            &basis,
            0,
            1.0,
            &geometry.integrals,
        );

        for (lhs, rhs) in prepared.iter().zip(legacy.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }

        let mut upper_only = Array2::from_elem(geometry.h0_matrix.dim(), 123.0);
        build_restricted_fock_upper_from_scratch_integrals_cached(
            &mut upper_only,
            &geometry.h0_matrix,
            &geometry.integrals.overlap,
            &scratch.scc_potential,
            &basis,
            0,
            1.0,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
        );
        for row in 0..upper_only.nrows() {
            for col in 0..upper_only.ncols() {
                if row <= col {
                    assert!((upper_only[[row, col]] - legacy[[row, col]]).abs() < 1.0e-12);
                } else {
                    assert_eq!(upper_only[[row, col]], 123.0);
                }
            }
        }
    }

    #[test]
    fn test_spin_polarized_solver_fock_pair_matches_fortran_pre_diag_pipeline() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let sparse_cache = SparseIntegralKernelCache::from_integrals(&integrals);
        let nao = basis.nao();

        let mut h0 = Array2::zeros((nao, nao));
        for i in 0..nao {
            h0[[i, i]] = -0.3 - 0.05 * i as f64;
        }
        if nao > 1 {
            h0[[0, 1]] = 0.02;
            h0[[1, 0]] = 0.02;
        }

        let mut potential = ScfPotentialScratch::new(&structure, &basis, 2);
        for iat in 0..structure.natoms {
            potential.vat[[iat, 0]] = 0.15 * (iat as f64 + 1.0);
            potential.vat[[iat, 1]] = -0.07 * (iat as f64 + 1.0);
        }
        for ish in 0..basis.nsh {
            potential.vsh[[ish, 0]] = 0.03 * (ish as f64 + 1.0);
            potential.vsh[[ish, 1]] = -0.02 * (ish as f64 + 1.0);
        }
        if structure.natoms > 0 {
            potential.vdp[[0, 0, 0]] = 0.08;
            potential.vdp[[0, 0, 1]] = -0.03;
            potential.vqp[[0, 0, 0]] = 0.05;
            potential.vqp[[0, 0, 1]] = -0.02;
        }
        prepare_shell_potential_for_fock(&mut potential, &basis, &structure);

        let mut solver_up = Array2::zeros(h0.dim());
        let mut solver_down = Array2::zeros(h0.dim());
        build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch(
            &mut solver_up,
            &mut solver_down,
            &h0,
            &integrals.overlap,
            &potential,
            &basis,
            &integrals,
            &sparse_cache,
        )
        .unwrap();

        let mut charge = h0.clone();
        let mut magnet = Array2::zeros(h0.dim());
        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut charge,
            &integrals.overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
            &sparse_cache,
        );
        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut magnet,
            &integrals.overlap,
            &potential,
            &basis,
            1,
            1.0,
            &integrals,
            &sparse_cache,
        );
        let mut packed = Array3::zeros((nao, nao, 2));
        packed.slice_mut(s![.., .., 0]).assign(&charge);
        packed.slice_mut(s![.., .., 1]).assign(&magnet);
        magnet_to_updown_3(&mut packed);
        for (actual, expected) in solver_up.iter().zip(packed.slice(s![.., .., 0]).iter()) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
        for (actual, expected) in solver_down.iter().zip(packed.slice(s![.., .., 1]).iter()) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_orthogonal_fock_cache_matches_reducing_assembled_fock() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.9, 0.0, 0.0),
                Point3::new(-0.2, 0.8, 0.0),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0_model = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry =
            build_scf_geometry_cache(&h0_model, &basis, &structure, None, None, None).unwrap();
        let nao = basis.nao();

        let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
        for ish in 0..basis.nsh {
            potential.vsh[[ish, 0]] = 0.01 * (ish as f64 + 1.0);
        }
        for iat in 0..structure.natoms {
            for component in 0..3 {
                potential.vdp[[component, iat, 0]] =
                    0.004 * (component as f64 + 1.0) * (iat as f64 + 1.0);
            }
            for component in 0..6 {
                potential.vqp[[component, iat, 0]] =
                    -0.002 * (component as f64 + 1.0) * (iat as f64 + 1.0);
            }
        }

        let mut solver = GeneralizedEigenSolver::with_algorithm(nao, ScfEigensolver::Sygvd)
            .expect("sygvd solver");
        solver
            .prepare_overlap(&geometry.integrals.overlap)
            .expect("prepare overlap");
        let mut cache = OrthogonalFockCache::new_with_transform(
            &geometry.h0_matrix,
            &geometry.integrals.overlap,
            &basis,
            &geometry.integrals,
            |matrix| solver.reduce_prepared_symmetric_in_place(matrix),
        )
        .expect("orthogonal fock cache");

        let mut assembled = geometry.h0_matrix.clone();
        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut assembled,
            &geometry.integrals.overlap,
            &potential,
            &basis,
            0,
            1.0,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
        );
        solver
            .reduce_prepared_symmetric_in_place(&mut assembled)
            .expect("reduce assembled fock");

        let mut cached = Array2::from_elem((nao, nao), -123.0);
        cache.build_restricted_into(&mut cached, &potential, 0);

        let mut max_diff = 0.0_f64;
        for col in 0..nao {
            for row in 0..=col {
                max_diff = max_diff.max((assembled[[row, col]] - cached[[row, col]]).abs());
            }
        }
        for col in 0..nao {
            for row in col + 1..nao {
                assert_eq!(
                    cached[[row, col]],
                    -123.0,
                    "orthogonal Fock builder should leave unused lower triangle untouched"
                );
            }
        }
        assert!(
            max_diff < 1.0e-10,
            "orthogonal Fock cache drifted from assembled reduction: {max_diff:e}"
        );
    }

    #[test]
    fn test_orthogonal_fock_cache_fused_spin_pair_matches_reduced_channels() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0_model = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry =
            build_scf_geometry_cache(&h0_model, &basis, &structure, None, None, None).unwrap();
        let nao = basis.nao();

        let mut potential = ScfPotentialScratch::new(&structure, &basis, 2);
        for ish in 0..basis.nsh {
            potential.vsh[[ish, 0]] = 0.015 * (ish as f64 + 1.0);
            potential.vsh[[ish, 1]] = -0.011 * (ish as f64 + 1.0);
        }
        for iat in 0..structure.natoms {
            for component in 0..3 {
                potential.vdp[[component, iat, 0]] =
                    0.003 * (component as f64 + 1.0) * (iat as f64 + 1.0);
                potential.vdp[[component, iat, 1]] =
                    -0.002 * (component as f64 + 1.0) * (iat as f64 + 2.0);
            }
            for component in 0..6 {
                potential.vqp[[component, iat, 0]] =
                    -0.001 * (component as f64 + 1.0) * (iat as f64 + 1.0);
                potential.vqp[[component, iat, 1]] =
                    0.0015 * (component as f64 + 1.0) * (iat as f64 + 2.0);
            }
        }

        let mut solver = GeneralizedEigenSolver::with_algorithm(nao, ScfEigensolver::Sygvd)
            .expect("sygvd solver");
        solver
            .prepare_overlap(&geometry.integrals.overlap)
            .expect("prepare overlap");
        let mut cache = OrthogonalFockCache::new_with_transform(
            &geometry.h0_matrix,
            &geometry.integrals.overlap,
            &basis,
            &geometry.integrals,
            |matrix| solver.reduce_prepared_symmetric_in_place(matrix),
        )
        .expect("orthogonal fock cache");

        let mut charge = geometry.h0_matrix.clone();
        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut charge,
            &geometry.integrals.overlap,
            &potential,
            &basis,
            0,
            1.0,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
        );
        solver
            .reduce_prepared_symmetric_in_place(&mut charge)
            .expect("reduce charge channel");

        let mut magnet = Array2::zeros((nao, nao));
        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut magnet,
            &geometry.integrals.overlap,
            &potential,
            &basis,
            1,
            1.0,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
        );
        solver
            .reduce_prepared_symmetric_in_place(&mut magnet)
            .expect("reduce magnetization channel");

        let mut actual_up = Array2::from_elem((nao, nao), -123.0);
        let mut actual_down = Array2::from_elem((nao, nao), 456.0);
        cache
            .build_spin_polarized_updown_pair_fused_into(
                &mut actual_up,
                &mut actual_down,
                &potential,
            )
            .expect("fused orthogonal spin pair");

        let mut max_diff = 0.0_f64;
        for col in 0..nao {
            for row in 0..=col {
                let expected_up = 0.5 * (charge[[row, col]] + magnet[[row, col]]);
                let expected_down = 0.5 * (charge[[row, col]] - magnet[[row, col]]);
                max_diff = max_diff.max((actual_up[[row, col]] - expected_up).abs());
                max_diff = max_diff.max((actual_down[[row, col]] - expected_down).abs());
            }
        }
        for col in 0..nao {
            for row in col + 1..nao {
                assert_eq!(
                    actual_up[[row, col]],
                    -123.0,
                    "orthogonal spin-pair builder should leave unused up lower triangle untouched"
                );
                assert_eq!(
                    actual_down[[row, col]],
                    456.0,
                    "orthogonal spin-pair builder should leave unused down lower triangle untouched"
                );
            }
        }
        assert!(
            max_diff < 1.0e-10,
            "fused orthogonal spin Fock cache drifted from reduced channels: {max_diff:e}"
        );
    }

    #[test]
    fn test_spin_polarized_solver_input_matches_doubled_pre_diag_pipeline() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let sparse_cache = SparseIntegralKernelCache::from_integrals(&integrals);
        let nao = basis.nao();

        let mut h0 = Array2::zeros((nao, nao));
        for i in 0..nao {
            h0[[i, i]] = -0.3 - 0.05 * i as f64;
        }
        if nao > 1 {
            h0[[0, 1]] = 0.02;
            h0[[1, 0]] = 0.02;
        }

        let mut potential = ScfPotentialScratch::new(&structure, &basis, 2);
        for iat in 0..structure.natoms {
            potential.vat[[iat, 0]] = 0.15 * (iat as f64 + 1.0);
            potential.vat[[iat, 1]] = -0.07 * (iat as f64 + 1.0);
        }
        for ish in 0..basis.nsh {
            potential.vsh[[ish, 0]] = 0.03 * (ish as f64 + 1.0);
            potential.vsh[[ish, 1]] = -0.02 * (ish as f64 + 1.0);
        }
        if structure.natoms > 0 {
            potential.vdp[[0, 0, 0]] = 0.08;
            potential.vdp[[0, 0, 1]] = -0.03;
            potential.vqp[[0, 0, 0]] = 0.05;
            potential.vqp[[0, 0, 1]] = -0.02;
        }
        prepare_shell_potential_for_fock(&mut potential, &basis, &structure);

        let mut fock_up = Array2::zeros(h0.dim());
        let mut fock_down = Array2::zeros(h0.dim());
        build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch(
            &mut fock_up,
            &mut fock_down,
            &h0,
            &integrals.overlap,
            &potential,
            &basis,
            &integrals,
            &sparse_cache,
        )
        .unwrap();
        fock_up.mapv_inplace(|value| 2.0 * value);
        fock_down.mapv_inplace(|value| 2.0 * value);

        let mut charge = h0.clone();
        let mut magnet = Array2::zeros(h0.dim());
        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut charge,
            &integrals.overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
            &sparse_cache,
        );
        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut magnet,
            &integrals.overlap,
            &potential,
            &basis,
            1,
            1.0,
            &integrals,
            &sparse_cache,
        );

        for mu in 0..nao {
            for nu in 0..nao {
                let charge_value = charge[[mu, nu]];
                let magnet_value = magnet[[mu, nu]];
                let expected_up = charge_value + magnet_value;
                let expected_down = charge_value - magnet_value;
                assert!((fock_up[[mu, nu]] - expected_up).abs() < 1.0e-12);
                assert!((fock_down[[mu, nu]] - expected_down).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn test_final_uhf_fock_exposure_preserves_full_builder_output() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0_model = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry =
            build_scf_geometry_cache(&h0_model, &basis, &structure, None, None, None).unwrap();
        let mut h0 = Array2::zeros(geometry.h0_matrix.dim());
        h0[[0, 0]] = -0.4;
        h0[[1, 1]] = -0.2;
        h0[[0, 1]] = 0.03;
        h0[[1, 0]] = -0.07;
        let potential = ScfPotentialScratch::new(&structure, &basis, 2);

        let final_fock = build_final_fock_matrices_from_scratch_integrals_cached(
            2,
            &h0,
            &geometry.integrals.overlap,
            &potential,
            &basis,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
        )
        .unwrap();

        assert_eq!(final_fock.len(), 2);
        assert_eq!(final_fock[0], h0);
        assert_eq!(final_fock[1], h0);
    }

    #[test]
    fn test_dual_channel_sparse_fock_pass_matches_two_single_channel_passes() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let sparse_cache = SparseIntegralKernelCache::from_integrals(&integrals);
        let nao = basis.nao();

        let mut charge = Array2::zeros((nao, nao));
        let mut magnet = Array2::zeros((nao, nao));
        let mut charge_ref = Array2::zeros((nao, nao));
        let mut magnet_ref = Array2::zeros((nao, nao));
        let mut potential = ScfPotentialScratch::new(&structure, &basis, 2);

        for ish in 0..basis.nsh {
            potential.vsh[[ish, 0]] = 0.04 * (ish as f64 + 1.0);
            potential.vsh[[ish, 1]] = -0.03 * (ish as f64 + 1.0);
        }
        for iat in 0..structure.natoms {
            for axis in 0..3 {
                potential.vdp[[axis, iat, 0]] = 0.01 * (axis as f64 + 1.0) * (iat as f64 + 1.0);
                potential.vdp[[axis, iat, 1]] = -0.015 * (axis as f64 + 1.0) * (iat as f64 + 1.0);
            }
            for axis in 0..6 {
                potential.vqp[[axis, iat, 0]] = -0.005 * (axis as f64 + 1.0);
                potential.vqp[[axis, iat, 1]] = 0.007 * (axis as f64 + 1.0);
            }
        }

        apply_prepared_density_dependent_potential_dual_channel_from_scratch_integrals_cached(
            &mut charge,
            1.0,
            &mut magnet,
            1.0,
            &integrals.overlap,
            &potential,
            &basis,
            &integrals,
            &sparse_cache,
        )
        .unwrap();

        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut charge_ref,
            &integrals.overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
            &sparse_cache,
        );
        apply_prepared_density_dependent_potential_from_scratch_integrals_cached(
            &mut magnet_ref,
            &integrals.overlap,
            &potential,
            &basis,
            1,
            1.0,
            &integrals,
            &sparse_cache,
        );

        for (actual, expected) in charge.iter().zip(charge_ref.iter()) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
        for (actual, expected) in magnet.iter().zip(magnet_ref.iter()) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_tio2_fock_builder_into_matches_allocating_builder() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let expected = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let mut actual = Array2::zeros(geometry.h0_matrix.dim());
        build_fock_matrix_into(
            &mut actual,
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        for (lhs, rhs) in actual.iter().zip(expected.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_apply_coulomb_potential_matches_overlap_weighted_form() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let mut overlap = Array2::zeros((nao, nao));

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");

        overlap[[ao0, ao0]] = 1.0;
        overlap[[ao1, ao1]] = 1.0;
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let potential = vec![1.2, -0.3];
        apply_coulomb_potential(&mut fock, &overlap, &potential, &basis, &structure);

        let expected_00 = -1.2;
        let expected_11 = 0.3;
        let expected_01 = -0.5 * (1.2 - 0.3) * 0.2;

        assert!((fock[[ao0, ao0]] - expected_00).abs() < 1e-12);
        assert!((fock[[ao1, ao1]] - expected_11).abs() < 1e-12);
        assert!((fock[[ao0, ao1]] - expected_01).abs() < 1e-12);
        assert!((fock[[ao1, ao0]] - expected_01).abs() < 1e-12);
    }

    #[test]
    fn test_apply_density_dependent_potential_applies_all_channels() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let mut overlap = Array2::zeros((nao, nao));
        let mut pot = Potential::new(&structure, &basis, 1, false);

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");
        let ish0 = basis.ish_at[0];

        pot.vat[[0, 0]] = 1.0;
        pot.vat[[1, 0]] = -2.0;
        pot.vsh[[ish0, 0]] = 0.5;
        pot.vao[[ao0, 0]] = 0.25;
        pot.vdp[[0, 0, 0]] = 0.3;
        pot.vqp[[0, 0, 0]] = 0.4;

        overlap[[ao0, ao0]] = 1.0;
        overlap[[ao1, ao1]] = 1.0;
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        dip[0][[ao0, ao0]] = 1.0;
        dip[0][[ao1, ao1]] = 1.5;
        dip[0][[ao0, ao1]] = 0.2;
        dip[0][[ao1, ao0]] = 0.2;

        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        quad[0][[ao0, ao0]] = 0.7;
        quad[0][[ao1, ao1]] = 0.9;
        quad[0][[ao0, ao1]] = 0.1;
        quad[0][[ao1, ao0]] = 0.1;

        apply_density_dependent_potential(
            &mut fock,
            &overlap,
            &mut pot,
            &basis,
            &structure,
            Some(&dip),
            Some(&quad),
        );

        let vao0 = 1.0 + 0.5 + 0.25;
        let vao1 = -2.0;
        let expected_00 = -1.0 * vao0 - 1.0 * 0.3 - 0.7 * 0.4;
        let expected_11 = -1.0 * vao1;
        let expected_01 = -0.2 * 0.5 * (vao0 + vao1) - 0.2 * 0.5 * 0.3 - 0.1 * 0.5 * 0.4;

        assert!((fock[[ao0, ao0]] - expected_00).abs() < 1e-12);
        assert!((fock[[ao1, ao1]] - expected_11).abs() < 1e-12);
        assert!((fock[[ao0, ao1]] - expected_01).abs() < 1e-12);
        assert!((fock[[ao1, ao0]] - expected_01).abs() < 1e-12);
    }

    #[test]
    fn test_prepare_shell_potential_for_fock_accumulates_shell_channel_only() {
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut pot = ScfPotentialScratch::new(&structure, &basis, 2);

        for iat in 0..structure.natoms {
            pot.vat[[iat, 0]] = 0.3 * (iat as f64 + 1.0);
            pot.vat[[iat, 1]] = -0.2 * (iat as f64 + 1.0);
        }
        for ish in 0..basis.nsh {
            pot.vsh[[ish, 0]] = 0.05 * (ish as f64 + 1.0);
            pot.vsh[[ish, 1]] = -0.04 * (ish as f64 + 1.0);
        }
        let mut expected_vsh = pot.vsh.clone();
        for spin in 0..pot.nspin {
            for ish in 0..basis.nsh {
                let shell_value = expected_vsh[[ish, spin]] + pot.vat[[basis.sh2at[ish], spin]];
                expected_vsh[[ish, spin]] = shell_value;
            }
        }

        prepare_shell_potential_for_fock(&mut pot, &basis, &structure);
        assert_eq!(pot.vsh, expected_vsh);
    }

    #[test]
    fn test_materialize_ao_overlap_potential_matches_legacy_preparation_without_ao_local_term() {
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut scratch = ScfPotentialScratch::new(&structure, &basis, 2);
        let mut legacy = Potential::new(&structure, &basis, 2, false);

        for iat in 0..structure.natoms {
            let up = 0.3 * (iat as f64 + 1.0);
            let down = -0.2 * (iat as f64 + 1.0);
            scratch.vat[[iat, 0]] = up;
            scratch.vat[[iat, 1]] = down;
            legacy.vat[[iat, 0]] = up;
            legacy.vat[[iat, 1]] = down;
        }
        for ish in 0..basis.nsh {
            let up = 0.05 * (ish as f64 + 1.0);
            let down = -0.04 * (ish as f64 + 1.0);
            scratch.vsh[[ish, 0]] = up;
            scratch.vsh[[ish, 1]] = down;
            legacy.vsh[[ish, 0]] = up;
            legacy.vsh[[ish, 1]] = down;
        }

        prepare_shell_potential_for_fock(&mut scratch, &basis, &structure);
        prepare_potential_for_fock(&mut legacy, &basis, &structure);
        let materialized = materialize_ao_overlap_potential(&scratch, &structure, &basis);

        assert_eq!(materialized.vat, legacy.vat);
        assert_eq!(materialized.vsh, legacy.vsh);
        assert_eq!(materialized.vao, legacy.vao);
    }

    #[test]
    fn test_apply_prepared_density_dependent_potential_pair_matches_separate_calls() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut overlap = Array2::zeros((nao, nao));
        overlap.diag_mut().fill(1.0);
        if nao > 1 {
            overlap[[0, 1]] = 0.2;
            overlap[[1, 0]] = 0.2;
        }

        let mut pot = Potential::new(&structure, &basis, 2, false);
        pot.vao[[0, 0]] = 0.7;
        pot.vao[[0, 1]] = -0.3;
        if nao > 1 {
            pot.vao[[1, 0]] = 0.4;
            pot.vao[[1, 1]] = -0.2;
        }
        pot.vdp[[0, 0, 0]] = 0.1;
        pot.vdp[[1, 1.min(structure.natoms - 1), 1]] = -0.2;
        pot.vqp[[0, 0, 0]] = 0.3;
        pot.vqp[[1, 1.min(structure.natoms - 1), 1]] = -0.1;

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        dip[0].diag_mut().fill(1.0);
        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        quad[0].diag_mut().fill(0.5);

        let h0 = Array2::eye(nao);
        let mut up_ref = h0.clone();
        let mut dn_ref = h0.clone();
        apply_prepared_density_dependent_potential(
            &mut up_ref,
            &overlap,
            &pot,
            &basis,
            0,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut dn_ref,
            &overlap,
            &pot,
            &basis,
            0,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut up_ref,
            &overlap,
            &pot,
            &basis,
            1,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut dn_ref,
            &overlap,
            &pot,
            &basis,
            1,
            -1.0,
            Some(&dip),
            Some(&quad),
        );

        let mut up_fused = h0.clone();
        let mut dn_fused = h0.clone();
        apply_prepared_density_dependent_potential_pair(
            &mut up_fused,
            1.0,
            &mut dn_fused,
            1.0,
            &overlap,
            &pot,
            &basis,
            0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential_pair(
            &mut up_fused,
            1.0,
            &mut dn_fused,
            -1.0,
            &overlap,
            &pot,
            &basis,
            1,
            Some(&dip),
            Some(&quad),
        );

        let max_up = up_ref
            .iter()
            .zip(up_fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_dn = dn_ref
            .iter()
            .zip(dn_fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_up < 1.0e-12, "up-channel mismatch: {max_up:e}");
        assert!(max_dn < 1.0e-12, "down-channel mismatch: {max_dn:e}");
    }

    fn apply_prepared_density_dependent_potential_kernel_legacy_reference(
        mut fock_a: Option<&mut Array2<f64>>,
        scale_a: f64,
        mut fock_b: Option<&mut Array2<f64>>,
        scale_b: f64,
        overlap: &Array2<f64>,
        potential: &Potential,
        basis: &BasisSet,
        ispin: usize,
        dipole_integrals: Option<&[Array2<f64>; 3]>,
        quadrupole_integrals: Option<&[Array2<f64>; 6]>,
    ) {
        let nao = basis.nao();
        for mu in 0..nao {
            for nu in 0..nao {
                let base = overlap[[mu, nu]]
                    * 0.5
                    * (potential.vao[[mu, ispin]] + potential.vao[[nu, ispin]]);
                if let Some(fock) = fock_a.as_mut() {
                    fock[[mu, nu]] -= scale_a * base;
                }
                if let Some(fock) = fock_b.as_mut() {
                    fock[[mu, nu]] -= scale_b * base;
                }
            }
        }
        if let Some(dip) = dipole_integrals {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let mut shift = 0.0;
                    for ic in 0..3 {
                        shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * shift;
                    }
                }
            }
        }
        if let Some(quad) = quadrupole_integrals {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let mut shift = 0.0;
                    for ic in 0..6 {
                        shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * shift;
                    }
                }
            }
        }
    }

    #[test]
    fn test_apply_prepared_density_dependent_potential_kernel_matches_legacy_three_pass() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut overlap = Array2::zeros((nao, nao));
        for mu in 0..nao {
            overlap[[mu, mu]] = 1.0 + 0.1 * mu as f64;
            for nu in 0..mu {
                let val = 0.05 * (1.0 + (mu + nu) as f64);
                overlap[[mu, nu]] = val;
                overlap[[nu, mu]] = val;
            }
        }

        let mut pot = Potential::new(&structure, &basis, 2, false);
        for mu in 0..nao {
            pot.vao[[mu, 0]] = 0.2 * (mu as f64 + 1.0);
            pot.vao[[mu, 1]] = -0.15 * (mu as f64 + 1.0);
        }
        for ic in 0..3 {
            for iat in 0..structure.natoms {
                pot.vdp[[ic, iat, 0]] = 0.03 * (ic as f64 + iat as f64 + 1.0);
                pot.vdp[[ic, iat, 1]] = -0.02 * (ic as f64 + iat as f64 + 1.0);
            }
        }
        for ic in 0..6 {
            for iat in 0..structure.natoms {
                pot.vqp[[ic, iat, 0]] = 0.01 * (ic as f64 + 2.0 * iat as f64 + 1.0);
                pot.vqp[[ic, iat, 1]] = -0.015 * (ic as f64 + 2.0 * iat as f64 + 1.0);
            }
        }

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        for ic in 0..3 {
            for mu in 0..nao {
                for nu in 0..nao {
                    dip[ic][[mu, nu]] = 0.02 * (ic as f64 + 1.0) * (1.0 + mu as f64 + nu as f64);
                }
            }
        }

        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        for ic in 0..6 {
            for mu in 0..nao {
                for nu in 0..nao {
                    quad[ic][[mu, nu]] =
                        0.005 * (ic as f64 + 1.0) * (1.0 + 2.0 * mu as f64 + nu as f64);
                }
            }
        }

        for ispin in 0..2 {
            for use_dipole in [false, true] {
                for use_quadrupole in [false, true] {
                    let dip_opt = use_dipole.then_some(&dip);
                    let quad_opt = use_quadrupole.then_some(&quad);

                    let mut single_ref = Array2::eye(nao);
                    let mut single_actual = Array2::eye(nao);
                    apply_prepared_density_dependent_potential_kernel_legacy_reference(
                        Some(&mut single_ref),
                        1.25,
                        None::<&mut Array2<f64>>,
                        0.0,
                        &overlap,
                        &pot,
                        &basis,
                        ispin,
                        dip_opt,
                        quad_opt,
                    );
                    apply_prepared_density_dependent_potential_kernel(
                        Some(&mut single_actual),
                        1.25,
                        None::<&mut Array2<f64>>,
                        0.0,
                        &overlap,
                        &pot,
                        &basis,
                        ispin,
                        dip_opt,
                        quad_opt,
                    );
                    let single_max = single_ref
                        .iter()
                        .zip(single_actual.iter())
                        .map(|(lhs, rhs)| (lhs - rhs).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        single_max < 1.0e-12,
                        "single mismatch spin={ispin} dip={use_dipole} quad={use_quadrupole}: {single_max:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn final_fock_spin_exposure_uses_charge_plus_minus_magnet_without_half_scaling() {
        let charge0 = arr2(&[[1.0, 2.0], [3.0, 4.0]]);
        let magnet0 = arr2(&[[0.25, -0.5], [0.75, -1.0]]);
        let mut charge = charge0.clone();
        let mut magnet = magnet0.clone();

        charge_magnetization_to_exposed_updown_in_place(&mut charge, &mut magnet);

        let expected_alpha = &charge0 + &magnet0;
        let expected_beta = &charge0 - &magnet0;

        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (charge[[i, j]] - expected_alpha[[i, j]]).abs() < 1.0e-14,
                    "alpha exposure mismatch at ({i},{j})"
                );
                assert!(
                    (magnet[[i, j]] - expected_beta[[i, j]]).abs() < 1.0e-14,
                    "beta exposure mismatch at ({i},{j})"
                );
            }
        }

        assert!(
            (charge[[0, 0]] - 0.5 * expected_alpha[[0, 0]]).abs() > 1.0e-12,
            "final spin AO Fock exposure must not retain the half-scaled charge/magnet intermediate"
        );
    }

    #[test]
    fn test_build_fock_matrix_matches_core_when_dynamic_terms_disabled() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.kcn.fill(0.0);
        h0.kcn_en.fill(0.0);
        h0.kq1.fill(0.0);
        h0.kq2.fill(0.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.density[0].fill(0.0);
        wfn.qat[0].fill(0.0);
        wfn.dpat[0].fill(0.0);
        wfn.qpat[0].fill(0.0);

        let core = build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let fock = build_fock_matrix(
            &h0,
            &core,
            &wfn,
            &integrals.overlap,
            &structure,
            &basis,
            &integrals,
        )
        .unwrap();

        for i in 0..basis.nao() {
            for j in 0..basis.nao() {
                assert!((fock[[i, j]] - core[[i, j]]).abs() < 1e-8);
            }
        }
    }
}
