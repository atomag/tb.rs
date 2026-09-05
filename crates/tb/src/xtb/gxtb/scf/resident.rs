//! Calculation-owned resident g-xTB SCF session (Stage 1).
//!
//! The session is owned by the prepared calculation runtime and survives
//! across SCF cycles and repeated runs of the same prepared calculation. It
//! owns the lifecycle of the persistent device-resident Fock state: the
//! geometry-static H0/overlap/multipole-integral buffers are uploaded once,
//! and every subsequent cycle reuses the retained pipeline, bind group, and
//! storage buffers, uploading only the iteration-dependent potentials.
//!
//! Stage 1 keeps the potential construction and the per-cycle eigensolve on
//! the host; Stage 2 integrates the full resident DIIS/subspace recurrence.
//! The session never rewrites the resident policy into another WebGPU
//! pipeline selector.

use crate::error::{Error, Result};
use crate::scf::f32_native::{BlockRangeF32, GxtbScfFockTicket, WebGpuContext};
use crate::electronic::ElectronicState;
use mctc::env::Real;
use ndarray::Array2;

const RESIDENT_LOW_VIRTUALS: usize = 4;
const RESIDENT_SUBSPACE_BLOCK: usize = 16;
const RESIDENT_LEVEL_SHIFT: f32 = 0.45;
const RESIDENT_PIVOT_FLOOR: f32 = 1.0e-5;
const RESIDENT_APPLIED_STEP: f32 = 1.0;
const RESIDENT_DIAGONAL_FLOOR: f32 = 1.0e-7;

/// Identity of one geometry-static resident Fock preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentFockKey {
    pub(crate) signature: u64,
    pub(crate) nao: usize,
    pub(crate) nspin: usize,
    pub(crate) shell_count: usize,
    pub(crate) atom_count: usize,
}

/// Borrowed geometry-static inputs uploaded once per preparation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResidentFockStatics<'a> {
    pub(crate) h0: &'a [f32],
    pub(crate) overlap: &'a [f32],
    pub(crate) dipole_integrals: &'a [f32],
    pub(crate) quadrupole_integrals: &'a [f32],
    pub(crate) ao_to_atom: &'a [u32],
    pub(crate) ao_to_shell: &'a [u32],
}

/// Borrowed iteration-dependent potentials uploaded every cycle.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResidentFockPotentials<'a> {
    pub(crate) shell: &'a [[f32; 2]],
    pub(crate) atom_dipole: &'a [[[f32; 3]; 2]],
    pub(crate) atom_quadrupole: &'a [[[f32; 6]; 2]],
}

#[derive(Debug, Clone)]
struct ResidentOrbitalState {
    n: usize,
    m: usize,
    q: Vec<f32>,
    occupations: Vec<f32>,
    overlap: Vec<f32>,
    blocks: Vec<BlockRangeF32>,
    seed_coefficients: Vec<f64>,
    seed_energies: Vec<f64>,
    last_mixed_fock: Vec<f32>,
    last_density: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ResidentOrbitalStep {
    pub(crate) error_rmsd: Real,
    pub(crate) history_len: usize,
    pub(crate) replaced_eigensolve: bool,
}

/// Persistent per-calculation resident SCF state.
///
/// The device buffers themselves are retained by the calculation-owned
/// [`WebGpuContext`]; the session pins their lifecycle: which geometry key is
/// prepared, when preparation must be repeated, and how many cycles have
/// reused the retained state.
#[derive(Debug, Default)]
pub(crate) struct GxtbResidentScfSession {
    prepared: Option<ResidentFockKey>,
    prepare_count: u64,
    fock_cycles: u64,
    pending_overlap: Vec<f32>,
    pending_first_fock: Vec<f32>,
    orbital: Option<ResidentOrbitalState>,
    orbital_steps: u64,
    final_canonicalizations: u64,
}

impl GxtbResidentScfSession {
    /// Whether the resident Fock state must be (re)prepared for `key`.
    ///
    /// Both the session bookkeeping and the context-retained state must agree;
    /// a context whose geometry-scoped resources were cleared elsewhere forces
    /// a fresh preparation even when the session key still matches.
    pub(crate) fn needs_fock_prepare(&self, context: &WebGpuContext, key: ResidentFockKey) -> bool {
        self.prepared != Some(key)
            || !context.gxtb_scf_fock_resident_matches(
                key.signature,
                key.nao,
                key.nspin,
                key.shell_count,
                key.atom_count,
            )
    }

    /// Upload the geometry-static Fock inputs and retain them on the device.
    pub(crate) fn prepare_fock(
        &mut self,
        context: &WebGpuContext,
        key: ResidentFockKey,
        statics: ResidentFockStatics<'_>,
    ) -> Result<()> {
        self.prepared = None;
        context.prepare_gxtb_scf_fock_resident_f32(
            statics.h0,
            statics.overlap,
            statics.dipole_integrals,
            statics.quadrupole_integrals,
            statics.ao_to_atom,
            statics.ao_to_shell,
            key.signature,
            key.nspin,
            key.nao,
            key.shell_count,
            key.atom_count,
        )?;
        self.prepared = Some(key);
        self.prepare_count += 1;
        Ok(())
    }

    /// Submit one resident Fock evaluation reusing the retained device state.
    ///
    /// Only the iteration-dependent potentials are uploaded; the returned
    /// ticket joins the host after independent CPU contributions finish.
    pub(crate) fn begin_fock_cycle(
        &mut self,
        context: &WebGpuContext,
        potentials: ResidentFockPotentials<'_>,
    ) -> Result<GxtbScfFockTicket> {
        if self.prepared.is_none() {
            return Err(Error::InvalidInput(
                "resident g-xTB SCF cycle was requested before the session prepared its \
                 geometry-static Fock state"
                    .to_string(),
            ));
        }
        let ticket = context.begin_gxtb_scf_fock_resident_f32(
            potentials.shell,
            potentials.atom_dipole,
            potentials.atom_quadrupole,
        )?;
        self.fock_cycles += 1;
        Ok(ticket)
    }

    /// Start one resident orbital-update run. The first macrocycle seeds the
    /// released DIIS history and remains CPU-canonical so the occupied and low
    /// virtual subspace has a numerically conservative initial basis.
    pub(crate) fn begin_orbital_step(
        &mut self,
        context: &WebGpuContext,
        zero_based_iteration: usize,
        wavefunction: &mut ElectronicState,
        overlap: &Array2<Real>,
    ) -> Result<Option<ResidentOrbitalStep>> {
        if wavefunction.nspin != 1 || wavefunction.coeff.len() != 1 {
            return Err(Error::InvalidInput(
                "resident orbital updates require one restricted coefficient channel".to_string(),
            ));
        }
        let n = overlap.nrows();
        if n == 0 || overlap.ncols() != n || wavefunction.coeff[0].dim() != (n, n) {
            return Err(Error::InvalidInput(
                "resident orbital update received inconsistent AO dimensions".to_string(),
            ));
        }
        let mut raw_fock = Vec::with_capacity(n * n);
        for row in 0..n {
            for col in 0..n {
                raw_fock.push(wavefunction.coeff[0][[row, col]] as f32);
            }
        }
        if zero_based_iteration == 0 {
            context.clear_resident_orbital_state();
            self.orbital = None;
            self.pending_overlap = overlap.iter().map(|&value| value as f32).collect();
            let seeded = context.resident_fock_diis_step_f32(&raw_fock)?;
            self.pending_first_fock = seeded.mixed_fock;
            return Ok(Some(ResidentOrbitalStep {
                error_rmsd: f64::from(seeded.error_rmsd),
                history_len: seeded.history_len,
                replaced_eigensolve: false,
            }));
        }
        let orbital = self.orbital.as_mut().ok_or_else(|| {
            Error::InvalidInput(
                "resident orbital update was requested before the CPU canonical seed".to_string(),
            )
        })?;
        if orbital.n != n {
            return Err(Error::InvalidInput(
                "resident orbital-update AO dimension changed after seeding".to_string(),
            ));
        }
        let diis = context.resident_fock_diis_step_f32(&raw_fock)?;
        let subspace = context.occupied_subspace_step_resident_f32(
            &diis.mixed_fock,
            &orbital.overlap,
            &orbital.q,
            &orbital.occupations,
            &orbital.blocks,
            orbital.n,
            orbital.m,
            RESIDENT_LEVEL_SHIFT,
            RESIDENT_PIVOT_FLOOR,
            RESIDENT_APPLIED_STEP,
            RESIDENT_DIAGONAL_FLOOR,
        )?;
        orbital.q = subspace.q;
        orbital.last_mixed_fock = diis.mixed_fock;
        orbital.last_density = subspace.density;

        let coefficients = &mut wavefunction.coeff[0];
        for row in 0..orbital.n {
            for col in 0..orbital.n {
                coefficients[[row, col]] = if col < orbital.m {
                    f64::from(orbital.q[row * orbital.m + col])
                } else {
                    orbital.seed_coefficients[row * orbital.n + col]
                };
            }
        }
        let energies = &mut wavefunction.emo[0];
        if energies.len() != orbital.n {
            return Err(Error::InvalidInput(
                "resident orbital-update energy extent changed after seeding".to_string(),
            ));
        }
        for index in 0..orbital.n {
            energies[index] = if index < orbital.m {
                f64::from(subspace.projected_eigenvalues[index])
            } else {
                orbital.seed_energies[index]
            };
        }
        let density = &mut wavefunction.density[0];
        if density.dim() != (orbital.n, orbital.n) {
            return Err(Error::InvalidInput(
                "resident orbital-update density extent changed after seeding".to_string(),
            ));
        }
        for row in 0..orbital.n {
            for col in 0..orbital.n {
                density[[row, col]] = f64::from(orbital.last_density[row * orbital.n + col]);
            }
        }
        self.orbital_steps += 1;
        Ok(Some(ResidentOrbitalStep {
            error_rmsd: f64::from(diis.error_rmsd),
            history_len: diis.history_len,
            replaced_eigensolve: true,
        }))
    }

    /// Capture the canonical CPU seed after the first macrocycle. Subsequent
    /// macrocycles update the occupied space plus four low virtual directions
    /// on the GPU and retain the remaining virtual tail only for API shape.
    pub(crate) fn capture_orbital_seed(&mut self, wavefunction: &ElectronicState) -> Result<bool> {
        if self.orbital.is_some() || self.pending_overlap.is_empty() {
            return Ok(false);
        }
        if wavefunction.nspin != 1
            || wavefunction.coeff.len() != 1
            || wavefunction.emo.len() != 1
            || wavefunction.focc.len() < 2
            || wavefunction.nel.len() < 2
        {
            return Err(Error::InvalidInput(
                "resident orbital seed requires a complete restricted wavefunction".to_string(),
            ));
        }
        let coefficients = &wavefunction.coeff[0];
        let n = coefficients.nrows();
        if n == 0
            || coefficients.ncols() != n
            || wavefunction.emo[0].len() != n
            || wavefunction.focc[0].len() != n
            || wavefunction.focc[1].len() != n
            || self.pending_overlap.len() != n * n
        {
            return Err(Error::InvalidInput(
                "resident orbital seed has inconsistent coefficient or occupation extents"
                    .to_string(),
            ));
        }
        let nocc = wavefunction.nel[0].max(wavefunction.nel[1]).ceil() as usize;
        if nocc == 0 || nocc > n {
            return Err(Error::InvalidInput(format!(
                "resident orbital seed has invalid occupied count {nocc} for {n} orbitals"
            )));
        }
        let m = nocc.saturating_add(RESIDENT_LOW_VIRTUALS).min(n);
        let mut q = vec![0.0_f32; n * m];
        for row in 0..n {
            for col in 0..m {
                q[row * m + col] = coefficients[[row, col]] as f32;
            }
        }
        let occupations = (0..m)
            .map(|index| (wavefunction.focc[0][index] + wavefunction.focc[1][index]) as f32)
            .collect::<Vec<_>>();
        let blocks = (0..n)
            .step_by(RESIDENT_SUBSPACE_BLOCK)
            .map(|start| BlockRangeF32 {
                start,
                len: (n - start).min(RESIDENT_SUBSPACE_BLOCK),
            })
            .collect::<Vec<_>>();
        self.orbital = Some(ResidentOrbitalState {
            n,
            m,
            q,
            occupations,
            overlap: std::mem::take(&mut self.pending_overlap),
            blocks,
            seed_coefficients: coefficients.iter().copied().collect(),
            seed_energies: wavefunction.emo[0].iter().copied().collect(),
            last_mixed_fock: std::mem::take(&mut self.pending_first_fock),
            last_density: wavefunction.density[0]
                .iter()
                .map(|&value| value as f32)
                .collect(),
        });
        Ok(true)
    }

    /// Restore the final mixed full Fock so the generic driver can perform one
    /// CPU canonicalization after convergence without rerunning intermediate
    /// generalized eigensolves.
    pub(crate) fn restore_final_fock(&mut self, wavefunction: &mut ElectronicState) -> Result<bool> {
        let Some(orbital) = self.orbital.as_ref() else {
            return Ok(false);
        };
        if orbital.last_mixed_fock.len() != orbital.n * orbital.n
            || wavefunction.coeff.len() != 1
            || wavefunction.coeff[0].dim() != (orbital.n, orbital.n)
        {
            return Err(Error::InvalidInput(
                "resident final canonicalization is missing its complete mixed Fock".to_string(),
            ));
        }
        for row in 0..orbital.n {
            for col in 0..orbital.n {
                wavefunction.coeff[0][[row, col]] =
                    f64::from(orbital.last_mixed_fock[row * orbital.n + col]);
            }
        }
        self.final_canonicalizations += 1;
        Ok(true)
    }

    /// Forget the prepared geometry so the next cycle re-prepares.
    pub(crate) fn invalidate(&mut self) {
        self.prepared = None;
        self.pending_overlap.clear();
        self.pending_first_fock.clear();
        self.orbital = None;
    }

    #[cfg(test)]
    pub(crate) fn prepared_key(&self) -> Option<ResidentFockKey> {
        self.prepared
    }

    #[cfg(test)]
    pub(crate) fn prepare_count(&self) -> u64 {
        self.prepare_count
    }

    #[cfg(test)]
    pub(crate) fn fock_cycles(&self) -> u64 {
        self.fock_cycles
    }

    #[cfg(test)]
    pub(crate) fn orbital_steps(&self) -> u64 {
        self.orbital_steps
    }

    #[cfg(test)]
    pub(crate) fn final_canonicalizations(&self) -> u64 {
        self.final_canonicalizations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(signature: u64) -> ResidentFockKey {
        ResidentFockKey {
            signature,
            nao: 2,
            nspin: 1,
            shell_count: 1,
            atom_count: 1,
        }
    }

    struct Fixture {
        h0: Vec<f32>,
        overlap: Vec<f32>,
        dipole: Vec<f32>,
        quadrupole: Vec<f32>,
        ao_to_atom: Vec<u32>,
        ao_to_shell: Vec<u32>,
        shell_potential: Vec<[f32; 2]>,
        atom_dipole: Vec<[[f32; 3]; 2]>,
        atom_quadrupole: Vec<[[f32; 6]; 2]>,
    }

    fn fixture() -> Fixture {
        let square = 4usize;
        Fixture {
            h0: vec![-1.0, 0.2, 0.2, -0.5],
            overlap: vec![1.0, 0.1, 0.1, 1.0],
            dipole: (0..3 * square).map(|i| 0.01 * i as f32).collect(),
            quadrupole: (0..6 * square).map(|i| 0.005 * i as f32).collect(),
            ao_to_atom: vec![0, 0],
            ao_to_shell: vec![0, 0],
            shell_potential: vec![[0.3, 0.0]],
            atom_dipole: vec![[[0.01, 0.02, 0.03], [0.0; 3]]],
            atom_quadrupole: vec![[[0.001, 0.002, 0.003, 0.004, 0.005, 0.006], [0.0; 6]]],
        }
    }

    fn statics(fixture: &Fixture) -> ResidentFockStatics<'_> {
        ResidentFockStatics {
            h0: &fixture.h0,
            overlap: &fixture.overlap,
            dipole_integrals: &fixture.dipole,
            quadrupole_integrals: &fixture.quadrupole,
            ao_to_atom: &fixture.ao_to_atom,
            ao_to_shell: &fixture.ao_to_shell,
        }
    }

    fn potentials(fixture: &Fixture) -> ResidentFockPotentials<'_> {
        ResidentFockPotentials {
            shell: &fixture.shell_potential,
            atom_dipole: &fixture.atom_dipole,
            atom_quadrupole: &fixture.atom_quadrupole,
        }
    }

    #[test]
    fn resident_session_defaults_are_unprepared() {
        let session = GxtbResidentScfSession::default();
        assert!(session.prepared_key().is_none());
        assert_eq!(session.prepare_count(), 0);
        assert_eq!(session.fock_cycles(), 0);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn resident_session_reuses_prepared_state_and_matches_one_shot_fock() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident SCF session WebGPU test: {error}");
                return;
            }
        };
        let fixture = fixture();
        let mut session = GxtbResidentScfSession::default();

        assert!(session.needs_fock_prepare(&context, key(0)));
        session
            .prepare_fock(&context, key(0), statics(&fixture))
            .expect("prepare resident session Fock state");
        assert!(!session.needs_fock_prepare(&context, key(0)));
        assert_eq!(session.prepared_key(), Some(key(0)));

        let first = session
            .begin_fock_cycle(&context, potentials(&fixture))
            .expect("first resident session cycle")
            .finish()
            .expect("first resident session Fock");
        let second = session
            .begin_fock_cycle(&context, potentials(&fixture))
            .expect("second resident session cycle")
            .finish()
            .expect("second resident session Fock");
        assert_eq!(session.prepare_count(), 1, "shared buffers must be reused");
        assert_eq!(session.fock_cycles(), 2);
        assert!(first.alpha.iter().all(|value| value.is_finite()));
        assert_eq!(
            first.alpha, second.alpha,
            "identical cycles must reuse identical state"
        );
        assert!(first.beta.is_none());

        // Parity against the one-shot compatibility entry point on an
        // independent session sharing the same device and pipelines.
        let baseline = context
            .fork_session()
            .gxtb_scf_fock_f32(
                &fixture.h0,
                &fixture.overlap,
                &fixture.dipole,
                &fixture.quadrupole,
                &fixture.ao_to_atom,
                &fixture.ao_to_shell,
                &fixture.shell_potential,
                &fixture.atom_dipole,
                &fixture.atom_quadrupole,
                1,
                2,
            )
            .expect("one-shot resident Fock baseline");
        for (index, (&actual, &expected)) in first.alpha.iter().zip(&baseline.alpha).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-6,
                "resident session Fock {index}: {actual:.8e} versus one-shot {expected:.8e}"
            );
        }

        // A different geometry key forces a fresh preparation.
        assert!(session.needs_fock_prepare(&context, key(1)));
        session
            .prepare_fock(&context, key(1), statics(&fixture))
            .expect("re-prepare resident session Fock state");
        session
            .begin_fock_cycle(&context, potentials(&fixture))
            .expect("post-invalidation resident session cycle")
            .finish_discard()
            .expect("discard post-invalidation Fock");
        assert_eq!(session.prepare_count(), 2);
        assert_eq!(session.fock_cycles(), 3);

        // Explicit invalidation forgets the prepared geometry.
        session.invalidate();
        assert!(session.needs_fock_prepare(&context, key(1)));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn resident_session_rejects_cycles_before_preparation() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident SCF session WebGPU test: {error}");
                return;
            }
        };
        let fixture = fixture();
        let mut session = GxtbResidentScfSession::default();
        let error = match session.begin_fock_cycle(&context.fork_session(), potentials(&fixture)) {
            Ok(_) => panic!("unprepared resident session must reject cycles"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("before the session prepared"));
    }
}
