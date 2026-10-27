//! One fixed-geometry CPU objective for explicitly supplied AO densities.
//!
//! Composition follows the existing accepted-density owner ledger in model.rs:
//! electronic components + current-charge repulsion + native revD4 + atomic
//! increments. The physical Fock is built by the existing normal-runtime full
//! ledger. No model coefficient, occupation or accepted SCF state is changed.

use super::*;
use crate::xtb::gxtb::scf::{IterationPolicy, OneElectronPolicy};
use std::collections::BTreeMap;

/// Products explicitly requested from the CPU fixed-density objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuDensityRequest {
    /// Complete scalar energy, named components and refreshed density sources.
    Energy,
    /// Also assemble the complete physical alpha/beta or restricted Fock.
    EnergyAndFock,
}

/// Off-equilibrium objective evaluated from one coherent set of AO densities.
///
/// `state` contains refreshed density-derived charges and multipoles. Its MO
/// coefficients and occupations are initialization data, so it is not an SCF
/// restart or a stationarity certificate. A restart factory must preserve and
/// validate its own metric-orthonormal coefficients and native occupations.
pub struct GxtbCpuDensityEvaluation {
    /// Complete zero-temperature internal energy in Hartree.
    pub total_energy: Real,
    /// Named additive energies in Hartree; the sum equals `total_energy`.
    pub energy_terms: BTreeMap<&'static str, Real>,
    /// Fresh shell/atom charge, spin, dipole and quadrupole source state.
    pub state: ElectronicState,
    /// Requested physical Focks; no mixed/DIIS or shifted matrix is returned.
    pub fock: Option<Vec<Array2<Real>>>,
}

impl GxtbCalculation {
    /// Private fixed-geometry physical-Fock response workspace. Its borrow
    /// prevents geometry/state replacement until all response probes finish.
    pub(crate) fn cpu_density_fock_evaluator<'a>(&'a self, options:&ScfOptions)
        ->Result<impl FnMut(&[Array2<Real>])->Result<Vec<Array2<Real>>> + 'a> {
        let structure=self.system.prepared_structure();
        let execution=self.method.execution();
        if execution.one_electron.resolve_for_geometry(0,structure.periodic)!=OneElectronPolicy::CpuF64
            || execution.scf.resolve_for_geometry(0,structure.periodic)!=IterationPolicy::CpuF64
            || self.has_interactions() || self.system.dispersion.scf_d4().is_none() {
            return Err(Error::InvalidInput("response Fock workspace requires native CPU g-xTB".into()));
        }
        let model=self.method.model_for_structure(structure)?;
        let prepared=self.system.prepared_components(structure,super::super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("response workspace has no prepared geometry".into()))?;
        let options=self.options(options);
        let n=self.basis().nao();
        let mut runtime=SinglepointExecutionRuntime::for_session();
        Ok(move |density:&[Array2<Real>]| {
            if !matches!(density.len(),1|2) || n==0 {
                return Err(Error::InvalidInput("invalid response density channels".into()));
            }
            for p in density {
                if p.dim()!=(n,n) || p.iter().any(|v|!v.is_finite()) {
                    return Err(Error::InvalidInput("invalid response density matrix".into()));
                }
                let scale=p.iter().map(|x|x.abs()).fold(1.0_f64,f64::max);
                for i in 0..n {for j in 0..i {if (p[[i,j]]-p[[j,i]]).abs()>1e-12*scale {
                    return Err(Error::InvalidInput("asymmetric response density".into()));
                }}}
            }
            let state=model.fixed_density_wavefunction_from_density_channels(structure,
                &prepared.acp_basis,&prepared.scf_integrals,density)?;
            crate::xtb::singlepoint::xtb_gxtb_fixed_density_focks_with_runtime(
                structure,&self.system,&state,&options,&mut runtime)
        })
    }

    /// Evaluate the complete CPU-f64 objective on one or two AO densities.
    ///
    /// The prepared geometry and basis are borrowed from this calculation.
    /// Every density-dependent source is rebuilt. Native revD4 uses this
    /// calculation's exact radii and switching widths. The scalar and physical
    /// Fock retain distinct implementations for derivative cross-validation.
    /// The retained SCF state, convergence and root work remain unchanged.
    ///
    /// Scope is the native-revD4 g-xTB Hamiltonian without auxiliary interactions.
    /// Disabled/replaced dispersion, solvation, added interactions and non-CPU
    /// policies return errors. This is a fixed-density internal-energy API;
    /// it supplies no entropy, SCF solution or physical model certification.
    pub fn evaluate_cpu_density(
        &self,
        density: &[Array2<Real>],
        options: &ScfOptions,
        request: CpuDensityRequest,
    ) -> Result<GxtbCpuDensityEvaluation> {
        let structure = self.system.prepared_structure();
        let execution = self.method.execution();
        if execution
            .one_electron
            .resolve_for_geometry(0, structure.periodic)
            != OneElectronPolicy::CpuF64
            || execution.scf.resolve_for_geometry(0, structure.periodic) != IterationPolicy::CpuF64
        {
            return Err(Error::InvalidInput(
                "fixed-density objective requires an explicit CPU-f64 calculation".into(),
            ));
        }
        if self.has_interactions() {
            return Err(Error::InvalidInput(
                "fixed-density objective has no scalar owner for auxiliary interactions".into(),
            ));
        }
        let n = self.basis().nao();
        if !matches!(density.len(), 1 | 2) || n == 0 {
            return Err(Error::InvalidInput(
                "fixed-density objective needs one or two nonempty AO channels".into(),
            ));
        }
        for p in density {
            if p.dim() != (n, n) || !p.iter().all(|x| x.is_finite()) {
                return Err(Error::InvalidInput(
                    "fixed-density objective received an invalid AO matrix".into(),
                ));
            }
            let scale = p.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            for i in 0..n {
                for j in 0..i {
                    if (p[[i, j]] - p[[j, i]]).abs() > 1e-12 * scale {
                        return Err(Error::InvalidInput(
                            "fixed-density objective requires symmetric real AO matrices".into(),
                        ));
                    }
                }
            }
        }
        let model = self.method.model_for_structure(structure)?;
        // Runtime preparation deliberately omits component H matrices. The
        // richer scalar ledger is an explicit lazy product, never substituted
        // into the ordinary SCF owner. Geometry replacement clears this cache.
        if self.density_components.get().is_none() {
            let prepared = model
                .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)?;
            let overlap = self.overlap()?;
            if prepared.scf_integrals.overlap.dim() != overlap.dim()
                || prepared
                    .scf_integrals
                    .overlap
                    .iter()
                    .zip(overlap)
                    .any(|(a, b)| (a - b).abs() > 1e-12)
            {
                return Err(Error::Numerical(
                    "scalar preparation changed the active AO metric".into(),
                ));
            }
            let _ = self.density_components.set(Box::new(prepared));
        }
        let prepared = self
            .density_components
            .get()
            .expect("initialized density geometry");
        let state = model.fixed_density_wavefunction_from_density_channels(
            structure,
            &prepared.acp_basis,
            &prepared.scf_integrals,
            density,
        )?;
        // Resolve the selected dispersion before evaluating a partially covered
        // scalar. This API rejects D3/None instead of silently substituting revD4.
        let dispersion = self.d4_summary_source(&state)?;
        let terms = model.fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            structure,
            &prepared.acp_basis,
            &prepared.scf_integrals,
            &prepared.state,
            &prepared.one_electron,
            &state,
        )?;
        let charges = state.qat[0]
            .as_slice()
            .ok_or_else(|| Error::InvalidInput("noncontiguous refreshed atomic charges".into()))?;
        let repulsion = model.repulsion_energy_from_pre_scf_state_with_charges(
            &prepared.state,
            charges,
            &mut model.new_cache(),
        )?;
        let energy_terms = BTreeMap::from([
            ("eht", terms.eeht.energy),
            ("h1_static", terms.eh1_static.energy),
            ("acp", terms.eacp.energy),
            ("tb1", terms.e1.energy),
            ("tb2", terms.e2.energy),
            ("tb3", terms.e3.energy),
            ("tb4", terms.e4.energy),
            ("aes", terms.eaes.energy),
            ("spin", terms.espin.energy),
            ("mfx", terms.emfx.energy),
            ("ofx", terms.eofx.energy),
            ("combined_exchange", terms.ekfock.energy),
            ("current_charge_repulsion", repulsion),
            ("d4_pair", dispersion.two_body_pair_energy),
            ("d4_atm", dispersion.atm_three_body_energy),
            ("atomic_increment", prepared.atomic_increment_energy),
        ]);
        let total_energy = terms.total_energy
            + repulsion
            + dispersion.total_energy
            + prepared.atomic_increment_energy;
        if !total_energy.is_finite() || !energy_terms.values().all(|x| x.is_finite()) {
            return Err(Error::Numerical(
                "nonfinite complete CPU density energy".into(),
            ));
        }
        let fock = if request == CpuDensityRequest::EnergyAndFock {
            let ledger = self.fixed_density_full_ledger(&state, options)?;
            let fock = ledger
                .matrices
                .hamiltonian
                .ok_or_else(|| Error::Numerical("complete physical CPU Fock is absent".into()))?;
            if ledger.matrices.overlap != prepared.scf_integrals.overlap
                || fock.len() != density.len()
                || fock
                    .iter()
                    .any(|f| f.dim() != (n, n) || !f.iter().all(|x| x.is_finite()))
            {
                return Err(Error::Numerical(
                    "incoherent complete CPU density Fock".into(),
                ));
            }
            Some(fock)
        } else {
            None
        };
        Ok(GxtbCpuDensityEvaluation {
            total_energy,
            energy_terms,
            state,
            fock,
        })
    }
}

#[cfg(test)]
mod response_workspace_tests {
    use super::*;
    use mctc::io::{read_poscar,CoordinateUnit,Element};
    use nalgebra::Point3;
    use std::{fs::File,path::PathBuf};

    #[test]
    fn response_workspace_matches_fresh_fock_and_retains_no_stale_density() {
        let water=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
            vec![Point3::new(0.1,0.2,0.3),Point3::new(1.5,0.1,0.9),Point3::new(-0.4,1.6,-0.1)]).unwrap();
        let path=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb/battery_derivatives/liBcc.poscar");
        let lithium=read_poscar(File::open(path).unwrap(),CoordinateUnit::Angstrom).unwrap();
        for structure in [water,lithium] {for unrestricted in [false,true] {
            let method=if unrestricted {Gxtb::default().with_spin_polarization()}else{Gxtb::default()};
            let mut calc=method.prepare(structure.clone()).unwrap();
            let controls=ScfOptions{energy_threshold:1e-10,density_threshold:1e-10,..Default::default()};
            assert!(calc.energy(&controls).unwrap().convergence.converged);
            let original=calc.state().unwrap().unwrap().density.clone();
            let mut response=calc.cpu_density_fock_evaluator(&controls).unwrap();
            let mut first=None;
            for step in [0.0,1e-4,-1e-4,0.0] {
                let mut trial=original.clone();
                for (spin,p) in trial.iter_mut().enumerate() {let x=step*if spin==0 {1.0}else{-1.0};p[[0,1]]+=x;p[[1,0]]+=x;}
                let got=response(&trial).unwrap();
                let expected=calc.evaluate_cpu_density(&trial,&controls,CpuDensityRequest::EnergyAndFock).unwrap().fock.unwrap();
                for (a,b) in got.iter().zip(&expected) {assert!(a.iter().zip(b).all(|(x,y)|(x-y).abs()<1e-12));}
                if step==0.0 {if let Some(old)=&first {assert_eq!(&got,old);}else{first=Some(got);}}
            }
            assert_eq!(&original,&calc.state().unwrap().unwrap().density);
            assert!(response(&[]).is_err());
            let mut bad=original.clone();bad[0][[0,1]]+=0.1;assert!(response(&bad).is_err());
            bad[0][[0,0]]=f64::NAN;assert!(response(&bad).is_err());
            let got=response(&original).unwrap();assert_eq!(got,first.unwrap());
        }}
    }
}

