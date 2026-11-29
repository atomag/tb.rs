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
    /// Condense physical auxiliary charge interactions once per scalar workspace.
    fn quadratic_density_charge_kernel(&self) -> Result<(Option<Array2<Real>>, Real)> {
        if !self.has_interactions() {
            return Ok((None, 0.0));
        }
        let structure = self.system.prepared_structure();
        let mut cache = crate::container::ContainerCache::new();
        self.system.interactions.update(structure, &mut cache)?;
        let kernel = self.system.interactions.quadratic_charge_kernel(structure, &mut cache)?
            .ok_or_else(|| Error::InvalidInput(
                "CPU density objective requires quadratic physical charge interactions".into(),
            ))?;
        let classical = self.system.interactions.get_engrad_nonsc(
            &crate::context::Context::default(), structure, &mut cache, None, None,
        )?;
        Ok((Some(kernel), classical))
    }

    /// Immutable component geometry shared by scalar workspaces and the audit ledger.
    /// Geometry replacement clears `density_components`; electronic trials never do.
    pub(super) fn density_component_geometry(
        &self,
        model: &super::super::Model,
    ) -> Result<&super::super::PreparedSystem> {
        if self.density_components.get().is_none() {
            let structure = self.system.prepared_structure();
            let prepared = model.prepare_pre_scf_components_with_gxtb_defaults(
                structure, structure.total_charge,
            )?;
            let overlap = self.overlap()?;
            let tol = if self
                .system
                .prepared_components(structure, super::super::ResponseLevel::Energy)?
                .is_some_and(|c| c.scf_integrals.overlap.is_empty())
            {
                1e-5
            } else {
                1e-12
            };
            if prepared.scf_integrals.overlap.dim() != overlap.dim()
                || prepared
                    .scf_integrals
                    .overlap
                    .iter()
                    .zip(overlap)
                    .any(|(a, b)| (a - b).abs() > tol)
            {
                return Err(Error::Numerical(
                    "scalar preparation changed the active AO metric".into(),
                ));
            }
            let _ = self.density_components.set(Box::new(prepared));
        }
        Ok(self.density_components.get().expect("initialized density geometry"))
    }

    /// Private scalar workspace with the same independent energy owners as the
    /// fresh audit ledger. Only geometry-dependent objects are retained.
    /// The borrow prevents replacing this geometry during response/optimization.
    pub(crate) fn cpu_density_energy_evaluator(&self)
        -> Result<impl FnMut(&[Array2<Real>]) -> Result<GxtbCpuDensityEvaluation> + '_> {
        use crate::container::ContainerCache;
        use crate::xtb::gxtb::spin::Polarization;
        let structure = self.system.prepared_structure();
        let execution = self.method.execution();
        if execution.one_electron.resolve_for_geometry(0, structure.periodic) != OneElectronPolicy::CpuF64
            || execution.scf.resolve_for_geometry(0, structure.periodic) != IterationPolicy::CpuF64
            || !self.system.interactions.supports_quadratic_charge() {
            return Err(Error::InvalidInput("scalar workspace requires native CPU g-xTB with supported quadratic charge interactions".into()));
        }
        let dispersion = self.system.dispersion.scf_d4().ok_or_else(||
            Error::InvalidInput("scalar workspace requires native revD4".into()))?;
        let model = self.method.model_for_structure(structure)?;
        let prepared = self.density_component_geometry(&model)?;
        let mut shell = model.shell_tb_runtime_from_pre_scf_state(structure, &prepared.acp_basis, &prepared.state)?;
        let offsite = shell.retained_first_order_offsite_potential(&prepared.acp_basis)?.clone();
        let spin = Polarization::from_gxtb_tables(structure, &prepared.acp_basis)?;
        let aes = model.aes_from_pre_scf_state_with_gxtb_defaults(structure, &prepared.state)?;
        let mut exchange = model.mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
            structure, &prepared.acp_basis, &prepared.state)?;
        let weights = exchange.term_weights();
        let mut repulsion_cache = model.new_cache();
        // Match d4_summary_source's geometry convention and the selected radii.
        let d4_structure = self.system.structure.central_cell_canonicalized()?;
        let mut d4_cache = ContainerCache::new();
        dispersion.update(&d4_structure, &mut d4_cache)?;
        let d4_atm = dispersion.non_scf_energy(&d4_structure, &mut d4_cache)?;
        let (interaction_kernel, interaction_classical) = self.quadratic_density_charge_kernel()?;
        let n = prepared.acp_basis.nao();
        let mut total_density = Array2::<Real>::zeros((n,n));
        Ok(move |density: &[Array2<Real>]| {
            if !matches!(density.len(),1|2) || n==0 {
                return Err(Error::InvalidInput("invalid scalar density channels".into()));
            }
            for p in density {
                if p.dim()!=(n,n) || p.iter().any(|v|!v.is_finite()) {
                    return Err(Error::InvalidInput("invalid scalar density matrix".into()));
                }
                let scale = p.iter().map(|x| x.abs()).fold(1.0_f64,f64::max);
                for i in 0..n { for j in 0..i {
                    if (p[[i,j]]-p[[j,i]]).abs()>1e-12*scale {
                        return Err(Error::InvalidInput("asymmetric scalar density".into()));
                    }
                }}
            }
            let basis = &prepared.acp_basis;
            let state = model.fixed_density_wavefunction_from_density_channels(
                structure, basis, &prepared.scf_integrals, density)?;
            let qsh = &state.qsh[0]; let qat = &state.qat[0];
            total_density.fill(0.0);
            for channel in density { total_density += channel; }
            let one = prepared.one_electron.energy(total_density.view())?;
            let e1 = shell.first_order().onsite_energy(basis, qat.view(), qsh.view())?;
            let e2 = shell.first_order().offsite_energy_from_potential(qsh.view(), offsite.view())?
                + shell.second_order_cache_mut().energy(qsh)?;
            let e3 = shell.third_order().energy(basis, qat.view(), qsh.view())?;
            let e4 = shell.fourth_order().shell_resolved_energy(basis, qsh.view())?;
            let espin = spin.energy(&state)?;
            let charges = qat.as_slice().ok_or_else(|| Error::InvalidInput("noncontiguous scalar charges".into()))?;
            let eaes = aes.energy(structure, charges, &state.dpat[0], &state.qpat[0])?;
            let ex = exchange.component_energy_for_density_with_shell_charges(
                structure,basis,&prepared.scf_integrals.overlap,density,density.len(),Some(qsh.view()))?;
            let emfx=weights.mfx*ex.mfx;
            let eofx=weights.ofx*ex.ofx;
            let combined=weights.combined_exchange*ex.combined_exchange;
            let repulsion=model.repulsion_energy_from_pre_scf_state_with_charges(
                &prepared.state,charges,&mut repulsion_cache)?;
            let d4_pair=dispersion.scf_energy(&d4_structure,&mut d4_cache,&state)?;
            // Preserve the audit ledger's summation order as well as its owners.
            let electronic=one.e_eht+one.e_h1_anisotropy+one.e_acp+e1+e2+espin+eaes+e3+e4+emfx+eofx+combined;
            let interaction_energy = interaction_kernel.as_ref()
                .map_or(0.0, |kernel| 0.5 * qat.dot(&kernel.dot(qat)));
            let total_energy=electronic+repulsion+(d4_pair+d4_atm)+prepared.atomic_increment_energy+interaction_energy+interaction_classical;
            let mut energy_terms=BTreeMap::from([
                ("eht",one.e_eht),("h1_static",one.e_h1_anisotropy),("acp",one.e_acp),
                ("tb1",e1),("tb2",e2),("tb3",e3),("tb4",e4),("aes",eaes),("spin",espin),
                ("mfx",emfx),("ofx",eofx),("combined_exchange",combined),
                ("current_charge_repulsion",repulsion),("d4_pair",d4_pair),("d4_atm",d4_atm),
                ("atomic_increment",prepared.atomic_increment_energy),
            ]);
            if interaction_kernel.is_some() {
                energy_terms.insert("quadratic_charge_interaction", interaction_energy);
                energy_terms.insert("classical_interaction", interaction_classical);
            }
            if !total_energy.is_finite() || energy_terms.values().any(|v|!v.is_finite()) {
                return Err(Error::Numerical("nonfinite scalar workspace energy".into()));
            }
            Ok(GxtbCpuDensityEvaluation {total_energy,energy_terms,state,fock:None})
        })
    }

    /// Private fixed-geometry physical-Fock response workspace. Its borrow
    /// prevents geometry/state replacement until all response probes finish.
    pub(crate) fn cpu_density_fock_evaluator<'a>(&'a self, options:&ScfOptions)
        ->Result<impl FnMut(&[Array2<Real>])->Result<Vec<Array2<Real>>> + 'a> {
        let structure=self.system.prepared_structure();
        let execution=self.method.execution();
        if execution.one_electron.resolve_for_geometry(0,structure.periodic)!=OneElectronPolicy::CpuF64
            || execution.scf.resolve_for_geometry(0,structure.periodic)!=IterationPolicy::CpuF64
            || !self.system.interactions.supports_quadratic_charge() || self.system.dispersion.scf_d4().is_none() {
            return Err(Error::InvalidInput("response Fock workspace requires native CPU g-xTB".into()));
        }
        let model=self.method.model_for_structure(structure)?;
        let prepared=self.system.prepared_components(structure,super::super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("response workspace has no prepared geometry".into()))?;
        let mut options=self.options(options);
        options.include_stabilizers = false;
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
    /// Scope is the native-revD4 g-xTB Hamiltonian with supported quadratic charge
    /// interactions. Other interaction forms, replaced dispersion, and non-CPU
    /// policies return errors. This is a fixed-density internal-energy API;
    /// it supplies no entropy, SCF solution or physical model certification.
    pub fn evaluate_cpu_density(
        &self,
        density: &[Array2<Real>],
        options: &ScfOptions,
        request: CpuDensityRequest,
    ) -> Result<GxtbCpuDensityEvaluation> {
        self.require_gamma_state()?;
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
        if !self.system.interactions.supports_quadratic_charge() {
            return Err(Error::InvalidInput(
                "fixed-density objective requires quadratic physical charge interactions".into(),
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
        let prepared = self.density_component_geometry(&model)?;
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
        let (interaction_kernel, interaction_classical) = self.quadratic_density_charge_kernel()?;
        let interaction_energy = interaction_kernel.as_ref()
            .map_or(0.0, |kernel| 0.5 * state.qat[0].dot(&kernel.dot(&state.qat[0])));
        let mut energy_terms = BTreeMap::from([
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
            + prepared.atomic_increment_energy
            + interaction_energy
            + interaction_classical;
        if interaction_kernel.is_some() {
            energy_terms.insert("quadratic_charge_interaction", interaction_energy);
            energy_terms.insert("classical_interaction", interaction_classical);
        }
        if !total_energy.is_finite() || !energy_terms.values().all(|x| x.is_finite()) {
            return Err(Error::Numerical(
                "nonfinite complete CPU density energy".into(),
            ));
        }
        let fock = if request == CpuDensityRequest::EnergyAndFock {
            let mut physical_options = options.clone();
            physical_options.include_stabilizers = false;
            let ledger = self.fixed_density_full_ledger(&state, &physical_options)?;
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
    fn scalar_workspace_reuses_geometry() {
        let mut geometry=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
            vec![Point3::new(0.1,0.2,0.3),Point3::new(1.5,0.1,0.9),Point3::new(-0.4,1.6,-0.1)]).unwrap();
        let mut calc=Gxtb::default().prepare(geometry.clone()).unwrap();
        let options=ScfOptions::default();
        assert!(calc.energy(&options).unwrap().convergence.converged);
        let density=calc.state().unwrap().unwrap().density.clone();
        assert!(calc.density_components.get().is_none());
        let first_energy={let mut evaluate=calc.cpu_density_energy_evaluator().unwrap();evaluate(&density).unwrap().total_energy};
        let first=calc.density_components.get().unwrap().as_ref();
        let reference=calc.evaluate_cpu_density(&density,&options,CpuDensityRequest::Energy).unwrap();
        assert!(std::ptr::eq(first,calc.density_components.get().unwrap().as_ref()));
        assert!((first_energy-reference.total_energy).abs()<2e-12);
        {let mut evaluate=calc.cpu_density_energy_evaluator().unwrap();
            assert_eq!(first_energy,evaluate(&density).unwrap().total_energy);}
        assert!(std::ptr::eq(first,calc.density_components.get().unwrap().as_ref()));
        geometry.positions[1].y+=0.03;
        calc.replace_structure(geometry,crate::StateReuse::Preserve).unwrap();
        assert!(calc.density_components.get().is_none());
        let changed={let mut evaluate=calc.cpu_density_energy_evaluator().unwrap();evaluate(&density).unwrap().total_energy};
        let expected=calc.evaluate_cpu_density(&density,&options,CpuDensityRequest::Energy).unwrap();
        assert!((changed-expected.total_energy).abs()<2e-12);
        assert!((changed-first_energy).abs()>1e-6);
    }

    #[test]
    fn scalar_workspace_matches_ledger() {
        let molecule=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
            vec![Point3::new(0.1,0.2,0.3),Point3::new(1.5,0.1,0.9),Point3::new(-0.4,1.6,-0.1)]).unwrap();
        let path=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb/battery_derivatives/liBcc.poscar");
        let periodic=read_poscar(File::open(path).unwrap(),CoordinateUnit::Angstrom).unwrap();
        for geometry in [molecule,periodic] {
            for unrestricted in [false,true] {
                let method=if unrestricted {Gxtb::default().with_spin_polarization()}else{Gxtb::default()};
                let method=method.with_dispersion_cutoff(crate::disp::d4::RealspaceCutoff {
                    cn:30.0,disp2:50.0,disp3:25.0},[5.0,5.0]).unwrap();
                // Fixed contract-test radii, shared by both geometry samples.
                // Bulk accuracy requires a separate radius/supercell convergence study.
                let method = if geometry.periodic == mctc::io::PeriodicBoundary::Bulk {
                    method.with_gamma_exchange_truncation(2.0, 3.0).unwrap()
                } else { method };
                let mut calc=method.prepare(geometry.clone()).unwrap();
                let controls=ScfOptions{max_iterations:5,..Default::default()};
                calc.energy(&controls).unwrap();
                for moved in [false,true] {
                    if moved {
                        let mut next=geometry.clone();
                        next.positions[1].y+=0.01;
                        calc.replace_structure(next,crate::StateReuse::Preserve).unwrap();
                        calc.energy(&controls).unwrap();
                    }
                    let original=calc.state().unwrap().unwrap().density.clone();
                    let mut evaluate=calc.cpu_density_energy_evaluator().unwrap();
                    let mut first=None;
                    for step in [0.0,1e-3,0.0] {
                        let mut density=original.clone();
                        for (s,p) in density.iter_mut().enumerate() {
                            let x=step*if s==0 {1.0}else{-1.0};p[[0,1]]+=x;p[[1,0]]+=x;
                        }
                        let got=evaluate(&density).unwrap();
                        let expected=calc.evaluate_cpu_density(&density,&controls,CpuDensityRequest::Energy).unwrap();
                        for (key,value) in &expected.energy_terms {
                            assert!((got.energy_terms[key]-value).abs()<2e-12,"{key}: {} vs {value}",got.energy_terms[key]);
                        }
                        assert!((got.total_energy-expected.total_energy).abs()<2e-12);
                        assert_eq!(got.state.qat,expected.state.qat);
                        if step==0.0 {if let Some(old)=first {assert_eq!(got.total_energy,old);}else{first=Some(got.total_energy);}}
                    }
                    assert!(evaluate(&[]).is_err());
                    let mut bad=original.clone();bad[0][[0,1]]+=0.1;assert!(evaluate(&bad).is_err());
                    bad[0][[0,0]]=f64::NAN;assert!(evaluate(&bad).is_err());
                    assert_eq!(evaluate(&original).unwrap().total_energy,first.unwrap());
                    assert_eq!(calc.state().unwrap().unwrap().density,original);
                }
            }
        }
    }

    #[test]
    fn response_workspace_matches_fock() {
        let water=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
            vec![Point3::new(0.1,0.2,0.3),Point3::new(1.5,0.1,0.9),Point3::new(-0.4,1.6,-0.1)]).unwrap();
        let path=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb/battery_derivatives/liBcc.poscar");
        let lithium=read_poscar(File::open(path).unwrap(),CoordinateUnit::Angstrom).unwrap();
        for structure in [water,lithium] {for unrestricted in [false,true] {
            let method=if unrestricted {Gxtb::default().with_spin_polarization()}else{Gxtb::default()};
            let method = if structure.periodic == mctc::io::PeriodicBoundary::Bulk {
                method.with_gamma_exchange_truncation(2.0, 3.0).unwrap()
            } else { method };
            let mut calc=method.prepare(structure.clone()).unwrap();
            let controls=ScfOptions{energy_threshold:1e-10,density_threshold:1e-10,..Default::default()};
            assert!(calc.energy(&controls).unwrap().convergence.converged);
            let original=calc.state().unwrap().unwrap().density.clone();
            let mut response=calc.cpu_density_fock_evaluator(&controls).unwrap();
            let mut first=None;
            for step in [0.0,1e-4,0.0] {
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
