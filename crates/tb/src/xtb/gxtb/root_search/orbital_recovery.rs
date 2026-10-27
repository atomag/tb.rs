//! Explicit variational recovery of a nonstationary Slater determinant.
//! The ordinary SCF map supplies no globalized step for a soft/negative mode.
//! Steihaug trust-region CG supplies a candidate on C^T S C=I; only the usual
//! independent CPU root certificate can commit it. See newton_ah in PySCF and
//! Helmich-Paris, arXiv:2012.08306. No physical coefficient is changed.
use super::*;

/// Work limits for an explicitly requested full-functional orbital recovery.
#[derive(Clone, Copy, Debug)]
pub struct CpuOrbitalRecoveryOptions {
    /// Maximum outer model/trial steps. Default 24; allowed range 1..=128.
    pub max_steps: usize,
    /// Total Hessian products, including predicted-decrease checks.
    pub max_hessian_products: usize,
    /// Maximum inner CG products for each step.
    pub max_products_per_step: usize,
    /// Initial orbital rotation norm, in radians. The maximum radius is one.
    pub trust_radius: f64,
    /// Orbital gradient norm required before launching ordinary SCF.
    /// This does not replace any SCF, restart or physical-root threshold.
    pub gradient_tolerance: f64,
    /// Central-difference step for the complete physical Fock response.
    pub response_step: f64,
}
impl Default for CpuOrbitalRecoveryOptions {
    fn default() -> Self {
        Self { max_steps:24, max_hessian_products:512, max_products_per_step:96,
            trust_radius:0.25, gradient_tolerance:1e-10, response_step:1e-4 }
    }
}
impl CpuOrbitalRecoveryOptions {
    pub(super) fn validate(self) -> Result<()> {
        if !(1..=128).contains(&self.max_steps)
            || !(1..=4096).contains(&self.max_hessian_products)
            || !(1..=256).contains(&self.max_products_per_step)
            || !self.trust_radius.is_finite() || self.trust_radius<=0.0 || self.trust_radius>1.0
            || !self.gradient_tolerance.is_finite() || self.gradient_tolerance<=0.0
            || self.gradient_tolerance>CPU_ROOT_PHYSICAL_TOLERANCE
            || !self.response_step.is_finite() || !(1e-6..=1e-2).contains(&self.response_step) {
            return Err(Error::InvalidInput("invalid bounded orbital-recovery options".into()));
        }
        Ok(())
    }
}

/// Optimizer evidence and the separately qualified candidate-selection result.
/// A small gradient is a stationarity condition, never a stability certificate.
#[derive(Default)]
pub struct CpuOrbitalRecoveryTrial {
    /// Original and accepted complete energies in Hartree. Differences at the
    /// scalar roundoff limit also require an independently decreasing gradient.
    pub energies: Vec<f64>,
    /// Physical orbital gradient norms corresponding to `energies`.
    pub gradient_norms: Vec<f64>,
    /// Outer trust-region model attempts, including rejected steps.
    pub attempted_steps: usize,
    /// Completed Hessian products, including predicted-decrease evaluations.
    pub hessian_products: usize,
    /// Attempted full physical Fock evaluations, including scalar trial calls.
    pub fock_evaluations: usize,
    /// Trust-region CG steps that encountered negative curvature.
    pub negative_curvature_steps: usize,
    /// True when the optimizer met its own gradient target.
    pub gradient_target_reached: bool,
    /// Candidate selection by the unchanged SCF/restart/energy owner.
    pub selection: Option<CpuRootTrialReport>,
    /// Explicit bounded-work or rejected-step termination reason.
    pub reason: Option<String>,
    /// Last valid determinant when the requested work ends before convergence.
    /// It is unqualified and is never installed as the retained root. Pass it
    /// explicitly to `try_orbital_newton_seed_candidate` to continue the work.
    pub checkpoint: Option<ElectronicState>,
    /// Last trust radius, in radians, for an explicitly continued checkpoint.
    pub trust_radius: f64,
}

impl std::fmt::Debug for CpuOrbitalRecoveryTrial {
    fn fmt(&self, f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        f.debug_struct("CpuOrbitalRecoveryTrial")
            .field("energies",&self.energies).field("gradient_norms",&self.gradient_norms)
            .field("attempted_steps",&self.attempted_steps).field("hessian_products",&self.hessian_products)
            .field("fock_evaluations",&self.fock_evaluations)
            .field("negative_curvature_steps",&self.negative_curvature_steps)
            .field("gradient_target_reached",&self.gradient_target_reached)
            .field("selection",&self.selection).field("reason",&self.reason)
            .field("has_unqualified_checkpoint",&self.checkpoint.is_some())
            .field("trust_radius",&self.trust_radius).finish()
    }
}

impl GxtbCpuRootSearch {
    /// Continue an explicitly supplied pure determinant under this frozen model.
    ///
    /// A checkpoint is a starting state only. Particle numbers and the allowed
    /// singlet spin expansion are checked before physical evaluation. The final
    /// independent SCF/restart and lower-energy checks are identical to ordinary
    /// candidate selection. Budget exhaustion returns another unqualified
    /// checkpoint and leaves the retained state unchanged.
    pub fn try_orbital_newton_seed_candidate(&mut self, seed:ElectronicState,
        options:CpuOrbitalRecoveryOptions, additional_cycles:usize) -> Result<CpuOrbitalRecoveryTrial> {
        options.validate()?;
        if additional_cycles<=CPU_ROOT_RESTART_CYCLES {
            return Err(Error::InvalidInput("orbital recovery needs SCF plus eight reserved restart cycles".into()));
        }
        self.prepare_explicit_candidate()?;
        if self.result.as_ref().is_some_and(|r|r.convergence.converged)
            && self.certificate.is_none() && self.qualification_error.is_none() {
            return Err(Error::InvalidInput("qualify the incumbent before orbital recovery".into()));
        }
        let reference=self.current.state()?.ok_or_else(||fail("missing recovery incumbent"))?;
        let expand=reference.nspin==1 && seed.nspin==2 && reference.nel.len()==2
            && (reference.nel[0]-reference.nel[1]).abs()<1e-8;
        if seed.nel!=reference.nel || seed.kt!=0.0 || (seed.nspin!=reference.nspin && !expand) {
            return Err(Error::InvalidInput("Newton seed changes the fixed population or spin sector".into()));
        }
        let mut report=CpuOrbitalRecoveryTrial::default();
        let outcome=orbital_seed_from_state(&self.current,&self.options,seed,options,&mut report);
        self.work.physical_fock_checks+=report.fock_evaluations;
        let seed=match outcome {
            Ok(seed)=>seed,
            Err(error)=>{self.work.errored_operations+=1;return Err(error);}
        };
        if let Some(seed)=seed {
            let request=if expand {CpuRootSeed::SpinExpandedRestart(seed)}else{CpuRootSeed::Restart(seed)};
            report.selection=Some(self.try_candidate(request,None,additional_cycles)?);
        }
        Ok(report)
    }

    /// Try a full-Hessian orbital recovery from the retained physical density.
    ///
    /// This method is explicit and never enabled by ordinary SCF. The density
    /// may be nonconverged, but must be a valid integer-occupation zero-T Slater
    /// state for this same geometry, spin and particle sector. Recovery uses a
    /// private clone; rejected steps or certification failures preserve the
    /// incumbent. A material phase and voltage still need separate acceptance.
    pub fn try_orbital_newton_candidate(&mut self, options:CpuOrbitalRecoveryOptions,
        additional_cycles:usize) -> Result<CpuOrbitalRecoveryTrial> {
        options.validate()?;
        if additional_cycles<=CPU_ROOT_RESTART_CYCLES {
            return Err(Error::InvalidInput("orbital recovery needs SCF plus eight reserved restart cycles".into()));
        }
        self.prepare_explicit_candidate()?;
        if self.result.as_ref().is_some_and(|r|r.convergence.converged)
            && self.certificate.is_none() && self.qualification_error.is_none() {
            return Err(Error::InvalidInput("qualify the incumbent before orbital recovery".into()));
        }
        let mut report=CpuOrbitalRecoveryTrial::default();
        let outcome=orbital_seed(&self.current,&self.options,options,&mut report);
        self.work.physical_fock_checks+=report.fock_evaluations;
        let seed=match outcome {
            Ok(seed)=>seed,
            Err(error)=>{self.work.errored_operations+=1;return Err(error);}
        };
        if let Some(seed)=seed {
            report.selection=Some(self.try_candidate(CpuRootSeed::Restart(seed),None,additional_cycles)?);
        }
        Ok(report)
    }
}

// The two branches are disjoint. A noise-sized negative delta-E must never
// bypass the physical-gradient guard through an Armijo comparison against an
// even smaller prediction. Scalar roundoff also cannot justify radius growth.
pub(super) fn accept_orbital_step(predicted:f64, change:f64, noise:f64, gradient:f64, next_gradient:f64)->bool {
    if !predicted.is_finite() || predicted>=0.0 || !change.is_finite()
        || !noise.is_finite() || noise<0.0 || !gradient.is_finite() || gradient<0.0
        || !next_gradient.is_finite() || next_gradient<0.0 {
        return false;
    }
    if change.abs()<=noise {
        next_gradient<0.8*gradient
    } else {
        change<0.1*predicted
    }
}

fn orbital_gradient(frame:&Frame)->Vec<f64> {
    frame.directions.iter().map(|d|2.0*d.df*frame.fm[d.spin][[d.j,d.i]]).collect()
}

fn orbital_seed(calc:&GxtbCalculation, controls:&ScfOptions,
    options:CpuOrbitalRecoveryOptions, report:&mut CpuOrbitalRecoveryTrial)
    ->Result<Option<ElectronicState>> {
    let state=calc.state()?.ok_or_else(||Error::InvalidInput("orbital recovery needs a retained state".into()))?.clone();
    orbital_seed_from_state(calc, controls, state, options, report)
}

// Follow the supplied pure determinant. Re-reading calc.state() here would
// replace a negative-mode UHF escape by the stationary RHF incumbent.
// Fixed-geometry physical evaluations remain private and leave calc unchanged.
pub(super) fn orbital_seed_from_state(calc:&GxtbCalculation, controls:&ScfOptions,
    mut state:ElectronicState, options:CpuOrbitalRecoveryOptions,
    report:&mut CpuOrbitalRecoveryTrial) -> Result<Option<ElectronicState>> {
    options.validate()?;
    if state.kt!=0.0 || !matches!(state.nspin,1|2) || state.nel.len()!=2
        || state.nel.iter().any(|x|!x.is_finite() || *x<0.0) {
        return Err(Error::InvalidInput("orbital recovery requires a finite zero-T population sector".into()));
    }
    let occupations=(0..state.nspin).map(|s|state.logical_occupation(s)
        .ok_or_else(||Error::InvalidInput("missing logical orbital occupation".into())))
        .collect::<Result<Vec<_>>>()?;
    let full=if state.nspin==1 {2.0}else{1.0};
    let overlap=calc.overlap()?;
    for (spin,occ) in occupations.iter().enumerate() {
        if occ.iter().any(|&f|f!=0.0 && f!=full) {
            return Err(Error::InvalidInput("orbital recovery requires pure integer Slater occupations".into()));
        }
        let expected=if state.nspin==1 {state.nel.iter().sum()}else{state.nel[spin]};
        if (occ.sum()-expected).abs()>CPU_ROOT_PHYSICAL_TOLERANCE
            || state.density.get(spin).is_none_or(|p|p.dim()!=overlap.dim()) {
            return Err(Error::InvalidInput("orbital recovery density/occupation sector mismatch".into()));
        }
        let count=(&state.density[spin]*&overlap.t()).sum();
        if !count.is_finite() || (count-expected).abs()>CPU_ROOT_PHYSICAL_TOLERANCE {
            return Err(Error::InvalidInput("orbital recovery density violates particle number".into()));
        }
    }
    state.clear_energy_weighted_density();
    let mut radius=options.trust_radius;
    report.trust_radius=radius;
    // One immutable geometry owns all physical Fock probes, including center
    // and trial points. Reuse its runtime across outer steps; every call still
    // rebuilds all density-dependent sources. The independent scalar ledger
    // remains the energy acceptance owner.
    let mut evaluate=calc.cpu_density_fock_evaluator(controls)?;
    let mut scalar=calc.cpu_density_energy_evaluator()?;
    for _ in 0..options.max_steps {
        report.fock_evaluations+=1;
        let center=scalar(&state.density)?;
        let energy=center.total_energy;
        if !energy.is_finite() {return Err(fail("nonfinite orbital recovery energy"));}
        let focks=evaluate(&state.density)?;
        let frame=Frame::from_slater(state.coeff.clone(),occupations.clone(),state.density.clone(),overlap,&focks)?;
        let gradient=orbital_gradient(&frame);let gn=norm(&gradient);
        if !gn.is_finite() {return Err(fail("nonfinite orbital recovery gradient"));}
        if report.energies.is_empty() {report.energies.push(energy);report.gradient_norms.push(gn);}
        #[cfg(test)]
        if std::env::var_os("GXTB_ORBITAL_RECOVERY_TRACE").is_some() {
            println!("ORBITAL_NEWTON_CENTER {}",serde_json::json!({"step":report.attempted_steps,
                "energy_Ha":energy,"gradient_norm":gn,"hessian_products":report.hessian_products,
                "trust_radius":radius,"nspin":state.nspin}));
        }
        if gn<options.gradient_tolerance {
            report.gradient_target_reached=true;return Ok(Some(state));
        }
        let remaining=options.max_hessian_products-report.hessian_products;
        if remaining<2 {
            report.reason=Some("Hessian product budget exhausted".into());
            report.checkpoint=Some(state);return Ok(None);
        }
        report.attempted_steps+=1;
        let diagonal=frame.directions.iter().map(|d|2.0*d.df*
            (frame.fm[d.spin][[d.j,d.j]]-frame.fm[d.spin][[d.i,d.i]])).collect::<Vec<_>>();
        let mut response=|density:&[Array2<f64>]|{report.fock_evaluations+=1;evaluate(density)};
        let mut products=0;
        let step=orbital_polish::truncated_newton(&gradient,&diagonal,radius,
            (gn*0.03).max(2e-12),options.max_products_per_step.min(remaining-1),
            &mut |x|{products+=1;frame.action(x,options.response_step,&mut response)});
        report.hessian_products+=products;
        let step=step?;
        debug_assert_eq!(products,step.products);
        if step.negative_curvature {report.negative_curvature_steps+=1;}
        let length=norm(&step.rotation);
        if !length.is_finite() || length<1e-14 {
            report.reason=Some("no resolved orbital correction".into());
            report.checkpoint=Some(state);return Ok(None);
        }
        let unit=step.rotation.iter().map(|v|v/length).collect::<Vec<_>>();
        report.hessian_products+=1;
        let hs=frame.action(&unit,options.response_step,&mut response)?;
        drop(response);
        let slope=dot(&gradient,&step.rotation);
        let quadratic=length*length*dot(&unit,&hs);
        let mut accepted=false;
        for backtrack in 0..9 {
            let alpha=0.5_f64.powi(backtrack);
            let (coeff,density)=frame.rotated(&unit,length*alpha)?;
            report.fock_evaluations+=1;
            let trial=scalar(&density)?;
            let fock=evaluate(&density)?;
            let fm=coeff.iter().zip(&fock).map(|(c,f)|c.t().dot(f).dot(c)).collect::<Vec<_>>();
            let ng=frame.directions.iter().map(|d|2.0*d.df*fm[d.spin][[d.j,d.i]]).collect::<Vec<_>>();
            let next_gn=norm(&ng);let de=trial.total_energy-energy;
            let predicted=alpha*slope+0.5*alpha*alpha*quadratic;
            let noise=16.0*f64::EPSILON*(energy.abs()+trial.total_energy.abs());
            if !de.is_finite() || !next_gn.is_finite() {return Err(fail("nonfinite orbital recovery trial"));}
            // Near scalar roundoff, require a substantial physical gradient
            // reduction as well. Final SCF/root thresholds remain unchanged.
            if accept_orbital_step(predicted,de,noise,gn,next_gn) {
                if backtrack==0 && step.boundary && de < -noise && de/predicted>0.75 {
                    radius=(2.0*radius).min(1.0);
                }
                if backtrack>0 {radius=(0.5*radius).max(1e-4);}
                report.trust_radius=radius;
                state.coeff=coeff;state.density=density;
                state.qat=trial.state.qat;state.qsh=trial.state.qsh;
                state.dpat=trial.state.dpat;state.qpat=trial.state.qpat;
                state.emo=fm.iter().map(|f|f.diag().to_owned()).collect();
                report.energies.push(trial.total_energy);report.gradient_norms.push(next_gn);
                accepted=true;
                if next_gn<options.gradient_tolerance {report.gradient_target_reached=true;return Ok(Some(state));}
                break;
            }
        }
        if !accepted {radius*=0.25;report.trust_radius=radius;if radius<1e-6 {
            report.reason=Some("trust-region trial steps rejected".into());
            report.checkpoint=Some(state);return Ok(None);
        }}
    }
    report.reason=Some("orbital step budget exhausted".into());
    report.checkpoint=Some(state);
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn molecule() -> Structure {
        Structure::new(vec![Element::Lithium,Element::Hydrogen],
            vec![Point3::origin(),Point3::new(3.0,0.2,0.0)]).unwrap()
    }
    fn controls() -> ScfOptions {
        ScfOptions {energy_threshold:1e-11,density_threshold:1e-12,max_iterations:250,..Default::default()}
    }
    fn displaced(unrestricted:bool) -> (GxtbCalculation,Gxtb,ScfOptions) {
        let method=if unrestricted {Gxtb::default().with_spin_polarization()}else{Gxtb::default()};
        let options=controls();let mut calc=method.clone().prepare(molecule()).unwrap();
        assert!(calc.energy(&options).unwrap().convergence.converged);
        let mut state=calc.state().unwrap().unwrap().clone();
        let eval=calc.evaluate_cpu_density(&state.density,&options,CpuDensityRequest::EnergyAndFock).unwrap();
        let occ=(0..state.nspin).map(|s|state.logical_occupation(s).unwrap()).collect();
        let frame=Frame::new(state.coeff.clone(),occ,state.density.clone(),calc.overlap().unwrap(),&eval.fock.unwrap()).unwrap();
        let mut direction=vec![0.0;frame.directions.len()];direction[0]=1.0;
        let (c,p)=frame.rotated(&direction,0.12).unwrap();
        state.coeff=c;state.density=p;calc.replace_state(state).unwrap();
        (calc,method,options)
    }

    #[test]
    fn full_functional_recovery_converges_valid_nonstationary_slater_states() {
        for spin in [false,true] {
            let (mut calc,method,options)=displaced(spin);
            let original=calc.state().unwrap().unwrap().clone();
            let mut report=CpuOrbitalRecoveryTrial::default();
            let seed=orbital_seed(&calc,&options,CpuOrbitalRecoveryOptions::default(),&mut report).unwrap().unwrap();
            assert!(report.gradient_target_reached && report.gradient_norms[0]>1e-3);
            assert!(report.gradient_norms.last().unwrap()<&1e-10);
            assert!(report.energies.last().unwrap()< &(report.energies[0]-1e-6));
            assert!(report.hessian_products<=512 && report.fock_evaluations>=2*report.hessian_products);
            assert_eq!(calc.state().unwrap().unwrap().density,original.density);
            assert_eq!(seed.nel,original.nel);assert_eq!(seed.focc,original.focc);
            calc.replace_state(seed).unwrap();
            let result=calc.energy(&options).unwrap();
            let certificate=super::super::super::qualify::certify(&calc,&result,&method,&options,8,&mut CpuRootWork::default()).unwrap();
            assert!(certificate.restart_density_error<CPU_ROOT_PHYSICAL_TOLERANCE);
        }
    }

    #[test]
    fn supplied_spin_escape_is_polished_without_replacing_restricted_incumbent() {
        let (mut candidate,method,options)=displaced(true);
        let initial=candidate.state().unwrap().unwrap().clone();
        let mut incumbent=Gxtb::default().prepare(molecule()).unwrap();
        incumbent.energy(&options).unwrap();
        let old=incumbent.state().unwrap().unwrap().clone();
        assert_eq!(old.nspin,1);assert_eq!(initial.nspin,2);
        let mut old_report=CpuOrbitalRecoveryTrial::default();
        let old_seed=orbital_seed(&incumbent,&options,Default::default(),&mut old_report).unwrap().unwrap();
        assert_eq!(old_seed.nspin,1);
        assert!(old_report.gradient_target_reached && old_report.attempted_steps==0);
        let start=incumbent.evaluate_cpu_density(&initial.density,&options,CpuDensityRequest::Energy).unwrap().total_energy;
        let mut report=CpuOrbitalRecoveryTrial::default();
        let seed=orbital_seed_from_state(&incumbent,&options,initial.clone(),Default::default(),&mut report).unwrap().unwrap();
        assert_eq!(seed.nspin,2);assert_eq!(seed.nel,initial.nel);assert_eq!(seed.focc,initial.focc);
        assert!((report.energies[0]-start).abs()<1e-12);
        assert!(report.gradient_norms[0]>1e-3 && report.gradient_target_reached);
        assert!(report.energies.last().unwrap()< &(start-1e-6));
        assert_eq!(incumbent.state().unwrap().unwrap().density,old.density);
        assert_eq!(incumbent.state().unwrap().unwrap().coeff,old.coeff);
        candidate.replace_state(seed).unwrap();
        let energy=candidate.energy(&options).unwrap();
        super::super::super::qualify::certify(&candidate,&energy,&method,&options,8,&mut CpuRootWork::default()).unwrap();
    }

    #[test]
    fn supplied_seed_work_exhaustion_preserves_incumbent() {
        let (candidate,_,options)=displaced(true);
        let seed=candidate.state().unwrap().unwrap().clone();
        let mut incumbent=Gxtb::default().prepare(molecule()).unwrap();
        incumbent.energy(&options).unwrap();
        let before=incumbent.state().unwrap().unwrap().clone();
        let mut report=CpuOrbitalRecoveryTrial::default();
        let result=orbital_seed_from_state(&incumbent,&options,seed,
            CpuOrbitalRecoveryOptions{max_hessian_products:1,..Default::default()},&mut report).unwrap();
        assert!(result.is_none() && !report.gradient_target_reached && report.selection.is_none());
        assert_eq!(report.reason.as_deref(),Some("Hessian product budget exhausted"));
        let checkpoint=report.checkpoint.take().expect("unqualified checkpoint retained");
        assert_eq!(checkpoint.nspin,2);
        let mut resumed=CpuOrbitalRecoveryTrial::default();
        let result=orbital_seed_from_state(&incumbent,&options,checkpoint,Default::default(),&mut resumed).unwrap();
        assert!(result.is_some() && resumed.gradient_target_reached && resumed.checkpoint.is_none());
        assert_eq!(incumbent.state().unwrap().unwrap().nspin,1);
        assert_eq!(incumbent.state().unwrap().unwrap().density,before.density);
    }

    #[test]
    fn exhausted_recovery_budget_keeps_original_density() {
        let (calc,_,options)=displaced(false);
        let before=calc.state().unwrap().unwrap().clone();
        let mut report=CpuOrbitalRecoveryTrial::default();
        let seed=orbital_seed(&calc,&options,CpuOrbitalRecoveryOptions {
            max_hessian_products:1,..Default::default()},&mut report).unwrap();
        assert!(seed.is_none() && report.selection.is_none() && !report.gradient_target_reached);
        assert_eq!(report.hessian_products,0);assert!(report.reason.is_some());
        assert_eq!(calc.state().unwrap().unwrap().density,before.density);
        assert_eq!(calc.state().unwrap().unwrap().coeff,before.coeff);
    }

    #[test]
    fn resumed_spin_checkpoint_uses_unchanged_public_root_qualification() {
        let (candidate,_,options)=displaced(true);
        let seed=candidate.state().unwrap().unwrap().clone();
        let mut search=GxtbCpuRootSearch::new_coherent(Gxtb::default(),molecule(),options).unwrap();
        search.qualify_current().unwrap();
        let energy=search.result().unwrap().total;
        let original=search.current.state().unwrap().unwrap().density.clone();
        let cert=search.certificate().unwrap().clone();
        let mut partial=search.try_orbital_newton_seed_candidate(seed,
            CpuOrbitalRecoveryOptions{max_hessian_products:1,..Default::default()},250).unwrap();
        assert!(partial.selection.is_none() && !partial.gradient_target_reached);
        let checkpoint=partial.checkpoint.take().unwrap();
        let resumed=search.try_orbital_newton_seed_candidate(checkpoint,Default::default(),250).unwrap();
        assert!(resumed.gradient_target_reached && resumed.checkpoint.is_none());
        assert_eq!(resumed.selection.unwrap().decision,CpuRootDecision::NotLower);
        assert_eq!(search.result().unwrap().total.to_bits(),energy.to_bits());
        assert_eq!(search.current.state().unwrap().unwrap().density,original);
        assert_eq!(search.certificate().unwrap(),&cert);
    }

    #[test]
    fn roundoff_energy_drop_cannot_override_a_worse_gradient() {
        // The actual 504-AO trajectory lowered E by 1.7e-11 Ha while the
        // physical gradient rose from 6.87e-7 to 1.41e-6. Its scalar noise
        // bound is about 3.02e-11 Ha. Such a step has no resolved energy gain.
        let noise=16.0*f64::EPSILON*(2.0*4252.5002811568);
        assert!(!accept_orbital_step(-1e-13,-1.7e-11,noise,6.87e-7,1.41e-6));
        assert!(!accept_orbital_step(-1e-13,-1.7e-11,noise,6.87e-7,6.86e-7));
        assert!(accept_orbital_step(-1e-13,-1.7e-11,noise,6.87e-7,1e-8));
        assert!(accept_orbital_step(-1e-13,1e-12,noise,6.87e-7,1e-8));
        assert!(accept_orbital_step(-1e-4,-8e-5,noise,1e-2,2e-2));
        assert!(!accept_orbital_step(-1e-4,8e-5,noise,1e-2,1e-5));
        assert!(!accept_orbital_step(1e-4,-8e-5,noise,1e-2,1e-5));
        for invalid in [f64::NAN,f64::INFINITY,f64::NEG_INFINITY] {
            assert!(!accept_orbital_step(invalid,0.0,noise,1.0,0.0));
            assert!(!accept_orbital_step(-1.0,invalid,noise,1.0,0.0));
            assert!(!accept_orbital_step(-1.0,0.0,invalid,1.0,0.0));
            assert!(!accept_orbital_step(-1.0,0.0,noise,invalid,0.0));
            assert!(!accept_orbital_step(-1.0,0.0,noise,1.0,invalid));
        }
        assert!(!accept_orbital_step(-1.0,0.0,-1.0,1.0,0.0));
    }

    #[test]
    fn invalid_recovery_controls_do_not_run_primary() {
        let mut search=GxtbCpuRootSearch::new_coherent(Gxtb::default(),molecule(),controls()).unwrap();
        let before=search.work();
        for bad in [CpuOrbitalRecoveryOptions{max_steps:0,..Default::default()},
                    CpuOrbitalRecoveryOptions{trust_radius:f64::NAN,..Default::default()},
                    CpuOrbitalRecoveryOptions{response_step:0.0,..Default::default()}] {
            assert!(search.try_orbital_newton_candidate(bad,250).is_err());
            assert_eq!(search.work(),before);assert!(!search.primary_attempted);
        }
        assert!(search.try_orbital_newton_candidate(Default::default(),8).is_err());
        assert_eq!(search.work(),before);
    }

    #[test]
    fn recovery_of_qualified_minimum_retains_incumbent() {
        let mut search=GxtbCpuRootSearch::new_coherent(Gxtb::default(),molecule(),controls()).unwrap();
        search.qualify_current().unwrap();
        let energy=search.result().unwrap().total;
        let density=search.current.state().unwrap().unwrap().density.clone();
        let cert=search.certificate().unwrap().clone();
        let report=search.try_orbital_newton_candidate(Default::default(),250).unwrap();
        assert!(report.gradient_target_reached);
        assert_eq!(report.selection.unwrap().decision,CpuRootDecision::NotLower);
        assert_eq!(search.result().unwrap().total.to_bits(),energy.to_bits());
        assert_eq!(search.current.state().unwrap().unwrap().density,density);
        assert_eq!(search.certificate().unwrap(),&cert);
    }
}

