//! Explicit translation covariance and symmetry-resolved root experiments.
//! Discrete translations are AO permutations. Each tested density remains a
//! pure Slater state; an averaged density is never accepted as an SCF root.
use super::*;
use crate::basis::BasisSet;
use crate::scf::solver::{solve_generalized_eigenvalue_with_solver,ScfEigensolver};
use crate::xtb::gxtb::GxtbPeriodicSampling;
use mctc::io::{read_poscar,CoordinateUnit};
use serde_json::{json,Value};
use std::{fs::File,path::PathBuf};
#[path="translation_space.rs"]
mod translation_space;
#[cfg(feature = "gxtb-audit")]
#[path = "periodic_exchange_probe.rs"]
mod periodic_exchange_probe;
use translation_space::{CellGroup,TranslationSlater,lift,restrict};

fn root()->PathBuf {PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")}
fn setup(mesh:[usize;3])->(Structure,GxtbPeriodicSampling,Gxtb,ScfOptions) {
    let primitive=read_poscar(File::open(root().join("crates/tb/tests/fixtures/gxtb/battery_derivatives/lic6.poscar")).unwrap(),CoordinateUnit::Angstrom).unwrap();
    let common=GxtbPeriodicSampling::new(&primitive,[1,1,2],0,256).unwrap();
    let grid=GxtbPeriodicSampling::new(common.supercell(),mesh,0,512).unwrap();
    let method=Gxtb::default().with_dispersion_cutoff(crate::disp::d4::RealspaceCutoff{cn:30.,disp2:50.,disp3:25.},[5.,5.]).unwrap();
    let mut options=ScfOptions{energy_threshold:1e-11,density_threshold:1e-12,max_iterations:250,..Default::default()};
    options.execution.range_i_enabled=false;
    options.execution.translation_blocks=crate::scf::ScfTranslationBlockPolicy::Disabled;
    (primitive,grid,method,options)
}
fn translation_maps(reference:&Structure,actual:&Structure,basis:&BasisSet)->[Vec<usize>;3] {
    let n=basis.nao();let nat=actual.natoms;
    let a=actual.lattice.as_ref().unwrap().vectors;let inverse=a.try_inverse().unwrap();
    let r=reference.lattice.as_ref().unwrap().vectors;
    let mut aos=vec![Vec::new();nat];
    for mu in 0..n {aos[basis.sh2at[basis.ao2sh[mu]]].push(mu);}
    std::array::from_fn(|axis| {
        let mut map=vec![usize::MAX;n];let mut seen=vec![false;nat];
        for i in 0..nat {
            let matches=(0..nat).filter(|&j| {
                if actual.elements[i]!=actual.elements[j] {return false;}
                let mut f=inverse*(actual.positions[i]-actual.positions[j]+r.column(axis));
                f.apply(|x|*x-=x.round());(a*f).norm()<1e-7
            }).collect::<Vec<_>>();
            assert_eq!(matches.len(),1);let j=matches[0];
            assert!(!seen[j]);seen[j]=true;assert_eq!(aos[i].len(),aos[j].len());
            for (&mu,&nu) in aos[i].iter().zip(&aos[j]){map[mu]=nu;}
        }
        assert!(map.iter().all(|&v|v<n));map
    })
}
fn shifted(a:&Array2<f64>,map:&[usize])->Array2<f64> {
    Array2::from_shape_fn(a.dim(),|(i,j)|a[[map[i],map[j]]])
}
fn max_abs(a:&Array2<f64>)->f64 {a.iter().fold(0.0_f64,|x,y|x.max(y.abs()))}
fn norm_matrix(a:&Array2<f64>)->f64 {a.iter().map(|x|x*x).sum::<f64>().sqrt()}
fn matrix(v:&Value,n:usize)->Array2<f64> {
    Array2::from_shape_vec((n,n),v.as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect()).unwrap()
}
fn save(name:&str,value:&Value) {
    let relative=PathBuf::from(std::env::var("GXTB_TRANSLATION_OUTPUT_DIR")
        .unwrap_or_else(|_|"benchmarks/gxtb-translation-three-step-20261012".into()));
    assert!((relative.starts_with("benchmarks") || relative.starts_with("target"))
        && !relative.components().any(|p|matches!(p,std::path::Component::ParentDir)));
    let dir=root().join(relative);
    std::fs::create_dir_all(&dir).unwrap();let p=dir.join(name);
    let bytes=serde_json::to_vec_pretty(value).unwrap();
    use std::io::Write;
    let mut out=std::fs::OpenOptions::new().create_new(true).write(true).open(p).unwrap();
    out.write_all(&bytes).unwrap();out.write_all(b"\n").unwrap();
}

#[test]
#[ignore="actual 108-C LiC6 broken-state full physical E/F covariance; no model admission"]
fn broken_state_energy_and_fock_are_translation_covariant() {
    let (primitive,grid,method,options)=setup([3,3,1]);
    let calc=method.prepare(grid.supercell().clone()).unwrap();
    let raw=std::fs::read(root().join("crates/tb/target/gxtb-inplane-repair-20261011/newton1/inplane_newton_final.json")).unwrap();
    let j:Value=serde_json::from_slice(&raw).unwrap();
    let n=calc.basis().nao();assert_eq!(j["n"],n);
    let s=calc.overlap().unwrap();assert!(max_abs(&(matrix(&j["overlap"],n)-s))<1e-12);
    let p=matrix(&j["density"][0],n);let maps=translation_maps(&primitive,calc.structure(),calc.basis());
    let center=calc.evaluate_cpu_density(&[p.clone()],&options,CpuDensityRequest::EnergyAndFock).unwrap();
    assert!((center.total_energy-j["energy"].as_f64().unwrap()).abs()<1e-10);
    assert!(((&p*&s.t()).sum()-450.0).abs()<1e-9);
    assert!(norm_matrix(&(p.dot(s).dot(&p)-&p*2.0))<1e-9);
    let mut rows=Vec::new();
    for (axis,map) in maps.iter().enumerate() {
        let translated=shifted(&p,map);
        let out=calc.evaluate_cpu_density(&[translated.clone()],&options,CpuDensityRequest::EnergyAndFock).unwrap();
        let expected=shifted(&center.fock.as_ref().unwrap()[0],map);
        let fe=max_abs(&(&out.fock.as_ref().unwrap()[0]-&expected));
        let de=out.total_energy-center.total_energy;
        let se=max_abs(&(shifted(s,map)-s));
        let density_change=max_abs(&(&translated-&p));
        let terms=center.energy_terms.iter().map(|(k,e)| {
            (*k,out.energy_terms[k]-e)
        }).collect::<std::collections::BTreeMap<_,_>>();
        let maximum_term=terms.values().fold(0.0_f64,|a,v|a.max(v.abs()));
        let row=json!({"axis":axis,"overlap_covariance":se,"density_change":density_change,
            "total_energy_covariance_Ha":de,"fock_covariance_max_Ha":fe,
            "component_energy_covariance_Ha":terms,"maximum_component_error_Ha":maximum_term});
        println!("TRANSLATION_COVARIANCE {row}");rows.push(row);
        assert!(se<1e-11 && de.abs()<1e-10 && fe<1e-10 && maximum_term<1e-10);
        if axis!=1 {assert!(density_change>0.01,"covariance control is vacuous");}
    }
    save("covariance.json",&json!({"schema":"gxtb-broken-translation-covariance-v1",
        "mesh":[3,3,1],"nao":n,"electrons":450,"energy_Ha":center.total_energy,
        "all_axes_passed":true,"rows":rows,"admitted_voltage_V":null}));
}

fn symmetry_newton(calc:&GxtbCalculation,options:&ScfOptions,slater:&mut TranslationSlater,
    maps:&[Vec<usize>;3])->Value {
    let mut radius=0.25_f64;let mut products=0;let mut history=Vec::new();let mut converged=false;
    for iteration in 0..40 {
        let p=slater.density();
        let evaluation=calc.evaluate_cpu_density(&[p.clone()],options,CpuDensityRequest::EnergyAndFock).unwrap();
        let energy=evaluation.total_energy;
        let frame=Frame::from_slater(vec![slater.c.clone()],vec![slater.occupations.clone()],vec![p.clone()],calc.overlap().unwrap(),evaluation.fock.as_ref().unwrap()).unwrap();
        let full_gradient=frame.directions.iter().map(|d|2.*d.df*frame.fm[d.spin][[d.j,d.i]]).collect::<Vec<_>>();
        let modes=slater.modes(&frame);let g=restrict(&full_gradient,&modes);let gn=norm(&g);
        let projection=lift(&g,&modes,full_gradient.len());
        let outside=norm(&full_gradient.iter().zip(projection).map(|(a,b)|a-b).collect::<Vec<_>>());
        let density_covariance=maps.iter().map(|map|max_abs(&(shifted(&p,map)-&p))).fold(0.,f64::max);
        assert!(density_covariance<1e-9 && outside<1e-8,"symmetry lost in pure orbital space");
        let row=json!({"iteration":iteration,"energy_Ha":energy,"projected_gradient":gn,
            "full_gradient":norm(&full_gradient),"forbidden_gradient":outside,"density_covariance":density_covariance,
            "allowed_directions":modes.len(),"full_directions":full_gradient.len(),"products":products});
        println!("SYMMETRY_NEWTON {row}");history.push(row);
        if gn<1e-10 {converged=true;break;}
        if products>=1023 {break;}
        let diag=frame.directions.iter().map(|d|2.*d.df*(frame.fm[d.spin][[d.j,d.j]]-frame.fm[d.spin][[d.i,d.i]])).collect::<Vec<_>>();
        let diagonal=modes.iter().map(|m|m.iter().map(|&(i,w)|w*w*diag[i]).sum()).collect::<Vec<_>>();
        let mut response=calc.cpu_density_fock_evaluator(options).unwrap();
        let step=orbital_polish::truncated_newton(&g,&diagonal,radius,(0.03*gn).max(2e-12),96.min(1023-products),&mut|x|{
            let full=lift(x,&modes,frame.directions.len());
            Ok(restrict(&frame.action(&full,1e-4,&mut response)?,&modes))
        }).unwrap();
        products+=step.products;
        let length=norm(&step.rotation);if length<1e-14 {break;}
        let direction=lift(&step.rotation,&modes,frame.directions.len());
        let unit=direction.iter().map(|x|x/length).collect::<Vec<_>>();
        let h=frame.action(&unit,1e-4,&mut response).unwrap();products+=1;
        let slope=dot(&g,&step.rotation);let quadratic=length*length*dot(&unit,&h);
        let mut accepted=false;
        for backtrack in 0..9 {
            let alpha=0.5_f64.powi(backtrack);let(c,p)=frame.rotated(&unit,length*alpha).unwrap();
            let trial=calc.evaluate_cpu_density(&p,options,CpuDensityRequest::EnergyAndFock).unwrap();
            let fm=c[0].t().dot(&trial.fock.as_ref().unwrap()[0]).dot(&c[0]);
            let ng=frame.directions.iter().map(|d|2.*d.df*fm[[d.j,d.i]]).collect::<Vec<_>>();
            let next=norm(&restrict(&ng,&modes));let de=trial.total_energy-energy;
            let predicted=alpha*slope+0.5*alpha*alpha*quadratic;
            let noise=16.*f64::EPSILON*(energy.abs()+trial.total_energy.abs());
            if super::orbital_recovery::accept_orbital_step(predicted,de,noise,gn,next) {
                if backtrack==0 && step.boundary && de < -noise && de/predicted>0.75 {radius=(2.*radius).min(1.);}
                if backtrack>0 {radius=(0.5*radius).max(1e-5);}
                slater.c=c.into_iter().next().unwrap();accepted=true;break;
            }
        }
        if !accepted {radius*=0.25;if radius<1e-7{break;}}
    }
    json!({"gradient_converged":converged,"hessian_products":products,"history":history})
}

fn charge_stability(calc:&GxtbCalculation,options:&ScfOptions,slater:&TranslationSlater)->Value {
    let p=slater.density();let evaluation=calc.evaluate_cpu_density(&[p.clone()],options,CpuDensityRequest::EnergyAndFock).unwrap();
    let frame=Frame::new(vec![slater.c.clone()],vec![slater.occupations.clone()],vec![p],calc.overlap().unwrap(),evaluation.fock.as_ref().unwrap()).unwrap();
    let modes=slater.modes(&frame);let mut response=calc.cpu_density_fock_evaluator(options).unwrap();
    let ritz=lowest(&frame,CpuRealStabilityOptions{max_products:48,response_step:1e-4,space:CpuRealStabilitySpace::ExistingSpin,..Default::default()},&mut response).unwrap();
    let hv=frame.action(&ritz.vector,5e-5,&mut response).unwrap();let curvature=dot(&ritz.vector,&hv);
    let invariant_weight=norm(&restrict(&ritz.vector,&modes)).powi(2);
    let mut scalar=Vec::new();
    for h in [0.02_f64,0.01] {
        let (_,pp)=frame.rotated(&ritz.vector,h).unwrap();let(_,pm)=frame.rotated(&ritz.vector,-h).unwrap();
        let ep=calc.evaluate_cpu_density(&pp,options,CpuDensityRequest::Energy).unwrap().total_energy;
        let em=calc.evaluate_cpu_density(&pm,options,CpuDensityRequest::Energy).unwrap().total_energy;
        scalar.push((ep+em-2.*evaluation.total_energy)/(h*h));
    }
    json!({"scope":"all real fixed-spin orbital rotations; magnetic and complex modes untested",
        "ritz_curvature_Ha":ritz.value,"refined_curvature_Ha":curvature,"ritz_residual_Ha":ritz.residual,
        "products":ritz.products+1,"scalar_curvatures_Ha":scalar,
        "symmetry_preserving_mode_weight":invariant_weight,"finite_q_weight":1.-invariant_weight,
        "negative_mode_confirmed":curvature< -1e-6 && scalar.iter().all(|&x|x< -1e-6),
        "global_stability_certified":false})
}

#[test]
#[ignore="symmetry-preserving full-functional LiC6 root and finite-q instability; explicit bounded work"]
fn symmetry_preserving_lic6_branch() {
    let mesh: [usize;3]=std::env::var("GXTB_SYMMETRY_MESH").unwrap_or_else(|_|"3,3,1".into()).split(',').map(|v|v.parse().unwrap()).collect::<Vec<_>>().try_into().unwrap();
    assert!(mesh.iter().all(|&v|v>=1&&v<=3));
    let tag=format!("{}x{}x{}",mesh[0],mesh[1],mesh[2]);
    let(primitive,grid,method,options)=setup(mesh);let mut calc=method.clone().prepare(grid.supercell().clone()).unwrap();
    let group=CellGroup::new(&primitive,calc.structure(),calc.basis());let maps=group.maps();
    assert_eq!(maps,translation_maps(&primitive,calc.structure(),calc.basis()));
    let n=calc.basis().nao();let occupied=25*group.cells.len()/2;assert_eq!(group.cells.len()%2,0);
    let seed_fock=if mesh==[3,3,1] {
        let raw=std::fs::read(root().join("crates/tb/target/gxtb-inplane-repair-20261011/newton1/inplane_newton_final.json")).unwrap();
        let j:Value=serde_json::from_slice(&raw).unwrap();assert_eq!(j["n"],n);
        assert!(max_abs(&(matrix(&j["overlap"],n)-calc.overlap().unwrap()))<1e-12);matrix(&j["fock"][0],n)
    } else {
        let mut one=options.clone();one.max_iterations=1;let _=calc.energy(&one).unwrap();
        let p=calc.state().unwrap().unwrap().density.clone();
        calc.evaluate_cpu_density(&p,&options,CpuDensityRequest::EnergyAndFock).unwrap().fock.unwrap().remove(0)
    };
    let mut slater=TranslationSlater::from_operator(&group,calc.overlap().unwrap(),&seed_fock,occupied);
    println!("SYMMETRY_SEED mesh={mesh:?} occupied={occupied} pairing_penalty_Ha={:.12e}",slater.one_body_occupation_penalty);
    let optimization=symmetry_newton(&calc,&options,&mut slater,&maps);
    let p=slater.density();let value=calc.evaluate_cpu_density(&[p.clone()],&options,CpuDensityRequest::EnergyAndFock).unwrap();
    let energy=value.total_energy;let gradient_converged=optimization["gradient_converged"]==true;
    let stability=if gradient_converged {charge_stability(&calc,&options,&slater)}else{json!(null)};
    println!("SYMMETRY_STABILITY {stability}");
    let(e,c)=solve_generalized_eigenvalue_with_solver(&value.fock.as_ref().unwrap()[0],calc.overlap().unwrap(),ScfEigensolver::Sygvd).unwrap();
    let mut cf=c.clone();for(j,mut col)in cf.columns_mut().into_iter().enumerate(){col*=if j<occupied{2.}else{0.};}
    let mapped=cf.dot(&c.t());let map_distance=norm_matrix(&(&mapped-&p));
    let mut state=value.state;state.nuhf=0.;state.set_fractional_electron_occupation((2*occupied)as f64);state.kt=0.;
    state.coeff=vec![slater.c.clone()];state.density=vec![p.clone()];
    state.focc=vec![&slater.occupations*0.5,&slater.occupations*0.5];
    state.emo=vec![slater.c.t().dot(&value.fock.as_ref().unwrap()[0]).dot(&slater.c).diag().to_owned()];
    calc.replace_state(state).unwrap();
    let ordinary=if gradient_converged && map_distance<1e-7 {Some(calc.energy(&options).unwrap())}else{None};
    let certificate=ordinary.as_ref().map(|r|super::super::qualify::certify(&calc,r,&method,&options,8,&mut CpuRootWork::default()));
    let certificate_ok=certificate.as_ref().is_some_and(|r|r.is_ok());
    let after=calc.state().unwrap().unwrap();let density_drift=norm_matrix(&(&after.density[0]-&p));
    let phase_errors=maps.iter().map(|m|max_abs(&(shifted(&after.density[0],m)-&after.density[0]))).collect::<Vec<_>>();
    let summary=json!({"schema":"gxtb-symmetry-root-v1","mesh":mesh,"primitive_kmesh":group.mesh,
        "nao":n,"electrons":2*occupied,"carbon_atoms":6*group.cells.len(),
        "energy_Ha":energy,"energy_Ha_per_C6":energy/group.cells.len()as f64,
        "optimization":optimization,"initial_pairing_penalty_Ha":slater.one_body_occupation_penalty,
        "physical_Aufbau_map_distance":map_distance,"finite_grid_gap_Ha":e[occupied]-e[occupied-1],
        "ordinary_SCF":ordinary.as_ref().map(|r|json!({"converged":r.convergence.converged,"cycles":r.convergence.iterations,"energy_Ha":r.total})),
        "independent_certificate_passed":certificate_ok,"certificate":format!("{certificate:?}"),
        "ordinary_density_drift":density_drift,"primitive_density_errors":phase_errors,
        "charge_stability":stability,"admitted_voltage_V":null});
    println!("SYMMETRY_RESULT {summary}");
    save(&format!("symmetry-{tag}.json"),&summary);
    let flatten=|a:&Array2<f64>|a.iter().copied().collect::<Vec<_>>();
    save(&format!("symmetry-state-{tag}.json"),&json!({"n":n,"energy_Ha":energy,"overlap":flatten(calc.overlap().unwrap()),
        "density":flatten(&p),"coeff":flatten(&slater.c),"occupation":slater.occupations.to_vec(),
        "fock":flatten(&value.fock.as_ref().unwrap()[0])}));
    assert!(gradient_converged,"bounded symmetry Newton did not converge; state remains unqualified");
}

#[test]
#[ignore="unrestricted real-orbital stability of the recovered broken LiC6 phase; explicit work"]
fn broken_lic6_unrestricted_stability() {
    let(primitive,grid,method,options)=setup([3,3,1]);
    let mut calc=method.clone().prepare(grid.supercell().clone()).unwrap();
    let j:Value=serde_json::from_slice(&std::fs::read(root().join("crates/tb/target/gxtb-inplane-repair-20261011/newton1/inplane_newton_final.json")).unwrap()).unwrap();
    let n=calc.basis().nao();assert_eq!(j["n"],n);
    assert!(max_abs(&(matrix(&j["overlap"],n)-calc.overlap().unwrap()))<1e-12);
    let p=matrix(&j["density"][0],n);let c=matrix(&j["coeff"][0],n);
    let evaluation=calc.evaluate_cpu_density(&[p.clone()],&options,CpuDensityRequest::EnergyAndFock).unwrap();
    let mut state=evaluation.state;state.nuhf=0.;state.set_fractional_electron_occupation(450.);state.kt=0.;
    state.emo=vec![c.t().dot(&evaluation.fock.unwrap()[0]).dot(&c).diag().to_owned()];
    state.coeff=vec![c];state.density=vec![p];calc.replace_state(state).unwrap();
    let energy=calc.energy(&options).unwrap();
    let cert=super::super::qualify::certify(&calc,&energy,&method,&options,8,&mut CpuRootWork::default()).unwrap();
    let mut search=GxtbCpuRootSearch::new_coherent(method,grid.supercell().clone(),options).unwrap();
    search.current=calc;search.primary_attempted=true;search.result=Some(energy);search.certificate=Some(cert);
    let phase=grid.check_reference_translations(&search,&primitive,1e-7).unwrap();
    let report=search.probe_real_stability(CpuRealStabilityOptions{space:CpuRealStabilitySpace::Unrestricted,
        max_products:64,response_step:1e-4,..Default::default()}).unwrap();
    let row=json!({"schema":"gxtb-broken-lic6-full-real-stability-v1","mesh":[3,3,1],
        "energy_Ha":report.center_energy,"primitive_preserved":phase.preserved,"primitive_errors":phase.density_errors,
        "dimension":report.dimension,"products":report.products,"curvature_Ha":report.lowest_curvature,
        "residual_Ha":report.residual,"response_step_error_Ha":report.response_step_error,
        "scalar_curvatures_Ha":report.scalar_curvatures,"ritz_converged":report.ritz_converged,
        "negative_mode_confirmed":report.negative_mode_confirmed,"spin_mode_overlap":report.spin_mode_overlap,
        "status":format!("{:?}",report.status),"scope":"all real unrestricted variations; complex/noncollinear and global minima untested",
        "admitted_voltage_V":null});
    println!("BROKEN_FULL_STABILITY {row}");save("broken-unrestricted-stability.json",&row);
}


#[test]
#[ignore="term-resolved scalar energy curvature on the independently found broken LiC6 opposite-spin negative mode; no voltage admission"]
fn broken_lic6_spin_odd_component_curvature() {
    let (_primitive,grid,method,options)=setup([3,3,1]);
    let calc=method.prepare(grid.supercell().clone()).unwrap();
    let file=root().join("crates/tb/target/gxtb-inplane-repair-20261011/newton1/inplane_newton_final.json");
    let j:Value=serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let n=calc.basis().nao();
    assert_eq!(j["n"],n);
    let s=calc.overlap().unwrap();
    assert!(max_abs(&(matrix(&j["overlap"],n)-s))<1e-12);
    let p=matrix(&j["density"][0],n);
    let c=matrix(&j["coeff"][0],n);
    let ps=vec![&p*0.5;2];
    let occ=Array1::from_shape_fn(n,|i|if i<225{1.0}else{0.0});
    let center=calc.evaluate_cpu_density(&ps,&options,CpuDensityRequest::EnergyAndFock).unwrap();
    assert!((center.total_energy-j["energy"].as_f64().unwrap()).abs()<1e-8);
    let frame=Frame::new(vec![c.clone(),c],vec![occ.clone(),occ],ps,s,&center.fock.unwrap()).unwrap();
    let mut response=calc.cpu_density_fock_evaluator(&options).unwrap();
    let ritz=lowest(&frame,CpuRealStabilityOptions{space:CpuRealStabilitySpace::Unrestricted,
        max_products:64,response_step:1e-4,..Default::default()},&mut response).unwrap();
    let half=ritz.vector.len()/2;
    let spin_overlap=dot(&ritz.vector[..half],&ritz.vector[half..])/
        (norm(&ritz.vector[..half])*norm(&ritz.vector[half..]));
    assert!(ritz.value< -1e-3 && spin_overlap< -0.99);
    let keys=["atomic_increment","eht","acp","h1_static","tb1","tb2","tb3","tb4",
              "aes","spin","combined_exchange","current_charge_repulsion","d4_pair","d4_atm"];
    let mut steps=Vec::new();
    for h in [0.02_f64,0.01]{
        let (_,plus)=frame.rotated(&ritz.vector,h).unwrap();
        let (_,minus)=frame.rotated(&ritz.vector,-h).unwrap();
        for trial in [&plus,&minus]{
            assert_eq!(trial.len(),2);
            assert!((((&trial[0]+&trial[1])*&s.t()).sum()-450.0).abs()<1e-9);
        }
        let ep=calc.evaluate_cpu_density(&plus,&options,CpuDensityRequest::Energy).unwrap();
        let em=calc.evaluate_cpu_density(&minus,&options,CpuDensityRequest::Energy).unwrap();
        let scalar=((ep.total_energy-center.total_energy)+(em.total_energy-center.total_energy))/(h*h);
        let mut parts=std::collections::BTreeMap::<String,f64>::new();
        let mut sum=0.0;
        for &key in &keys{
            let v=((ep.energy_terms[key]-center.energy_terms[key])+
                   (em.energy_terms[key]-center.energy_terms[key]))/(h*h);
            parts.insert(key.to_string(),v);
            sum+=v;
        }
        let other=sum-scalar;
        let row=json!({"h":h,"scalar_curvature_Ha":scalar,"energy_owner_curvatures_Ha":parts,
                        "sum_owner_curvatures_Ha":sum,"owner_closure_error_Ha":other,
                        "known_diagnostic_duplicate_exchange":["mfx","ofx"]});
        println!("SPIN_ODD_COMPONENT {row}");steps.push(row);
        assert!((scalar-ritz.value).abs()<5e-4);
        assert!(other.abs()<1e-4,"energy owner ledger not closed on spin curvature");
    }
    let summary=json!({"schema":"gxtb-lic6-spin-odd-curvature-owners-v1",
        "same_physical_Hamiltonian":true,"unrestricted_particle_number":[225,225],
        "energy_Ha":center.total_energy,"Ritz_curvature_Ha":ritz.value,
        "Ritz_residual_Ha":ritz.residual,"Ritz_products":ritz.products,
        "spin_channel_mode_overlap":spin_overlap,"finite_stencils":steps,
        "no_periodic_model_or_parameter_change":true,"admitted_voltage_V":null});
    println!("SPIN_ODD_RESULT {summary}");
    save("broken-spin-curvature-owners.json",&summary);
}


