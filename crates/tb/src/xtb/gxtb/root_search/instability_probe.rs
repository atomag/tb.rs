//! Opt-in independent numerical diagnosis of LiC12 saddle and in-plane LiC6 SCF.

#[test]
#[ignore = "explicit in-plane SCF failure diagnosis; no root or voltage admission"]
fn lic6_inplane_terminal_probe() {
    let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let input=read_poscar(File::open(root.join("crates/tb/tests/fixtures/gxtb/battery_derivatives/lic6.poscar")).unwrap(),CoordinateUnit::Angstrom).unwrap();
    let common=GxtbPeriodicSampling::new(&input,[1,1,2],0,256).unwrap();
    let grid=GxtbPeriodicSampling::new(common.supercell(),[3,3,1],0,256).unwrap();
    let canonical=std::env::var("GXTB_INPLANE_CANONICAL").as_deref()==Ok("1");
    let mut options=ScfOptions {energy_threshold:1e-11,density_threshold:1e-12,max_iterations:250,..Default::default()};
    options.execution.range_i_enabled=false;
    if canonical {options.execution.translation_blocks=crate::scf::ScfTranslationBlockPolicy::Disabled;}
    let method=Gxtb::default().with_dispersion_cutoff(
        crate::disp::d4::RealspaceCutoff{cn:30.0,disp2:50.0,disp3:25.0},[5.0,5.0]).unwrap();
    let mut calc=method.prepare(grid.supercell().clone()).unwrap();
    let result=calc.energy(&options).unwrap();
    let st=calc.state().unwrap().unwrap();
    let eval=calc.evaluate_cpu_density(&st.density,&options,CpuDensityRequest::EnergyAndFock).unwrap();
    let f=eval.fock.as_ref().unwrap();let s=calc.overlap().unwrap();let n=s.nrows();
    let occ=st.logical_occupation(0).unwrap();let nocc=occ.iter().filter(|&&v|v>0.5).count();
    let (eps,v)=solve_generalized_eigenvalue_with_solver(&f[0],s,ScfEigensolver::Sygvd).unwrap();
    let mut vf=v.clone();for(mut col,&o) in vf.columns_mut().into_iter().zip(&occ){col*=o;}
    let mapped=vf.dot(&v.t());let delta=&mapped-&st.density[0];
    let mo=st.coeff[0].t().dot(&f[0]).dot(&st.coeff[0]);
    let mut gradients=Vec::new();
    for i in 0..nocc {for j in nocc..n {gradients.push((2.0*(occ[i]-occ[j])*mo[[j,i]],i,j));}}
    gradients.sort_by(|a,b|b.0.abs().total_cmp(&a.0.abs()));
    let mut rebuilt=st.clone();rebuilt.update_density();
    let mut rows=Vec::new();
    let delta_norm=frob(&delta);assert!(delta_norm.is_finite());
    if delta_norm>1e-13 {
        let unit=&delta/delta_norm;
        let mut response=calc.cpu_density_fock_evaluator(&options).unwrap();
        for h in [1e-3,1e-4] {
            let mut maps=Vec::new();
            for sign in [1.0,-1.0] {
                let trial=vec![&st.density[0]+&unit*(sign*h)];
                let ft=response(&trial).unwrap();
                let (_,c)=solve_generalized_eigenvalue_with_solver(&ft[0],s,ScfEigensolver::Sygvd).unwrap();
                let mut cf=c.clone();for(mut col,&o) in cf.columns_mut().into_iter().zip(&occ){col*=o;}
                maps.push(cf.dot(&c.t()));
            }
            let jv=(&maps[0]-&maps[1])/(2.0*h);
            rows.push(json!({"h":h,"map_direction_gain":(&unit*&jv).sum(),"map_direction_norm":frob(&jv),"Jv_minus_v":frob(&(&jv-&unit))}));
        }
    }
    let summary=json!({"canonical":canonical,"SCF_converged":result.convergence.converged,"iterations":result.convergence.iterations,
        "energy_Ha":eval.total_energy,"reported_energy_error_Ha":eval.total_energy-result.total,"nao":n,"electrons":st.nel,
        "SCF_gap_Ha":st.emo[0][nocc]-st.emo[0][nocc-1],"physical_gap_Ha":eps[nocc]-eps[nocc-1],
        "projector_map_distance":delta_norm,"representation_error":frob(&(&rebuilt.density[0]-&st.density[0])),
        "commutator_norm":frob(&(f[0].dot(&st.density[0]).dot(s)-s.dot(&st.density[0]).dot(&f[0]))),
        "orbital_gradient_max":gradients[0].0.abs(),"orbital_gradient_norm":gradients.iter().map(|x|x.0*x.0).sum::<f64>().sqrt(),
        "largest_gradient_pairs":gradients[..12].to_vec(),"directional_SCF_jacobian":rows});
    println!("INPLANE_TERMINAL {summary}");
    if let Ok(relative)=std::env::var("GXTB_INPLANE_OUTPUT") {
        let path=PathBuf::from(relative);assert!(path.starts_with("target") && !path.components().any(|p|matches!(p,std::path::Component::ParentDir)));
        assert!(!path.exists());std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let flatten=|a:&Array2<f64>|a.iter().copied().collect::<Vec<_>>();
        std::fs::write(path,serde_json::to_vec(&json!({"summary":summary,"n":n,"overlap":flatten(s),
            "fock":f.iter().map(flatten).collect::<Vec<_>>(),"density":st.density.iter().map(flatten).collect::<Vec<_>>(),
            "coeff":st.coeff.iter().map(flatten).collect::<Vec<_>>(),"occupation":occ.to_vec(),"emo":st.emo[0].to_vec()})).unwrap()).unwrap();
    }
}

use super::*;
use crate::scf::solver::{solve_generalized_eigenvalue_with_solver, ScfEigensolver};
use crate::xtb::gxtb::GxtbPeriodicSampling;
use mctc::io::{read_poscar, CoordinateUnit};
use serde_json::json;
use std::{fs::File, path::PathBuf};

fn setup() -> (GxtbPeriodicSampling, Gxtb, ScfOptions) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let input = read_poscar(File::open(root.join("crates/tb/tests/fixtures/gxtb/battery_derivatives/lic12.poscar")).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let grid = GxtbPeriodicSampling::new(&input, [2, 2, 2], 0, 256).unwrap();
    let raw = std::fs::read(root.join("benchmarks/gxtb-p0-20261010/lic12-exact-guard-2x2x1.json")).unwrap();
    let source: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let n = source["nao"].as_u64().unwrap() as usize;
    let nat = source["natom"].as_u64().unwrap() as usize;
    let array = |key: &serde_json::Value| key.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>();
    let overlap = array(&source["overlap"]);
    let pa = array(&source["density"][0]);
    let pb = array(&source["density"][1]);
    let atoms: Vec<usize> = source["ao_atom"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let mut moments = vec![0.0; input.natoms];
    for i in 0..n { for j in 0..n {
        moments[atoms[i] % input.natoms] += (pa[i*n+j]-pb[i*n+j])*overlap[j*n+i] / (nat/input.natoms) as f64;
    }}
    let options = ScfOptions {
        energy_threshold: 1e-11, density_threshold: 1e-12, max_iterations: 250,
        initial_magnetic_moments: Some(grid.repeat_initial_moments(&moments).unwrap()),
        ..ScfOptions::default()
    };
    let method = Gxtb::default().with_spin_polarization().with_dispersion_cutoff(
        crate::disp::d4::RealspaceCutoff { cn: 30.0, disp2: 50.0, disp3: 25.0 }, [5.0,5.0]).unwrap();
    (grid, method, options)
}

#[test]
#[ignore = "explicit full-functional in-plane Newton recovery and strict independent certificate"]
fn lic6_inplane_newton_recovery_probe() {
    let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let input=read_poscar(File::open(root.join("crates/tb/tests/fixtures/gxtb/battery_derivatives/lic6.poscar")).unwrap(),CoordinateUnit::Angstrom).unwrap();
    let common=GxtbPeriodicSampling::new(&input,[1,1,2],0,256).unwrap();
    let grid=GxtbPeriodicSampling::new(common.supercell(),[3,3,1],0,256).unwrap();
    let mut controls=ScfOptions{energy_threshold:1e-11,density_threshold:1e-12,max_iterations:250,..Default::default()};
    controls.execution.range_i_enabled=false;
    controls.execution.translation_blocks=crate::scf::ScfTranslationBlockPolicy::Disabled;
    let method=Gxtb::default().with_dispersion_cutoff(
        crate::disp::d4::RealspaceCutoff{cn:30.0,disp2:50.0,disp3:25.0},[5.0,5.0]).unwrap();
    let mut calc=method.clone().prepare(grid.supercell().clone()).unwrap();
    let path=PathBuf::from(std::env::var("GXTB_INPLANE_RESTART").unwrap_or_else(|_|"target/gxtb-inplane-repair-20261011/automatic.json".into()));
    assert!(path.starts_with("target/gxtb-inplane-repair-20261011") && !path.components().any(|p|matches!(p,std::path::Component::ParentDir)));
    let j:serde_json::Value=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let n=calc.basis().nao();assert_eq!(j["n"],n);
    let matrix=|v:&serde_json::Value|Array2::from_shape_vec((n,n),v.as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect()).unwrap();
    assert!(frob(&(matrix(&j["overlap"])-calc.overlap().unwrap()))<1e-10);
    let mut state=calc.evaluate_cpu_density(&[matrix(&j["density"][0])],&controls,CpuDensityRequest::Energy).unwrap().state;
    state.nuhf=0.0;state.set_fractional_electron_occupation(450.0);state.kt=0.0;
    state.coeff=vec![matrix(&j["coeff"][0])];state.emo=vec![Array1::from_iter(j["emo"].as_array().unwrap().iter().map(|x|x.as_f64().unwrap()))];
    let before=state.density.clone();state.update_density();assert!(frob(&(&state.density[0]-&before[0]))<1e-10);
    let mut radius=0.25_f64;let mut total_products=0;
    for round in 0..24 {
        let evaluated=calc.evaluate_cpu_density(&state.density,&controls,CpuDensityRequest::EnergyAndFock).unwrap();
        let energy=evaluated.total_energy;let focks=evaluated.fock.as_ref().unwrap();
        let occ=(0..state.nspin).map(|spin|state.logical_occupation(spin).unwrap()).collect::<Vec<_>>();
        let fm=state.coeff.iter().zip(focks).map(|(c,f)|c.t().dot(f).dot(c)).collect::<Vec<_>>();
        let mut directions=Vec::new();for (spin,o) in occ.iter().enumerate(){for i in 0..n{for jj in i+1..n{let df=o[i]-o[jj];if df!=0.0{directions.push(Direction{spin,i,j:jj,df});}}}}
        let frame=Frame{c:state.coeff.clone(),f:occ,p:state.density.clone(),fm,directions};
        let g=frame.directions.iter().map(|d|2.0*d.df*frame.fm[d.spin][[d.j,d.i]]).collect::<Vec<_>>();
        let gn=norm(&g);println!("INPLANE_NEWTON_CENTER round={round} E={energy:.16e} grad={gn:.9e} radius={radius:.5e}");
        if gn<1e-10 {break;}
        let diagonal=frame.directions.iter().map(|d|2.0*d.df*(frame.fm[d.spin][[d.j,d.j]]-frame.fm[d.spin][[d.i,d.i]])).collect::<Vec<_>>();
        let mut response=calc.cpu_density_fock_evaluator(&controls).unwrap();
        let step=super::orbital_polish::truncated_newton(&g,&diagonal,radius,(0.03*gn).max(2e-12),96,&mut|x|frame.action(x,1e-4,&mut response)).unwrap();
        total_products+=step.products;
        let length=norm(&step.rotation);if length<1e-14 {break;}
        let unit=step.rotation.iter().map(|v|v/length).collect::<Vec<_>>();
        let hs=frame.action(&unit,1e-4,&mut response).unwrap();
        let slope=dot(&g,&step.rotation);let quadratic=length*length*dot(&unit,&hs);
        println!("INPLANE_NEWTON_STEP round={round} norm={length:.8e} slope={slope:.8e} quadratic={quadratic:.8e} products={} residual={:.8e} negative={}",step.products,step.residual,step.negative_curvature);
        let mut accepted=false;
        for backtrack in 0..9 {
            let alpha=0.5_f64.powi(backtrack);let (c,p)=frame.rotated(&unit,length*alpha).unwrap();
            let trial=calc.evaluate_cpu_density(&p,&controls,CpuDensityRequest::EnergyAndFock).unwrap();
            let next_fm=c.iter().zip(trial.fock.as_ref().unwrap()).map(|(c,f)|c.t().dot(f).dot(c)).collect::<Vec<_>>();
            let gnew=frame.directions.iter().map(|d|2.0*d.df*next_fm[d.spin][[d.j,d.i]]).collect::<Vec<_>>();let next_gn=norm(&gnew);
            let de=trial.total_energy-energy;let predicted=alpha*slope+0.5*alpha*alpha*quadratic;
            let noise=16.0*f64::EPSILON*(energy.abs()+trial.total_energy.abs());
            println!("INPLANE_NEWTON_TRIAL round={round} alpha={alpha} dE={de:.9e} predicted={predicted:.9e} grad={next_gn:.9e}");
            if super::orbital_recovery::accept_orbital_step(predicted,de,noise,gn,next_gn) {
                if backtrack==0 && step.boundary && de < -noise && de/predicted>0.75 {radius=(2.0*radius).min(1.0);}
                if backtrack>0 {radius=(radius*0.5).max(1e-4);}
                state.coeff=c;state.density=p;state.qat=trial.state.qat;state.qsh=trial.state.qsh;
                state.dpat=trial.state.dpat;state.qpat=trial.state.qpat;state.emo=next_fm.iter().map(|m|m.diag().to_owned()).collect();
                accepted=true;break;
            }
        }
        if !accepted {radius*=0.25;if radius<1e-6 {println!("INPLANE_NEWTON_EXHAUSTED");break;}}
    }
    calc.replace_state(state).unwrap();inspect(&calc,&controls,"inplane_newton_seed");
    let result=calc.energy(&controls).unwrap();
    let certificate=super::super::qualify::certify(&calc,&result,&method,&controls,8,&mut CpuRootWork::default());
    println!("INPLANE_NEWTON_FINAL energy={:.16e} SCF_converged={} SCF_iterations={} H_products={total_products} certificate={certificate:?}",result.total,result.convergence.converged,result.convergence.iterations);
    inspect(&calc,&controls,"inplane_newton_final");
    if std::env::var("GXTB_INPLANE_REQUIRE").as_deref()==Ok("1"){assert!(certificate.is_ok(),"independent zero-T root certification failed");}
}

#[test]
#[ignore = "independent scalar and Hessian-response decomposition on failed in-plane density"]
fn lic6_inplane_soft_response_audit() {
    let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let input=read_poscar(File::open(root.join("crates/tb/tests/fixtures/gxtb/battery_derivatives/lic6.poscar")).unwrap(),CoordinateUnit::Angstrom).unwrap();
    let common=GxtbPeriodicSampling::new(&input,[1,1,2],0,256).unwrap();
    let grid=GxtbPeriodicSampling::new(common.supercell(),[3,3,1],0,256).unwrap();
    let controls=ScfOptions{energy_threshold:1e-11,density_threshold:1e-12,max_iterations:250,..Default::default()};
    let method=Gxtb::default().with_dispersion_cutoff(crate::disp::d4::RealspaceCutoff{cn:30.0,disp2:50.0,disp3:25.0},[5.0,5.0]).unwrap();
    let calc=method.prepare(grid.supercell().clone()).unwrap();
    let j:serde_json::Value=serde_json::from_slice(&std::fs::read("target/gxtb-inplane-repair-20261011/automatic.json").unwrap()).unwrap();
    let n=calc.basis().nao();assert_eq!(j["n"],n);
    let mat=|v:&serde_json::Value|Array2::from_shape_vec((n,n),v.as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect()).unwrap();
    let p=vec![mat(&j["density"][0])];let c=vec![mat(&j["coeff"][0])];
    let occ=vec![Array1::from_iter(j["occupation"].as_array().unwrap().iter().map(|v|v.as_f64().unwrap()))];
    let center=calc.evaluate_cpu_density(&p,&controls,CpuDensityRequest::EnergyAndFock).unwrap();
    let f=center.fock.as_ref().unwrap();
    let frame=Frame::from_slater(c,occ,p,calc.overlap().unwrap(),f).unwrap();
    let g=frame.directions.iter().map(|d|2.0*d.df*frame.fm[d.spin][[d.j,d.i]]).collect::<Vec<_>>();
    let diagonal=frame.directions.iter().map(|d|2.0*d.df*(frame.fm[d.spin][[d.j,d.j]]-frame.fm[d.spin][[d.i,d.i]])).collect::<Vec<_>>();
    let mut eval=calc.cpu_density_fock_evaluator(&controls).unwrap();
    let step=super::orbital_polish::truncated_newton(&g,&diagonal,0.25,(0.03*norm(&g)).max(2e-12),96,&mut |x|frame.action(x,1e-4,&mut eval)).unwrap();
    let len=norm(&step.rotation);let v=step.rotation.iter().map(|x|x/len).collect::<Vec<_>>();
    let full=frame.action(&v,1e-4,&mut eval).unwrap();let half=frame.action(&v,5e-5,&mut eval).unwrap();
    let constant=frame.action(&v,1e-4,&mut |_|Ok(f.clone())).unwrap();
    let curvature=dot(&v,&full);let gap=dot(&v,&constant);
    let mut scalar=Vec::new();
    for h in [0.005,0.0025,0.00125] {
        let (_,pa)=frame.rotated(&v,h).unwrap();let(_,pb)=frame.rotated(&v,-h).unwrap();
        let a=calc.evaluate_cpu_density(&pa,&controls,CpuDensityRequest::Energy).unwrap().total_energy;
        let b=calc.evaluate_cpu_density(&pb,&controls,CpuDensityRequest::Energy).unwrap().total_energy;
        scalar.push((h,(a+b-2.0*center.total_energy)/(h*h)));
    }
    let extrapolated=(4.0*scalar[1].1-scalar[0].1)/3.0;
    let h_error=norm(&full.iter().zip(&half).map(|(x,y)|x-y).collect::<Vec<_>>());
    let result=json!({"gradient_norm":norm(&g),"dimension":v.len(),"CG_products":step.products,
        "gap_only_curvature_Ha":gap,"induced_response_curvature_Ha":curvature-gap,
        "full_curvature_Ha":curvature,"response_step_error":h_error,"scalar_curvatures":scalar,
        "scalar_Richardson":extrapolated,"scalar_vs_H_error":(extrapolated-curvature).abs(),
        "is_eigenvalue":false,"is_stationary_stability_certificate":false});
    println!("INPLANE_SOFT_RESPONSE {result}");
    assert!(gap>100.0*curvature.abs(),"soft-direction cancellation control is vacuous");
    assert!(h_error<1e-6 && (extrapolated-curvature).abs()<5e-6,
        "full response/scalar curvature are inconsistent");
}

fn frob(matrix: &Array2<f64>) -> f64 { matrix.iter().map(|v| v*v).sum::<f64>().sqrt() }
fn inspect(calc: &GxtbCalculation, controls: &ScfOptions, label: &str) {
    let st = calc.state().unwrap().unwrap();
    let evaluation = calc.evaluate_cpu_density(&st.density, controls, CpuDensityRequest::EnergyAndFock).unwrap();
    let focks = evaluation.fock.unwrap();
    let s = calc.overlap().unwrap();
    let mut rows = Vec::new();
    for (spin,f) in focks.iter().enumerate() {
        let c = &st.coeff[spin];
        let p = &st.density[spin];
        let occ = st.logical_occupation(spin).unwrap();
        let sc = s.dot(c);
        let mo = c.t().dot(f).dot(c);
        let mut g2 = 0.0;
        for i in 0..occ.len() { for j in i+1..occ.len() {
            let g = 2.0*(occ[i]-occ[j])*mo[[j,i]]; g2 += g*g;
        }}
        let mut sce = sc.clone();
        for (mut col,&e) in sce.columns_mut().into_iter().zip(&st.emo[spin]) { col *= e; }
        let mut solvers = Vec::new();
        for solver in [ScfEigensolver::Sygvd, ScfEigensolver::Sygvr] {
            let (e,v) = solve_generalized_eigenvalue_with_solver(f,s,solver).unwrap();
            let mut sve = s.dot(&v);
            for (mut col,&x) in sve.columns_mut().into_iter().zip(&e) { col *= x; }
            let mut vf = v.clone();
            for (mut col,&x) in vf.columns_mut().into_iter().zip(&occ) { col *= x; }
            let po = vf.dot(&v.t());
            let occupied = occ.iter().filter(|&&x| x>0.5).count();
            solvers.push(json!({"algorithm":format!("{solver:?}"),
                "eigen_residual":frob(&(f.dot(&v)-sve)),
                "metric_error":frob(&(v.t().dot(s).dot(&v)-Array2::<f64>::eye(s.nrows()))),
                "density_distance":frob(&(&po-p)),
                "gap":e[occupied]-e[occupied-1]}));
        }
        rows.push(json!({"spin":spin,"orbital_gradient":g2.sqrt(),
            "physical_eigen_residual":frob(&(f.dot(c)-sce)),
            "commutator":frob(&(f.dot(p).dot(s)-s.dot(p).dot(f))),
            "solvers":solvers}));
    }
    println!("P0_NUMERIC {}",json!({"label":label,"energy":evaluation.total_energy,"checks":rows}));
    if let Ok(directory) = std::env::var("GXTB_NUMERIC_OUTPUT") {
        let directory = PathBuf::from(directory);
        assert!(directory.starts_with("target") || directory.starts_with("benchmarks"));
        std::fs::create_dir_all(&directory).unwrap();
        let file = directory.join(format!("{label}.json"));
        assert!(!file.exists(), "refuse to overwrite numerical evidence");
        let flatten = |a: &Array2<f64>| a.iter().copied().collect::<Vec<_>>();
        std::fs::write(file,serde_json::to_vec(&json!({"n":s.nrows(),"overlap":flatten(s),
            "fock":focks.iter().map(flatten).collect::<Vec<_>>(),
            "coeff":st.coeff.iter().map(flatten).collect::<Vec<_>>(),
            "density":st.density.iter().map(flatten).collect::<Vec<_>>(),
            "energy":evaluation.total_energy})).unwrap()).unwrap();
    }
}

fn saved_escape_seed(calc: &GxtbCalculation, controls: &ScfOptions) -> ElectronicState {
    let path = PathBuf::from(std::env::var("GXTB_NUMERIC_RESTART").expect("explicit saved density path"));
    assert!(path.starts_with("target") && !path.components().any(|p| matches!(p,std::path::Component::ParentDir)));
    let j:serde_json::Value=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let n=j["n"].as_u64().unwrap() as usize;
    assert_eq!(n,calc.basis().nao());
    let matrix=|v:&serde_json::Value| {
        let values:Vec<f64>=v.as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect();
        assert!(values.iter().all(|v|v.is_finite()));
        Array2::from_shape_vec((n,n),values).unwrap()
    };
    let overlap=matrix(&j["overlap"]);
    assert!((&overlap-calc.overlap().unwrap()).iter().all(|x|x.abs()<1e-12));
    let density=vec![matrix(&j["density"][0]),matrix(&j["density"][1])];
    let eval=calc.evaluate_cpu_density(&density,controls,CpuDensityRequest::EnergyAndFock).unwrap();
    let mut state=eval.state;
    assert_eq!(state.nspin,2);
    state.coeff=vec![matrix(&j["coeff"][0]),matrix(&j["coeff"][1])];
    state.emo=state.coeff.iter().zip(eval.fock.unwrap()).map(|(c,f)|c.t().dot(&f).dot(c).diag().to_owned()).collect();
    state.nuhf=0.0;
    state.set_fractional_electron_occupation(392.0);
    state.kt=0.0;
    let mut rebuilt=state.clone(); rebuilt.update_density();
    assert!(rebuilt.density.iter().zip(&state.density).all(|(a,b)|frob(&(a-b))<1e-10));
    state
}

#[test]
#[ignore = "explicit unresolved-candidate orbital Hessian diagnosis; no root admission"]
fn lic12_saved_escape_soft_mode_probe() {
    let (grid,method,controls)=setup();
    let calc=method.prepare(grid.supercell().clone()).unwrap();
    let state=saved_escape_seed(&calc,&controls);
    let evaluated=calc.evaluate_cpu_density(&state.density,&controls,CpuDensityRequest::EnergyAndFock).unwrap();
    let energy=evaluated.total_energy;
    let occupations=(0..state.nspin).map(|spin|state.logical_occupation(spin).unwrap()).collect();
    let frame=Frame::new(state.coeff,occupations,state.density,calc.overlap().unwrap(),&evaluated.fock.unwrap()).unwrap();
    let mut response=calc.cpu_density_fock_evaluator(&controls).unwrap();
    let started=std::time::Instant::now();
    let ritz=lowest(&frame,CpuRealStabilityOptions{max_products:128,..Default::default()},&mut response).unwrap();
    let refined=frame.action(&ritz.vector,5e-4,&mut response).unwrap();
    let curvature=dot(&ritz.vector,&refined);
    let gradient:Vec<_>=frame.directions.iter().map(|d|2.0*d.df*frame.fm[d.spin][[d.j,d.i]]).collect();
    let slope=dot(&gradient,&ritz.vector);
    println!("P0_SOFT_MODE energy={energy:.16e} curvature={:.10e} residual={:.10e} products={} step_error={:.10e} slope={slope:.10e} seconds={:.3}",ritz.value,ritz.residual,ritz.products,(ritz.value-curvature).abs(),started.elapsed().as_secs_f64());
    for h in [0.1,0.03,0.01] {
        let mut delta=[0.0;2];
        for (side,sign) in [-1.0,1.0].into_iter().enumerate() {
            let (_,p)=frame.rotated(&ritz.vector,sign*h).unwrap();
            delta[side]=calc.evaluate_cpu_density(&p,&controls,CpuDensityRequest::Energy).unwrap().total_energy-energy;
        }
        println!("P0_SOFT_SCALAR h={h} minus={:.10e} plus={:.10e} curvature={:.10e}",delta[0],delta[1],(delta[0]+delta[1])/(h*h));
    }
}

#[test]
#[ignore = "explicit physical-commutator DIIS seed experiment; no admitted voltage"]
fn lic12_saved_escape_commutator_diis_probe() {
    let (grid,method,mut controls)=setup();
    controls.execution.range_i_enabled=false;
    controls.execution.translation_blocks=crate::scf::ScfTranslationBlockPolicy::Disabled;
    let mut calc=method.clone().prepare(grid.supercell().clone()).unwrap();
    let mut state=saved_escape_seed(&calc,&controls);
    let s=calc.overlap().unwrap().clone();let corth=state.coeff[0].clone();
    let mut response=calc.cpu_density_fock_evaluator(&controls).unwrap();
    let mut history:Vec<(Vec<Array2<f64>>,Vec<f64>)>=Vec::new();
    for iteration in 0..160 {
        let focks=response(&state.density).unwrap();
        let mut residual=Vec::new();
        for (p,f) in state.density.iter().zip(&focks) {
            // PySCF scf.diis.get_err_vec_orth: Corth^T(S P F-F P S)Corth.
            let m=corth.t().dot(&s).dot(p).dot(f).dot(&corth);
            residual.extend((&m-&m.t()).iter().copied());
        }
        let error=norm(&residual);
        if iteration%10==0 || error<1e-10 {println!("P0_CDIIS iteration={iteration} gradient={error:.8e}");}
        if error<1e-11 {break;}
        history.push((focks.clone(),residual));if history.len()>8 {history.remove(0);}
        let k=history.len();let mut mixed=focks.clone();
        if k>1 {
            let mut gram=DMatrix::from_fn(k+1,k+1,|i,j| {
                if i==k && j==k {0.0}else if i==k || j==k {1.0}else{dot(&history[i].1,&history[j].1)}
            });
            let scale=(0..k).map(|i|gram[(i,i)]).fold(0.0_f64,f64::max);
            for i in 0..k {for j in 0..k {gram[(i,j)]/=scale;}}
            let spectrum=super::super::spectral::checked_spectrum(&gram).unwrap();
            let mut coefficient=vec![0.0;k+1];
            let max=spectrum.eigenvalues.iter().map(|x|x.abs()).fold(0.0_f64,f64::max);
            for j in 0..k+1 {
                let eigenvalue=spectrum.eigenvalues[j];
                if eigenvalue.abs()>128.0*f64::EPSILON*max {
                    let w=spectrum.eigenvectors[(k,j)]/eigenvalue;
                    for i in 0..k+1 {coefficient[i]+=w*spectrum.eigenvectors[(i,j)];}
                }
            }
            let defect=(0..k+1).map(|i| {
                let value=(0..k+1).map(|j|gram[(i,j)]*coefficient[j]).sum::<f64>()-if i==k {1.0}else{0.0};value*value
            }).sum::<f64>().sqrt();
            assert!(defect<1e-9,"commutator DIIS affine solve defect {defect:e}");
            // Difference form preserves the common Fock when coefficients cancel.
            for (spin,out) in mixed.iter_mut().enumerate() {
                for (entry,&weight) in coefficient[..k-1].iter().enumerate() {
                    let delta=&history[entry].0[spin]-&focks[spin];out.scaled_add(weight,&delta);
                }
            }
        }
        for (spin,fock) in mixed.iter().enumerate() {
            let (e,c)=solve_generalized_eigenvalue_with_solver(fock,&s,ScfEigensolver::Sygvd).unwrap();
            state.coeff[spin]=c;state.emo[spin]=e;
        }
        state.update_density();
    }
    drop(response);
    // Install fresh physical sources before the unchanged ordinary SCF certificate.
    let evaluated=calc.evaluate_cpu_density(&state.density,&controls,CpuDensityRequest::Energy).unwrap();
    state.qat=evaluated.state.qat;state.qsh=evaluated.state.qsh;state.dpat=evaluated.state.dpat;state.qpat=evaluated.state.qpat;
    calc.replace_state(state).unwrap();inspect(&calc,&controls,"cdiis_seed");
    let result=calc.energy(&controls).unwrap();
    let certificate=super::super::qualify::certify(&calc,&result,&method,&controls,8,&mut CpuRootWork::default());
    println!("P0_CDIIS_SCF converged={} cycles={} energy={:.16e} certificate={certificate:?}",result.convergence.converged,result.convergence.iterations,result.total);
    inspect(&calc,&controls,"cdiis_final");
    if let Ok(certificate)=certificate {
        let mut root=GxtbCpuRootSearch::new_coherent(method,grid.supercell().clone(),controls).unwrap();
        root.current=calc;root.result=Some(result);root.certificate=Some(certificate);root.primary_attempted=true;
        let report=root.probe_real_stability(CpuRealStabilityOptions{max_products:64,..Default::default()}).unwrap();
        println!("P0_CDIIS_STABILITY {}",json!({"curvature":report.lowest_curvature,"residual":report.residual,
            "status":format!("{:?}",report.status),"ritz_converged":report.ritz_converged,"products":report.products}));
        let gradient=root.qualified_gradient().unwrap();
        println!("P0_CDIIS_GRADIENT energy={} finite={} cycles={}",gradient.energy.total,gradient.gradient.iter().all(|x|x.is_finite()),root.work.derivative_cycles);
    }
}

#[test]
#[ignore = "explicit bounded orbital Newton seed experiment; no admitted voltage"]
fn lic12_saved_escape_newton_probe() {
    let (grid,method,mut controls)=setup();
    controls.execution.range_i_enabled=false;
    controls.execution.translation_blocks=crate::scf::ScfTranslationBlockPolicy::Disabled;
    let mut calc=method.clone().prepare(grid.supercell().clone()).unwrap();
    let mut state=saved_escape_seed(&calc,&controls);
    for round in 0..8 {
        let evaluated=calc.evaluate_cpu_density(&state.density,&controls,CpuDensityRequest::EnergyAndFock).unwrap();
        let energy=evaluated.total_energy;
        let focks=evaluated.fock.unwrap();
        let occupations=(0..state.nspin).map(|spin|state.logical_occupation(spin).unwrap()).collect::<Vec<_>>();
        // The saved state was already checked against its native orbital spectrum.
        let fm=state.coeff.iter().zip(&focks).map(|(c,f)|c.t().dot(f).dot(c)).collect::<Vec<_>>();
        let mut directions=Vec::new();
        for (spin,occ) in occupations.iter().enumerate() {for i in 0..occ.len(){for j in i+1..occ.len(){
            let df=occ[i]-occ[j];if df!=0.0 {directions.push(Direction{spin,i,j,df});}
        }}}
        let frame=Frame{c:state.coeff.clone(),f:occupations,p:state.density.clone(),fm,directions};
        let gradient=frame.directions.iter().map(|d|2.0*d.df*frame.fm[d.spin][[d.j,d.i]]).collect::<Vec<_>>();
        let gn=norm(&gradient);
        println!("P0_NEWTON_CENTER round={round} energy={energy:.16e} gradient={gn:.8e}");
        if gn<5e-11 {break;}
        let diagonal=frame.directions.iter().map(|d|2.0*d.df*(frame.fm[d.spin][[d.j,d.j]]-frame.fm[d.spin][[d.i,d.i]])).collect::<Vec<_>>();
        let mut response=calc.cpu_density_fock_evaluator(&controls).unwrap();
        let step=super::orbital_polish::truncated_newton(&gradient,&diagonal,0.05,(gn*1e-3).max(2e-12),40,&mut |x| {
            frame.action(x,1e-4,&mut response)
        }).unwrap();
        let length=norm(&step.rotation);let slope=dot(&gradient,&step.rotation);
        println!("P0_NEWTON_STEP round={round} norm={length:.8e} slope={slope:.8e} products={} residual={:.8e} boundary={} negative={}",step.products,step.residual,step.boundary,step.negative_curvature);
        let unit=step.rotation.iter().map(|x|x/length).collect::<Vec<_>>();
        let mut accepted=false;
        for backtrack in 0..8 {
            let scale=0.5_f64.powi(backtrack);
            let (c,p)=frame.rotated(&unit,length*scale).unwrap();
            let trial=calc.evaluate_cpu_density(&p,&controls,CpuDensityRequest::EnergyAndFock).unwrap();
            let f=trial.fock.unwrap();let fm=c.iter().zip(&f).map(|(c,f)|c.t().dot(f).dot(c)).collect::<Vec<_>>();
            let new_gradient=frame.directions.iter().map(|d|2.0*d.df*fm[d.spin][[d.j,d.i]]).collect::<Vec<_>>();
            let next_gn=norm(&new_gradient);
            // A trial within scalar summation noise must still reduce the
            // actual physical orbital gradient. Final SCF gates are unchanged.
            println!("P0_NEWTON_TRIAL round={round} scale={scale} dE={:.8e} gradient={next_gn:.8e}",trial.total_energy-energy);
            if trial.total_energy<energy-1e-11 || (trial.total_energy<=energy+1e-11 && next_gn<gn) {
                println!("P0_NEWTON_ACCEPT round={round} scale={scale} dE={:.8e} gradient={next_gn:.8e}",trial.total_energy-energy);
                state.coeff=c;state.density=p;state.qat=trial.state.qat;state.qsh=trial.state.qsh;
                state.dpat=trial.state.dpat;state.qpat=trial.state.qpat;state.emo=fm.iter().map(|m|m.diag().to_owned()).collect();
                accepted=true;break;
            }
        }
        if !accepted {println!("P0_NEWTON_REJECT round={round}");break;}
    }
    calc.replace_state(state).unwrap();
    inspect(&calc,&controls,"newton_seed");
    let result=calc.energy(&controls).unwrap();
    let certificate=super::super::qualify::certify(&calc,&result,&method,&controls,8,&mut CpuRootWork::default());
    println!("P0_NEWTON_SCF converged={} cycles={} energy={:.16e} certificate={certificate:?}",result.convergence.converged,result.convergence.iterations,result.total);
    inspect(&calc,&controls,"newton_final");
    if let Ok(certificate)=certificate {
        let mut root=GxtbCpuRootSearch::new_coherent(method,grid.supercell().clone(),controls).unwrap();
        root.current=calc;root.result=Some(result);root.certificate=Some(certificate);root.primary_attempted=true;
        let report=root.probe_real_stability(CpuRealStabilityOptions{max_products:40,..Default::default()}).unwrap();
        println!("P0_NEWTON_STABILITY {}",json!({"curvature":report.lowest_curvature,"residual":report.residual,
            "status":format!("{:?}",report.status),"ritz_converged":report.ritz_converged,"products":report.products}));
        let gradient=root.qualified_gradient().unwrap();
        println!("P0_NEWTON_GRADIENT energy={} finite={} cycles={}",gradient.energy.total,gradient.gradient.iter().all(|x|x.is_finite()),root.work.derivative_cycles);
    }
}

#[test]
#[ignore = "explicit same-density SCF recovery comparison; no admitted voltage"]
fn lic12_saved_escape_pulay_probe() {
    let (grid,method,mut controls)=setup();
    controls.execution.range_i_enabled=false;
    controls.execution.translation_blocks=crate::scf::ScfTranslationBlockPolicy::Disabled;
    let mut calc=method.clone().prepare(grid.supercell().clone()).unwrap();
    let seed=saved_escape_seed(&calc,&controls);
    let interval=std::env::var("GXTB_NUMERIC_PULAY").unwrap_or_else(|_|"3".into()).parse::<usize>().unwrap();
    assert!((1..=20).contains(&interval));
    let mixing=std::env::var("GXTB_NUMERIC_MIXING").unwrap_or_else(|_|"0.2".into()).parse::<f64>().unwrap();
    controls.gxtb_periodic_pulay=Some(crate::scf::ScfGxtbPeriodicPulay::new(interval,mixing).unwrap());
    calc.replace_state(seed).unwrap();
    let result=calc.energy(&controls).unwrap();
    let mut work=CpuRootWork::default();
    let certificate=super::super::qualify::certify(&calc,&result,&method,&controls,8,&mut work);
    println!("P0_PULAY {}",json!({"interval":interval,"mixing":mixing,"energy":result.total,
        "converged":result.convergence.converged,"iterations":result.convergence.iterations,
        "certificate":format!("{certificate:?}")}));
    inspect(&calc,&controls,&format!("pulay_{interval}"));
    if let Ok(certificate)=certificate {
        let mut root=GxtbCpuRootSearch::new_coherent(method,grid.supercell().clone(),controls).unwrap();
        root.current=calc;root.result=Some(result);root.certificate=Some(certificate);root.primary_attempted=true;
        let result=root.qualified_gradient().unwrap();
        println!("P0_RECOVERED_GRADIENT {}",json!({"energy":result.energy.total,
            "derivative_cycles":root.work.derivative_cycles,"finite":result.gradient.iter().all(|x|x.is_finite())}));
        let report=root.probe_real_stability(CpuRealStabilityOptions{max_products:40,..Default::default()}).unwrap();
        println!("P0_RECOVERED_STABILITY {}",json!({"curvature":report.lowest_curvature,"residual":report.residual,
            "ritz_converged":report.ritz_converged,"status":format!("{:?}",report.status),"products":report.products}));
    }
}

#[test]
#[ignore = "explicit 96-C LiC12 SCF stability diagnosis; no admitted voltage"]
fn lic12_saddle_escape_numerical_probe() {
    let (grid,method,mut controls) = setup();
    let mut search = grid.prepare(method.clone(),controls.clone()).unwrap();
    search.qualify_with_polish(250).unwrap();
    inspect(&search.current,&controls,"incumbent");
    let st = search.current.state().unwrap().unwrap();
    let p = st.density.clone();
    let eval = search.current.evaluate_cpu_density(&p,&controls,CpuDensityRequest::EnergyAndFock).unwrap();
    let f = (0..st.nspin).map(|spin|st.logical_occupation(spin).unwrap()).collect();
    let frame = Frame::new(st.coeff.clone(),f,p,search.current.overlap().unwrap(),&eval.fock.unwrap()).unwrap();
    let ritz = lowest(&frame,CpuRealStabilityOptions {max_products:16,..Default::default()},&mut |p| {
        Ok(search.current.evaluate_cpu_density(p,&controls,CpuDensityRequest::EnergyAndFock)?.fock.unwrap())
    }).unwrap();
    assert!(ritz.value < -1e-5);
    let mut best = None;
    for angle in [0.1,-0.1,0.3,-0.3,1.0,-1.0,3.0,-3.0] {
        let (c,p) = frame.rotated(&ritz.vector,angle).unwrap();
        let v = search.current.evaluate_cpu_density(&p,&controls,CpuDensityRequest::Energy).unwrap();
        if best.as_ref().is_none_or(|(energy, _): &(f64,ElectronicState)| v.total_energy<*energy) {
            let mut next = st.clone(); next.density=p; next.coeff=c;
            best=Some((v.total_energy,next));
        }
    }
    let (seed_energy,seed) = best.unwrap();
    println!("P0_ESCAPE_SEED energy={seed_energy:.16e} curvature={:.10e}",ritz.value);
    controls.execution.range_i_enabled=false;
    let mut candidate = method.clone().prepare(grid.supercell().clone()).unwrap();
    candidate.replace_state(seed).unwrap();
    let result=candidate.energy(&controls).unwrap();
    println!("P0_ESCAPE_SCF converged={} iterations={} energy={:.16e}",result.convergence.converged,result.convergence.iterations,result.total);
    inspect(&candidate,&controls,"escaped");
    if std::env::var("GXTB_NUMERIC_REPLAY").as_deref()==Ok("1") {
        let seed = candidate.state().unwrap().unwrap().clone();
        controls.execution.translation_blocks=crate::scf::ScfTranslationBlockPolicy::Disabled;
        for solver in [ScfEigensolver::Sygvd,ScfEigensolver::Sygvr] {
            let mut next=method.clone().prepare(grid.supercell().clone()).unwrap();
            next.replace_state(seed.clone()).unwrap();
            controls.eigensolver=solver;
            let result=next.energy(&controls).unwrap();
            println!("P0_REPLAY solver={solver:?} converged={} cycles={} energy={:.16e}",result.convergence.converged,result.convergence.iterations,result.total);
            inspect(&next,&controls,&format!("replay_{solver:?}"));
        }
    }
}
