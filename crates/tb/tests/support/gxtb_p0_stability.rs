//! Coupled real occupied/virtual Hessian in a bounded frontier subspace.
//! F is the complete fixed-density derivative, including live charges and revD4.
//! H_uv = 4 (gap_u delta_uv + <a_u|dF/dtheta_v|i_u>) for a closed shell.
//! Singlet and opposite-spin directions are checked against actual rotated energies.
use ndarray::Array2;
use nalgebra::DMatrix;
use serde_json::{json,Value};
use tb::electronic::ElectronicState;
use tb::xtb::gxtb::{CpuDensityRequest, GxtbCalculation};
use tb::xtb::ScfOptions;

fn contract(a:&Array2<f64>, c:&Array2<f64>, i:usize, j:usize)->f64 {
    c.column(i).dot(&a.dot(&c.column(j)))
}
fn rotate(c:&Array2<f64>, p:&Array2<f64>, pairs:&[(usize,usize)], mode:&[f64], t:f64, occ:f64) -> (Array2<f64>,Array2<f64>) {
    let mut cc=c.clone(); let mut pp=p.clone(); let n=c.nrows();
    for (&(i,a),&v) in pairs.iter().zip(mode) {
        let (s,k)=(t*v).sin_cos();
        for mu in 0..n {for nu in 0..n {
            pp[[mu,nu]]+=occ*(s*s*(cc[[mu,a]]*cc[[nu,a]]-cc[[mu,i]]*cc[[nu,i]])
                +s*k*(cc[[mu,i]]*cc[[nu,a]]+cc[[mu,a]]*cc[[nu,i]]));
        }}
        for mu in 0..n {let x=cc[[mu,i]];let y=cc[[mu,a]];cc[[mu,i]]=k*x+s*y;cc[[mu,a]]=k*y-s*x;}
    }
    (cc,pp)
}

pub fn probe(calc:&GxtbCalculation, state:&ElectronicState, total:f64)->Value {
    if state.nspin!=1 {return json!({"status":"restricted_reference_required","stability_certified":false});}
    let options=ScfOptions {energy_threshold:1e-11,density_threshold:1e-12,max_iterations:250,..ScfOptions::default()};
    let occ=state.logical_occupation(0).unwrap();
    let occupied:Vec<_>=(0..occ.len()).filter(|&i|occ[i]>1.0).rev().take(3).collect();
    let virtuals:Vec<_>=(0..occ.len()).filter(|&i|occ[i]<1e-8).take(3).collect();
    let pairs:Vec<_>=occupied.iter().flat_map(|&i|virtuals.iter().map(move |&a|(i,a))).collect();
    let n=state.density[0].nrows();let m=pairs.len();assert!(m>0);
    let c=&state.coeff[0]; let p=&state.density[0];let s=calc.overlap().unwrap();
    let metric=c.t().dot(s).dot(c);
    let metric_error=metric.indexed_iter().map(|((i,j),&x)|(x-if i==j{1.0}else{0.0}).abs()).fold(0.0_f64,f64::max);
    assert!(metric_error<1e-8);
    let center=calc.evaluate_cpu_density(&state.density,&options,CpuDensityRequest::EnergyAndFock).unwrap();
    assert!((center.total_energy-total).abs()<1e-8);
    let f0=&center.fock.as_ref().unwrap()[0];
    let gaps:Vec<_>=pairs.iter().map(|&(i,a)|contract(f0,c,a,a)-contract(f0,c,i,i)).collect();
    let mut sectors=Vec::new();
    for triplet in [false,true] {
        let mut eigs=Vec::new();let mut matrices=Vec::new();
        let half=p*0.5;
        if triplet {
            let equal=calc.evaluate_cpu_density(&[half.clone(),half.clone()],&options,CpuDensityRequest::Energy).unwrap();
            assert!((equal.total_energy-total).abs()<1e-8,"restricted/unrestricted equal-density mismatch");
        }
        for h in [1e-3,5e-4] {
            let mut hessian=DMatrix::<f64>::zeros(m,m);
            for (v,&(j,b)) in pairs.iter().enumerate() {
                let mut dp=Array2::<f64>::zeros((n,n));
                let factor=if triplet {1.0} else {2.0};
                for mu in 0..n {for nu in 0..n {
                    dp[[mu,nu]]=factor*(c[[mu,j]]*c[[nu,b]]+c[[mu,b]]*c[[nu,j]])*h;
                }}
                let plus=if triplet {vec![&half+&dp,&half-&dp]} else {vec![p+&dp]};
                let minus=if triplet {vec![&half-&dp,&half+&dp]} else {vec![p-&dp]};
                let fp=calc.evaluate_cpu_density(&plus,&options,CpuDensityRequest::EnergyAndFock).unwrap().fock.unwrap();
                let fm=calc.evaluate_cpu_density(&minus,&options,CpuDensityRequest::EnergyAndFock).unwrap().fock.unwrap();
                let response=if triplet {(&fp[0]-&fp[1]-&fm[0]+&fm[1])/(2.0*h)} else {(&fp[0]-&fm[0])/(2.0*h)};
                for (u,&(i,a)) in pairs.iter().enumerate() {
                    hessian[(u,v)]=(if triplet{2.0}else{4.0})*contract(&response,c,a,i);
                    if u==v {hessian[(u,v)]+=4.0*gaps[u];}
                }
            }
            let asymmetry=(&hessian-hessian.transpose()).norm();
            assert!(asymmetry<2e-5,"complete Fock response Hessian asymmetry {asymmetry:e}");
            let symmetric=(&hessian+hessian.transpose())*0.5;
            let eig=nalgebra::linalg::SymmetricEigen::new(symmetric.clone());
            let idx=(0..m).min_by(|&i,&j|eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j])).unwrap();
            let mode=eig.eigenvectors.column(idx).into_owned();let lambda=eig.eigenvalues[idx];
            let residual=(&symmetric*&mode-&mode*lambda).norm();assert!(residual<1e-9);
            eigs.push((lambda,mode));matrices.push((hessian,asymmetry));
        }
        let lambda=eigs[1].0;let mode=eigs[1].1.as_slice();let mut stencils=Vec::new();
        for h in [0.01,0.005] {
            let mut vals=Vec::new();let mut particle_error=0.0_f64;
            for sign in [-1.0,1.0] {
                let densities=if triplet {
                    vec![rotate(c,&half,&pairs,mode,sign*h,1.0).1,rotate(c,&half,&pairs,mode,-sign*h,1.0).1]
                } else {vec![rotate(c,p,&pairs,mode,sign*h,2.0).1]};
                for d in &densities {
                    let count:f64=d.iter().zip(s.t()).map(|(a,b)|a*b).sum();
                    let expected:f64=state.nel.iter().sum::<f64>()/densities.len() as f64;
                    particle_error=particle_error.max((count-expected).abs());
                }
                assert!(particle_error<1e-8);
                vals.push(calc.evaluate_cpu_density(&densities,&options,CpuDensityRequest::Energy).unwrap().total_energy);
            }
            let curvature=(vals[0]+vals[1]-2.0*total)/(h*h);
            stencils.push(json!({"h":h,"curvature_Ha":curvature,"minus_delta_Ha":vals[0]-total,"plus_delta_Ha":vals[1]-total,"particle_error":particle_error}));
        }
        let curvature=stencils[1]["curvature_Ha"].as_f64().unwrap();
        let step_error=(stencils[0]["curvature_Ha"].as_f64().unwrap()-curvature).abs()/3.0;
        assert!((curvature-lambda).abs()<2e-5+4.0*step_error,"orbital Hessian disagrees with independent energy curvature: {curvature} vs {lambda}");
        sectors.push(json!({"sector":if triplet{"opposite_spin"}else{"charge"},"dimension":m,
            "min_eigenvalues_Ha":[eigs[0].0,lambda],"hessian_step_error":(&matrices[0].0-&matrices[1].0).norm(),
            "asymmetry":[matrices[0].1,matrices[1].1],"negative_mode_confirmed":lambda< -1e-5 && curvature< -1e-5,
            "energy_stencils":stencils,"mode":mode}));
    }
    json!({"status":"executed_coupled_frontier_hessian","stability_certified":false,"metric_error":metric_error,
        "center_energy_error_Ha":center.total_energy-total,"pairs":pairs,"sectors":sectors,
        "omitted":"remaining orbital subspace and complex rotations; positive subspace eigenvalues do not prove full stability"})
}

/// Coupled unrestricted alpha/beta frontier check after spin-mode recovery.
/// Positive curvature is limited to this declared subspace.
pub fn probe_unrestricted(calc:&GxtbCalculation,state:&ElectronicState,total:f64)->Value {
    assert_eq!(state.nspin,2);
    let options=ScfOptions::default();let n=state.density[0].nrows();
    let mut pairs=Vec::new();
    for spin in 0..2 {
        let occ=state.logical_occupation(spin).unwrap();
        let filled:Vec<_>=(0..n).filter(|&i|occ[i]>0.5).rev().take(3).collect();
        let empty:Vec<_>=(0..n).filter(|&i|occ[i]<1e-8).take(3).collect();
        for &i in &filled {for &a in &empty {pairs.push((spin,i,a));}}
    }
    let center=calc.evaluate_cpu_density(&state.density,&options,CpuDensityRequest::EnergyAndFock).unwrap();
    assert!((center.total_energy-total).abs()<1e-8);
    let m=pairs.len();assert!(m>0);
    let gaps:Vec<_>=pairs.iter().map(|&(spin,i,a)| {
        let f=&center.fock.as_ref().unwrap()[spin];let c=&state.coeff[spin];
        contract(f,c,a,a)-contract(f,c,i,i)
    }).collect();
    let mut spectra=Vec::new();let mut matrices=Vec::new();
    for h in [1e-3,5e-4] {
        let mut hessian=DMatrix::<f64>::zeros(m,m);
        for (v,&(spin,j,b)) in pairs.iter().enumerate() {
            let c=&state.coeff[spin];let mut plus=state.density.clone();let mut minus=plus.clone();
            for mu in 0..n {for nu in 0..n {
                let d=h*(c[[mu,j]]*c[[nu,b]]+c[[mu,b]]*c[[nu,j]]);
                plus[spin][[mu,nu]]+=d;minus[spin][[mu,nu]]-=d;
            }}
            let fp=calc.evaluate_cpu_density(&plus,&options,CpuDensityRequest::EnergyAndFock).unwrap().fock.unwrap();
            let fm=calc.evaluate_cpu_density(&minus,&options,CpuDensityRequest::EnergyAndFock).unwrap().fock.unwrap();
            for (u,&(target,i,a)) in pairs.iter().enumerate() {
                let response=(&fp[target]-&fm[target])/(2.0*h);
                hessian[(u,v)]=2.0*contract(&response,&state.coeff[target],a,i);
                if u==v {hessian[(u,v)]+=2.0*gaps[u];}
            }
        }
        let asymmetry=(&hessian-hessian.transpose()).norm();
        assert!(asymmetry<2e-5);
        let symmetric=(&hessian+hessian.transpose())*0.5;
        let eig=nalgebra::linalg::SymmetricEigen::new(symmetric.clone());
        let idx=(0..m).min_by(|&i,&j|eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j])).unwrap();
        let mode=eig.eigenvectors.column(idx).into_owned();let lambda=eig.eigenvalues[idx];
        assert!((&symmetric*&mode-&mode*lambda).norm()<1e-9);
        spectra.push((lambda,mode,asymmetry));matrices.push(hessian);
    }
    let mode=spectra[1].1.as_slice();let mut rows=Vec::new();
    for h in [0.01,0.005] {
        let mut energies=Vec::new();
        for sign in [-1.0,1.0] {
            let mut densities=Vec::new();
            for spin in 0..2 {
                let selected:Vec<_>=pairs.iter().enumerate().filter(|(_,p)|p.0==spin).map(|(u,&(_,i,a))|(u,(i,a))).collect();
                let ids:Vec<_>=selected.iter().map(|&(_,p)|p).collect();
                let direction:Vec<_>=selected.iter().map(|&(u,_)|mode[u]).collect();
                densities.push(rotate(&state.coeff[spin],&state.density[spin],&ids,&direction,sign*h,1.0).1);
            }
            energies.push(calc.evaluate_cpu_density(&densities,&options,CpuDensityRequest::Energy).unwrap().total_energy);
        }
        rows.push(json!({"h":h,"curvature_Ha":(energies[0]+energies[1]-2.0*total)/(h*h),
            "minus_delta_Ha":energies[0]-total,"plus_delta_Ha":energies[1]-total}));
    }
    let curvature=rows[1]["curvature_Ha"].as_f64().unwrap();
    let step=(rows[0]["curvature_Ha"].as_f64().unwrap()-curvature).abs()/3.0;
    let lambda=spectra[1].0;
    assert!((curvature-lambda).abs()<2e-5+4.0*step);
    json!({"status":"executed_coupled_unrestricted_frontier","stability_certified":false,"dimension":m,
        "min_eigenvalues_Ha":[spectra[0].0,lambda],"negative_mode_confirmed":lambda< -1e-5 && curvature< -1e-5,
        "asymmetry":[spectra[0].2,spectra[1].2],"hessian_step_error":(&matrices[0]-&matrices[1]).norm(),
        "energy_stencils":rows,"pairs":pairs,"omitted":"remaining real orbital directions and complex/noncollinear spin space"})
}

/// Construct a coherent same-N_alpha/N_beta seed only after a negative spin mode
/// has passed independent energy stencils. Candidate acceptance remains separate.
pub fn spin_seed(calc:&GxtbCalculation,state:&ElectronicState,total:f64,report:&Value)->Option<(ElectronicState,f64)> {
    let sector=report.get("sectors")?.as_array()?.iter().find(|r|r["sector"]=="opposite_spin" && r["negative_mode_confirmed"]==true)?;
    let pairs:Vec<(usize,usize)>=report["pairs"].as_array()?.iter().map(|p|(p[0].as_u64().unwrap() as usize,p[1].as_u64().unwrap() as usize)).collect();
    let mode:Vec<f64>=sector["mode"].as_array()?.iter().map(|x|x.as_f64().unwrap()).collect();
    let half=&state.density[0]*0.5;let mut best=None;let mut energy=total;
    for angle in [0.1,0.3] {
        let (ca,pa)=rotate(&state.coeff[0],&half,&pairs,&mode,angle,1.0);
        let (cb,pb)=rotate(&state.coeff[0],&half,&pairs,&mode,-angle,1.0);
        let evaluated=calc.evaluate_cpu_density(&[pa,pb],&ScfOptions::default(),CpuDensityRequest::Energy).unwrap();
        if evaluated.total_energy<energy-1e-10 {
            energy=evaluated.total_energy;
            let mut seed=evaluated.state;
            seed.coeff=vec![ca,cb];seed.emo=vec![state.emo[0].clone();2];
            seed.focc=state.focc.clone();seed.nel=state.nel.clone();seed.nocc=state.nocc;seed.kt=0.0;
            assert_eq!(seed.nspin,2);
            best=Some((seed,energy));
        }
    }
    best
}

#[test]
fn sequential_rotations_preserve_metric_and_occupations() {
    let c=Array2::eye(4);let p=ndarray::Array2::from_diag(&ndarray::array![2.0,2.0,0.0,0.0]);
    let (cc,pp)=rotate(&c,&p,&[(0,2),(0,3),(1,2)],&[0.5,-0.4,0.3],0.2,2.0);
    let reconstructed=cc.dot(&p).dot(&cc.t());
    assert!(pp.iter().zip(&reconstructed).all(|(a,b)|(a-b).abs()<1e-14));
    let trace:f64=pp.diag().sum();assert!((trace-4.0).abs()<1e-14);
    assert!((&pp.dot(&pp)-&pp*2.0).iter().all(|v|v.abs()<1e-14));
}
