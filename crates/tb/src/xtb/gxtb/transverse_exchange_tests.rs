use super::*;
use mctc::io::{Element,Lattice};
use nalgebra::{Point3,Matrix3,Rotation3};

fn system()->Structure {
    Structure::new(vec![Element::O,Element::H,Element::H],
        vec![Point3::origin(),Point3::new(1.5,0.2,1.1),Point3::new(-1.4,0.4,1.2)]).unwrap()
}
fn prepared(s:&Structure,q:&[f64])->TransverseExchange {
    let b=gxtb_qvszp_basis_table().gxtb_descriptor_basis_set(s,q).unwrap();
    TransverseExchange::new(s,&b,q).unwrap()
}
fn density(n:usize)->Vec<Array2<f64>> {
    (0..2).map(|sp|Array2::from_shape_fn((n,n),|(i,j)|0.04*((i+j+sp+1)as f64).cos()+if i==j {0.7}else{0.0})).collect()
}
#[test]
fn paired_transition_kernel_has_zero_one_electron_self_energy() {
    let s=system();let q=[0.0;3];let raw=prepared(&s,&q);
    let n=raw.nao;
    let orbital:Vec<f64>=(0..n).map(|i|0.2*((i+1) as f64).sin()).collect();
    let p=Array2::from_shape_fn((n,n),|(i,j)|orbital[i]*orbital[j]);
    let density=vec![p,Array2::zeros((n,n))];
    let old=raw.energy(&density).unwrap();
    assert!(old.abs()>1e-6,"one-electron probe must exercise nonzero pair products");
    let paired=raw.with_direct_completion(true);
    let actual=paired.energy(&density).unwrap();
    println!("TRANSVERSE_ONE_ELECTRON {}",serde_json::json!({
        "exchange_only_Ha":old,"paired_Ha":actual,"rank_one":true}));
    assert!(actual.abs()<1e-13,"paired kernel has spurious one-electron energy {actual:e}");
}
#[test]
fn paired_transition_kernel_matches_four_index_contractions() {
    let s=system();let q=[-0.2,0.1,0.15];
    let term=prepared(&s,&q).with_direct_completion(true);let n=term.nao;
    let index=|i:usize,j:usize,k:usize,l:usize|((i*n+j)*n+k)*n+l;
    let mut eri=vec![0.0;n*n*n*n];
    for pair in &term.pairs {
        for i in 0..3 {for k in 0..3 {
            let a=pair.pi[i];let b=pair.si;let c=pair.pi[k];
            let value=pair.j*((if i==k {1.0}else{0.0})-pair.u[i]*pair.u[k]);
            for (u,v,w,x) in [(a,b,c,b),(b,a,c,b),(a,b,b,c),(b,a,b,c)] {
                eri[index(u,v,w,x)]+=value;
            }
        }}
    }
    for channels in [1,2] {
        let full=density(n);let p=if channels==1 {vec![&full[0]+&full[1]]}else{full};
        let spins=if channels==1 {vec![&p[0]*0.5,&p[0]*0.5]}else{p.clone()};
        let total=&spins[0]+&spins[1];
        let mut reference=vec![Array2::<f64>::zeros((n,n));2];
        for spin in 0..2 {for i in 0..n {for j in 0..n {for k in 0..n {for l in 0..n {
            reference[spin][[i,j]]+=total[[k,l]]*eri[index(i,j,k,l)]
                -spins[spin][[k,l]]*eri[index(i,k,j,l)];
        }}}}}
        let energy=0.5*spins.iter().zip(&reference).map(|(d,f)|
            d.iter().zip(f).map(|(x,y)|x*y).sum::<f64>()).sum::<f64>();
        assert!((term.energy(&p).unwrap()-energy).abs()<1e-12);
        let mut f=vec![Array2::zeros((n,n));channels];term.add_fock(&p,&mut f).unwrap();
        for spin in 0..channels {
            assert!(f[spin].iter().zip(&reference[spin]).all(|(a,b)|(a-b).abs()<1e-12));
        }
    }
}

#[test]
fn paired_transition_kernel_geometry_charge_and_density_derivatives() {
    let s=system();let q=[-0.2,0.1,0.15];
    let build=|s:&Structure,q:&[f64]|prepared(s,q).with_direct_completion(true);
    let term=build(&s,&q);let p=density(term.nao);let e=term.energy(&p).unwrap();
    let mut f=vec![Array2::zeros(p[0].dim());2];term.add_fock(&p,&mut f).unwrap();
    let (gradient,_,charge)=term.derivatives(&p).unwrap();
    let d=Array2::from_shape_fn(p[0].dim(),|(i,j)|0.03*((i+j+2) as f64).cos());
    let mut maxf=0.0_f64;let mut maxg=0.0_f64;let mut maxq=0.0_f64;
    for h in [2e-4,1e-4] {
        for spin in 0..2 {
            let mut pp=p.clone();let mut pm=p.clone();pp[spin]+=&(&d*h);pm[spin]-=&(&d*h);
            let ep=term.energy(&pp).unwrap();let em=term.energy(&pm).unwrap();
            let analytic=f[spin].iter().zip(&d).map(|(a,b)|a*b).sum::<f64>();
            maxf=maxf.max(((ep-em)/(2.0*h)-analytic).abs());
            let mut fp=vec![Array2::zeros(p[0].dim());2];let mut fm=fp.clone();
            term.add_fock(&pp,&mut fp).unwrap();term.add_fock(&pm,&mut fm).unwrap();
            let curvature=fp[spin].iter().zip(&fm[spin]).zip(&d)
                .map(|((a,b),d)|(a-b)*d/(2.0*h)).sum::<f64>();
            assert!(((ep+em-2.0*e)/(h*h)-curvature).abs()<1e-8);
        }
        for atom in 0..3 {for axis in 0..3 {
            let mut sp=s.clone();let mut sm=s.clone();sp.positions[atom][axis]+=h;sm.positions[atom][axis]-=h;
            let fd=(build(&sp,&q).energy(&p).unwrap()-build(&sm,&q).energy(&p).unwrap())/(2.0*h);
            maxg=maxg.max((fd-gradient[[atom,axis]]).abs());
        }}
        for atom in 0..3 {
            let mut qp=q;let mut qm=q;qp[atom]+=h;qm[atom]-=h;
            let fd=(build(&s,&qp).energy(&p).unwrap()-build(&s,&qm).energy(&p).unwrap())/(2.0*h);
            maxq=maxq.max((fd-charge[atom]).abs());
        }
    }
    println!("PAIRED_KERNEL_DERIVATIVES {}",serde_json::json!({
        "fock_error":maxf,"geometry_error":maxg,"charge_source_error":maxq}));
    assert!(maxf<1e-10&&maxg<1e-8&&maxq<1e-8);
}

#[test]
fn transverse_density_geometry_and_coefficient_derivatives() {
    let s=system();let q=[-0.2,0.1,0.15];let term=prepared(&s,&q);let p=density(term.nao);
    let e=term.energy(&p).unwrap();assert!(e.abs()>1e-4);
    let (g,_,qa)=term.derivatives(&p).unwrap();let mut f=vec![Array2::zeros(p[0].dim());2];term.add_fock(&p,&mut f).unwrap();
    let d=Array2::from_shape_fn(p[0].dim(),|(i,j)|0.02*((i*j+3)as f64).sin());
    let mut maxg=0.0_f64;let mut maxq=0.0_f64;
    for h in [2e-4,1e-4] {
        for sp in 0..2 {
            let mut plus=p.clone();let mut minus=p.clone();plus[sp]+=&(&d*h);minus[sp]-=&(&d*h);
            let ep=term.energy(&plus).unwrap();let em=term.energy(&minus).unwrap();
            let fa=f[sp].iter().zip(&d).map(|(a,b)|a*b).sum::<f64>();
            assert!(((ep-em)/(2.0*h)-fa).abs()<1e-10);
            let mut fp=vec![Array2::zeros(p[0].dim());2];let mut fm=fp.clone();
            term.add_fock(&plus,&mut fp).unwrap();term.add_fock(&minus,&mut fm).unwrap();
            let curv=fp[sp].iter().zip(&fm[sp]).zip(&d).map(|((a,b),d)|(a-b)*d/(2.0*h)).sum::<f64>();
            assert!(((ep+em-2.0*e)/(h*h)-curv).abs()<1e-8);
        }
        for atom in 0..3 {for axis in 0..3 {
            let mut sp=s.clone();let mut sm=s.clone();sp.positions[atom][axis]+=h;sm.positions[atom][axis]-=h;
            let fd=(prepared(&sp,&q).energy(&p).unwrap()-prepared(&sm,&q).energy(&p).unwrap())/(2.0*h);
            maxg=maxg.max((fd-g[[atom,axis]]).abs());assert!((fd-g[[atom,axis]]).abs()<1e-8);
        }}
        for atom in 0..3 {
            let mut qp=q;let mut qm=q;qp[atom]+=h;qm[atom]-=h;
            let fd=(prepared(&s,&qp).energy(&p).unwrap()-prepared(&s,&qm).energy(&p).unwrap())/(2.0*h);
            maxq=maxq.max((fd-qa[atom]).abs());assert!((fd-qa[atom]).abs()<1e-8);
        }
    }
    println!("TRANSVERSE_CORE {}",serde_json::json!({"gradient_error_Ha_per_Bohr":maxg,"qeff_error_Ha":maxq,"energy_Ha":e}));
}
#[test]
fn transverse_spin_rotation_and_invalid_inputs() {
    let s=system();let q=[0.0;3];let term=prepared(&s,&q);let p=density(term.nao);
    let total=&p[0]+&p[1];let restricted=vec![total.clone()];let unrestricted=vec![&total*0.5,&total*0.5];
    assert!((term.energy(&restricted).unwrap()-term.energy(&unrestricted).unwrap()).abs()<1e-14);
    let r=Rotation3::from_euler_angles(0.21,-0.37,0.45);let mut rotated=s.clone();
    for v in &mut rotated.positions {*v=r*(*v);}
    let mut u=Array2::<f64>::eye(term.nao);let order=[1,2,0];
    for i in 0..3 {for j in 0..3 {u[[1+i,1+j]]=r.matrix()[(order[i],order[j])];}}
    let pr:Vec<_>=p.iter().map(|p|u.dot(p).dot(&u.t())).collect();
    let er=prepared(&rotated,&q).energy(&pr).unwrap();assert!((er-term.energy(&p).unwrap()).abs()<1e-13);
    assert!(term.energy(&[]).is_err());let mut bad=p.clone();bad[0][[0,0]]=f64::NAN;assert!(term.energy(&bad).is_err());
    assert!(TransverseExchange::new(&s,&gxtb_qvszp_basis_table().gxtb_descriptor_basis_set(&s,&q).unwrap(),&[f64::NAN;3]).is_err());
}
#[test]
fn transverse_periodic_strain_matches_scalar_energy() {
    let mut s=system();s.periodic=PeriodicBoundary::Bulk;s.lattice=Some(Lattice::new(Matrix3::identity()*16.0));
    let q=[0.0;3];let term=prepared(&s,&q);let p=density(term.nao);let (_,sigma,_)=term.derivatives(&p).unwrap();
    let mut max=0.0_f64;
    for (i,j) in [(0,0),(1,2)] {
        let h=1e-4;let mut eps=Matrix3::identity();eps[(i,j)]+=h;let mut epm=Matrix3::identity();epm[(i,j)]-=h;
        let mut plus=s.clone();let mut minus=s.clone();
        for v in &mut plus.positions {*v=Point3::from(eps*v.coords);}
        for v in &mut minus.positions {*v=Point3::from(epm*v.coords);}
        plus.lattice=Some(Lattice::new(eps*s.lattice.as_ref().unwrap().vectors));
        minus.lattice=Some(Lattice::new(epm*s.lattice.as_ref().unwrap().vectors));
        let fd=(prepared(&plus,&q).energy(&p).unwrap()-prepared(&minus,&q).energy(&p).unwrap())/(2.0*h);
        max=max.max((fd-sigma[[i,j]]).abs());assert!((fd-sigma[[i,j]]).abs()<1e-8,"strain {i},{j}: {fd} {}",sigma[[i,j]]);
    }
    println!("TRANSVERSE_STRAIN {}",serde_json::json!({"error_Ha":max,"pair_images":term.pairs.len()}));
}
#[test]
#[ignore="independent full-Gaussian q-vSZP pair-integral oracle"]
fn transverse_matches_independent_gaussian_oracle() {
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/gxtb-anchored-density-20261013");
    let sources:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(root.join("transition-snapshots.json")).unwrap()).unwrap();
    let reference:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(root.join("transverse-results.json")).unwrap()).unwrap();
    let mut maxe=0.0_f64;let mut maxj=0.0_f64;let mut count=0;
    for (row,oracle) in sources.as_array().unwrap().iter().zip(reference["rows"].as_array().unwrap()) {
        let z:Vec<_>=row["atomic_numbers"].as_array().unwrap().iter().map(|v|match v.as_u64().unwrap(){1=>Element::H,3=>Element::Lithium,6=>Element::C,8=>Element::O,_=>panic!("oracle element")}).collect();
        let pos=row["positions_Bohr"].as_array().unwrap().iter().map(|v|Point3::new(v[0].as_f64().unwrap(),v[1].as_f64().unwrap(),v[2].as_f64().unwrap())).collect();
        let mut s=Structure::new(z,pos).unwrap();s.num_unpaired=row["unpaired"].as_u64().unwrap() as usize;
        let labels=if s.natoms==13 {let mut x=vec![0;12];x.push(1);x}else{vec![0;s.natoms]};
        let charges=if s.natoms==13 {vec![0.0,0.0]}else{vec![0.0]};
        let model=crate::xtb::gxtb::Model::from_gxtb_tables_with_eeqbc_fragment(&s,crate::multicharge::EeqbcFragmentSpec::new(labels,charges).unwrap()).unwrap();
        let prep=model.prepare_pre_scf_components_with_gxtb_defaults(&s,0.0).unwrap();
        let term=TransverseExchange::new(&s,&prep.acp_basis,prep.state.qvszp_effective_charges()).unwrap();
        let p:Vec<_>=row["density"].as_array().unwrap().iter().map(|p|Array2::from_shape_fn((term.nao,term.nao),|(i,j)|p[i][j].as_f64().unwrap())).collect();
        let err=(term.energy(&p).unwrap()-oracle["correction_Ha"].as_f64().unwrap()).abs();maxe=maxe.max(err);assert!(err<1e-11);
        for pair in &term.pairs {
            let other=oracle["pairs"].as_array().unwrap().iter().find(|v|v["p_atom"].as_u64()==Some(pair.a as u64)&&v["s_atom"].as_u64()==Some(pair.b as u64)).unwrap();
            let err=(pair.j-other["integral_Ha"].as_f64().unwrap()).abs();maxj=maxj.max(err);assert!(err<1e-11);count+=1;
        }
    }
    println!("TRANSVERSE_ORACLE {}",serde_json::json!({"pair_count":count,"energy_error_Ha":maxe,"integral_error_Ha":maxj}));
}
