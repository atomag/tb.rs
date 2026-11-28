use super::*;
use mctc::io::Element;
use nalgebra::{Point3, Rotation3};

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
fn transverse_density_and_geometry_response_obey_exact_identities() {
    let structure = system();
    let exchange = prepared(&structure, &[-0.2, 0.1, 0.15]);
    let density = density(exchange.nao);
    let direction: Vec<_> = (0..2)
        .map(|spin| {
            Array2::from_shape_fn(density[spin].dim(), |(i, j)| {
                0.03 * ((i + j + spin + 2) as f64).cos()
            })
        })
        .collect();
    let combined: Vec<_> = density.iter().zip(&direction).map(|(p, d)| p + d).collect();
    for direct_completion in [false, true] {
        let term = exchange.clone().with_direct_completion(direct_completion);
        let mut fock = vec![Array2::zeros(density[0].dim()); 2];
        term.add_fock(&density, &mut fock).unwrap();
        let expected = fock
            .iter()
            .zip(&direction)
            .map(|(f, d)| (f * d).sum())
            .sum::<f64>();
        let cross = term.energy(&combined).unwrap()
            - term.energy(&density).unwrap()
            - term.energy(&direction).unwrap();
        assert!(expected.abs() > 1e-5);
        assert!((cross - expected).abs() < 1e-12);
        let (gradient, strain, charge) = term.derivatives(&density).unwrap();
        assert!(gradient.iter().any(|g| g.abs() > 1e-5));
        assert!(charge.iter().any(|q| q.abs() > 1e-5));
        for a in 0..3 {
            assert!(gradient.column(a).sum().abs() < 1e-13);
            for b in 0..3 {
                let virial: f64 = structure
                    .positions
                    .iter()
                    .enumerate()
                    .map(|(atom, position)| gradient[[atom, a]] * position[b])
                    .sum();
                assert!((virial - strain[[a, b]]).abs() < 1e-13);
            }
        }
    }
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
