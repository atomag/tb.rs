//! Physical finite-supercell BO contract. No SCF or voltage acceptance implied.
//! Radial source: named released get_gbocorr_0d; KFOCK BO source is -4 B o SP.
//! E_BO = nspin/2 sum_ij B_ij (SP)_ij (SP)_ji for each density channel.
#![cfg(feature = "gxtb-audit")]
use mctc::io::{read_poscar, CoordinateUnit, Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
use ndarray::{Array1, Array2};
use std::{fs::File, path::PathBuf};
use tb::audit::exchange::*;
use tb::basis::BasisSet;
use tb::xtb::gxtb::GxtbPeriodicSampling;

fn phase(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives").join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}
fn skew() -> Structure {
    Structure::new(vec![Element::Lithium, Element::C],
        vec![Point3::new(0.3, 0.5, 0.9), Point3::new(8.7, 1.3, 4.2)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::new(10., 2.1, 0.4, 0., 11., 0.7, 0., 0., 13.)), PeriodicBoundary::Bulk)
}
fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 { a.iter().zip(b).map(|(x,y)|x*y).sum() }
fn err(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(x,y)|(x-y).abs()).fold(0., f64::max)
}
fn ao_bo(b: &BasisSet, k: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((b.nao,b.nao), |(i,j)| k[[b.sh2at[b.ao2sh[i]],b.sh2at[b.ao2sh[j]]]])
}
// Independent index loops, with no call into the KFOCK matrix algebra.
fn oracle(s: &Array2<f64>, p: &Array2<f64>, k: &Array2<f64>, nspin: usize) -> (f64, Array2<f64>) {
    let n=s.nrows();
    let mut sp=Array2::<f64>::zeros((n,n));
    for i in 0..n { for j in 0..n { for l in 0..n { sp[[i,j]]+=s[[i,l]]*p[[l,j]]; } } }
    let mut e=0.;
    let mut f=Array2::<f64>::zeros((n,n));
    for i in 0..n { for j in 0..n {
        e+=0.5*nspin as f64*k[[i,j]]*sp[[i,j]]*sp[[j,i]];
        for l in 0..n {
            f[[i,j]]+=0.5*nspin as f64*(k[[i,l]]*sp[[i,l]]*s[[l,j]]+s[[i,l]]*k[[l,j]]*sp[[j,l]]);
        }
    } }
    (e,f)
}

#[test]
fn ws_bo_localized_band_and_nonzero_bond_limits() {
    for name in ["graphite","liBcc","lic6","lic12"] {
        let s=phase(name); let b=BasisSet::new_gfn2(&s).unwrap();
        let k=gxtb_bocorr_wigner_seitz(&s,None).unwrap().0;
        assert!(k.diag().iter().all(|&v|v==0.));
        let kao=ao_bo(&b,&k); let overlap=Array2::eye(b.nao);
        let p=Array2::from_diag(&Array1::from_shape_fn(b.nao,|i| {
            let a=b.sh2at[b.ao2sh[i]];
            if s.elements[a]==Element::C || i==b.iao_sh[b.ish_at[a]] {1.} else {0.}
        }));
        if name=="graphite" {
            let raw=gxtb_bocorr_untruncated_lattice_sum(&s,None).unwrap().0;
            let (raw_e,_)=oracle(&overlap,&p,&ao_bo(&b,&raw),1);
            assert!(raw_e.abs()>1e-3,"historical BO alias control is vacuous");
            println!("BO_HISTORICAL localized_self_alias_Ha_per_C={}",raw_e/s.natoms as f64);
        }
        let (e,f)=oracle(&overlap,&p,&kao,1);
        assert_eq!(e,0.); assert!(f.iter().all(|&x|x==0.));
        println!("BO_LIMIT {name} energy={e:e} max_fock={:e}",f.iter().map(|x|x.abs()).fold(0.,f64::max));
    }
    // A real local bond carries BO energy; zeroing every BO coefficient fails.
    let s=skew(); let b=BasisSet::new_gfn2(&s).unwrap();
    let k=gxtb_bocorr_wigner_seitz(&s,None).unwrap().0;
    let mut p=Array2::<f64>::zeros((b.nao,b.nao));
    let j=b.iao_sh[b.ish_at[1]];
    for (i,l) in [(0,0),(0,j),(j,0),(j,j)] { p[[i,l]]=1.; }
    let (e,_)=oracle(&Array2::eye(b.nao),&p,&ao_bo(&b,&k),1);
    assert!(k[[0,1]].abs()>1e-7); assert!((e-k[[0,1]]).abs()<1e-14);
}

#[test]
fn ws_bo_nonorthogonal_index_oracle_matches_live_kfock_and_spin_derivative() {
    let s=skew(); let b=BasisSet::new_gfn2(&s).unwrap(); let n=b.nao;
    let overlap=Array2::from_shape_fn((n,n),|(i,j)|if i==j{1.}else{0.02*((i+j+1)as f64).sin()});
    let p=Array2::from_shape_fn((n,n),|(i,j)|if i==j{0.6}else{0.02*((i+j+3)as f64).cos()});
    let d=Array2::from_shape_fn((n,n),|(i,j)|0.03*((i+j+2)as f64).sin());
    let mut scales=GxtbKfockLocalCorrectionScales::from_gxtb_tables(&s,&b).unwrap();
    scales.atom_bond_order_damping_matrix=gxtb_bocorr_wigner_seitz(&s,None).unwrap().0;
    let k=ao_bo(&b,&scales.atom_bond_order_damping_matrix);
    let full=GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&s,&b,Array1::zeros(b.nsh).view()).unwrap()
        .with_local_correction_scales_for_audit(scales.clone());
    scales.atom_bond_order_damping_matrix.fill(0.);
    let zero=full.clone().with_local_correction_scales_for_audit(scales);
    let mut worst=0.0_f64;
    for spin in [1,2] {
        let f=full.fock_matrix_for_density_with_nspin(&s,&b,overlap.view(),p.view(),spin).unwrap()
            -zero.fock_matrix_for_density_with_nspin(&s,&b,overlap.view(),p.view(),spin).unwrap();
        let (e,reference)=oracle(&overlap,&p,&k,spin);
        worst=worst.max(err(&f,&reference));
        assert!(err(&f,&reference)<2e-12,"BO Fock index error {}",err(&f,&reference));
        assert!((mfx_energy_from_fock(f.view(),p.view()).unwrap()-e).abs()<2e-12);
        for h in [1e-4,5e-5] {
            let ep=oracle(&overlap,&(&p+&(&d*h)),&k,spin).0;
            let em=oracle(&overlap,&(&p-&(&d*h)),&k,spin).0;
            assert!(((ep-em)/(2.*h)-dot(&d,&f)).abs()<2e-10);
        }
    }
    println!("BO_INDEX_ORACLE max_fock_error_Ha={worst:e}");
}

#[test]
fn ws_bo_geometry_finite_limit_lattice_and_invalid_inputs() {
    let s=skew(); let w=ndarray::array![[0.3,0.7],[-0.2,0.4]];
    let (k,g,sigma)=gxtb_bocorr_wigner_seitz(&s,Some(w.view())).unwrap();
    assert_eq!(k,gxtb_bocorr_wigner_seitz(&s,None).unwrap().0);
    let scalar=|s:&Structure|dot(&gxtb_bocorr_wigner_seitz(s,None).unwrap().0,&w);
    let mut worst=0.0_f64;
    for h in [1e-4,5e-5] {
        for i in 0..2 { for a in 0..3 {
            let mut p=s.clone();let mut m=s.clone();p.positions[i][a]+=h;m.positions[i][a]-=h;
            worst=worst.max(((scalar(&p)-scalar(&m))/(2.*h)-g[[i,a]]).abs());
        } }
        for a in 0..3 { for b in 0..3 {
            let deform=|sign:f64| { let mut f=Matrix3::identity();f[(a,b)]+=sign*h;
                let mut t=s.clone();for r in &mut t.positions {r.coords=f*r.coords;}
                t.lattice=Some(Lattice::new(f*s.lattice.as_ref().unwrap().vectors)); t };
            worst=worst.max(((scalar(&deform(1.))-scalar(&deform(-1.)))/(2.*h)-sigma[[a,b]]).abs());
        } }
    }
    assert!(worst<2e-8,"BO geometry derivative {worst:e}");
    let mut translated=s.clone();translated.positions[1].coords+=s.lattice.as_ref().unwrap().vectors*Vector3::new(3.,-2.,1.);
    assert!((scalar(&translated)-scalar(&s)).abs()<1e-12);
    let mut relabeled=s.clone();relabeled.lattice=Some(Lattice::new(s.lattice.as_ref().unwrap().vectors*Matrix3::new(1.,2.,0.,0.,1.,1.,0.,0.,1.)));
    assert!((scalar(&relabeled)-scalar(&s)).abs()<1e-12);
    let mut finite=s.clone();finite.lattice=Some(Lattice::new(Matrix3::identity()*100.));
    let large=gxtb_bocorr_wigner_seitz(&finite,None).unwrap().0;
    finite.periodic=PeriodicBoundary::None;finite.lattice=None;
    assert!(err(&large,&gxtb_bocorr_damping_matrix_from_tables(&finite).unwrap())<1e-14);
    assert!(gxtb_bocorr_wigner_seitz(&s,Some(Array2::zeros((3,3)).view())).is_err());
    assert!(gxtb_bocorr_wigner_seitz(&s,Some(Array2::from_elem((2,2),f64::NAN).view())).is_err());
    let mut bad=s.clone();bad.positions[1]=bad.positions[0];assert!(gxtb_bocorr_wigner_seitz(&bad,None).is_err());
    println!("BO_GEOMETRY max_force_or_strain_error={worst:e}");
}

#[test]
fn ws_bo_graphite_equal_images_are_one_coefficient_and_resolved_bonds_survive() {
    let primitive=phase("graphite");
    for mesh in [[1,1,1],[2,2,1]] {
        let grid=GxtbPeriodicSampling::new(&primitive,mesh,0,128).unwrap();let s=grid.supercell();
        let l=s.lattice.as_ref().unwrap().vectors;
        let k=gxtb_bocorr_wigner_seitz(s,None).unwrap().0;
        let params=gxtb_mfx_atom_parameters_from_tables(s).unwrap();
        let strengths=gxtb_bocorr_pair_strength_from_atom_parameters(&params).unwrap();
        let radii=gxtb_bocorr_pair_radius_from_atom_parameters(&params).unwrap();
        let refs=gxtb_mfx_reference_distances_from_tables(s).unwrap();
        let mut resolved_bonds=vec![0;s.natoms];let mut multiple=0;
        for i in 0..s.natoms { for j in 0..i {
            let delta=s.positions[i]-s.positions[j];let mut best=f64::INFINITY;let mut ties=0;
            for x in -3..=3 {for y in -3..=3 {for z in -3..=3 {
                let r=(delta+l*Vector3::new(x as f64,y as f64,z as f64)).norm();
                if r<best-1e-9 {best=r;ties=1;} else if (r-best).abs()<1e-9 {ties+=1;}
            }}}
            let scalar=0.5*strengths[[i,j]]*libm::erfc(1.889_726_124_620_440_4/refs[[i,j]]*(best-radii[[i,j]]));
            assert!((k[[i,j]]-scalar).abs()<1e-13);
            if best<2.8 {resolved_bonds[i]+=1;resolved_bonds[j]+=1;if ties>1 {multiple+=1;}}
        } }
        if mesh==[1,1,1] {assert!(multiple>0);} else {assert!(resolved_bonds.iter().all(|&n|n==3));}
        println!("BO_BONDS mesh={mesh:?} resolved={resolved_bonds:?} aliased_nearest_pairs={multiple}");
    }
}
