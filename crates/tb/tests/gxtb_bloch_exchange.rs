//! Complex two-momentum tests for the existing finite-WS MFX functional.
//! The four-index scalar oracle is independent of the matrix Fock contraction.
#![cfg(feature = "gxtb-audit")]
#[path = "support/gxtb_bloch_exchange.rs"]
mod bloch;
use bloch::{Blocks, Grid, C};
use nalgebra::{DMatrix, DVector, linalg::SymmetricEigen};
use ndarray::Array2;
use serde_json::json;
use tb::audit::exchange::{mfx_energy_from_fock, mfx_fock_matrix_compact};

fn maxerr(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}
fn pair(a: &Array2<f64>, b: &Array2<f64>) -> f64 { (a * &b.t()).sum() }

fn fixture(mesh: [usize; 3]) -> (Grid, Array2<f64>, Array2<f64>, Array2<f64>) {
    let nc = mesh.iter().product::<usize>();
    let grid = Grid::new(mesh, (0..nc).map(|r| vec![2*r, 2*r+1]).collect());
    let n = nc*2;
    let field = |gamma: bool| Array2::from_shape_fn((n, n), |(i, j)| {
        let r = grid.difference(j/2, i/2);
        let reverse = grid.difference(i/2, j/2);
        let raw = |r: usize, i: usize, j: usize| {
            let oscillation = ((1 + r*7 + i*3 + j*11) as f64).sin();
            if gamma { 0.2 + 0.07*oscillation }
            else { 0.025*oscillation / nc as f64 }
        };
        let x = 0.5*(raw(r,i%2,j%2)+raw(reverse,j%2,i%2));
        if i == j { x + if gamma { 0.5 } else { 1.0 } } else { x }
    });
    let s = field(false);
    let gamma = field(true);
    let p = Array2::from_shape_fn((n,n), |(i,j)| {
        let a = 0.02*((i+j+1) as f64).cos();
        if i == j { a + 0.5 + 0.2*(i as f64).sin().powi(2) } else { a }
    });
    (grid,s,p,gamma)
}

/// SI148 with the closed-shell factor -1/4; divide extensive energy by N.
fn four_index_energy(s: &Array2<f64>, p: &Array2<f64>, g: &Array2<f64>, cells: usize) -> f64 {
    let n = s.nrows();
    let mut energy = 0.0;
    for mu in 0..n { for nu in 0..n { for la in 0..n { for ka in 0..n {
        let eri = 0.25*s[[mu,la]]*s[[ka,nu]]
            *(g[[mu,ka]]+g[[mu,nu]]+g[[la,ka]]+g[[la,nu]]);
        energy -= 0.25*p[[nu,mu]]*p[[la,ka]]*eri;
    }}}}
    energy/cells as f64
}

fn hermitian_error(p: &Blocks, nc: usize) -> f64 {
    let mut error = 0.0_f64;
    for k in 0..nc { for l in 0..nc {
        for ((i,j),v) in p[k*nc+l].indexed_iter() {
            error = error.max((*v-p[l*nc+k][[j,i]].conj()).norm());
        }
    }}
    error
}

#[test]
fn two_k_mfx_matches_four_index_scalar_fock_and_hessian() {
    for mesh in [[3,1,1],[3,2,1],[2,3,2]] {
        let (grid,s,p,g) = fixture(mesh);
        let n = p.nrows();
        let sk = grid.to_two_k(&s);
        let pk = grid.to_two_k(&p);
        let gh = grid.kernel(&g);
        assert!(grid.diagonal(&sk,1e-12).is_ok());
        assert!(grid.diagonal(&pk,1e-12).is_err());
        assert!(pk.iter().flat_map(|a|a.iter()).any(|v|v.im.abs()>1e-3));
        assert!(maxerr(&grid.to_real(&pk),&p)<1e-13);
        let fk = grid.mfx(&sk,&pk,&gh);
        assert!(hermitian_error(&fk,grid.count)<1e-12);
        let actual = mfx_fock_matrix_compact(s.view(),p.view(),g.view()).unwrap();
        let error = maxerr(&grid.to_real(&fk),&actual);
        assert!(error<1e-12,"two-k Fock error {error:e}");
        let scalar = four_index_energy(&s,&p,&g,grid.count);
        let energy = 0.5*grid.trace_pair(&pk,&fk);
        assert!((scalar-energy).abs()<1e-12);
        assert!((mfx_energy_from_fock(actual.view(),p.view()).unwrap()/grid.count as f64-energy).abs()<1e-12);

        let mut delta = Array2::from_shape_fn((n,n), |(i,j)| 0.03*((i+j*3+1) as f64).cos());
        delta = (&delta+&delta.t())*0.5;
        let shift = pair(&delta,&s)/s.diag().sum();
        for i in 0..n { delta[[i,i]]-=shift; }
        assert!(pair(&delta,&s).abs()<1e-12);
        let dk = grid.to_two_k(&delta);
        let df = grid.mfx(&sk,&dk,&gh);
        let first = grid.trace_pair(&dk,&fk);
        let second = grid.trace_pair(&dk,&df);
        let mut worst_first = 0.0_f64;
        let mut worst_second = 0.0_f64;
        for h in [1e-3_f64,5e-4] {
            let ep = four_index_energy(&s,&(&p+&delta*h),&g,grid.count);
            let em = four_index_energy(&s,&(&p-&delta*h),&g,grid.count);
            worst_first = worst_first.max(((ep-em)/(2.0*h)-first).abs());
            worst_second = worst_second.max(((ep+em-2.0*scalar)/(h*h)-second).abs());
        }
        assert!(worst_first<1e-9 && worst_second<1e-7);
        let half: Blocks = pk.iter().map(|a|a*C::new(0.5,0.0)).collect();
        let spin_fock: Blocks = grid.mfx(&sk,&half,&gh).iter().map(|a|a*C::new(2.0,0.0)).collect();
        let unrestricted = 2.0*0.5*grid.trace_pair(&half,&spin_fock);
        assert!((unrestricted-energy).abs()<1e-12);
        println!("BLOCH_EXCHANGE {}",json!({"mesh":mesh,"fock_error_Ha":error,
            "energy_error_Ha_per_cell":energy-scalar,"first_derivative_error":worst_first,
            "second_derivative_error":worst_second,"spin_error":unrestricted-energy,
            "retains_two_k":true,"scope":"finite-BvK MFX; no bulk or combined-local acceptance"}));
    }
}

#[test]
fn dropping_offdiagonal_momenta_changes_the_state_and_exchange() {
    let (grid,s,p,g) = fixture([3,2,1]);
    let sk = grid.to_two_k(&s);
    let pk = grid.to_two_k(&p);
    let gh = grid.kernel(&g);
    let mut diagonal = pk.clone();
    for k in 0..grid.count { for l in 0..grid.count {
        if k != l { diagonal[k*grid.count+l].fill(C::new(0.0,0.0)); }
    }}
    assert!(grid.diagonal(&diagonal,1e-12).is_ok());
    let f = grid.mfx(&sk,&pk,&gh);
    let fd = grid.mfx(&sk,&diagonal,&gh);
    let de = 0.5*(grid.trace_pair(&pk,&f)-grid.trace_pair(&diagonal,&fd));
    let density_error = maxerr(&p,&grid.to_real(&diagonal));
    assert!(de.abs()>1e-5 && density_error>0.01);
    println!("BLOCH_PROJECTION {}",json!({"discarded_energy_Ha_per_cell":de,
        "density_abs_error":density_error,"diagonal_only_input_rejected":true}));
}

#[test]
fn two_k_opposite_spin_slater_rotation_preserves_metric_and_curvature() {
    let (grid,s,_,g) = fixture([3,1,1]);
    let n = s.nrows();
    let metric = DMatrix::from_fn(n,n,|i,j|s[[i,j]]);
    let eig = SymmetricEigen::try_new(metric.clone(),1e-15,10000).unwrap();
    assert!(eig.eigenvalues.iter().all(|&x|x>0.5));
    let inverse_root = &eig.eigenvectors*DMatrix::from_diagonal(&DVector::from_iterator(n,
        eig.eigenvalues.iter().map(|x|1.0/x.sqrt())))*eig.eigenvectors.transpose();
    let c = Array2::from_shape_fn((n,n),|(i,j)|inverse_root[(i,j)]);
    let occupation = Array2::from_shape_fn((n,n),|(i,j)|if i==j && i<n/2 {1.0}else{0.0});
    let density = |angle: f64| {
        let mut r = Array2::<f64>::eye(n);
        r[[0,0]]=angle.cos(); r[[n-1,n-1]]=angle.cos();
        r[[0,n-1]]=-angle.sin(); r[[n-1,0]]=angle.sin();
        let u = c.dot(&r);
        assert!(maxerr(&u.t().dot(&s).dot(&u),&Array2::eye(n))<1e-12);
        let p = u.dot(&occupation).dot(&u.t());
        assert!((pair(&p,&s)-(n/2) as f64).abs()<1e-12);
        assert!(maxerr(&p.dot(&s).dot(&p),&p)<1e-12);
        p
    };
    let sk = grid.to_two_k(&s);
    let gh = grid.kernel(&g);
    let energy = |angle: f64, direct: bool| {
        [angle,-angle].into_iter().map(|a| {
            let p = density(a);
            if direct { 2.0*four_index_energy(&s,&p,&g,grid.count) }
            else {
                let pk = grid.to_two_k(&p);
                grid.trace_pair(&pk,&grid.mfx(&sk,&pk,&gh))
            }
        }).sum::<f64>()
    };
    let e0 = energy(0.0,false);
    assert!((e0-energy(0.0,true)).abs()<1e-12);
    for h in [0.02_f64,0.01] {
        let c1 = (energy(h,false)+energy(-h,false)-2.0*e0)/(h*h);
        let c2 = (energy(h,true)+energy(-h,true)-2.0*energy(0.0,true))/(h*h);
        assert!((c1-c2).abs()<1e-9);
        println!("BLOCH_SPIN_CURVATURE {}",json!({"h":h,"curvature_Ha_per_cell":c1,
            "four_index_error":c1-c2,"same_spin_particle_counts":[n/2,n/2]}));
    }
}
