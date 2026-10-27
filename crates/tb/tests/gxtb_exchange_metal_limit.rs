//! Image-resolved thermodynamic reference for a declared one-dimensional band.
//! This isolates quadrature from interaction support. It is not a graphite model.
//! S=I, one active orbital/cell, dispersion -2t cos(k), one electron/cell.
//! P(R)=2 sin(pi R/2)/(pi R); the RHF exchange is -1/4 sum_R gamma(R) P(R)^2.
#![cfg(feature = "gxtb-audit")]
use std::{fs::File,path::PathBuf};
use ndarray::Array2;
use mctc::io::{read_poscar,CoordinateUnit};
use serde_json::json;
use tb::audit::exchange::{gxtb_mfx_reference_distances_from_tables,gxtb_mfx_shell_hardness,
    gxtb_mfx_effective_pair_hardness,mfx_screened_gamma_from_effective_hardness,
    mfx_fock_matrix_compact,mfx_energy_from_fock};
use tb::xtb::gxtb::exchange::mulliken::Kernel;

#[test]
fn metallic_band_ws_sampling_converges_to_image_resolved_exchange() {
    let path=PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/graphite.poscar");
    let structure=read_poscar(File::open(path).unwrap(),CoordinateUnit::Angstrom).unwrap();
    let r0=gxtb_mfx_reference_distances_from_tables(&structure).unwrap()[[0,0]];
    let u=gxtb_mfx_shell_hardness(6,1).unwrap();
    let effective=gxtb_mfx_effective_pair_hardness(u,u,1.0,1,1,false).unwrap();
    let onsite=gxtb_mfx_effective_pair_hardness(u,u,1.0,1,1,true).unwrap();
    let kernel=Kernel::gxtb_2025_defaults();
    let spacing=2.68_f64; // Declared model lattice constant, in Bohr.
    let beta=kernel.screening_intercept+kernel.screening_reference_distance_slope*r0;
    assert!(beta<0.0 && effective>0.0);
    let gamma=|r:i32|mfx_screened_gamma_from_effective_hardness(
        r.unsigned_abs() as f64*spacing,r0,if r==0 {onsite}else{effective},kernel).unwrap();
    let exact_p=|r:i32|if r==0 {1.0} else {
        2.0*(std::f64::consts::FRAC_PI_2*r as f64).sin()/(std::f64::consts::PI*r as f64)
    };
    let exact=|cut:i32| -0.25*(-cut..=cut).map(|r|gamma(r)*exact_p(r).powi(2)).sum::<f64>();
    let reference=exact(256);
    // gamma(R)<=U exp(beta |R| a), |P(R)|<=1, including the full omitted tail.
    let tail_bound=0.5*effective*(beta*spacing*257.0).exp()/(1.0-(beta*spacing).exp());
    assert!(tail_bound<1e-14 && (reference-exact(512)).abs()<1e-14);
    let mut rows=Vec::new();
    let mut previous_error=f64::INFINITY;
    for cells in [6_usize,10,18,34,66] {
        // N=4m+2 keeps both Fermi points strictly between grid points.
        let kpoints:Vec<_>=(0..cells).map(|j|std::f64::consts::TAU*j as f64/cells as f64).collect();
        let occupied:Vec<_>=kpoints.iter().copied().filter(|k|k.cos()>0.0).collect();
        assert_eq!(occupied.len()*2,cells);
        let discrete_p=|r:i32|2.0/cells as f64*occupied.iter().map(|k|(k*r as f64).cos()).sum::<f64>();
        let representative=|r:usize| if r<=cells/2 {r as i32}else{r as i32-cells as i32};
        let coefficients:Vec<_>=(0..cells).map(|r|gamma(representative(r))).collect();
        let p=Array2::from_shape_fn((cells,cells),|(i,j)|discrete_p(j as i32-i as i32));
        assert!((p.diag().sum()-cells as f64).abs()<1e-10);
        let idempotency=&p.dot(&p)-&p*2.0;
        assert!(idempotency.iter().all(|x|x.abs()<1e-10));
        let g=Array2::from_shape_fn((cells,cells),|(i,j)|coefficients[(j+cells-i)%cells]);
        let f=mfx_fock_matrix_compact(Array2::<f64>::eye(cells).view(),p.view(),g.view()).unwrap();
        let energy=mfx_energy_from_fock(f.view(),p.view()).unwrap()/cells as f64;
        let scalar=-0.25*(0..cells).map(|r|coefficients[r]*discrete_p(r as i32).powi(2)).sum::<f64>();
        assert!((energy-scalar).abs()<1e-12);
        // The exact infinite density at the same finite support isolates the
        // boundary truncation. Its difference from E_N isolates density sampling.
        let support_only=-0.25*(0..cells).map(|r|coefficients[r]*exact_p(representative(r)).powi(2)).sum::<f64>();
        // Historical infinite coefficient folding with the coherent finite-grid
        // density is a distinct quadrature; retain it only as a diagnostic.
        let coherent=-0.25*(-256_i32..=256).map(|r|gamma(r)*discrete_p(r).powi(2)).sum::<f64>();
        let error=(energy-reference).abs();
        assert!(error<previous_error,"metallic finite-grid error did not decrease");
        previous_error=error;
        let row=json!({"cells":cells,"ws_Ha_per_cell":energy,"reference_Ha_per_cell":reference,
            "total_error_Ha":energy-reference,"support_error_Ha":support_only-reference,
            "density_sampling_error_Ha":energy-support_only,
            "coherent_infinite_gamma_Ha":coherent,"pure_integer_occupations":true});
        println!("METALLIC_EXCHANGE_LIMIT {row}");rows.push(row);
    }
    let first=rows[0]["total_error_Ha"].as_f64().unwrap().abs();
    assert!(previous_error<first/50.0);
    assert!(rows.last().unwrap()["support_error_Ha"].as_f64().unwrap().abs()<1e-9);
    println!("METALLIC_EXCHANGE_REFERENCE {}",json!({"tail_bound_Ha":tail_bound,
        "beta_inverse_Bohr":beta,"lattice_spacing_Bohr":spacing,"reference_Ha":reference,
        "central_hardness_Ha":onsite,"offsite_hardness_Ha":effective,
        "scope":"analytic 1D half-filled band with the unchanged C-p radial kernel; no 3D phase or voltage acceptance"}));
}
