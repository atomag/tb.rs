//! Public regression for preserving the full D4 matrix-vector product across
//! potential and energy calls.

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array1;

use tb::container::ContainerCache;
use tb::context::Context;
use tb::disp::d4::{D4Dispersion, DispersionCache};
use tb::disp::r#type::DispersionType;
use tb::wavefunction::Wavefunction;

fn water() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.81, 0.0, 0.0),
            Point3::new(-0.48, 1.75, 0.0),
        ],
    )
    .expect("water fixture")
}

#[test]
fn energy_preserves_full_vvec_after_potential() {
    let structure = water();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let context = Context::default();
    let mut wavefunction = Wavefunction::default();
    wavefunction.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];
    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache)
        .expect("initialize D4 cache");

    d4.get_potential(&context, &structure, &mut cache, &wavefunction)
        .expect("D4 potential");
    let vvec_after_potential = cache
        .raw
        .as_mut()
        .and_then(|raw| raw.downcast_mut::<DispersionCache>())
        .and_then(|cache| cache.vvec.clone())
        .expect("full vvec after potential");

    d4.get_energy(&context, &structure, &mut cache, &wavefunction)
        .expect("D4 energy");
    let vvec_after_energy = cache
        .raw
        .as_mut()
        .and_then(|raw| raw.downcast_mut::<DispersionCache>())
        .and_then(|cache| cache.vvec.clone())
        .expect("full vvec after energy");

    assert!(
        vvec_after_potential
            .iter()
            .zip(vvec_after_energy.iter())
            .all(|(lhs, rhs)| (lhs - rhs).abs() < 1.0e-15),
        "energy must reuse the cached full D*g product"
    );
}
