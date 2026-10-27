use super::*;
use dftd4::webgpu::EeqGpuD4;
use nalgebra::Matrix3;
fn cell() -> Structure {
    Structure::new(
        vec![Element::Carbon, Element::Oxygen, Element::Hydrogen],
        vec![
            Point3::new(0.3, 0.4, 0.5),
            Point3::new(2.4, 1.1, 0.8),
            Point3::new(1.2, 2.6, 1.3),
        ],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(4.7, 1.0, 0.7, 0.0, 5.3, 0.4, 0.0, 0.0, 6.1)),
        PeriodicBoundary::Bulk,
    )
}
fn options() -> Options {
    let mut o = Options::gfn2();
    o.cutoff = RealspaceCutoff {
        cn: 7.2,
        disp2: 7.0,
        disp3: 5.5,
    };
    o.widths = [1.0, 1.0];
    o
}
#[test]
fn supercell_replication_preserves_energy_and_response_per_cell() {
    let ctx = context();
    let s = cell();
    let q = [0.2, -0.3, 0.1];
    for rev in [false, true] {
        let m: Model = if rev {
            RevD4Model::new(&s).into()
        } else {
            D4Model::new(&s, D4QMod::Eeq).into()
        };
        let mut o = options();
        if rev {
            o.damping = Options::gxtb().damping;
        }
        o.atm_charges = AtmCharges::Provided;
        let mut base = GpuD4::new(ctx.clone(), &s, &m, o, &q).unwrap();
        let original = base.evaluate().unwrap();
        let mut p = s.positions.clone();
        let a = s.lattice.as_ref().unwrap().vectors.column(0).into_owned();
        p.extend(s.positions.iter().map(|v| v + a));
        let mut z = s.elements.clone();
        z.extend_from_slice(&s.elements);
        let mut lattice = s.lattice.as_ref().unwrap().vectors;
        lattice.set_column(0, &(2.0 * a));
        let bigger = Structure::new(z, p)
            .unwrap()
            .with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk);
        let repeated = [q, q].concat();
        let mm: Model = if rev {
            RevD4Model::new(&bigger).into()
        } else {
            D4Model::new(&bigger, D4QMod::Eeq).into()
        };
        let mut pass = GpuD4::new(ctx.clone(), &bigger, &mm, o, &repeated).unwrap();
        let out = pass.evaluate().unwrap();
        close(
            out.energy,
            2.0 * original.energy,
            5e-8,
            "supercell extensive energy",
        );
        for a in 0..3 {
            for b in 0..3 {
                close(
                    out.sigma[a][b],
                    2.0 * original.sigma[a][b],
                    3e-7,
                    "supercell strain",
                );
            }
        }
        for i in 0..6 {
            for a in 0..3 {
                close(
                    out.gradient[i][a],
                    original.gradient[i % 3][a],
                    3e-7,
                    "supercell gradient",
                );
            }
        }
    }
}
#[test]
fn automatic_charge_lifecycle_and_explicit_boundary_errors() {
    let ctx = context();
    let mut s = cell();
    let o = options();
    let mut calc = EeqGpuD4::d4(ctx.clone(), &s, o).unwrap();
    let old = calc.evaluate().unwrap();
    let bytes = calc.allocated_bytes();
    s.total_charge = 0.5;
    calc.update_geometry(&s).unwrap();
    close(
        calc.charges().iter().sum(),
        0.5,
        1e-10,
        "updated total charge",
    );
    assert_eq!(bytes, calc.allocated_bytes());
    let current = calc.evaluate().unwrap();
    assert!((old.energy - current.energy).abs() > 1e-8);
    let q = calc.charges().to_vec();
    let larger = s.clone().with_lattice(
        Lattice::new(s.lattice.as_ref().unwrap().vectors * 1.1),
        PeriodicBoundary::Bulk,
    );
    assert!(calc.update_geometry(&larger).is_err());
    assert_eq!(calc.charges(), q);
    assert_eq!(calc.evaluate().unwrap().energy, current.energy);
    let m = Model::from(D4Model::new(&larger, D4QMod::Eeq));
    calc.replace_geometry(&larger, &m, o).unwrap();
    let changed = calc.evaluate().unwrap();
    let mut fresh = EeqGpuD4::d4(ctx.clone(), &larger, o).unwrap();
    assert_eq!(changed.energy, fresh.evaluate().unwrap().energy);
    for periodic in [PeriodicBoundary::Chain, PeriodicBoundary::Slab] {
        let mut unsupported = s.clone();
        unsupported.periodic = periodic;
        assert!(EeqGpuD4::d4(ctx.clone(), &unsupported, o).is_err());
    }
    let mut broken = s.clone();
    broken.lattice = None;
    assert!(EeqGpuD4::d4(ctx.clone(), &broken, o).is_err());
    let mut huge = s;
    huge.natoms = usize::MAX;
    assert!(EeqGpuD4::new(ctx, &huge, &m, o).is_err());
}
