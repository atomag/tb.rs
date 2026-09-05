# dftd4

A reusable Rust implementation of DFT-D4 and D4S reference models, EEQ
charges, coordination numbers, damping functions, and molecular dispersion
energy evaluation. The crate has no dependency on the `tb` application crate.

```rust
use dftd4::{
    compute_dispersion_energy, D4Model, D4QMod, Element, Point3, RationalDampingParameters,
    RealspaceCutoff, Structure,
};

let structure = Structure::new(
    vec![Element::Hydrogen, Element::Hydrogen],
    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
)?;
let model = D4Model::new(&structure, D4QMod::Eeq);
let energy = compute_dispersion_energy(
    &structure,
    &model,
    &RationalDampingParameters::GFN2_XTB,
    &RealspaceCutoff::default(),
);
assert!(energy.total.is_finite());
# Ok::<(), Box<dyn std::error::Error>>(())
```

## License

LGPL-3.0-or-later. See `COPYING` and `COPYING.LESSER`.
