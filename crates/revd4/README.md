# revd4

`revd4` owns the g-xTB-specific DFT-revD4 reference model: the element tables for H–Lr,
pair-dependent coordination-number interpolation, and the tanh charge-scaling equations.
It implements the numerical `dftd4::DispersionModel` contract and depends only on the
generic `dftd4` package among first-party crates.

```rust
use dftd4::{Element, Point3, Structure};
use revd4::RevD4Model;

let structure = Structure::new(
    vec![Element::Hydrogen, Element::Oxygen],
    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)],
)?;
let model = RevD4Model::new(&structure);
assert_eq!(model.ncoup, structure.natoms);
# Ok::<(), Box<dyn std::error::Error>>(())
```
