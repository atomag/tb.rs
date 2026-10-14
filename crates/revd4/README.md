# revd4

Compatibility imports for the unified `dftd4` library. `RevD4Model`, its H–Lr
reference tables, pair-dependent CN interpolation, and tanh charge scaling now
have one owner in `dftd4`. The reexports are type-identical and add no runtime
forwarding. New code can import `dftd4::RevD4Model` directly.

The independent GPU pass is `dftd4::webgpu::GpuD4` with the `webgpu` feature.
It shares its model tables and shader equations with the existing TB GPU adapter.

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
