# tb.rs

Rust tight-binding methods for molecules and periodic structures. Start with g-xTB. GFN2-xTB is also available.

Run tight-binding calculations in your browser with [Tako](https://tako.atom.li/). For Python, install [Atomli](https://pypi.org/project/atomli/) with its tight-binding engine.

```sh
python -m pip install "atomli[tb]"
```

Calculate the g-xTB energy of a water molecule on the CPU. Coordinates are in ångströms.

```python
from atomli import Atoms
from atomli.calculators import XTB

water = Atoms("OH2", positions=[(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)])
water.calc = XTB(method="gxtb", device="cpu")
print(f"{water.get_potential_energy():.6f} eV")
```

## Build

Dependencies are vendored, and `rust-toolchain.toml` pins the nightly toolchain that rustup installs on first use.

```sh
cargo build --locked --offline --release -p tb-cli   # target/release/tb
target/release/tb energy -m gxtb water.xyz
```

Validate with [cargo-nextest](https://nexte.st), which stops any test that runs past 300 s. The second command runs the GPU tests and needs a WebGPU adapter.

```sh
cargo nextest run --locked --offline --workspace --exclude tb-cli
cargo nextest run --locked --offline -p tb --features webgpu --lib
```

`tb-cli` is excluded because it turns on Enzyme for the whole build, which test binaries cannot link.

Calculations use all available cores unless `TB_THREADS=<n>` is set; `TB_THREADS=1` runs serially.

The Raman and Hessian kernels need Enzyme, behind the `enzyme` feature that `tb-cli` enables. Without it they panic when called.

## Rust API

```rust
use mctc::io::{read_xyz, CoordinateUnit};
use tb::xtb::singlepoint::ScfOptions;
use tb::xtb::Gxtb;

let xyz = "3\nwater\nO 0.00 0.00 0.00\nH 0.96 0.00 0.00\nH -0.24 0.93 0.00\n";
let structure = read_xyz(xyz.as_bytes(), CoordinateUnit::Angstrom)?;
let mut calculation = Gxtb::default().prepare(structure)?;
let result = calculation.energy(&ScfOptions::default())?;
println!("{:.9} Ha", result.total);
```

Use `Gfn2` for GFN2-xTB and `calculation.gradient(&options)` for the gradient. The full program is `crates/tb/examples/gxtb_energy.rs`. `tb` is not on crates.io, so use it from inside this workspace.

Copyright © 2026 Boyu Wu. [License and third-party terms](LICENSE).
