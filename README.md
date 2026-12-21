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

By default, native WebGPU builds require Slang 2026.13 to compile shaders to SPIR-V.
Set `SLANGC=/path/to/slangc` if `slangc` is outside `PATH`.
On Metal, wgpu uses Naga to translate SPIR-V to Metal Shading Language.

Browser builds (WebAssembly) use the checked-in WGSL shaders.
Set `TB_SHADER_TARGET=wgsl` to use these shaders on native targets.
Native builds never switch to WGSL automatically.

Run the workspace and WebGPU tests together with [cargo-nextest](https://nexte.st) 0.9.100 or later.
The suite needs a WebGPU adapter. The 120-second limit applies to the complete run after compilation.
Each test process uses one CPU worker in this command.

```sh
TB_THREADS=1 cargo nextest run --locked --offline --workspace --features tb/webgpu,dispersion/webgpu --no-fail-fast
```

Calculations use all available cores unless `TB_THREADS=<n>` is set; `TB_THREADS=1` runs serially.

## Molecular g-xTB single-point Hessian

Generate an initial Hessian for geomeTRIC from the same XYZ geometry and atom order
you will use for optimization.

```sh
target/release/tb frequencies -m gxtb input.xyz --sph --sph-rmsd 0.10 --output hessian.txt
```

With a native WebGPU build, add `--backend webgpu` for molecular g-xTB.
The resident SCF requires zero-temperature integer occupations. For a molecular
Hessian, the host prepares orbital coefficients and sparse response weights.
The GPU computes the overlap transform, transition densities, shell and
multipole projections, exchange response and orbital operator. It solves the
coupled-perturbed equations by diagonally preconditioned conjugate gradients
using float-float arithmetic (two f32 words). Complete Cartesian panels also
contract the orbital relaxation term before readback. Assembly and the first
solve share a submission. The host checks the returned amplitudes against the
original f64 operator at 1e-11. A failed check returns an error.

For P orbital pairs and F response features, the dense operator needs 8P²
bytes. Assembly also uses two 8PF-byte buffers. F includes three square AO
matrices per spin plus shell and multipole channels. Each buffer must fit
the device binding limit. Larger jobs can use the matrix-free CPU solver.
Native builds using external shaders require the matching shader pack.

The GPU also computes SPH relaxation forces. The optimizer, RMSD restraint,
fixed-density curvature and symmetry-reduced or streamed relaxation contractions
still use the CPU. Standalone electric response supplies AO Jacobian panels
from the host for GPU projection and solution.

Pass `--hessian file:hessian.txt` to geomeTRIC. The file contains the unweighted
Cartesian matrix in Hartree/bohr², ordered by atom (x, y, z). The input XYZ stays
unchanged. Without `--sph`, the Hessian is evaluated directly at the input geometry.

Following [xTB's SPH procedure](https://xtb-docs.readthedocs.io/en/latest/hessian.html#single-point-hessian-sph-calculations),
the first relaxation is unconstrained. If its aligned RMSD exceeds the target
(default 0.10 Å), up to ten L-BFGS relaxations restart from the input, adjusting
a Gaussian restraint by bisection. Check the reported RMSD and bias strength.
The target applies to the whole molecule and does not constrain individual bonds.
The final analytical Hessian includes restraint curvature. No thermochemical
frequency scaling is applied.

Rust callers can use `GxtbCalculation::single_point_hessian(&options, 0.10)`.
The session retains the final geometry. The symbolic checks in
`scripts/derive_sph.py` use atomli-sym only during development.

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
