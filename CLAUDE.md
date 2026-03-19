# ctb.rs - Tight-Binding Quantum Chemistry in Rust

This is a Rust implementation of the extended tight-binding methods from the tblite library.

## CRITICAL: No Simplifications Allowed

**ALL algorithms MUST match the Fortran tblite reference implementation exactly.**

Simplifications are **strictly forbidden** and will be reverted. Any change that:
- Reduces algorithmic complexity vs Fortran
- Omits terms or approximates formulas
- Changes boundary conditions or cutoffs
- Combines separate calculations into simplified forms
- Skips convergence or accuracy checks

**is automatically rejected** unless documented as a performance enhancement that preserves numerical accuracy.

### CRITICAL: No "Just Use LAPACK" Suggestions

**DO NOT** suggest using external LAPACK libraries (e.g., Intel MKL, OpenBLAS, netlib) as a solution to performance problems. When LAPACK routines are slow or missing:

1. **Translate the Fortran LAPACK implementation to Rust** - The project maintains pure Rust implementations of required LAPACK routines
2. **Optimize the existing Rust implementation** - Profile and improve the translated code
3. **Consider algorithmic improvements** - Better cache usage, loop reordering, vectorization

This policy ensures:
- **Numerical parity** with the Fortran reference
- **Portability** without external library dependencies
- **Debuggability** with line-by-line correspondence to Fortran

External LAPACK bindings are **not acceptable** unless explicitly requested by the user.

See: `todo.txt` SECTION 0 for current simplifications that MUST be fixed.

## tblite Validation Scope

For integral behavior, the validation scope must match the current Fortran project exactly:

- Keep generic recurrence logic, including `g`-shell handling, when it exists in `ref/tblite/src/tblite/integral/`.
- Do not try to force production GFN1/GFN2/IPEA1 runs to execute `g`; current upstream parametrizations only instantiate `l <= 2`.
- Treat app-level parity and performance reports as validation of the current production `tblite run` path.
- Cover translated-but-unused-by-current-parametrization branches such as `g` with direct recurrence or kernel tests against the Fortran source.

## Project Structure

The project is organized as a Cargo workspace with the following crates:

### Core Crates

1. **`mctc/`** - Molecular computation toolkit core
   - `env/` - Environment, error handling, accuracy settings
   - `io/` - Input/output for structures and file formats
   - `ncoord/` - Coordination number calculations (ERF, EXP, D4)
   - `data/` - Atomic data (covalent radii, EN, VdW)

2. **`dftd4/`** - DFT-D4 dispersion correction library
   - `model/` - D4 model implementation
   - `damping/` - Rational damping parameters
   - `dispersion/` - Main dispersion calculation
   - `charges/` - EEQ charge model
   - `ncoord/` - D4 coordination number
   - `param/` - Element parameters

3. **`tblite/`** - Main tight-binding library
   - `xtb/` - xTB Hamiltonian (GFN1, GFN2, IPEA1)
   - `basis/` - Basis set handling
   - `integral/` - Integral calculation
   - `coulomb/` - Coulomb interactions
   - `scf/` - SCF procedures
   - `wavefunction/` - Wavefunction data
   - `disp/` - Dispersion wrappers
   - `ncoord/` - Coordination number (xtb-specific)
   - `repulsion/` - Repulsion energy
   - `classical/` - Classical corrections

### Application Crate

4. **`app/`** - Command-line interface
   - Single-point energy calculations
   - Geometry optimization
   - Frequency calculations
   - Molecular dynamics

## Fortran Reference Mapping

The Rust implementation follows the structure of the original tblite Fortran code:

| Fortran Module | Rust Module | Description |
|----------------|-------------|-------------|
| `mctc-lib/src/mctc/env` | `mctc::env` | Error handling, accuracy |
| `mctc-lib/src/mctc/io` | `mctc::io` | Structure, file I/O |
| `mctc-lib/src/mctc/ncoord` | `mctc::ncoord` | Coordination number |
| `mctc-lib/src/mctc/data` | `mctc::data` | Atomic data tables |
| `dftd4/src/dftd4` | `dftd4` | D4 dispersion |
| `tblite/src/tblite/xtb` | `tblite::xtb` | xTB Hamiltonian |
| `tblite/src/tblite/basis` | `tblite::basis` | Basis sets |
| `tblite/src/tblite/integral` | `tblite::integral` | Integrals |
| `tblite/src/tblite/coulomb` | `tblite::coulomb` | Coulomb |
| `tblite/src/tblite/scf` | `tblite::scf` | SCF |
| `tblite/src/tblite/wavefunction` | `tblite::wavefunction` | Wavefunction |

## Implementation Order

1. **Phase 1**: mctc crate (foundation)
   - Data types, error handling
   - Atomic data (radii, EN)
   - Coordination numbers

2. **Phase 2**: dftd4 crate
   - D4 model
   - EEQ charges
   - Dispersion energy

3. **Phase 3**: tblite core
   - Basis sets (GFN2)
   - Core Hamiltonian
   - Integrals (overlap)

4. **Phase 4**: SCF
   - Wavefunction
   - Mixer
   - SCF iterator

5. **Phase 5**: Interactions
   - Coulomb
   - Repulsion
   - Halogen

6. **Phase 6**: Gradients and post-processing

## Usage Example (Future)

```rust
use mctc::io::{Structure, Element};
use mctc::env::Real;
use tblite::calculator::Calculator;
use tblite::xtb::gfn2::Gfn2Calculator;

// Load structure
let elements = vec![Element::O, Element::H, Element::H];
let positions = vec![
    Point3::new(0.0, 0.0, 0.0),
    Point3::new(0.96, 0.0, 0.0),
    Point3::new(-0.24, 0.93, 0.0),
];
let structure = Structure::new(elements, positions)?;

// Create GFN2-xTB calculator
let calc = Gfn2Calculator::new(&structure)?;

// Run single-point calculation
let result = calc.single_point(&structure, None)?;
println!("Energy: {} Hartree", result.energy);
```
