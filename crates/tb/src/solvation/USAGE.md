# Solvation Module Usage Guide

## Overview

The solvation module provides implicit solvation models for computing the effects of solvent on molecular properties without explicit solvent molecules. This guide covers creating solvation models, using them with calculations, and understanding available options.

## Creating Solvation Models

### ALPB Solvation

ALPB (Analytical Linearized Poisson-Boltzmann) is the fastest and most commonly used solvation model.

```rust
use tblite::solvation::{AlpbModel, Solvent};

// Create ALPB model for a specific solvent
let solvent = Solvent::water();
let model = AlpbModel::new(solvent);

// Or use the convenience constructor
let model = AlpbModel::for_solvent(Solvent::methanol());

// With custom parameters
use tblite::solvation::AlpbParameters;
let params = AlpbParameters {
    solvent: Solvent::water(),
    born_scaling: 0.9,      // Adjust Born radii scaling
    probe_radius: 1.4,      // Å
    epsilon: 78.36,
    n: 1.333,
    use_alpb_correction: true,
};
let model = AlpbModel::with_parameters(params);
```

### C-PCM Solvation

C-PCM (Conductor-like Polarizable Continuum Model) is more accurate but requires surface discretization.

```rust
use tblite::solvation::{CpcmModel, Solvent};

// Create C-PCM model
let solvent = Solvent::water();
let mut model = CpcmModel::new(solvent);

// Initialize Born radii calculator (required for C-PCM)
model.initialize_born(&structure)?;

// Or create with custom grid settings
use tblite::solvation::CpcmParameters;
let params = CpcmParameters {
    solvent: Solvent::water(),
    probe_radius: 1.4,
    epsilon: 78.36,
    n: 1.333,
    grid_order: 11,           // Lebedev grid order (11 = 50 points)
    tolerance: 1e-10,         // Convergence tolerance
    max_iter: 1000,            // Maximum CG iterations
    switching_width: 0.2,        // Å, width of switching function
};
```

### CDS Solvation

CDS (Cavity Dispersion Solvation) adds non-electrostatic solvation corrections.

```rust
use tblite::solvation::{CdsModel, Solvent};

// Create CDS model
let solvent = Solvent::water();
let model = CdsModel::new(solvent);

// Or create with custom parameters
use tblite::solvation::{CdsParameters, CdsCavityParameters, CdsDispersionParameters};
let cavity_params = CdsCavityParameters {
    surface_tension: 0.005,     // kcal/mol/Å²
    pressure: 0.001,              // kcal/mol/Å³
    curvature_correction: 0.0,
};

let disp_params = CdsDispersionParameters {
    c6_scaling: 1.0,
    c12_scaling: 1.0,
    cutoff: 10.0,                // Å
};

let params = CdsParameters {
    solvent: Solvent::water(),
    cavity: cavity_params,
    dispersion: disp_params,
    use_cavity: true,
    use_dispersion: true,
    use_repulsion: true,
};
let model = CdsModel::with_parameters(params);
```

### CM5 Charge Correction

CM5 corrects atomic charges for better solvation electrostatics.

```rust
use tblite::solvation::{Cm5Correction, Solvent};

// Create CM5 correction
let solvent = Solvent::water();
let natoms = structure.natoms;
let cm5 = Cm5Correction::new(solvent, natoms);

// With custom options
use tblite::solvation::Cm5Parameters;
let params = Cm5Parameters::new(solvent, natoms)
    .with_hirshfeld(true)        // Use Hirshfeld reference charges
    .with_cm5(true)             // Apply CM5 correction
    .with_hirshfeld_scale(1.0); // Scaling for Hirshfeld charges
```

## Using with XtbCalculator

### Direct Calculation

Perform a single-point solvation calculation:

```rust
use mctc::io::Structure;
use ndarray::Array1;
use tblite::solvation::AlpbModel;

// Load structure and charges
let structure = Structure::from_file("water.xyz")?;
let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

// Create solvation model
let model = AlpbModel::new(Solvent::water());

// Calculate solvation
let state = model.calculate(&structure, &charges)?;

println!("Solvation energy: {:.6} Hartree", state.energy);
println!("  Electrostatic: {:.6}", state.energy_elec);
println!("  Born radii: {:?}", state.born_radii);
```

### Gradient Calculation

Compute analytical gradients for geometry optimization:

```rust
// Calculate gradient
let gradient = model.gradient(&structure, &charges, None)?;

// Gradient is a (natoms, 3) array
for i in 0..gradient.nrows() {
    println!("Atom {} gradient: ({:.6}, {:.6}, {:.6})",
        i, gradient[[i, 0]], gradient[[i, 1]], gradient[[i, 2]]);
}
```

### Combined Models

Use multiple solvation components together:

```rust
use tblite::solvation::{AlpbModel, CdsModel, SolvationState};

let alpb = AlpbModel::new(Solvent::water());
let cds = CdsModel::new(Solvent::water());

// Calculate ALPB
let mut state = alpb.calculate(&structure, &charges)?;

// Add CDS contribution
let cds_state = cds.calculate(&structure, &charges)?;
state.energy_cds = cds_state.energy_cds;
state.energy = state.energy_elec + state.energy_cds;

println!("Total solvation energy: {:.6} Hartree", state.energy);
```

## Supported Solvents

The module includes properties for common solvents:

| Solvent | Method Name | Dielectric (ε) | Refractive Index (n) | Density (g/cm³) |
|----------|-------------|------------------|----------------------|-------------------|
| Water | `water()` | 78.36 | 1.333 | 0.997 |
| Methanol | `methanol()` | 32.63 | 1.328 | 0.791 |
| Ethanol | `ethanol()` | 24.55 | 1.361 | 0.789 |
| Acetonitrile | `acetonitrile()` | 35.69 | 1.344 | 0.777 |
| DMSO | `dmso()` | 46.70 | 1.480 | 1.100 |
| Acetone | `acetone()` | 20.70 | 1.359 | 0.784 |
| Dichloromethane | `dichloromethane()` | 8.93 | 1.424 | 1.326 |
| Chloroform | `chloroform()` | 4.81 | 1.445 | 1.489 |
| THF | `tetrahydrofuran()` | 7.43 | 1.407 | 0.889 |
| Benzene | `benzene()` | 2.27 | 1.498 | 0.876 |
| Toluene | `toluene()` | 2.38 | 1.496 | 0.866 |
| Hexane | `hexane()` | 1.89 | 1.372 | 0.659 |
| Cyclohexane | `cyclohexane()` | 2.02 | 1.426 | 0.778 |
| Diethyl ether | `ethyl_ether()` | 4.24 | 1.352 | 0.713 |
| CCl4 | `carbon_tetrachloride()` | 2.24 | 1.461 | 1.594 |
| Nitromethane | `nitromethane()` | 35.87 | 1.381 | 1.137 |
| DMF | `n_n_dimethylformamide()` | 36.70 | 1.428 | 0.944 |

### Solvent Lookup by Name

```rust
use tblite::solvation::get_solvent_data;

// Case-insensitive lookup
let water = get_solvent_data("water")?;
let methanol = get_solvent_data("MeOH")?;
let thf = get_solvent_data("THF")?;
```

## Performance Tips

### Choosing Grid Order (C-PCM)

| System Size | Recommended Order | Points | Use Case |
|-------------|-------------------|---------|-----------|
| < 10 atoms | 5 (14 points) | 14 | Quick tests |
| 10-50 atoms | 11 (50 points) | 50 | Default/production |
| 50-100 atoms | 23 (146 points) | 146 | Accurate calculations |
| > 100 atoms | 35-47 (194-266 points) | 194-266 | High accuracy |

Higher grid orders increase computational cost as O(N²) in number of surface points.

### Convergence Settings

Default settings work well for most cases:

```rust
// Tight convergence (recommended for publication)
tolerance: 1e-10,
max_iter: 1000,

// Loose convergence (for screening)
tolerance: 1e-6,
max_iter: 100,

// Very tight convergence (difficult systems)
tolerance: 1e-12,
max_iter: 5000,
```

### Born Radii Methods

The OBC (Onufriev-Bashford-Case) descreening is faster:

```rust
use tblite::solvation::BornParameters;

// Fast: OBC descreening
let params = BornParameters::alpb(Solvent::water());

// Slower but potentially more accurate: volume-scaled
let mut params = BornParameters::new(Solvent::water());
params.use_obc = false;
params.use_volume_scaled = true;
```

### Gradient vs Finite Difference

Analytical gradients are much faster:

```rust
// Analytical gradient (fast, recommended)
let grad = model.gradient(&structure, &charges, None)?;

// Finite difference gradient (slow, for testing only)
let delta = 1e-5;
// ... numerical differentiation ...
```

## Advanced Usage

### Custom Solvent Properties

Define custom solvent properties:

```rust
use tblite::solvation::Solvent;

let custom_solvent = Solvent::new(
    "Custom solvent",
    50.0,       // Dielectric constant
    1.4,        // Refractive index
    0.8,        // Density (g/cm³)
    298.15,      // Temperature (K)
    0.03,        // Surface tension (J/m²)
    15.0,        // pKa
    15.0,        // pKb
);
```

### Accessing Intermediate Results

```rust
// After calculation, access intermediate results
let state = model.calculate(&structure, &charges)?;

// Born radii for each atom
println!("Born radii: {:?}", state.born_radii);

// Surface areas (C-PCM)
println!("Surface areas: {:?}", state.surface_areas);

// CM5-corrected charges
println!("CM5 charges: {:?}", state.cm5_charges);

// Apparent surface charges (C-PCM)
if let Some(asc) = state.asc {
    println!("Number of ASC points: {}", asc.len());
}
```

### Combining with SCF

Use solvation in self-consistent field calculations:

```rust
// In SCF loop:
for iteration in 0..max_iter {
    // 1. Compute charges from wavefunction
    let charges = compute_charges(&density_matrix);

    // 2. Update solvation state (using charges)
    let solv_state = solvation_model.calculate(&structure, &charges)?;

    // 3. Add solvation potential to Fock matrix
    let fock = build_fock(&density_matrix);
    add_solvation_potential(&mut fock, &solv_state);

    // 4. Solve SCF
    density_matrix = solve_scf(&fock);

    // 5. Check convergence
    if converged(&density_matrix) { break; }
}
```

## Error Handling

Common errors and solutions:

```rust
use mctc::env::Result;

match model.calculate(&structure, &charges) {
    Ok(state) => {
        // Success
        println!("Energy: {:.6}", state.energy);
    }
    Err(e) => {
        match e {
            mctc::env::Error::InvalidInput(msg) => {
                eprintln!("Invalid input: {}", msg);
                // Check structure validity, charge count, etc.
            }
            mctc::env::Error::Numerical(msg) => {
                eprintln!("Numerical error: {}", msg);
                // Try tighter convergence or different parameters
            }
            _ => {
                eprintln!("Error: {:?}", e);
            }
        }
    }
}
```

## Testing and Validation

### Gradient Accuracy

Test analytical gradients against finite differences:

```rust
use tblite::solvation::gradient::{is_gradient_finite, check_translational_invariance};

let grad = model.gradient(&structure, &charges, None)?;

// Check for NaN/Inf
assert!(is_gradient_finite(&grad));

// Check translational invariance (neutral system)
assert!(check_translational_invariance(&grad, &charges, 1e-6));

// Compare with finite difference
let analytical = model.gradient(&structure, &charges, None)?;
let numerical = finite_difference_gradient(&model, &structure, &charges);

for i in 0..analytical.nrows() {
    for d in 0..3 {
        let rel_error = (analytical[[i,d]] - numerical[[i,d]]).abs()
            / analytical[[i,d]].abs();
        assert!(rel_error < 0.01, "Gradient error too large");
    }
}
```

### Energy Decomposition

Inspect energy components:

```rust
let state = model.calculate(&structure, &charges)?;

println!("Energy decomposition:");
println!("  Total:          {:.6} Hartree", state.energy);
println!("  Electrostatic:   {:.6} Hartree", state.energy_elec);
println!("  CDS:            {:.6} Hartree", state.energy_cds);
println!("  CM5 correction: {:.6} Hartree", state.energy_cm5);
```

## Limitations

1. **C-PCM**: Requires well-defined molecular surface. May fail for:
   - Very small molecules (< 3 atoms)
   - Highly overlapping atoms
   - Atoms with unreasonable radii

2. **CDS**: Parameters are fitted to specific solvents:
   - Best for solvents in the predefined list
   - May need reparametrization for exotic solvents
   - Less accurate for ionic solvents

3. **CM5**: Charge corrections work best for:
   - Organic molecules (C, H, N, O, S, P, halogens)
   - Neutral or singly-charged systems
   - May need adjustment for transition metals

4. **ALPB**: Limited accuracy for:
   - Highly non-spherical molecules
   - Strongly charged systems
   - Multiple conformations close in energy

## Examples

### Simple ALPB Calculation

```rust
use mctc::io::Structure;
use ndarray::Array1;
use tblite::solvation::{AlpbModel, Solvent};

fn main() -> mctc::env::Result<()> {
    // Load structure
    let structure = Structure::from_file("water.xyz")?;

    // Set charges (in atomic units)
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    // Create ALPB model
    let model = AlpbModel::new(Solvent::water());

    // Calculate solvation
    let state = model.calculate(&structure, &charges)?;

    println!("Solvation energy: {:.6} Hartree", state.energy);
    println!("Born radii: {:?}", state.born_radii);

    Ok(())
}
```

### Geometry Optimization with Solvation

```rust
use tblite::solvation::{AlpbModel, Solvent};

fn optimize_with_solvation(
    mut structure: Structure,
    charges: &Array1<Real>,
    solvent: Solvent,
) -> mctc::env::Result<Structure> {
    let model = AlpbModel::new(solvent);
    let max_steps = 100;
    let tolerance = 1e-6;

    for step in 0..max_steps {
        // Calculate gradient (gas phase + solvation)
        let gas_grad = gas_phase_gradient(&structure, charges)?;
        let solv_grad = model.gradient(&structure, charges, None)?;
        let total_grad = &gas_grad + &solv_grad;

        // Check convergence
        if gradient_norm(&total_grad) < tolerance {
            break;
        }

        // Update geometry
        update_geometry(&mut structure, &total_grad);
    }

    Ok(structure)
}
```

### Solvent Comparison

```rust
use tblite::solvation::{AlpbModel, get_solvent_data};

fn compare_solvents(structure: &Structure, charges: &Array1<Real) -> mctc::env::Result<()> {
    let solvents = vec!["water", "methanol", "dmso", "hexane"];

    for name in solvents {
        let solvent = get_solvent_data(name)?;
        let model = AlpbModel::new(solvent);
        let state = model.calculate(structure, charges)?;

        println!("{:12}: {:.6} Hartree (ε = {:.2})",
            name, state.energy, solvent.epsilon);
    }

    Ok(())
}
```

## Further Reading

- Theory: `theory.md` - Detailed theoretical background
- API docs: `mod.rs` - Module-level documentation
- Examples: `examples/` - Additional code examples
