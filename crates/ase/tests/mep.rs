use ase::{
    Atoms, Calculation, Calculator, ClimbingImageNeb, DimerControl, DimerEigenmodeSearch,
    IdppCalculator, MinModeAtoms, MinModeTranslate, NebMethod, NebOptimizable, NebPreconditioner,
    BFGS,
};
use mctc::env::Real;
use nalgebra::{Point3, Vector3};
use ndarray::{Array1, Array2};
use std::cell::Cell;
use std::rc::Rc;

#[derive(Debug, Clone)]
struct HillCalculator;

impl Calculator for HillCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let x = atoms.positions()[0].x;
        let energy = -0.5 * x * x;
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        forces[[0, 0]] = x;
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| forces.mapv(|value| -value)),
            forces: wants_forces.then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

#[derive(Debug, Clone)]
struct QuadraticBowl;

impl Calculator for QuadraticBowl {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let position = atoms.positions()[0];
        let energy = 0.5 * position.coords.norm_squared();
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        forces[[0, 0]] = -position.x;
        forces[[0, 1]] = -position.y;
        forces[[0, 2]] = -position.z;
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| forces.mapv(|value| -value)),
            forces: wants_forces.then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

#[derive(Debug, Clone)]
struct FixedImageCalculator {
    energy: Real,
    force: Vector3<Real>,
}

impl Calculator for FixedImageCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        for iat in 0..atoms.len() {
            forces[[iat, 0]] = self.force.x;
            forces[[iat, 1]] = self.force.y;
            forces[[iat, 2]] = self.force.z;
        }
        Ok(Calculation {
            energy: self.energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: self.energy,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| forces.mapv(|value| -value)),
            forces: wants_forces.then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

#[derive(Debug, Clone)]
struct CountingFixedImageCalculator {
    energy: Real,
    force: Vector3<Real>,
    calls: Rc<Cell<usize>>,
}

impl CountingFixedImageCalculator {
    fn new(energy: Real, force: Vector3<Real>) -> Self {
        Self {
            energy,
            force,
            calls: Rc::new(Cell::new(0)),
        }
    }

    fn calls(&self) -> usize {
        self.calls.get()
    }
}

impl Calculator for CountingFixedImageCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.calls.set(self.calls.get() + 1);
        FixedImageCalculator {
            energy: self.energy,
            force: self.force,
        }
        .calculate(atoms, properties)
    }
}

fn one_h(x: Real) -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H"], &[[x, 0.0, 0.0]])
}

fn one_h_xy(x: Real, y: Real) -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H"], &[[x, y, 0.0]])
}

#[derive(Debug, Clone)]
struct DoubleWell2D;

impl Calculator for DoubleWell2D {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let position = atoms.positions()[0];
        let x = position.x;
        let y = position.y;
        let energy = (x * x - 1.0).powi(2) + 0.5 * y * y;
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        forces[[0, 0]] = -4.0 * x * (x * x - 1.0);
        forces[[0, 1]] = -y;
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| forces.mapv(|value| -value)),
            forces: wants_forces.then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

#[test]
fn climbing_image_neb_inverts_parallel_force_on_highest_image() -> ase::Result<()> {
    let images = vec![one_h(-1.0)?, one_h(0.2)?, one_h(1.0)?];
    let mut calculators = vec![HillCalculator, HillCalculator, HillCalculator];
    let mut neb = ClimbingImageNeb::new(images)
        .with_method(NebMethod::ImprovedTangent)
        .with_spring_constant(0.1);

    let forces = neb.get_forces(&mut calculators)?;

    assert_eq!(forces.shape(), &[1, 3]);
    assert!((forces[[0, 0]] + 0.2).abs() < 1.0e-12);
    assert!(forces[[0, 1]].abs() < 1.0e-12);
    assert!(forces[[0, 2]].abs() < 1.0e-12);
    assert_eq!(neb.highest_image(), Some(1));
    Ok(())
}

#[test]
fn aseneb_climbing_projection_uses_actual_nonzero_tangent_magnitude() -> ase::Result<()> {
    let images = vec![one_h(-0.1)?, one_h(0.02)?, one_h(0.1)?];
    let mut calculators = vec![HillCalculator, HillCalculator, HillCalculator];
    let mut neb = ClimbingImageNeb::new(images)
        .with_method(NebMethod::Aseneb)
        .with_spring_constant(0.1);

    let forces = neb.get_forces(&mut calculators)?;

    assert!((forces[[0, 0]] + 0.02).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn neb_positions_only_expose_interior_images() -> ase::Result<()> {
    let images = vec![one_h(-1.0)?, one_h(0.0)?, one_h(1.0)?];
    let mut neb = ClimbingImageNeb::new(images);

    assert_eq!(neb.positions(), vec![[0.0, 0.0, 0.0]]);
    neb.set_positions(&[[0.4, 0.0, 0.0]])?;

    assert_eq!(neb.images()[0].positions()[0], Point3::new(-1.0, 0.0, 0.0));
    assert_eq!(neb.images()[1].positions()[0], Point3::new(0.4, 0.0, 0.0));
    assert_eq!(neb.images()[2].positions()[0], Point3::new(1.0, 0.0, 0.0));
    Ok(())
}

#[test]
fn neb_reuses_fixed_endpoint_energies_between_force_calls() -> ase::Result<()> {
    let images = vec![one_h(0.0)?, one_h(1.0)?, one_h(2.0)?, one_h(3.0)?];
    let mut calculators = vec![
        CountingFixedImageCalculator::new(0.0, Vector3::zeros()),
        CountingFixedImageCalculator::new(0.2, Vector3::new(0.1, 0.0, 0.0)),
        CountingFixedImageCalculator::new(0.4, Vector3::new(0.2, 0.0, 0.0)),
        CountingFixedImageCalculator::new(0.0, Vector3::zeros()),
    ];
    let call_handles = calculators.clone();
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(false)
        .with_method(NebMethod::ImprovedTangent);

    let _ = neb.get_forces(&mut calculators)?;
    let _ = neb.get_forces(&mut calculators)?;

    assert_eq!(call_handles[0].calls(), 1);
    assert_eq!(call_handles[1].calls(), 2);
    assert_eq!(call_handles[2].calls(), 2);
    assert_eq!(call_handles[3].calls(), 1);
    Ok(())
}

#[test]
fn neb_endpoint_cache_invalidates_when_endpoint_geometry_changes() -> ase::Result<()> {
    let images = vec![one_h(0.0)?, one_h(1.0)?, one_h(2.0)?, one_h(3.0)?];
    let mut calculators = vec![
        CountingFixedImageCalculator::new(0.0, Vector3::zeros()),
        CountingFixedImageCalculator::new(0.2, Vector3::new(0.1, 0.0, 0.0)),
        CountingFixedImageCalculator::new(0.4, Vector3::new(0.2, 0.0, 0.0)),
        CountingFixedImageCalculator::new(0.0, Vector3::zeros()),
    ];
    let call_handles = calculators.clone();
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(false)
        .with_method(NebMethod::ImprovedTangent);

    let _ = neb.get_forces(&mut calculators)?;
    neb.images_mut()[0].set_positions_bohr(&[[0.1, 0.0, 0.0]])?;
    let _ = neb.get_forces(&mut calculators)?;

    assert_eq!(call_handles[0].calls(), 2);
    assert_eq!(call_handles[3].calls(), 1);
    Ok(())
}

#[test]
fn spline_neb_matches_ase_identity_precon_force_projection() -> ase::Result<()> {
    let images = vec![
        one_h_xy(-1.0, 0.0)?,
        one_h_xy(-0.2, 0.8)?,
        one_h_xy(0.4, -0.35)?,
        one_h_xy(1.0, 0.0)?,
    ];
    let mut calculators = vec![
        FixedImageCalculator {
            energy: 0.0,
            force: Vector3::zeros(),
        },
        FixedImageCalculator {
            energy: 0.4,
            force: Vector3::new(0.3, 0.4, 0.0),
        },
        FixedImageCalculator {
            energy: 0.8,
            force: Vector3::new(-0.2, 0.5, 0.0),
        },
        FixedImageCalculator {
            energy: 0.0,
            force: Vector3::zeros(),
        },
    ];
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(false)
        .with_method(NebMethod::Spline)
        .with_spring_constant(0.2);

    let forces = neb.get_forces(&mut calculators)?;

    // Generated from ASE NEB(method='spline', precon=None) with the same band.
    assert!((forces[[0, 0]] - 0.4652062629522627).abs() < 1.0e-12);
    assert!((forces[[0, 1]] - 0.15404315656573386).abs() < 1.0e-12);
    assert!((forces[[1, 0]] - 0.11222975625657153).abs() < 1.0e-12);
    assert!((forces[[1, 1]] - 0.317679896522652).abs() < 1.0e-12);
    assert_eq!(neb.highest_image(), Some(2));
    assert!((neb.residual().unwrap() - 0.4652062629522627).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn string_neb_matches_ase_identity_precon_force_projection() -> ase::Result<()> {
    let images = vec![
        one_h_xy(-1.0, 0.0)?,
        one_h_xy(-0.2, 0.8)?,
        one_h_xy(0.4, -0.35)?,
        one_h_xy(1.0, 0.0)?,
    ];
    let mut calculators = vec![
        FixedImageCalculator {
            energy: 0.0,
            force: Vector3::zeros(),
        },
        FixedImageCalculator {
            energy: 0.4,
            force: Vector3::new(0.3, 0.4, 0.0),
        },
        FixedImageCalculator {
            energy: 0.8,
            force: Vector3::new(-0.2, 0.5, 0.0),
        },
        FixedImageCalculator {
            energy: 0.0,
            force: Vector3::zeros(),
        },
    ];
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(false)
        .with_method(NebMethod::String)
        .with_spring_constant(0.2);

    let forces = neb.get_forces(&mut calculators)?;

    // Generated from ASE NEB(method='string', precon=None) with the same band.
    assert!((forces[[0, 0]] - 0.3918750031874962).abs() < 1.0e-12);
    assert!((forces[[0, 1]] - 0.26321774144216725).abs() < 1.0e-12);
    assert!((forces[[1, 0]] - 0.16687128921077443).abs() < 1.0e-12);
    assert!((forces[[1, 1]] - 0.2857731043520018).abs() < 1.0e-12);
    assert_eq!(neb.highest_image(), Some(2));
    assert!((neb.residual().unwrap() - 0.3918750031874962).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn string_neb_reparameterizes_positions_like_ase_identity_precon() -> ase::Result<()> {
    let images = vec![
        one_h_xy(-1.0, 0.0)?,
        one_h_xy(0.0, 0.0)?,
        one_h_xy(0.2, 0.0)?,
        one_h_xy(1.0, 0.0)?,
    ];
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(false)
        .with_method(NebMethod::String)
        .with_spring_constant(0.2);

    neb.set_positions(&[[-0.2, 0.9, 0.0], [0.55, -0.45, 0.0]])?;

    // Generated from ASE StringMethod.adjust_positions with precon=None.
    assert!((neb.images()[1].positions()[0].x + 0.23800802190909925).abs() < 1.0e-12);
    assert!((neb.images()[1].positions()[0].y - 0.947677844162533).abs() < 1.0e-12);
    assert!((neb.images()[2].positions()[0].x - 0.2872816485179433).abs() < 1.0e-12);
    assert!((neb.images()[2].positions()[0].y + 0.16844497029099081).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn spline_and_string_neb_match_ase_diagonal_preconditioner() -> ase::Result<()> {
    let images = vec![
        one_h_xy(-1.0, 0.0)?,
        one_h_xy(-0.2, 0.8)?,
        one_h_xy(0.4, -0.35)?,
        one_h_xy(1.0, 0.0)?,
    ];
    let calculators = vec![
        FixedImageCalculator {
            energy: 0.0,
            force: Vector3::zeros(),
        },
        FixedImageCalculator {
            energy: 0.4,
            force: Vector3::new(0.3, 0.4, 0.0),
        },
        FixedImageCalculator {
            energy: 0.8,
            force: Vector3::new(-0.2, 0.5, 0.0),
        },
        FixedImageCalculator {
            energy: 0.0,
            force: Vector3::zeros(),
        },
    ];
    let preconditioners = vec![NebPreconditioner::diagonal(vec![2.0, 3.0, 4.0]); 4];
    let mut spline_calculators = calculators.clone();
    let mut string_calculators = calculators;
    let mut spline = ClimbingImageNeb::new(images.clone())
        .with_climb(false)
        .with_method(NebMethod::Spline)
        .with_spring_constant(0.2)
        .with_preconditioners(preconditioners.clone());
    let mut string = ClimbingImageNeb::new(images)
        .with_climb(false)
        .with_method(NebMethod::String)
        .with_spring_constant(0.2)
        .with_preconditioners(preconditioners);

    let spline_forces = spline.get_forces(&mut spline_calculators)?;
    let string_forces = string.get_forces(&mut string_calculators)?;

    // Generated from ASE NEB with a custom diagonal Precon P=diag(2, 3, 4).
    assert!((spline_forces[[0, 0]] - 0.26866704102339145).abs() < 1.0e-12);
    assert!((spline_forces[[0, 1]] + 0.04438332443313173).abs() < 1.0e-12);
    assert!((spline_forces[[1, 0]] - 0.0006456338907634557).abs() < 1.0e-12);
    assert!((spline_forces[[1, 1]] - 0.12320539879891493).abs() < 1.0e-12);
    assert!((spline.residual().unwrap() - 0.5373340820467829).abs() < 1.0e-12);
    assert!((string_forces[[0, 0]] - 0.18426058666147915).abs() < 1.0e-12);
    assert!((string_forces[[0, 1]] - 0.08202441973704488).abs() < 1.0e-12);
    assert!((string_forces[[1, 0]] - 0.06250272295818901).abs() < 1.0e-12);
    assert!((string_forces[[1, 1]] - 0.09649398158635485).abs() < 1.0e-12);
    assert!((string.residual().unwrap() - 0.3685211733229583).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn spline_and_string_neb_match_ase_on_double_well_path() -> ase::Result<()> {
    let images = vec![
        one_h_xy(-1.0, 0.0)?,
        one_h_xy(-0.35, 0.55)?,
        one_h_xy(0.25, -0.35)?,
        one_h_xy(1.0, 0.0)?,
    ];
    let mut spline_calculators = vec![DoubleWell2D, DoubleWell2D, DoubleWell2D, DoubleWell2D];
    let mut string_calculators = spline_calculators.clone();

    let mut spline = ClimbingImageNeb::new(images.clone())
        .with_climb(false)
        .with_method(NebMethod::Spline)
        .with_spring_constant(0.1);
    let mut string = ClimbingImageNeb::new(images)
        .with_climb(false)
        .with_method(NebMethod::String)
        .with_spring_constant(0.1);

    let spline_forces = spline.get_forces(&mut spline_calculators)?;
    let string_forces = string.get_forces(&mut string_calculators)?;

    // Generated from ASE NEB on E=(x^2-1)^2 + 0.5*y^2.
    assert!((spline_forces[[0, 0]] + 0.7413659163241891).abs() < 1.0e-12);
    assert!((spline_forces[[0, 1]] + 0.9568040245005625).abs() < 1.0e-12);
    assert!((spline_forces[[1, 0]] - 0.5585398592686209).abs() < 1.0e-12);
    assert!((spline_forces[[1, 1]] - 0.6847099699258246).abs() < 1.0e-12);
    assert!((string_forces[[0, 0]] + 0.7753345445360904).abs() < 1.0e-12);
    assert!((string_forces[[0, 1]] + 0.9284369380526327).abs() < 1.0e-12);
    assert!((string_forces[[1, 0]] - 0.5845037630750831).abs() < 1.0e-12);
    assert!((string_forces[[1, 1]] - 0.6617778023225356).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn string_neb_optimizes_double_well_path_to_known_mep() -> ase::Result<()> {
    let images = vec![
        one_h_xy(-1.0, 0.0)?,
        one_h_xy(0.0, 0.5)?,
        one_h_xy(1.0, 0.0)?,
    ];
    let mut calculators = vec![DoubleWell2D, DoubleWell2D, DoubleWell2D];
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(true)
        .with_method(NebMethod::String)
        .with_spring_constant(0.1);

    let result = {
        let mut optimizable = NebOptimizable::new(&mut neb, &mut calculators);
        BFGS::new()
            .with_alpha(1.0)
            .with_maxstep_bohr(0.2)
            .with_fmax(1.0e-5)
            .with_max_steps(20)
            .run(&mut optimizable)?
    };

    assert!(result.converged, "{result:?}");
    assert!(neb.images()[1].positions()[0].x.abs() < 1.0e-8);
    for image in &neb.images()[1..neb.images().len() - 1] {
        assert!(
            image.positions()[0].y.abs() < 1.0e-5,
            "position={:?}, result={result:?}",
            image.positions()[0]
        );
    }
    assert!((neb.potential_energy() - 1.0).abs() < 1.0e-4);
    Ok(())
}

#[test]
fn idpp_calculator_matches_ase_pair_potential_formula() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])?;
    let mut calc = IdppCalculator::new(vec![vec![0.0, 1.5], vec![1.5, 0.0]])?;

    let energy = atoms.get_potential_energy(&mut calc)?;
    let forces = atoms.get_forces(&mut calc)?;

    // Generated from ASE IDPP.calculate for d=2.0 and target=1.5.
    assert!((energy - 0.015625).abs() < 1.0e-12);
    assert!((forces[[0, 0]] - 0.03125).abs() < 1.0e-12);
    assert!((forces[[1, 0]] + 0.03125).abs() < 1.0e-12);
    assert!(forces[[0, 1]].abs() < 1.0e-12);
    Ok(())
}

#[test]
fn dynamic_neb_zeroes_relaxed_non_saddle_images_like_ase() -> ase::Result<()> {
    let images = vec![one_h(0.0)?, one_h(1.0)?, one_h(2.0)?, one_h(3.0)?];
    let mut calculators = vec![
        FixedImageCalculator {
            energy: 0.0,
            force: Vector3::zeros(),
        },
        FixedImageCalculator {
            energy: 0.1,
            force: Vector3::new(0.0, 0.01, 0.0),
        },
        FixedImageCalculator {
            energy: 1.0,
            force: Vector3::new(0.0, 0.10, 0.0),
        },
        FixedImageCalculator {
            energy: 0.0,
            force: Vector3::zeros(),
        },
    ];
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(false)
        .with_spring_constant(0.0)
        .with_dynamic_relaxation(0.05, 0.0);

    let forces = neb.get_forces(&mut calculators)?;

    assert!(forces[[0, 1]].abs() < 1.0e-12);
    assert!((forces[[1, 1]] - 0.10).abs() < 1.0e-12);
    assert_eq!(neb.highest_image(), Some(2));
    Ok(())
}

#[test]
fn dimer_projected_forces_follow_ase_positive_curvature_rule() -> ase::Result<()> {
    let atoms = one_h(1.0)?;
    let control = DimerControl::new();
    let mut minmode = MinModeAtoms::new(atoms, control)
        .with_eigenmode(vec![Vector3::new(1.0, 0.0, 0.0)])
        .with_curvature(1.0);
    let mut calc = QuadraticBowl;

    let projected = minmode.get_projected_forces(&mut calc)?;

    assert!((projected[[0, 0]] - 1.0).abs() < 1.0e-12);
    assert!(projected[[0, 1]].abs() < 1.0e-12);
    assert!(projected[[0, 2]].abs() < 1.0e-12);
    Ok(())
}

#[test]
fn dimer_translate_takes_forced_maximum_step_for_positive_curvature() -> ase::Result<()> {
    let atoms = one_h(1.0)?;
    let control = DimerControl::new().with_maximum_translation(0.1);
    let mut minmode = MinModeAtoms::new(atoms, control)
        .with_eigenmode(vec![Vector3::new(1.0, 0.0, 0.0)])
        .with_curvature(1.0);
    let mut calc = QuadraticBowl;
    let mut translate = MinModeTranslate::new();

    translate.step(&mut minmode, &mut calc)?;

    assert!((minmode.atoms().positions()[0].x - 1.1).abs() < 1.0e-12);
    assert!((minmode.potential_energy(&mut calc)? - 0.5 * 1.1 * 1.1).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn minmode_translate_run_reports_accepted_steps_and_convergence() -> ase::Result<()> {
    let atoms = one_h(0.02)?;
    let control = DimerControl::new()
        .with_maximum_translation(0.1)
        .with_trial_trans_step(0.01)
        .with_max_num_rot(0);
    let mut minmode = MinModeAtoms::new(atoms, control)
        .with_eigenmode(vec![Vector3::new(1.0, 0.0, 0.0)])
        .with_curvature(-1.0);
    let mut calc = HillCalculator;
    let mut translate = MinModeTranslate::new();

    let result = translate.run(&mut minmode, &mut calc, 1.0e-8, 5)?;

    assert!(result.converged);
    assert!(result.steps > 0);
    assert!(result.final_fmax < 1.0e-8);
    assert!(result.curvature < 0.0);
    assert!(result.forcecalls > 0);
    assert!(minmode.atoms().positions()[0].x.abs() < 1.0e-8);
    Ok(())
}

#[test]
fn dimer_eigenmode_search_estimates_curvature_from_virtual_forces() -> ase::Result<()> {
    let atoms = one_h(0.0)?;
    let control = DimerControl::new()
        .with_dimer_separation(1.0e-3)
        .with_max_num_rot(0)
        .with_use_central_forces(false);
    let mut minmode =
        MinModeAtoms::new(atoms, control).with_eigenmode(vec![Vector3::new(1.0, 0.0, 0.0)]);
    let mut calc = QuadraticBowl;

    DimerEigenmodeSearch::new().converge_to_eigenmode(&mut minmode, &mut calc)?;

    assert!((minmode.curvature() - 1.0).abs() < 1.0e-8);
    Ok(())
}

#[test]
fn dimer_reuses_virtual_forces_for_repeated_trial_positions() -> ase::Result<()> {
    let atoms = one_h(0.0)?;
    let control = DimerControl::new();
    let mut minmode =
        MinModeAtoms::new(atoms, control).with_eigenmode(vec![Vector3::new(1.0, 0.0, 0.0)]);
    let mut calc = CountingFixedImageCalculator::new(0.0, Vector3::new(0.1, 0.0, 0.0));
    let trial = vec![Vector3::new(0.01, 0.0, 0.0)];

    let _ = minmode.real_forces_at(&mut calc, Some(&trial))?;
    let _ = minmode.real_forces_at(&mut calc, Some(&trial))?;

    assert_eq!(calc.calls(), 1);
    Ok(())
}

#[test]
fn dimer_vector_displacement_respects_mask_center_radius_and_number_like_ase() -> ase::Result<()> {
    let mut atoms = Atoms::from_symbols_positions_bohr(
        &["H", "H", "H"],
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
    )?;
    let control = DimerControl::new()
        .with_displacement_method("vector")
        .with_mask(vec![true, false, true])
        .with_displacement_center_atom(0)
        .with_displacement_radius(2.0)
        .with_number_of_displacement_atoms(2);
    let mut minmode = MinModeAtoms::new(atoms.clone(), control);

    minmode.displace_vector(&[
        Vector3::new(0.1, 0.2, 0.3),
        Vector3::new(0.4, 0.5, 0.6),
        Vector3::new(0.7, 0.8, 0.9),
    ])?;
    atoms = minmode.atoms().clone();

    // Generated from ASE MinModeAtoms.displace(method='vector') with the same
    // mask, displacement_center=0, displacement_radius=2.0, and
    // number_of_displacement_atoms=2.
    assert_eq!(atoms.positions()[0], Point3::new(0.1, 0.2, 0.3));
    assert_eq!(atoms.positions()[1], Point3::new(1.0, 0.0, 0.0));
    assert_eq!(atoms.positions()[2], Point3::new(3.0, 0.0, 0.0));
    Ok(())
}

#[test]
fn dimer_supplied_higher_order_modes_initialize_like_ase() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    let control = DimerControl::new().with_order(2);
    let mut minmode = MinModeAtoms::new(atoms, control).with_eigenmodes(vec![
        vec![Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 0.0, 0.0)],
        vec![Vector3::new(1.0, 1.0, 0.0), Vector3::new(0.0, 0.0, 0.0)],
    ]);
    let mut calc = QuadraticBowl;

    let _ = minmode.potential_energy(&mut calc)?;

    let first = minmode.eigenmode_order(1);
    let second = minmode.eigenmode_order(2);
    let dot = first
        .iter()
        .zip(second.iter())
        .map(|(left, right)| left.dot(right))
        .sum::<Real>();
    assert!((dot - std::f64::consts::FRAC_1_SQRT_2).abs() < 1.0e-12);
    assert!((first[0].norm() - 1.0).abs() < 1.0e-12);
    assert!((second[0].norm() - 1.0).abs() < 1.0e-12);
    Ok(())
}
