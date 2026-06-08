use ase::{
    Atoms, AtomsOptimizable, Calculation, Calculator, ElectronicStructureCalculator, Method,
    MolecularDynamics, Optimizable, TbCalculator,
};
use mctc::env::Real;
use ndarray::{Array1, Array2};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;

thread_local! {
    static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
    static TRACK_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
}

#[global_allocator]
static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            TRACK_ALLOCATIONS.with(|enabled| {
                if enabled.get() {
                    ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                }
            });
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            TRACK_ALLOCATIONS.with(|enabled| {
                if enabled.get() {
                    ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() && new_ptr != ptr {
            TRACK_ALLOCATIONS.with(|enabled| {
                if enabled.get() {
                    ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                }
            });
        }
        new_ptr
    }
}

fn count_allocations<F, R>(f: F) -> (usize, R)
where
    F: FnOnce() -> R,
{
    ALLOCATION_COUNT.with(|count| count.set(0));
    TRACK_ALLOCATIONS.with(|enabled| enabled.set(true));
    let result = f();
    TRACK_ALLOCATIONS.with(|enabled| enabled.set(false));
    let allocations = ALLOCATION_COUNT.with(|count| {
        let value = count.get();
        count.set(0);
        value
    });
    (allocations, result)
}

#[derive(Debug, Default)]
struct CheapCalculator {
    calls: usize,
    force_calls: usize,
}

impl Calculator for CheapCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.calls += 1;
        let wants_forces = properties
            .iter()
            .any(|property| *property == "forces" || *property == "gradient");
        if wants_forces {
            self.force_calls += 1;
        }
        let forces = Array2::<Real>::zeros((atoms.len(), 3));
        Ok(Calculation {
            energy: atoms
                .positions()
                .iter()
                .map(|position| 0.5 * position.coords.norm_squared())
                .sum(),
            energies: Array1::zeros(0),
            classical_energy: 0.0,
            scf_energy: 0.0,
            gradient: properties
                .iter()
                .any(|property| *property == "gradient")
                .then(|| forces.mapv(|value| -value)),
            forces: properties
                .iter()
                .any(|property| *property == "forces")
                .then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

fn h2_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
}

#[test]
fn tb_force_only_calculation_does_not_store_duplicate_gradient() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let force_only = calc.calculate(&atoms, &["forces"])?;
    assert!(force_only.forces.is_some());
    assert!(force_only.gradient.is_none());

    calc.reset();
    let gradient_only = calc.calculate(&atoms, &["gradient"])?;
    assert!(gradient_only.gradient.is_some());
    assert!(gradient_only.forces.is_none());

    calc.reset();
    let both = calc.calculate(&atoms, &["gradient", "forces"])?;
    assert!(both.gradient.is_some());
    assert!(both.forces.is_some());
    Ok(())
}

#[test]
fn atoms_optimizable_cache_hits_do_not_allocate_or_recalculate() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let mut calc = CheapCalculator::default();
    {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        assert!(optimizable.get_value()?.is_finite());

        let (allocations, result) = count_allocations(|| -> ase::Result<()> {
            for _ in 0..200 {
                assert!(optimizable.get_value()?.is_finite());
            }
            Ok(())
        });
        result?;
        assert!(
            allocations <= 1,
            "cached AtomsOptimizable::get_value allocated {allocations} times"
        );
    }
    assert_eq!(calc.calls, 1);
    Ok(())
}

#[test]
fn bussi_verlet_reuses_forces_across_steps() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    atoms.set_velocities_bohr_per_au(&[[0.01, 0.0, 0.0], [0.0, -0.01, 0.0]])?;
    let mut calc = CheapCalculator::default();

    MolecularDynamics::bussi()
        .with_steps(3)
        .with_timestep_fs(0.2)
        .with_temperature_k(300.0)
        .with_store_frames(false)
        .with_seed(17)
        .run(&mut atoms, &mut calc)?;

    assert_eq!(calc.force_calls, 4);
    Ok(())
}

#[test]
fn borrowed_electronic_getters_do_not_allocate_on_cache_hits() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    assert!(calc.eigenvalue_spectrum(&atoms)?.is_gamma_only());

    let (allocations, result) = count_allocations(|| -> ase::Result<()> {
        for _ in 0..200 {
            let eigenvalues_len = calc.get_eigenvalues_view(&atoms, 0, 0)?.len();
            let occupations_len = calc.get_occupation_numbers_view(&atoms, 0, 0)?.len();
            let weights_len = calc.get_k_point_weights_view(&atoms)?.len();
            assert_eq!(eigenvalues_len, occupations_len);
            assert_eq!(weights_len, 1);
        }
        Ok(())
    });
    result?;
    assert!(
        allocations <= 1,
        "borrowed electronic getter loop allocated {allocations} times"
    );
    assert_eq!(calc.evaluations(), 1);
    assert_eq!(calc.electronic_spectrum_builds(), 1);
    Ok(())
}
