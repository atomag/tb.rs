use ase::{
    Atoms, Calculator, EigenvalueSpectrum, ElectronicDos, ElectronicStructureCalculator, Method,
    ProjectedDos, TbCalculator,
};
use mctc::env::Real;
use ndarray::{array, Array1};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::PI;
use std::time::Instant;
use tblite::wavefunction::Wavefunction;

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

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual={actual:.16e} expected={expected:.16e} diff={:.3e} tol={tol:.3e}",
        (actual - expected).abs()
    );
}

fn assert_overlap_orthonormal(
    wfn: &tblite::wavefunction::Wavefunction,
    overlap: &ndarray::Array2<Real>,
) {
    for (spin, coeff) in wfn.coeff.iter().enumerate() {
        assert_eq!(
            overlap.dim(),
            (coeff.nrows(), coeff.nrows()),
            "overlap shape must match coefficient rows for spin {spin}"
        );
        let sc = overlap.dot(coeff);
        let ctsc = coeff.t().dot(&sc);
        for row in 0..ctsc.nrows() {
            for col in 0..ctsc.ncols() {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert_close(ctsc[[row, col]], expected, 1.0e-8);
            }
        }
    }
}

#[test]
fn frontier_uses_occupations_and_checks_electron_count() -> ase::Result<()> {
    let spectrum = EigenvalueSpectrum::new(
        vec![vec![vec![-5.0, -1.0, 0.5]], vec![vec![-4.8, -0.8, 0.6]]],
        Some(vec![vec![vec![1.0, 1.0, 0.0]], vec![vec![1.0, 1.0, 0.0]]]),
        vec![1.0],
        Some(-0.15),
    )?;

    let frontier = spectrum.frontier()?;

    assert_eq!(frontier.homo.as_ref().map(|orb| orb.spin), Some(1));
    assert_eq!(frontier.homo.as_ref().map(|orb| orb.band), Some(1));
    assert_eq!(frontier.lumo.as_ref().map(|orb| orb.spin), Some(0));
    assert_eq!(frontier.lumo.as_ref().map(|orb| orb.band), Some(2));
    assert_close(frontier.gap_ev.unwrap(), 1.3, 1.0e-12);
    assert_close(spectrum.electron_count()?, 4.0, 1.0e-12);
    spectrum.check_electron_count(4.0, 1.0e-12)?;
    assert!(spectrum.check_electron_count(3.0, 1.0e-12).is_err());
    Ok(())
}

#[test]
fn spectrum_uses_array3_storage_and_marks_gamma_only() -> ase::Result<()> {
    let spectrum = EigenvalueSpectrum::new(
        vec![vec![vec![-5.0, -1.0, 0.5]], vec![vec![-4.8, -0.8, 0.6]]],
        Some(vec![vec![vec![1.0, 1.0, 0.0]], vec![vec![1.0, 1.0, 0.0]]]),
        vec![1.0],
        Some(-0.15),
    )?;

    assert_eq!(spectrum.eigenvalues_ev().shape(), &[2, 1, 3]);
    assert_eq!(spectrum.occupations().unwrap().shape(), &[2, 1, 3]);
    assert!(spectrum.is_gamma_only());
    assert_close(spectrum.eigenvalues_ev()[[1, 0, 2]], 0.6, 1.0e-12);
    Ok(())
}

#[test]
fn ase_style_gaussian_dos_matches_formula_and_integrates_states() -> ase::Result<()> {
    let spectrum = EigenvalueSpectrum::new(
        vec![vec![vec![-1.0, 1.0]]],
        Some(vec![vec![vec![2.0, 0.0]]]),
        vec![1.0],
        Some(0.0),
    )?;

    let dos = ElectronicDos::gaussian(&spectrum, 0.2, Some((-2.0, 2.0)), 9)?;
    let width: Real = 0.2;
    let expected_at_zero = 2.0
        * ((-((0.0 + 1.0) / width).powi(2)).exp() + (-((0.0 - 1.0) / width).powi(2)).exp())
        / (PI.sqrt() * width);

    assert_close(dos.energies_ev()[4], 0.0, 1.0e-12);
    assert_close(dos.total_dos()[4], expected_at_zero, 1.0e-15);

    let dense = ElectronicDos::gaussian(&spectrum, 0.2, Some((-6.0, 6.0)), 12_001)?;
    assert_close(*dense.integrated_total_dos().last().unwrap(), 4.0, 5.0e-4);
    Ok(())
}

#[test]
fn lorentzian_dos_matches_formula() -> ase::Result<()> {
    let spectrum = EigenvalueSpectrum::new(
        vec![vec![vec![0.0]]],
        Some(vec![vec![vec![1.0]]]),
        vec![1.0],
        Some(0.0),
    )?;

    let dos = ElectronicDos::lorentzian(&spectrum, 0.5, Some((-1.0, 1.0)), 3)?;

    assert_close(dos.energies_ev()[1], 0.0, 1.0e-12);
    assert_close(dos.total_dos()[1], 2.0 / (PI * 0.5), 1.0e-12);
    Ok(())
}

#[test]
fn projected_dos_from_mulliken_weights_sums_to_total_for_atoms_and_shells() -> ase::Result<()> {
    let mut wfn = Wavefunction::default();
    wfn.nspin = 1;
    wfn.emo = vec![Array1::from_vec(vec![
        -1.0 / 27.211_386_245_988,
        1.0 / 27.211_386_245_988,
    ])];
    wfn.focc = vec![Array1::from_vec(vec![2.0, 0.0])];
    wfn.coeff = vec![array![[1.0, 0.0], [0.0, 1.0]]];
    wfn.ao_to_atom = vec![0, 1];
    wfn.ao_to_shell = vec![0, 1];
    wfn.shell_to_atom = vec![0, 1];
    let overlap = array![[1.0, 0.0], [0.0, 1.0]];

    let atom_pdos =
        ProjectedDos::from_wavefunction_atoms(&wfn, &overlap, 0.2, Some((-2.0, 2.0)), 401)?;
    let shell_pdos =
        ProjectedDos::from_wavefunction_shells(&wfn, &overlap, 0.2, Some((-2.0, 2.0)), 401)?;

    for i in 0..atom_pdos.energies_ev().len() {
        let atom_sum = atom_pdos.series_dos(0)?[i] + atom_pdos.series_dos(1)?[i];
        let shell_sum = shell_pdos.series_dos(0)?[i] + shell_pdos.series_dos(1)?[i];
        assert_close(atom_sum, atom_pdos.total_dos()[i], 1.0e-12);
        assert_close(shell_sum, shell_pdos.total_dos()[i], 1.0e-12);
    }

    assert!(atom_pdos.series_dos(0)?[100] > atom_pdos.series_dos(1)?[100]);
    assert!(atom_pdos.series_dos(1)?[300] > atom_pdos.series_dos(0)?[300]);
    Ok(())
}

#[test]
fn projected_dos_mulliken_uses_overlap_not_squared_coefficients() -> ase::Result<()> {
    let overlap = array![[1.0, 0.5], [0.5, 1.0]];
    let norm = 0.84_f64.sqrt().recip();
    let mut wfn = Wavefunction::default();
    wfn.nspin = 1;
    wfn.emo = vec![Array1::from_vec(vec![-1.0 / ase::HARTREE_TO_EV])];
    wfn.focc = vec![Array1::from_vec(vec![2.0])];
    wfn.coeff = vec![array![[0.8 * norm], [0.2 * norm]]];
    wfn.ao_to_atom = vec![0, 1];
    wfn.ao_to_shell = vec![0, 1];
    wfn.shell_to_atom = vec![0, 1];

    let pdos = ProjectedDos::from_wavefunction_atoms(&wfn, &overlap, 0.2, Some((-2.0, 2.0)), 401)?;

    let center = 100;
    assert_close(pdos.energies_ev()[center], -1.0, 1.0e-12);
    assert_close(
        pdos.series_dos(0)?[center] / pdos.total_dos()[center],
        0.72 / 0.84,
        1.0e-12,
    );
    assert_close(
        pdos.series_dos(1)?[center] / pdos.total_dos()[center],
        0.12 / 0.84,
        1.0e-12,
    );
    Ok(())
}

#[test]
fn ase_style_dos_window_defaults_follow_eigenvalue_padding() -> ase::Result<()> {
    let spectrum = EigenvalueSpectrum::new(
        vec![vec![vec![-2.0, 0.0, 3.0]]],
        Some(vec![vec![vec![2.0, 2.0, 0.0]]]),
        vec![1.0],
        Some(1.0),
    )?;

    let dos = ElectronicDos::gaussian(&spectrum, 0.2, None, 401)?;

    assert_close(dos.energies_ev()[0], -4.0, 1.0e-12);
    assert_close(*dos.energies_ev().last().unwrap(), 3.0, 1.0e-12);
    Ok(())
}

#[test]
fn tb_calculator_electronic_spectrum_reuses_cached_wavefunction() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    calc.clear_evaluations();

    let spectrum = calc.get_eigenvalue_spectrum(&atoms)?;
    let first_evaluations = calc.evaluations();
    let eigenvalues = calc.get_eigenvalues(&atoms, 0, 0)?;
    let occupations = calc.get_occupation_numbers(&atoms, 0, 0)?;
    let weights = calc.get_k_point_weights(&atoms)?;
    let second_evaluations = calc.evaluations();

    assert_eq!(first_evaluations, 1);
    assert_eq!(second_evaluations, 1);
    assert_eq!(weights, vec![1.0]);
    assert_eq!(
        spectrum.get_number_of_spins(),
        calc.get_number_of_spins(&atoms)?
    );
    assert_eq!(eigenvalues.len(), occupations.len());
    assert!(!eigenvalues.is_empty());
    assert!(calc.get_fermi_level(&atoms)?.is_finite());
    Ok(())
}

#[test]
fn tb_calculator_electronic_spectrum_exposes_cached_overlap() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    calc.clear_evaluations();

    let spectrum = calc.get_eigenvalue_spectrum(&atoms)?;
    let first_evaluations = calc.evaluations();
    let wfn = calc.wavefunction().unwrap().clone();
    {
        let overlap = calc.get_overlap_matrix(&atoms)?;
        assert_eq!(overlap.nrows(), spectrum.get_number_of_bands());
        assert_eq!(overlap.ncols(), spectrum.get_number_of_bands());
        assert_overlap_orthonormal(&wfn, overlap);
    }
    let second_evaluations = calc.evaluations();

    assert_eq!(first_evaluations, 1);
    assert_eq!(second_evaluations, 1);
    Ok(())
}

#[test]
fn tb_calculator_electronic_spectrum_reuses_energy_overlap_cache() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    calc.clear_evaluations();

    let energy = calc.get_potential_energy(&atoms)?;
    let first_evaluations = calc.evaluations();
    let spectrum = calc.get_eigenvalue_spectrum(&atoms)?;
    let second_evaluations = calc.evaluations();
    let wfn = calc.wavefunction().unwrap().clone();
    {
        let overlap = calc.get_overlap_matrix(&atoms)?;
        assert_eq!(overlap.nrows(), spectrum.get_number_of_bands());
        assert_overlap_orthonormal(&wfn, overlap);
    }
    let third_evaluations = calc.evaluations();

    assert!(energy.is_finite());
    assert_eq!(first_evaluations, 1);
    assert_eq!(second_evaluations, 1);
    assert_eq!(third_evaluations, 1);
    Ok(())
}

#[test]
fn repeated_electronic_getters_reuse_backend_and_spectrum_cache() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    calc.clear_evaluations();

    assert!(calc.eigenvalue_spectrum(&atoms)?.is_gamma_only());
    assert_eq!(calc.evaluations(), 1);
    assert_eq!(calc.electronic_spectrum_builds(), 1);

    let started = Instant::now();
    let (allocations, result) = count_allocations(|| -> ase::Result<()> {
        for _ in 0..200 {
            assert!(calc.eigenvalue_spectrum(&atoms)?.is_gamma_only());
            let eigenvalues = calc.get_eigenvalues(&atoms, 0, 0)?;
            let occupations = calc.get_occupation_numbers(&atoms, 0, 0)?;
            let weights = calc.get_k_point_weights(&atoms)?;
            let fermi = calc.get_fermi_level(&atoms)?;
            assert_eq!(weights.as_slice(), &[1.0]);
            assert_eq!(eigenvalues.len(), occupations.len());
            assert!(fermi.is_finite());
        }
        Ok(())
    });
    result?;
    let elapsed = started.elapsed();

    assert_eq!(calc.evaluations(), 1);
    assert_eq!(calc.electronic_spectrum_builds(), 1);
    assert!(
        allocations <= 800,
        "cached electronic getter loop allocated {allocations} times"
    );
    assert!(
        elapsed.as_secs_f64() < 5.0,
        "cached electronic getter loop took {elapsed:?}"
    );
    Ok(())
}
