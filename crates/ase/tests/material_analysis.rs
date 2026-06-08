use ase::{
    Atoms, Calculation, Calculator, ElasticAnalysis, EosModel, EquationOfState, ExcitationMethod,
    ExcitationSpectrum, ExcitedState, MdAnalysis, MdFrame, PhotoSpectrum,
};
use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{Array1, Array2};

fn birch_murnaghan_energy(volume: Real, e0: Real, v0: Real, b0: Real, bp: Real) -> Real {
    let eta = (v0 / volume).powf(2.0 / 3.0) - 1.0;
    e0 + 9.0 * v0 * b0 / 16.0
        * (bp * eta.powi(3) + (6.0 - 4.0 * (v0 / volume).powf(2.0 / 3.0)) * eta.powi(2))
}

#[test]
fn eos_birch_murnaghan_recovers_reference_parameters() -> ase::Result<()> {
    let e0 = -5.0;
    let v0 = 16.0;
    let b0 = 0.45;
    let bp = 4.2;
    let volumes = vec![13.6, 14.4, 15.2, 16.0, 16.8, 17.6, 18.4];
    let energies = volumes
        .iter()
        .map(|&volume| birch_murnaghan_energy(volume, e0, v0, b0, bp))
        .collect::<Vec<_>>();

    let fit = EquationOfState::new(volumes, energies)
        .with_model(EosModel::BirchMurnaghan)
        .fit()?;

    assert!((fit.e0 - e0).abs() < 1.0e-8);
    assert!((fit.v0 - v0).abs() < 1.0e-8);
    assert!((fit.b0 - b0).abs() < 1.0e-8);
    assert!((fit.bp - bp).abs() < 1.0e-7);
    Ok(())
}

#[test]
fn eos_p3_uses_ase_polynomial_in_volume() -> ase::Result<()> {
    let volumes = vec![8.0, 9.0, 10.0, 11.0, 12.0];
    let energies = volumes
        .iter()
        .map(|&volume| -2.0 + 0.2 * (volume - 10.0) * (volume - 10.0))
        .collect::<Vec<_>>();

    let fit = EquationOfState::new(volumes, energies)
        .with_model(EosModel::P3)
        .fit()?;

    assert!((fit.e0 + 2.0).abs() < 1.0e-10, "{fit:?}");
    assert!((fit.v0 - 10.0).abs() < 1.0e-10, "{fit:?}");
    assert!((fit.b0 - 4.0).abs() < 1.0e-10, "{fit:?}");
    Ok(())
}

#[derive(Debug, Clone)]
struct LinearElasticCalculator {
    reference_cell: Matrix3<Real>,
    c: [[Real; 6]; 6],
    calls: usize,
    stress_calls: usize,
}

impl LinearElasticCalculator {
    fn strain_voigt(&self, atoms: &Atoms) -> [Real; 6] {
        let cell = atoms.cell().copied().unwrap();
        let deformation = cell * self.reference_cell.try_inverse().unwrap();
        let strain = 0.5 * (deformation + deformation.transpose()) - Matrix3::identity();
        [
            strain[(0, 0)],
            strain[(1, 1)],
            strain[(2, 2)],
            2.0 * strain[(1, 2)],
            2.0 * strain[(0, 2)],
            2.0 * strain[(0, 1)],
        ]
    }
}

impl Calculator for LinearElasticCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.calls += 1;
        if properties.iter().any(|property| *property == "stress") {
            self.stress_calls += 1;
        }
        let strain = self.strain_voigt(atoms);
        let mut stress_voigt = [0.0; 6];
        for i in 0..6 {
            stress_voigt[i] = (0..6).map(|j| self.c[i][j] * strain[j]).sum::<Real>();
        }
        let stress = Array2::from_shape_vec(
            (3, 3),
            vec![
                stress_voigt[0],
                stress_voigt[5],
                stress_voigt[4],
                stress_voigt[5],
                stress_voigt[1],
                stress_voigt[3],
                stress_voigt[4],
                stress_voigt[3],
                stress_voigt[2],
            ],
        )
        .unwrap();
        let volume = atoms.cell().unwrap().determinant().abs();
        let energy = 0.5 * volume * (0..6).map(|i| strain[i] * stress_voigt[i]).sum::<Real>();
        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: None,
            forces: properties
                .iter()
                .any(|property| *property == "forces")
                .then(|| Array2::zeros((atoms.len(), 3))),
            stress: properties
                .iter()
                .any(|property| *property == "stress")
                .then_some(stress),
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

#[test]
fn elastic_analysis_recovers_cubic_tensor_and_moduli() -> ase::Result<()> {
    let cell = Matrix3::identity() * 8.0;
    let atoms = Atoms::from_structure(
        Structure::new(vec![Element::Silicon], vec![Point3::origin()])?
            .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk),
    );
    let mut c = [[0.0; 6]; 6];
    let c11 = 1.65;
    let c12 = 0.64;
    let c44 = 0.79;
    for i in 0..3 {
        c[i][i] = c11;
        for j in 0..3 {
            if i != j {
                c[i][j] = c12;
            }
        }
    }
    for i in 3..6 {
        c[i][i] = c44;
    }
    let mut calc = LinearElasticCalculator {
        reference_cell: cell,
        c,
        calls: 0,
        stress_calls: 0,
    };

    let elastic = ElasticAnalysis::new(&atoms)
        .with_delta(1.0e-4)
        .calculate(&mut calc)?;

    assert!((elastic.tensor()[0][0] - c11).abs() < 1.0e-8);
    assert!((elastic.tensor()[0][1] - c12).abs() < 1.0e-8);
    assert!((elastic.tensor()[3][3] - c44).abs() < 1.0e-8);
    assert!((elastic.voigt_bulk_modulus() - (c11 + 2.0 * c12) / 3.0).abs() < 1.0e-8);
    assert!(elastic.is_cubic_stable());
    assert_eq!(calc.calls, 12);
    assert_eq!(calc.stress_calls, 12);
    Ok(())
}

#[derive(Debug, Clone)]
struct CountingVolumeCalculator {
    calls: usize,
    energy_calls: usize,
}

impl Calculator for CountingVolumeCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.calls += 1;
        if properties.iter().any(|property| *property == "energy") {
            self.energy_calls += 1;
        }
        let energy = atoms.cell().unwrap().determinant().abs();
        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: None,
            forces: None,
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

#[test]
fn eos_scan_uses_one_energy_evaluation_per_volume() -> ase::Result<()> {
    let cell = Matrix3::identity() * 4.0;
    let atoms = Atoms::from_structure(
        Structure::new(vec![Element::Silicon], vec![Point3::origin()])?
            .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk),
    );
    let mut calc = CountingVolumeCalculator {
        calls: 0,
        energy_calls: 0,
    };
    let scales = [0.98, 1.0, 1.02, 1.04];

    let scan = EquationOfState::scan(&atoms, &mut calc, &scales)?;

    assert_eq!(scan.volumes.len(), scales.len());
    assert_eq!(scan.energies.len(), scales.len());
    assert_eq!(calc.calls, scales.len());
    assert_eq!(calc.energy_calls, scales.len());
    Ok(())
}

#[test]
fn photo_spectrum_folds_excitations_and_reports_oscillator_summary() -> ase::Result<()> {
    let spectrum = ExcitationSpectrum {
        method: ExcitationMethod::StdaXtb,
        states: vec![
            ExcitedState {
                energy_ev: 2.0,
                oscillator_strength: Some(0.5),
                transition_dipole_au: Some([1.0, 0.0, 0.0]),
                dominant_transitions: Vec::new(),
            },
            ExcitedState {
                energy_ev: 3.0,
                oscillator_strength: Some(1.0),
                transition_dipole_au: Some([0.0, 1.0, 0.0]),
                dominant_transitions: Vec::new(),
            },
            ExcitedState {
                energy_ev: 4.0,
                oscillator_strength: None,
                transition_dipole_au: None,
                dominant_transitions: Vec::new(),
            },
        ],
    };

    let photo = PhotoSpectrum::from_excitations(&spectrum);
    let folded = photo.gaussian(1.0, 4.0, 1.0, 0.2)?;

    assert_eq!(photo.bright_state_count(0.1), 2);
    assert_eq!(photo.first_bright_energy_ev(0.1), Some(2.0));
    assert!((photo.oscillator_strength_sum() - 1.5).abs() < 1.0e-12);
    assert_eq!(folded.energies_ev, vec![1.0, 2.0, 3.0, 4.0]);
    assert!(folded.intensities[2] > folded.intensities[1]);
    assert!(folded.intensities[1] > folded.intensities[0]);
    Ok(())
}

fn frame(step: usize, time_fs: Real, x: Real, velocity_x: Real) -> ase::Result<MdFrame> {
    let mut atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[x, 0.0, 0.0]])?;
    atoms.set_velocities_bohr_per_au(&[[velocity_x, 0.0, 0.0]])?;
    Ok(MdFrame {
        step,
        time_fs,
        potential_energy: 0.0,
        kinetic_energy: atoms.kinetic_energy(),
        total_energy: atoms.kinetic_energy(),
        temperature_k: atoms.temperature_k(),
        atoms,
    })
}

fn pbc_frame(
    step: usize,
    time_fs: Real,
    x: Real,
    velocity_x: Real,
    cell_length: Real,
) -> ase::Result<MdFrame> {
    let mut frame = frame(step, time_fs, x, velocity_x)?;
    frame
        .atoms
        .set_cell(Matrix3::identity() * cell_length, PeriodicBoundary::Bulk);
    Ok(frame)
}

fn multi_velocity_frame(
    step: usize,
    time_fs: Real,
    velocities: [[Real; 3]; 2],
) -> ase::Result<MdFrame> {
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    atoms.set_velocities_bohr_per_au(&velocities)?;
    Ok(MdFrame {
        step,
        time_fs,
        potential_energy: 0.0,
        kinetic_energy: atoms.kinetic_energy(),
        total_energy: atoms.kinetic_energy(),
        temperature_k: atoms.temperature_k(),
        atoms,
    })
}

#[test]
fn md_analysis_reports_msd_diffusion_and_velocity_autocorrelation() -> ase::Result<()> {
    let frames = vec![
        frame(0, 0.0, 0.0, 0.2)?,
        frame(1, 1.0, 6.0_f64.sqrt(), 0.2)?,
        frame(2, 2.0, 12.0_f64.sqrt(), 0.2)?,
        frame(3, 3.0, 18.0_f64.sqrt(), 0.2)?,
    ];

    let analysis = MdAnalysis::new(&frames)?;
    let msd = analysis.mean_squared_displacement()?;
    let vacf = analysis.velocity_autocorrelation()?;

    assert_eq!(msd.times_fs, vec![0.0, 1.0, 2.0, 3.0]);
    assert!((msd.values_bohr2[3] - 18.0).abs() < 1.0e-12);
    assert!((msd.diffusion_coefficient_bohr2_per_fs(3)? - 1.0).abs() < 1.0e-12);
    assert_eq!(vacf.times_fs, msd.times_fs);
    assert!((vacf.values[0] - 0.04).abs() < 1.0e-12);
    assert!((vacf.normalized()[3] - 1.0).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn md_analysis_unwraps_pbc_displacements_for_msd() -> ase::Result<()> {
    let frames = vec![
        pbc_frame(0, 0.0, 9.0, 0.0, 10.0)?,
        pbc_frame(1, 1.0, 1.0, 0.0, 10.0)?,
    ];

    let analysis = MdAnalysis::new(&frames)?;
    let msd = analysis.mean_squared_displacement()?;

    assert!((msd.values_bohr2[1] - 4.0).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn md_analysis_vacf_uses_multiple_time_origins() -> ase::Result<()> {
    let frames = vec![
        frame(0, 0.0, 0.0, 1.0)?,
        frame(1, 1.0, 0.0, 2.0)?,
        frame(2, 2.0, 0.0, 3.0)?,
    ];

    let analysis = MdAnalysis::new(&frames)?;
    let vacf = analysis.velocity_autocorrelation()?;

    assert_eq!(vacf.times_fs, vec![0.0, 1.0, 2.0]);
    assert!((vacf.values[0] - 14.0 / 3.0).abs() < 1.0e-12);
    assert!((vacf.values[1] - 4.0).abs() < 1.0e-12);
    assert!((vacf.values[2] - 3.0).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn md_analysis_vacf_fft_matches_direct_multi_origin_reference() -> ase::Result<()> {
    let frames = vec![
        multi_velocity_frame(0, 0.0, [[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])?,
        multi_velocity_frame(1, 1.0, [[2.0, 0.0, 1.0], [1.0, 0.0, 2.0]])?,
        multi_velocity_frame(2, 2.0, [[3.0, 1.0, 0.0], [2.0, 2.0, 0.0]])?,
        multi_velocity_frame(3, 3.0, [[4.0, 0.0, 1.0], [3.0, 1.0, 1.0]])?,
    ];

    let analysis = MdAnalysis::new(&frames)?;
    let all_atoms = analysis.velocity_autocorrelation()?;
    let atom0 = analysis.velocity_autocorrelation_for_atoms(&[0])?;

    assert_eq!(all_atoms.times_fs, vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(atom0.times_fs, all_atoms.times_fs);
    for (actual, expected) in all_atoms
        .values
        .iter()
        .zip([63.0 / 8.0, 16.0 / 3.0, 21.0 / 4.0, 3.0])
    {
        assert!((actual - expected).abs() < 1.0e-12);
    }
    for (actual, expected) in atom0.values.iter().zip([37.0 / 4.0, 20.0 / 3.0, 7.0, 4.0]) {
        assert!((actual - expected).abs() < 1.0e-12);
    }
    Ok(())
}

#[test]
fn md_analysis_diffusion_fit_can_use_time_window() -> ase::Result<()> {
    let msd = ase::MeanSquaredDisplacement {
        times_fs: vec![0.0, 1.0, 2.0, 3.0],
        values_bohr2: vec![0.0, 0.1, 12.0, 18.0],
    };

    assert!((msd.diffusion_coefficient_bohr2_per_fs_window(3, 2.0, 3.0)? - 1.0).abs() < 1.0e-12);
    Ok(())
}
