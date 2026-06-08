use ase::{
    Atoms, Calculation, Calculator, ElasticAnalysis, EosModel, EquationOfState, ExcitationMethod,
    ExcitationSpectrum, ExcitedState, MdAnalysis, MdFrame, PhotoSpectrum,
};
use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{Array1, Array2};
use std::hint::black_box;
use std::time::Instant;

fn birch_murnaghan_energy(volume: Real, e0: Real, v0: Real, b0: Real, bp: Real) -> Real {
    let eta = (v0 / volume).powf(2.0 / 3.0) - 1.0;
    e0 + 9.0 * v0 * b0 / 16.0
        * (bp * eta.powi(3) + (6.0 - 4.0 * (v0 / volume).powf(2.0 / 3.0)) * eta.powi(2))
}

#[derive(Debug, Clone)]
struct LinearElasticCalculator {
    reference_cell: Matrix3<Real>,
    c: [[Real; 6]; 6],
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

#[derive(Debug, Clone)]
struct MaterialAnalysisOutput {
    eos_v0: Real,
    eos_e0: Real,
    eos_b0: Real,
    eos_bp: Real,
    elastic_c11: Real,
    elastic_c12: Real,
    elastic_c44: Real,
    elastic_bulk_voigt: Real,
    elastic_shear_voigt: Real,
    photo_oscillator_strength_sum: Real,
    photo_first_bright_ev: Real,
    photo_intensity_2ev: Real,
    photo_intensity_3ev: Real,
    md_msd_final_bohr2: Real,
    md_diffusion_bohr2_per_fs: Real,
    md_vacf0: Real,
    md_vacf_norm_final: Real,
}

impl MaterialAnalysisOutput {
    fn checksum(&self) -> Real {
        self.eos_v0
            + self.eos_e0
            + self.eos_b0
            + self.eos_bp
            + self.elastic_c11
            + self.elastic_c12
            + self.elastic_c44
            + self.elastic_bulk_voigt
            + self.elastic_shear_voigt
            + self.photo_oscillator_strength_sum
            + self.photo_first_bright_ev
            + self.photo_intensity_2ev
            + self.photo_intensity_3ev
            + self.md_msd_final_bohr2
            + self.md_diffusion_bohr2_per_fs
            + self.md_vacf0
            + self.md_vacf_norm_final
    }
}

fn run_once() -> Result<MaterialAnalysisOutput, Box<dyn std::error::Error>> {
    let e0 = -5.0;
    let v0 = 16.0;
    let b0 = 0.45;
    let bp = 4.2;
    let volumes = vec![13.6, 14.4, 15.2, 16.0, 16.8, 17.6, 18.4];
    let energies = volumes
        .iter()
        .map(|&volume| birch_murnaghan_energy(volume, e0, v0, b0, bp))
        .collect::<Vec<_>>();
    let eos = EquationOfState::new(volumes, energies)
        .with_model(EosModel::BirchMurnaghan)
        .fit()?;

    let cell = Matrix3::identity() * 8.0;
    let atoms = Atoms::from_structure(
        Structure::new(vec![Element::Silicon], vec![Point3::origin()])?
            .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk),
    );
    let mut c = [[0.0; 6]; 6];
    for i in 0..3 {
        c[i][i] = 1.65;
        for j in 0..3 {
            if i != j {
                c[i][j] = 0.64;
            }
        }
    }
    c[3][3] = 0.79;
    c[4][4] = 0.79;
    c[5][5] = 0.79;
    let mut calc = LinearElasticCalculator {
        reference_cell: cell,
        c,
    };
    let elastic = ElasticAnalysis::new(&atoms)
        .with_delta(1.0e-4)
        .calculate(&mut calc)?;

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
        ],
    };
    let photo = PhotoSpectrum::from_excitations(&spectrum);
    let folded = photo.gaussian(1.0, 4.0, 1.0, 0.2)?;

    let frames = vec![
        frame(0, 0.0, 0.0, 0.2)?,
        frame(1, 1.0, 6.0_f64.sqrt(), 0.2)?,
        frame(2, 2.0, 12.0_f64.sqrt(), 0.2)?,
        frame(3, 3.0, 18.0_f64.sqrt(), 0.2)?,
    ];
    let analysis = MdAnalysis::new(&frames)?;
    let msd = analysis.mean_squared_displacement()?;
    let vacf = analysis.velocity_autocorrelation()?;

    Ok(MaterialAnalysisOutput {
        eos_v0: eos.v0,
        eos_e0: eos.e0,
        eos_b0: eos.b0,
        eos_bp: eos.bp,
        elastic_c11: elastic.tensor()[0][0],
        elastic_c12: elastic.tensor()[0][1],
        elastic_c44: elastic.tensor()[3][3],
        elastic_bulk_voigt: elastic.voigt_bulk_modulus(),
        elastic_shear_voigt: elastic.voigt_shear_modulus(),
        photo_oscillator_strength_sum: photo.oscillator_strength_sum(),
        photo_first_bright_ev: photo.first_bright_energy_ev(0.1).unwrap(),
        photo_intensity_2ev: folded.intensities[1],
        photo_intensity_3ev: folded.intensities[2],
        md_msd_final_bohr2: msd.values_bohr2[3],
        md_diffusion_bohr2_per_fs: msd.diffusion_coefficient_bohr2_per_fs(3)?,
        md_vacf0: vacf.values[0],
        md_vacf_norm_final: vacf.normalized()[3],
    })
}

fn print_output(output: &MaterialAnalysisOutput) {
    println!("eos_v0={:.16e}", output.eos_v0);
    println!("eos_e0={:.16e}", output.eos_e0);
    println!("eos_b0={:.16e}", output.eos_b0);
    println!("eos_bp={:.16e}", output.eos_bp);
    println!("elastic_c11={:.16e}", output.elastic_c11);
    println!("elastic_c12={:.16e}", output.elastic_c12);
    println!("elastic_c44={:.16e}", output.elastic_c44);
    println!("elastic_bulk_voigt={:.16e}", output.elastic_bulk_voigt);
    println!("elastic_shear_voigt={:.16e}", output.elastic_shear_voigt);
    println!(
        "photo_oscillator_strength_sum={:.16e}",
        output.photo_oscillator_strength_sum
    );
    println!(
        "photo_first_bright_ev={:.16e}",
        output.photo_first_bright_ev
    );
    println!("photo_intensity_2ev={:.16e}", output.photo_intensity_2ev);
    println!("photo_intensity_3ev={:.16e}", output.photo_intensity_3ev);
    println!("md_msd_final_bohr2={:.16e}", output.md_msd_final_bohr2);
    println!(
        "md_diffusion_bohr2_per_fs={:.16e}",
        output.md_diffusion_bohr2_per_fs
    );
    println!("md_vacf0={:.16e}", output.md_vacf0);
    println!("md_vacf_norm_final={:.16e}", output.md_vacf_norm_final);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.get(1).map(String::as_str) == Some("--bench") {
        let iterations = args
            .get(2)
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(10_000);
        let start = Instant::now();
        let mut checksum = 0.0;
        for _ in 0..iterations {
            checksum += black_box(run_once()?.checksum());
        }
        let seconds = start.elapsed().as_secs_f64();
        println!("bench_iterations={iterations}");
        println!("bench_seconds={seconds:.16e}");
        println!(
            "bench_seconds_per_iteration={:.16e}",
            seconds / iterations as Real
        );
        println!("bench_checksum={checksum:.16e}");
        return Ok(());
    }

    let output = run_once()?;
    print_output(&output);
    Ok(())
}
