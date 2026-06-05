use ase::{Atoms, Method, PlaczekRaman, TbCalculator, TbOptimizer, TransitionResponseMethod};
use mctc::env::Real;

const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: Real = 27.211_386_245_988 / 0.529_177_210_92;

fn water() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(
        &["O", "H", "H"],
        &[
            [0.000000, 0.000000, 0.000000],
            [0.000000, 1.432336, 1.107152],
            [0.000000, -1.432336, 1.107152],
        ],
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let optimize = std::env::args().any(|arg| arg == "--optimize");
    let mut atoms = water()?;

    if optimize {
        let mut opt_calc = TbCalculator::new(Method::Gfn2, &atoms)?;
        let result = TbOptimizer::lbfgs_line_search()
            .with_fmax(1.0e-5 / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM)
            .with_max_steps(100)
            .with_maxstep_angstrom(0.2)
            .with_alpha(70.0)
            .with_optimize_cell(false)
            .run(&mut atoms, &mut opt_calc)?;
        println!("optimized=true");
        println!("optimizer_converged={}", result.converged);
        println!("optimizer_steps={}", result.steps);
        println!("optimizer_evaluations={}", result.evaluations);
        println!(
            "optimizer_final_fmax_ev_per_angstrom={:.12e}",
            result.final_force_max * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
        );
    } else {
        println!("optimized=false");
    }

    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    let data = PlaczekRaman::new(&atoms)
        .with_delta_bohr(0.01)
        .with_nfree(2)
        .with_response_method(TransitionResponseMethod::StdaXtbLinearResponse)
        .with_nstates(16)
        .with_frequencies_ev([0.0, 0.650_153_160, 1.165_265_080])
        .calculate(&atoms, &mut calc)?;

    println!("backend=rust-ase-gfn2-stda");
    println!("response_method={:?}", data.response_method());
    println!("response_nstates={}", data.nstates());
    println!("response_frequencies_ev={:?}", data.frequencies_ev());
    println!("activities_unit=Angstrom^4/amu");
    println!("mode frequency_cm_inv activity_0ev activity_0p65015316ev activity_1p16526508ev");
    let frequencies = data.vibrations().frequencies_cm_inv();
    let activities = data.activities_by_frequency();
    for (mode, frequency) in frequencies.iter().enumerate() {
        println!(
            "{} {:.8} {:.12e} {:.12e} {:.12e}",
            mode,
            if frequency.imaginary.abs() > 0.0 {
                -frequency.imaginary
            } else {
                frequency.real
            },
            activities[0][mode],
            activities[1][mode],
            activities[2][mode],
        );
    }

    Ok(())
}
