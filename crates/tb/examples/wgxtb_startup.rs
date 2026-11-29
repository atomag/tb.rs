//! Measure preparation separately from SCF and orbital relaxation.
use mctc::{io::Element, Structure};
use std::time::Instant;
use tb::xtb::{Gxtb, ScfOptions, Wgxtb, WgxtbSpace};

fn main() -> tb::Result<()> {
    let count: usize = std::env::args()
        .nth(1)
        .unwrap_or("1".into())
        .parse()
        .unwrap();
    let gpu = std::env::args().nth(2).as_deref() == Some("wgpu");
    let solve = std::env::args().nth(3).as_deref() == Some("solve");
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    for i in 0..count {
        let x = 5.0 * (i % 4) as f64;
        let y = 5.0 * (i / 4) as f64;
        for (element, p) in [
            (Element::O, [x, y, 0.0]),
            (Element::H, [x + 1.43, y, 1.11]),
            (Element::H, [x - 1.43, y, 1.11]),
        ] {
            elements.push(element);
            positions.push(p.into());
        }
    }
    let structure = Structure::new(elements, positions)?;
    let start = Instant::now();
    let mut native = Gxtb::default().prepare(structure.clone())?;
    let native_ms = start.elapsed().as_secs_f64() * 1000.0;
    let options = ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-11,
        max_iter: 200,
        ..Default::default()
    };
    let start = Instant::now();
    let native_cycles = if solve {
        let anchor = native.energy(&options)?;
        assert!(anchor.convergence.converged);
        anchor.convergence.iterations
    } else {
        0
    };
    let anchor_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let grid = tb::xtb::wgxtb::MolecularGrid::build(&structure, 1, true)?;
    let grid_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    #[cfg(feature = "webgpu")]
    let space = if gpu {
        WgxtbSpace::from_native_for_webgpu(&native, &[1.0], 1, None)?
    } else {
        WgxtbSpace::from_native(&native, &[1.0], 1)?
    };
    #[cfg(not(feature = "webgpu"))]
    let space = WgxtbSpace::from_native(&native, &[1.0], 1)?;
    let space_ms = start.elapsed().as_secs_f64() * 1000.0;
    let n = space.physical.dimension();
    let start = Instant::now();
    #[cfg(feature = "webgpu")]
    let space = if gpu { space.with_webgpu()? } else { space };
    let upload_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let (energy, iterations) = if solve {
        let state = native.state()?.expect("converged native state");
        let model = Wgxtb::prepare_from_space(&native, &options, state, &space)?;
        let (_, result, iterations) =
            model.minimize(&vec![0.0; model.dimension()], None, 1e-5, 80)?;
        (result.energy_hartree.to_string(), iterations)
    } else {
        ("null".into(), 0)
    };
    let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!("{{\"waters\":{count},\"gpu\":{gpu},\"nao\":{n},\"grids\":{},\"native_ms\":{native_ms},\"grid_ms\":{grid_ms},\"space_ms\":{space_ms},\"upload_ms\":{upload_ms},\"anchor_ms\":{anchor_ms},\"native_cycles\":{native_cycles},\"solve_ms\":{solve_ms},\"iterations\":{iterations},\"energy\":{energy},\"overlap_trace\":{}}}",
        grid.coords.len(), space.physical.overlap().diag().sum());
    Ok(())
}
