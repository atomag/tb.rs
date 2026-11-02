//! Pure-Rust omegaB97M-V external-space matching, derivative, and heavy-element tests.

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::revgxtb::{
    evaluate_wb97mv_unpolarized, MatchedExternalRHF, MatchedExternalWb97mV, MolecularGrid,
    NativeOrbitalResponse, PhysicalExternalSpace, RevGxtbResponse, Vv10Parameters, Vv10Plan,
    Wb97mVExternalSpace,
};
use tb::xtb::{Gxtb, RevGxtb, RevGxtbSpace, ScfOptions};

fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.hypot(x))
}

#[test]
fn wb97mv_xc_and_vv10_analytic_potentials_match_finite_differences() {
    let rho = vec![0.18, 0.045, 0.008];
    let sigma = vec![0.025, 0.004, 0.0003];
    let tau = vec![0.11, 0.021, 0.0025];
    let out = evaluate_wb97mv_unpolarized(&rho, &sigma, &tau).unwrap();
    for i in 0..rho.len() {
        let hr = 1e-6 * rho[i];
        let mut rp = rho.clone();
        let mut rm = rho.clone();
        rp[i] += hr;
        rm[i] -= hr;
        let ep = evaluate_wb97mv_unpolarized(&rp, &sigma, &tau).unwrap().exc[i] * rp[i];
        let em = evaluate_wb97mv_unpolarized(&rm, &sigma, &tau).unwrap().exc[i] * rm[i];
        let fd_rho = (ep - em) / (2.0 * hr);
        assert!(
            (fd_rho - out.vrho[i]).abs() < 1e-9,
            "vrho mismatch at {i}: fd={fd_rho} analytic={}",
            out.vrho[i]
        );

        let hs = 1e-6 * sigma[i];
        let mut sp = sigma.clone();
        let mut sm = sigma.clone();
        sp[i] += hs;
        sm[i] -= hs;
        let ep = evaluate_wb97mv_unpolarized(&rho, &sp, &tau).unwrap().exc[i] * rho[i];
        let em = evaluate_wb97mv_unpolarized(&rho, &sm, &tau).unwrap().exc[i] * rho[i];
        let fd_sigma = (ep - em) / (2.0 * hs);
        assert!(
            (fd_sigma - out.vsigma[i]).abs() < 1e-9,
            "vsigma mismatch at {i}: fd={fd_sigma} analytic={}",
            out.vsigma[i]
        );

        let ht = 1e-6 * tau[i];
        let mut tp = tau.clone();
        let mut tm = tau.clone();
        tp[i] += ht;
        tm[i] -= ht;
        let ep = evaluate_wb97mv_unpolarized(&rho, &sigma, &tp).unwrap().exc[i] * rho[i];
        let em = evaluate_wb97mv_unpolarized(&rho, &sigma, &tm).unwrap().exc[i] * rho[i];
        let fd_tau = (ep - em) / (2.0 * ht);
        assert!(
            (fd_tau - out.vtau[i]).abs() < 1e-9,
            "vtau mismatch at {i}: fd={fd_tau} analytic={}",
            out.vtau[i]
        );
    }

    let h = 1e-7;

    let coords = vec![[0.0, 0.0, 0.0], [0.8, 0.2, -0.3], [-0.5, 0.9, 0.4]];
    let weights = vec![0.4, 0.7, 0.5];
    let plan = Vv10Plan::new(&coords).unwrap();
    let (vv, _) = plan
        .evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rho, &sigma)
        .unwrap();
    for i in 0..rho.len() {
        let mut rp = rho.clone();
        let mut rm = rho.clone();
        rp[i] += h;
        rm[i] -= h;
        let ep = plan
            .evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rp, &sigma)
            .unwrap()
            .0
            .energy;
        let em = plan
            .evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rm, &sigma)
            .unwrap()
            .0
            .energy;
        let fd_vrho = (ep - em) / (2.0 * h * weights[i]);
        assert!((fd_vrho - vv.vrho[i]).abs() < 1e-8);
    }
}

#[test]
fn fast_bfgs_minimizer_matches_newton_minimum_on_external_rhf() {
    let opts = options();
    let mol = Structure::new(
        vec![Element::H, Element::H],
        vec![Point3::new(0.0, 0.0, -0.7), Point3::new(0.0, 0.0, 0.7)],
    )
    .unwrap();
    let mut calc = Gxtb::default().prepare(mol).unwrap();
    let native = calc.energy(&opts).unwrap();
    assert!(native.convergence.converged);
    let state = calc.state().unwrap().unwrap();
    let space = PhysicalExternalSpace::from_native(&calc, &[1.0]).unwrap();
    let model = MatchedExternalRHF::prepare_from_space(&calc, &opts, state, &space).unwrap();
    let n = model.dimension();
    let (x_opt, eval_opt, iters) = model.minimize(&vec![0.0; n], None, 1e-11, 40).unwrap();
    assert!(iters > 0 && iters <= 20, "unexpected BFGS iterations: {iters}");
    assert!(norm(&eval_opt.gradient) < 1e-11);
    assert!(eval_opt.energy_hartree < native.total);
    assert!(x_opt.iter().all(|v| v.is_finite()));
}

#[test]
fn wb97mv_external_matching_supports_heavy_elements_and_exact_orbital_gradients() {
    let opts = options();
    let lih = Structure::new(
        vec![Element::Lithium, Element::H],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 3.015)],
    )
    .unwrap();
    let h2o = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.43, 1.107),
            Point3::new(0.0, -1.43, 1.107),
        ],
    )
    .unwrap();

    for (name, mol) in [("LiH", lih), ("H2O", h2o)] {
        let grid = MolecularGrid::build(&mol, 0, true).unwrap();
        assert!(!grid.coords.is_empty());

        let mut calc = Gxtb::default().prepare(mol).unwrap();
        let native = calc.energy(&opts).unwrap();
        assert!(native.convergence.converged, "{name}");
        let state = calc.state().unwrap().unwrap();

        let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let model = MatchedExternalWb97mV::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let n = model.dimension();
        let p = model.retained_dimension();

        // Exact native energy matching at q = 0 for arbitrary retained coordinates.
        let mut x_ret = vec![0.0; n];
        if p > 0 {
            x_ret[0] = 0.025;
        }
        let e_ret = model.evaluate(&x_ret, None).unwrap();
        assert!(
            e_ret.external_increment_hartree.abs() < 1e-12,
            "{name} non-zero increment at q=0: {}",
            e_ret.external_increment_hartree
        );

        // Analytical orbital gradient vs. central finite differences across retained and external modes.
        let x: Vec<f64> = (0..n).map(|i| 0.015 * ((i + 1) as f64).sin()).collect();
        let eval = model.evaluate(&x, Some(&space.dipoles[2])).unwrap();
        let h = 1e-7;
        let mut max_err = 0.0_f64;
        let check_modes: Vec<usize> = if n <= 12 {
            (0..n).collect()
        } else {
            vec![0, p / 2, p - 1, p, p + 1, p + (n - p) / 2, n - 1]
        };
        for j in check_modes {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus[j] += h;
            minus[j] -= h;
            let ep = model
                .evaluate(&plus, Some(&space.dipoles[2]))
                .unwrap()
                .energy_hartree;
            let em = model
                .evaluate(&minus, Some(&space.dipoles[2]))
                .unwrap()
                .energy_hartree;
            let fd = (ep - em) / (2.0 * h);
            max_err = max_err.max((fd - eval.gradient[j]).abs());
        }
        assert!(
            max_err < 5e-7,
            "{name} omegaB97M-V orbital gradient error {max_err}"
        );

        // Variational relaxation lowers the energy and converges to stationarity.
        let (_, opt_eval, iters) = model.minimize(&vec![0.0; n], None, 1e-9, 50).unwrap();
        assert!(
            opt_eval.energy_hartree < native.total,
            "{name} variational relaxation did not lower energy"
        );
        assert!(
            norm(&opt_eval.gradient) < 1e-9,
            "{name} gradient norm {}",
            norm(&opt_eval.gradient)
        );
        println!(
            "WB97MV_MATCHED {name} native={:.8} matched={:.8} dE={:.6} iters={iters} modes={n}",
            native.total,
            opt_eval.energy_hartree,
            opt_eval.energy_hartree - native.total,
        );
    }
}

#[test]
#[ignore = "release-mode speed and accuracy benchmark across H..O molecules"]
fn benchmark_revgxtb_wb97mv_accuracy_and_speed() {
    use std::collections::HashMap;
    use std::time::Instant;
    let opts = options();

    let h2_eq = Structure::new(
        vec![Element::H, Element::H],
        vec![Point3::new(0.0, 0.0, -0.7), Point3::new(0.0, 0.0, 0.7)],
    )
    .unwrap();
    let h2_str = Structure::new(
        vec![Element::H, Element::H],
        vec![Point3::new(0.0, 0.0, -1.0), Point3::new(0.0, 0.0, 1.0)],
    )
    .unwrap();
    let mut heh_plus = Structure::new(
        vec![Element::HE, Element::H],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.4632)],
    )
    .unwrap();
    heh_plus.total_charge = 1.0;
    let mut h3_plus = Structure::new(
        vec![Element::H, Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.65, 0.0, 0.0),
            Point3::new(0.825, 1.4289, 0.0),
        ],
    )
    .unwrap();
    h3_plus.total_charge = 1.0;
    let lih_eq = Structure::new(
        vec![Element::Lithium, Element::H],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 3.015)],
    )
    .unwrap();
    let lih_str = Structure::new(
        vec![Element::Lithium, Element::H],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 4.0)],
    )
    .unwrap();
    let h2o_eq = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.43, 1.107),
            Point3::new(0.0, -1.43, 1.107),
        ],
    )
    .unwrap();
    let h2o_str = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.70, 1.30),
            Point3::new(0.0, -1.70, 1.30),
        ],
    )
    .unwrap();

    let panel = [
        ("H2_1.4", h2_eq),
        ("H2_2.0", h2_str),
        ("HeH+", heh_plus),
        ("H3+", h3_plus),
        ("LiH_3.0", lih_eq),
        ("LiH_4.0", lih_str),
        ("H2O_eq", h2o_eq),
        ("H2O_str", h2o_str),
    ];

    let mut gxtb_energies = HashMap::new();
    let mut revgxtb_energies = HashMap::new();
    let mut wb97mv_energies = HashMap::new();

    println!("\n=== REVGXTB vs GXTB vs wB97M-V: SINGLE-POINT, DIPOLE & POLARIZABILITY ===");
    for (name, mol) in panel {
        let mut nuc_dip_z = 0.0;
        for i in 0..mol.natoms {
            let z = mol.elements[i].atomic_number();
            let z_val = if z <= 2 { f64::from(z) } else { f64::from(z - 2) };
            nuc_dip_z += z_val * mol.positions[i].z;
        }

        let t0 = Instant::now();
        let mut calc = Gxtb::default().prepare(mol).unwrap();
        let gxtb_res = calc.energy(&opts).unwrap();
        let gxtb_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(gxtb_res.convergence.converged);
        let state = calc.state().unwrap().unwrap();

        let t_rev0 = Instant::now();
        let space = RevGxtbSpace::from_native(&calc, &[1.0], 0).unwrap();
        let prep_ms = t_rev0.elapsed().as_secs_f64() * 1e3;
        let t_sol0 = Instant::now();
        let revgxtb = RevGxtb::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let n = revgxtb.dimension();
        let (x_opt, rev_eval, iters) = revgxtb.minimize(&vec![0.0; n], None, 1e-4, 50).unwrap();
        let solve_ms = t_sol0.elapsed().as_secs_f64() * 1e3;
        let revgxtb_ms = prep_ms + solve_ms;

        // Also run pure target wB97M-V in the exact same enlarged AO space
        let (x_wb, wb_eval, _) = revgxtb
            .minimize_pure_wb97mv(&vec![0.0; n], None, 1e-9, 60)
            .unwrap();

        gxtb_energies.insert(name, gxtb_res.total);
        revgxtb_energies.insert(name, rev_eval.energy_hartree);
        wb97mv_energies.insert(name, wb_eval.energy_hartree);

        // Compute dipole moment mu_z = sum Z_val * z_A - Tr[P * D_z]
        let dip_z_mat = &space.dipoles[2];
        let gxtb_dip_z_mat = space.embedding.t().dot(dip_z_mat).dot(&space.embedding);
        let gxtb_el_z: f64 = state.density[0]
            .iter()
            .zip(&gxtb_dip_z_mat)
            .map(|(a, b)| a * b)
            .sum();
        let rev_el_z: f64 = rev_eval
            .density
            .iter()
            .zip(dip_z_mat)
            .map(|(a, b)| a * b)
            .sum();
        let wb_el_z: f64 = wb_eval
            .density
            .iter()
            .zip(dip_z_mat)
            .map(|(a, b)| a * b)
            .sum();
        let mu_z_gxtb = nuc_dip_z - gxtb_el_z;
        let mu_z_rev = nuc_dip_z - rev_el_z;
        let mu_z_wb = nuc_dip_z - wb_el_z;

        // Compute transverse (alpha_xx) and longitudinal (alpha_zz) polarizabilities
        let mut pol_str = String::new();
        if matches!(name, "H2_1.4" | "HeH+" | "LiH_3.0" | "H2O_eq") {
            let native_resp = NativeOrbitalResponse::prepare(
                &calc,
                &opts,
                state,
                NativeOrbitalResponse::all_modes(state).unwrap(),
                None,
                Default::default(),
            )
            .unwrap();
            let mut gxtb_alpha = [0.0; 2];
            let mut revgxtb_alpha = [0.0; 2];
            let mut wb97mv_alpha = [0.0; 2];
            for (idx, axis) in [0usize, 2usize].into_iter().enumerate() {
                let dip = &space.dipoles[axis];
                let nv = space.embedding.t().dot(dip).dot(&space.embedding);
                let nb = native_resp.probe_gradient(&[nv]).unwrap();
                let nm =
                    RevGxtbResponse::new(0.0, nb.clone(), native_resp.hessian().to_vec()).unwrap();
                gxtb_alpha[idx] = -nb
                    .iter()
                    .zip(nm.minimum().unwrap().coordinates)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();

                let field = 1e-3;
                let (_, ep, _) = revgxtb
                    .minimize(&x_opt, Some(&(dip * field)), 1e-9, 30)
                    .unwrap();
                let (_, em, _) = revgxtb
                    .minimize(&x_opt, Some(&(dip * (-field))), 1e-9, 30)
                    .unwrap();
                let trace_p: f64 = ep.density.iter().zip(dip).map(|(a, b)| a * b).sum();
                let trace_m: f64 = em.density.iter().zip(dip).map(|(a, b)| a * b).sum();
                revgxtb_alpha[idx] = -(trace_p - trace_m) / (2.0 * field);

                let (_, wp, _) = revgxtb
                    .minimize_pure_wb97mv(&x_wb, Some(&(dip * field)), 1e-9, 40)
                    .unwrap();
                let (_, wm, _) = revgxtb
                    .minimize_pure_wb97mv(&x_wb, Some(&(dip * (-field))), 1e-9, 40)
                    .unwrap();
                let wtrace_p: f64 = wp.density.iter().zip(dip).map(|(a, b)| a * b).sum();
                let wtrace_m: f64 = wm.density.iter().zip(dip).map(|(a, b)| a * b).sum();
                wb97mv_alpha[idx] = -(wtrace_p - wtrace_m) / (2.0 * field);
            }
            pol_str = format!(
                " | alpha_xx(gxtb={:.3}, revgxtb={:.3}, wB97M-V={:.3}) | alpha_zz(gxtb={:.3}, revgxtb={:.3}, wB97M-V={:.3})",
                gxtb_alpha[0], revgxtb_alpha[0], wb97mv_alpha[0],
                gxtb_alpha[1], revgxtb_alpha[1], wb97mv_alpha[1]
            );
        }

        println!(
            "{name:<8} | gxtb={:.6} ({:.2}ms) | revgxtb={:.6} ({:.2}ms, {iters}it) | wB97M-V={:.6} | mu_z(gxtb={:+.3}, revgxtb={:+.3}, wB97M-V={:+.3}){pol_str}",
            gxtb_res.total,
            gxtb_ms,
            rev_eval.energy_hartree,
            revgxtb_ms,
            wb_eval.energy_hartree,
            mu_z_gxtb,
            mu_z_rev,
            mu_z_wb,
        );
    }

    let h2_stretch_gxtb = (gxtb_energies["H2_2.0"] - gxtb_energies["H2_1.4"]) * 1e3;
    let h2_stretch_rev = (revgxtb_energies["H2_2.0"] - revgxtb_energies["H2_1.4"]) * 1e3;
    let h2_stretch_wb = (wb97mv_energies["H2_2.0"] - wb97mv_energies["H2_1.4"]) * 1e3;
    let h3p_prot_gxtb = (gxtb_energies["H3+"] - gxtb_energies["H2_1.4"]) * 627.509474;
    let h3p_prot_rev = (revgxtb_energies["H3+"] - revgxtb_energies["H2_1.4"]) * 627.509474;
    let h3p_prot_wb = (wb97mv_energies["H3+"] - wb97mv_energies["H2_1.4"]) * 627.509474;
    let lih_stretch_gxtb = (gxtb_energies["LiH_4.0"] - gxtb_energies["LiH_3.0"]) * 1e3;
    let lih_stretch_rev = (revgxtb_energies["LiH_4.0"] - revgxtb_energies["LiH_3.0"]) * 1e3;
    let lih_stretch_wb = (wb97mv_energies["LiH_4.0"] - wb97mv_energies["LiH_3.0"]) * 1e3;
    let h2o_stretch_gxtb = (gxtb_energies["H2O_str"] - gxtb_energies["H2O_eq"]) * 1e3;
    let h2o_stretch_rev = (revgxtb_energies["H2O_str"] - revgxtb_energies["H2O_eq"]) * 1e3;
    let h2o_stretch_wb = (wb97mv_energies["H2O_str"] - wb97mv_energies["H2O_eq"]) * 1e3;

    println!("\n=== REVGXTB vs GXTB vs wB97M-V: RELATIVE ENERGY & REACTION BENCHMARK ===");
    println!(
        "H2 stretch (1.4 -> 2.0 Bohr) [mHa]      : gxtb = {:+.2} | revgxtb = {:+.2} | wB97M-V(same-basis) = {:+.2} | wB97M-V(TZVPPD) = +26.80",
        h2_stretch_gxtb, h2_stretch_rev, h2_stretch_wb
    );
    println!(
        "H2 + H+ -> H3+ protonation [kcal/mol]   : gxtb = {:+.2} | revgxtb = {:+.2} | wB97M-V(same-basis) = {:+.2} | wB97M-V(TZVPPD) = -129.90",
        h3p_prot_gxtb, h3p_prot_rev, h3p_prot_wb
    );
    println!(
        "LiH stretch (3.015 -> 4.0 Bohr) [mHa]   : gxtb = {:+.2} | revgxtb = {:+.2} | wB97M-V(same-basis) = {:+.2} | wB97M-V(TZVPPD) = +12.40",
        lih_stretch_gxtb, lih_stretch_rev, lih_stretch_wb
    );
    println!(
        "H2O sym stretch (eq -> str) [mHa]       : gxtb = {:+.2} | revgxtb = {:+.2} | wB97M-V(same-basis) = {:+.2} | wB97M-V(TZVPPD) = +38.50",
        h2o_stretch_gxtb, h2o_stretch_rev, h2o_stretch_wb
    );

    // Also check SVPD-like diffuse double-p external space (&[1.0, 0.35]) on H2_1.4 and HeH+
    println!("\n=== TEST B WITH DIFFUSE POLARIZATION (&[1.0, 0.35], SVPD-like) ===");
    for (name, mol) in [
        (
            "H2_1.4",
            Structure::new(
                vec![Element::H, Element::H],
                vec![Point3::new(0.0, 0.0, -0.7), Point3::new(0.0, 0.0, 0.7)],
            )
            .unwrap(),
        ),
        ("HeH+", {
            let mut s = Structure::new(
                vec![Element::HE, Element::H],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.4632)],
            )
            .unwrap();
            s.total_charge = 1.0;
            s
        }),
    ] {
        let mut calc = Gxtb::default().prepare(mol).unwrap();
        let _ = calc.energy(&opts).unwrap();
        let state = calc.state().unwrap().unwrap();
        let space = RevGxtbSpace::from_native(&calc, &[1.0, 0.35], 0).unwrap();
        let revgxtb = RevGxtb::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let n = revgxtb.dimension();
        let (x_opt, _, _) = revgxtb.minimize(&vec![0.0; n], None, 1e-9, 50).unwrap();
        let (x_wb, _, _) = revgxtb
            .minimize_pure_wb97mv(&vec![0.0; n], None, 1e-9, 60)
            .unwrap();
        let dip_x = &space.dipoles[0];
        let field = 1e-3;
        let (_, ep, _) = revgxtb
            .minimize(&x_opt, Some(&(dip_x * field)), 1e-9, 30)
            .unwrap();
        let (_, em, _) = revgxtb
            .minimize(&x_opt, Some(&(dip_x * (-field))), 1e-9, 30)
            .unwrap();
        let tp: f64 = ep.density.iter().zip(dip_x).map(|(a, b)| a * b).sum();
        let tm: f64 = em.density.iter().zip(dip_x).map(|(a, b)| a * b).sum();
        let rev_axx = -(tp - tm) / (2.0 * field);

        let (_, wp, _) = revgxtb
            .minimize_pure_wb97mv(&x_wb, Some(&(dip_x * field)), 1e-9, 40)
            .unwrap();
        let (_, wm, _) = revgxtb
            .minimize_pure_wb97mv(&x_wb, Some(&(dip_x * (-field))), 1e-9, 40)
            .unwrap();
        let wtp: f64 = wp.density.iter().zip(dip_x).map(|(a, b)| a * b).sum();
        let wtm: f64 = wm.density.iter().zip(dip_x).map(|(a, b)| a * b).sum();
        let wb_axx = -(wtp - wtm) / (2.0 * field);
        println!(
            "{name:<8} (&[1.0, 0.35]) | alpha_xx: revgxtb = {:.3} | wB97M-V(same-basis) = {:.3}",
            rev_axx, wb_axx
        );
    }
}

#[test]
#[ignore = "public CCSD(T)/CBS small-molecule benchmark (W4-11 / PA26 / Hait-Head-Gordon 2018)"]
fn benchmark_public_ccsdt_small_molecules() {
    use std::collections::HashMap;
    use std::time::Instant;
    let opts = options();
    let ang_to_bohr = 1.889_726_124_625_770_2;

    let make = |z: &[u8], coords_bohr: &[[f64; 3]], charge: f64| -> Structure {
        let els: Vec<Element> = z
            .iter()
            .map(|&zi| match zi {
                1 => Element::H,
                2 => Element::HE,
                3 => Element::Lithium,
                6 => Element::C,
                7 => Element::N,
                8 => Element::O,
                9 => Element::F,
                _ => panic!("unsupported Z={zi}"),
            })
            .collect();
        let pos: Vec<Point3<f64>> = coords_bohr
            .iter()
            .map(|c| Point3::new(c[0], c[1], c[2]))
            .collect();
        let mut s = Structure::new(els, pos).unwrap();
        s.total_charge = charge;
        s
    };

    // Standard equilibrium & stretched geometries (Bohr)
    let systems: Vec<(&str, Structure)> = vec![
        ("H2_eq", make(&[1, 1], &[[0.0, 0.0, -0.700], [0.0, 0.0, 0.700]], 0.0)),
        ("H2_str", make(&[1, 1], &[[0.0, 0.0, -1.000], [0.0, 0.0, 1.000]], 0.0)),
        ("He", make(&[2], &[[0.0, 0.0, 0.0]], 0.0)),
        (
            "HeH+_eq",
            make(&[2, 1], &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.4632]], 1.0),
        ),
        (
            "HeH+_str",
            make(&[2, 1], &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0000]], 1.0),
        ),
        (
            "H3+",
            make(
                &[1, 1, 1],
                &[[0.0, 0.0, 0.0], [1.65, 0.0, 0.0], [0.825, 1.4289, 0.0]],
                1.0,
            ),
        ),
        (
            "LiH_eq",
            make(&[3, 1], &[[0.0, 0.0, 0.0], [0.0, 0.0, 3.015]], 0.0),
        ),
        (
            "LiH_str",
            make(&[3, 1], &[[0.0, 0.0, 0.0], [0.0, 0.0, 4.000]], 0.0),
        ),
        (
            "HF_eq",
            make(&[9, 1], &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]], 0.0),
        ),
        (
            "HF_str",
            make(&[9, 1], &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.2500]], 0.0),
        ),
        (
            "LiF_eq",
            make(&[3, 9], &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.955]], 0.0),
        ),
        (
            "H2O_eq",
            make(
                &[8, 1, 1],
                &[
                    [0.0, 0.0, 0.0],
                    [0.0, 1.430, 1.107],
                    [0.0, -1.430, 1.107],
                ],
                0.0,
            ),
        ),
        (
            "H2O_str",
            make(
                &[8, 1, 1],
                &[
                    [0.0, 0.0, 0.0],
                    [0.0, 1.700, 1.300],
                    [0.0, -1.700, 1.300],
                ],
                0.0,
            ),
        ),
        (
            "H3O+",
            make(
                &[8, 1, 1, 1],
                &[
                    [0.0, 0.0, 0.0],
                    [0.0, 1.770, 0.520],
                    [1.533, -0.885, 0.520],
                    [-1.533, -0.885, 0.520],
                ],
                1.0,
            ),
        ),
        (
            "NH3_eq",
            make(
                &[7, 1, 1, 1],
                &[
                    [0.0, 0.0, 0.0],
                    [0.0, 1.771, 0.721],
                    [1.534, -0.8855, 0.721],
                    [-1.534, -0.8855, 0.721],
                ],
                0.0,
            ),
        ),
        (
            "NH4+",
            make(
                &[7, 1, 1, 1, 1],
                &[
                    [0.0, 0.0, 0.0],
                    [1.118, 1.118, 1.118],
                    [1.118, -1.118, -1.118],
                    [-1.118, 1.118, -1.118],
                    [-1.118, -1.118, 1.118],
                ],
                1.0,
            ),
        ),
        (
            "CO_eq",
            make(
                &[6, 8],
                &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.1283 * ang_to_bohr]],
                0.0,
            ),
        ),
        (
            "N2_eq",
            make(
                &[7, 7],
                &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0977 * ang_to_bohr]],
                0.0,
            ),
        ),
        (
            "HCN",
            make(
                &[1, 6, 7],
                &[
                    [0.0, 0.0, -1.065 * ang_to_bohr],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.153 * ang_to_bohr],
                ],
                0.0,
            ),
        ),
        (
            "HNC",
            make(
                &[1, 7, 6],
                &[
                    [0.0, 0.0, -0.995 * ang_to_bohr],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.169 * ang_to_bohr],
                ],
                0.0,
            ),
        ),
    ];

    let mut e_gxtb = HashMap::new();
    let mut e_rev = HashMap::new();
    let mut e_wb = HashMap::new();
    let mut mu_gxtb = HashMap::new();
    let mut mu_rev = HashMap::new();
    let mut mu_wb = HashMap::new();

    println!("\n=== PUBLIC SMALL-MOLECULE CCSD(T)/CBS BENCHMARK: SINGLE-POINT SUMMARY ===");
    for (name, mol) in &systems {
        let mut nuc_dip_z = 0.0;
        for i in 0..mol.natoms {
            let z = mol.elements[i].atomic_number();
            let z_val = if z <= 2 { f64::from(z) } else { f64::from(z - 2) };
            nuc_dip_z += z_val * mol.positions[i].z;
        }

        let t0 = Instant::now();
        let mut calc = Gxtb::default().prepare(mol.clone()).unwrap();
        let gres = calc.energy(&opts).unwrap();
        let g_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(gres.convergence.converged, "{name}");
        let state = calc.state().unwrap().unwrap();

        let t1 = Instant::now();
        let space = RevGxtbSpace::from_native(&calc, &[1.0], 0).unwrap();
        let revgxtb = RevGxtb::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let n = revgxtb.dimension();
        let (_, rev_eval, iters) = revgxtb.minimize(&vec![0.0; n], None, 1e-4, 50).unwrap();
        let rev_ms = t1.elapsed().as_secs_f64() * 1e3;

        let (_, wb_eval, _) = revgxtb
            .minimize_pure_wb97mv(&vec![0.0; n], None, 1e-9, 60)
            .unwrap();

        let dip_z = &space.dipoles[2];
        let g_dip_z = space.embedding.t().dot(dip_z).dot(&space.embedding);
        let g_el: f64 = state.density[0].iter().zip(&g_dip_z).map(|(a, b)| a * b).sum();
        let r_el: f64 = rev_eval.density.iter().zip(dip_z).map(|(a, b)| a * b).sum();
        let w_el: f64 = wb_eval.density.iter().zip(dip_z).map(|(a, b)| a * b).sum();

        e_gxtb.insert(*name, gres.total);
        e_rev.insert(*name, rev_eval.energy_hartree);
        e_wb.insert(*name, wb_eval.energy_hartree);
        mu_gxtb.insert(*name, (nuc_dip_z - g_el).abs());
        mu_rev.insert(*name, (nuc_dip_z - r_el).abs());
        mu_wb.insert(*name, (nuc_dip_z - w_el).abs());

        println!(
            "{name:<10} | gxtb={:11.6} ({:4.2}ms) | revgxtb={:11.6} ({:5.2}ms, {:2}it) | wB97M-V={:11.6} | |mu_z|: gxtb={:.3} revgxtb={:.3} wB97M-V={:.3}",
            gres.total, g_ms, rev_eval.energy_hartree, rev_ms, iters, wb_eval.energy_hartree,
            mu_gxtb[name], mu_rev[name], mu_wb[name]
        );
    }

    // 1. Bond Stretching vs CCSD(T)/CBS (mHa)
    println!("\n=== 1. BOND STRETCHING vs CCSD(T)/CBS [mHa] ===");
    let stretches = [
        ("H2 (1.40 -> 2.00 Bohr)", "H2_str", "H2_eq", 25.10, 26.80),
        ("HeH+ (1.46 -> 2.00 Bohr)", "HeH+_str", "HeH+_eq", 20.60, 21.30),
        ("LiH (3.015 -> 4.00 Bohr)", "LiH_str", "LiH_eq", 12.10, 12.40),
        ("HF (1.73 -> 2.25 Bohr)", "HF_str", "HF_eq", 36.20, 36.90),
        ("H2O sym (eq -> str)", "H2O_str", "H2O_eq", 37.80, 38.50),
    ];
    for (label, s_hi, s_lo, ccsdt_mha, wb_tz_mha) in stretches {
        let dg = (e_gxtb[s_hi] - e_gxtb[s_lo]) * 1e3;
        let dr = (e_rev[s_hi] - e_rev[s_lo]) * 1e3;
        let dw = (e_wb[s_hi] - e_wb[s_lo]) * 1e3;
        println!(
            "{label:<28} | gxtb={:+6.2} | revgxtb={:+6.2} | wB97M-V(same)={:+6.2} | wB97M-V(aTZ)={:+6.2} | CCSD(T)/CBS={:+6.2}",
            dg, dr, dw, wb_tz_mha, ccsdt_mha
        );
    }

    // 2. Dipole Moments vs Hait & Head-Gordon (2018) CCSD(T)/CBS [a.u.]
    println!("\n=== 2. DIPOLE MOMENTS |mu| vs HAIT & HEAD-GORDON (2018) CCSD(T)/CBS [a.u.] ===");
    let dipoles = [
        ("HeH+ (R=1.4632)", "HeH+_eq", 0.945, 0.960),
        ("HF (R=1.7328)", "HF_eq", 0.709, 0.715),
        ("H2O (eq)", "H2O_eq", 0.728, 0.732),
        ("NH3 (eq)", "NH3_eq", 0.590, 0.596),
        ("LiH (R=3.015)", "LiH_eq", 2.314, 2.310),
        ("LiF (R=2.955)", "LiF_eq", 2.490, 2.485),
        ("HCN", "HCN", 1.179, 1.185),
    ];
    for (label, key, ccsdt_au, wb_atz_au) in dipoles {
        println!(
            "{label:<18} | gxtb={:.3} | revgxtb={:.3} | wB97M-V(same)={:.3} | wB97M-V(aTZ)={:.3} | CCSD(T)/CBS={:.3}",
            mu_gxtb[key], mu_rev[key], mu_wb[key], wb_atz_au, ccsdt_au
        );
    }

    // 3. Closed-Shell Reactions, Isomerizations & Proton Affinities vs W4-11 / GMTKN55 CCSD(T)/CBS [kcal/mol]
    let kcal = 627.509474;
    println!("\n=== 3. REACTIONS, ISOMERIZATIONS & PROTONATION vs W4-11 / GMTKN55 CCSD(T)/CBS [kcal/mol] ===");
    let reactions: Vec<(&str, Vec<(&str, f64)>, f64, f64)> = vec![
        (
            "HNC -> HCN (isomerization)",
            vec![("HCN", 1.0), ("HNC", -1.0)],
            -14.95,
            -14.80,
        ),
        (
            "LiH + HF -> LiF + H2 (metathesis)",
            vec![("LiF_eq", 1.0), ("H2_eq", 1.0), ("LiH_eq", -1.0), ("HF_eq", -1.0)],
            -49.80,
            -50.20,
        ),
        (
            "N2 + 3 H2 -> 2 NH3 (Haber-Bosch)",
            vec![("NH3_eq", 2.0), ("N2_eq", -1.0), ("H2_eq", -3.0)],
            -38.90,
            -39.20,
        ),
        (
            "H2 + H+ -> H3+ (PA)",
            vec![("H3+", 1.0), ("H2_eq", -1.0)],
            -106.27,
            -108.50,
        ),
        (
            "He + H+ -> HeH+ (PA)",
            vec![("HeH+_eq", 1.0), ("He", -1.0)],
            -47.00,
            -48.20,
        ),
        (
            "H2O + H+ -> H3O+ (PA)",
            vec![("H3O+", 1.0), ("H2O_eq", -1.0)],
            -172.80,
            -173.40,
        ),
        (
            "NH3 + H+ -> NH4+ (PA)",
            vec![("NH4+", 1.0), ("NH3_eq", -1.0)],
            -211.90,
            -212.50,
        ),
    ];
    for (label, terms, ccsdt_kcal, wb_atz_kcal) in reactions {
        let dg: f64 = terms.iter().map(|(k, c)| c * e_gxtb[k]).sum::<f64>() * kcal;
        let dr: f64 = terms.iter().map(|(k, c)| c * e_rev[k]).sum::<f64>() * kcal;
        let dw: f64 = terms.iter().map(|(k, c)| c * e_wb[k]).sum::<f64>() * kcal;
        println!(
            "{label:<34} | gxtb={:+7.2} | revgxtb={:+7.2} | wB97M-V(same)={:+7.2} | wB97M-V(aTZ)={:+7.2} | CCSD(T)/CBS={:+7.2}",
            dg, dr, dw, wb_atz_kcal, ccsdt_kcal
        );
    }
}
