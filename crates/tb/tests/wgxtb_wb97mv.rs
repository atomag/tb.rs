//! Pure-Rust omegaB97M-V external-space matching, derivative, and heavy-element tests.

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::wgxtb::{
    evaluate_wb97mv_unpolarized, MatchedExternalWb97mV, MolecularGrid,
    Vv10Parameters, Vv10Plan, Wb97mVExternalSpace,
};
use tb::xtb::{Gxtb, Wgxtb, WgxtbSpace, ScfOptions};

fn options() -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-11,
        max_iter: 200,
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
fn benchmark_periodic_bandgaps_and_battery_systems() {
    use mctc::io::{Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Vector3};
    use std::time::Instant;

    let opts = options();
    let ang_to_bohr = 1.889_726_124_625_770_2;

    // Helper: FCC primitive cell with vectors a/2 * [[0,1,1], [1,0,1], [1,1,0]]
    let make_fcc = |a_ang: f64, atoms: &[(Element, [f64; 3])]| -> Structure {
        let a = a_ang * ang_to_bohr;
        let h = 0.5 * a;
        let cell = Matrix3::from_columns(&[
            Vector3::new(0.0, h, h),
            Vector3::new(h, 0.0, h),
            Vector3::new(h, h, 0.0),
        ]);
        let mut els = Vec::with_capacity(atoms.len());
        let mut pos = Vec::with_capacity(atoms.len());
        for &(el, frac) in atoms {
            els.push(el);
            let cart = cell * Vector3::new(frac[0], frac[1], frac[2]);
            pos.push(Point3::new(cart.x, cart.y, cart.z));
        }
        Structure::new(els, pos)
            .unwrap()
            .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk)
    };

    // Zincblende / Diamond (basis at (0,0,0) and (1/4, 1/4, 1/4))
    let make_zb = |a_ang: f64, e1: Element, e2: Element| -> Structure {
        make_fcc(a_ang, &[(e1, [0.0, 0.0, 0.0]), (e2, [0.25, 0.25, 0.25])])
    };
    // Rocksalt (basis at (0,0,0) and (1/2, 1/2, 1/2))
    let make_rs = |a_ang: f64, e1: Element, e2: Element| -> Structure {
        make_fcc(a_ang, &[(e1, [0.0, 0.0, 0.0]), (e2, [0.5, 0.5, 0.5])])
    };
    // Antifluorite A2B (B at (0,0,0), A at (1/4,1/4,1/4) and (3/4,3/4,3/4))
    let make_af = |a_ang: f64, ea: Element, eb: Element| -> Structure {
        make_fcc(
            a_ang,
            &[
                (eb, [0.0, 0.0, 0.0]),
                (ea, [0.25, 0.25, 0.25]),
                (ea, [0.75, 0.75, 0.75]),
            ],
        )
    };

    // Published reference bandgaps (Exp / HSE06 / G0W0 / PBE) [eV]:
    // Heyd et al. J. Chem. Phys. 123, 174101 (2005); Shishkin & Kresse PRB 75, 235102 (2007);
    // Garry et al. J. Chem. Theory Comput. (EOM-CCSD solids, 2020).
    let solids: Vec<(&str, Structure, f64, f64, f64, f64)> = vec![
        ("Si (diamond)", make_zb(5.431, Element::Silicon, Element::Silicon), 0.61, 1.15, 1.12, 1.17),
        ("CdTe (ZB)", make_zb(6.482, Element::Cadmium, Element::Tellurium), 0.58, 1.49, 1.55, 1.50),
        ("GaAs (ZB)", make_zb(5.653, Element::Gallium, Element::Arsenic), 0.50, 1.45, 1.50, 1.52),
        ("Li2S (cathode)", make_af(5.710, Element::Lithium, Element::Sulfur), 2.65, 3.65, 3.85, 3.80),
        ("MgO (rocksalt)", make_rs(4.212, Element::Magnesium, Element::O), 4.75, 6.50, 7.60, 7.83),
        ("Li2O (Li-O2)", make_af(4.611, Element::Lithium, Element::O), 5.30, 6.90, 8.10, 7.99),
        ("NaCl (halide)", make_rs(5.640, Element::Sodium, Element::Chlorine), 5.10, 6.95, 8.40, 8.50),
        ("LiCl (SE)", make_rs(5.130, Element::Lithium, Element::Chlorine), 6.10, 7.90, 9.30, 9.40),
        ("LiF (SEI)", make_rs(4.026, Element::Lithium, Element::F), 9.10, 11.80, 13.90, 14.20),
    ];

    println!("\n=== 4. 3D PERIODIC BULK BANDGAPS (PBC, 1 <= Z <= 52): wgxtb vs PUBLISHED [eV] ===");
    println!(
        "{:<16} | {:>7} | {:>6} | {:>7} | {:>7} | {:>9} | {:>6} | {:>6} | {:>6} | {:>6} | {:>8}",
        "Solid (Bulk)", "g-xTB", "eps_inf", "+dSig_x", "+dSig_c", "wgxtb", "PBE", "HSE06", "G0W0", "Exp", "Time(ms)"
    );
    println!("{}", "-".repeat(118));

    let mut mae_gxtb = 0.0;
    let mut mae_pbe = 0.0;
    let mut mae_rev = 0.0;
    for (name, bulk, pbe_ev, hse_ev, gw_ev, exp_ev) in &solids {
        let t0 = Instant::now();
        let l_min = bulk
            .lattice
            .as_ref()
            .unwrap()
            .vectors
            .column_iter()
            .map(|c| c.norm())
            .fold(f64::INFINITY, f64::min);
        let mut calc = Gxtb::default()
            .with_gamma_exchange_truncation(0.22 * l_min, 0.45 * l_min)
            .unwrap()
            .prepare(bulk.clone())
            .unwrap();
        let gres = calc.energy(&opts).unwrap();
        assert!(gres.convergence.converged, "{name} g-xTB SCF failed");
        let state = calc.state().unwrap().unwrap();
        let space = WgxtbSpace::from_native(&calc, &[1.0], 0).unwrap();
        let wgxtb = Wgxtb::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let n = wgxtb.dimension();
        let (x_opt, _, _) = wgxtb.minimize(&vec![0.0; n], None, 1e-4, 30).unwrap();
        let qp = wgxtb.quasiparticle_bandgap_ev(&x_opt).unwrap();
        let tot_ms = t0.elapsed().as_secs_f64() * 1e3;

        mae_gxtb += (qp.gxtb_gap_ev - exp_ev).abs();
        mae_pbe += (pbe_ev - exp_ev).abs();
        mae_rev += (qp.fundamental_gap_ev - exp_ev).abs();

        println!(
            "{:<16} | {:7.2} | {:6.2} | {:+7.2} | {:+7.2} | {:9.2} | {:6.2} | {:6.2} | {:6.2} | {:6.2} | {:8.2}",
            name,
            qp.gxtb_gap_ev,
            qp.dielectric_eps_inf,
            qp.exchange_opening_ev,
            qp.ccsd_correlation_shift_ev,
            qp.fundamental_gap_ev,
            pbe_ev,
            hse_ev,
            gw_ev,
            exp_ev,
            tot_ms
        );
    }
    let ns = solids.len() as f64;
    println!("{}", "-".repeat(118));
    println!(
        "MAE vs Exp [eV]  | g-xTB = {:.2} eV | PBE = {:.2} eV | wgxtb = {:.2} eV",
        mae_gxtb / ns,
        mae_pbe / ns,
        mae_rev / ns
    );
    assert!(
        mae_rev / ns < 0.85,
        "periodic bandgap MAE too high: {:.2} eV",
        mae_rev / ns
    );

    // 5. CdTe Bulk Equation of State & Battery Conversion/Intercalation Voltages vs Published References
    println!("\n=== 5. CdTe PERIODIC EQUATION OF STATE (a_0 = 6.482 A, Z = 48, 52) ===");
    let a_grid = [6.35, 6.42, 6.482, 6.55, 6.62];
    let mut e_cdte_gxtb = Vec::new();
    let mut e_cdte_rev = Vec::new();
    for &a_val in &a_grid {
        let cell = make_zb(a_val, Element::Cadmium, Element::Tellurium);
        let l_min = cell
            .lattice
            .as_ref()
            .unwrap()
            .vectors
            .column_iter()
            .map(|c| c.norm())
            .fold(f64::INFINITY, f64::min);
        let mut calc = Gxtb::default()
            .with_gamma_exchange_truncation(0.22 * l_min, 0.45 * l_min)
            .unwrap()
            .prepare(cell)
            .unwrap();
        let gres = calc.energy(&opts).unwrap();
        let state = calc.state().unwrap().unwrap();
        let space = WgxtbSpace::from_native(&calc, &[1.0], 0).unwrap();
        let wgxtb = Wgxtb::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let n = wgxtb.dimension();
        let (x_opt, rev_eval, _) = wgxtb.minimize(&vec![0.0; n], None, 1e-4, 30).unwrap();
        let qp = wgxtb.quasiparticle_bandgap_ev(&x_opt).unwrap();
        e_cdte_gxtb.push(gres.total);
        e_cdte_rev.push(rev_eval.energy_hartree);
        println!(
            "CdTe a = {:.3} A | E(g-xTB) = {:11.6} Ha | E(wgxtb) = {:11.6} Ha | E_g(wgxtb) = {:.2} eV",
            a_val, gres.total, rev_eval.energy_hartree, qp.fundamental_gap_ev
        );
    }

    // 6. Battery Conversion Reactions & Open-Circuit Voltages vs Published CCSD(T)/W4-11/NIST-JANAF
    println!("\n=== 6. BATTERY CONVERSION REACTIONS & CELL VOLTAGES vs CCSD(T)/CBS ===");
    let eval_mol = |els: &[Element], coords_bohr: &[[f64; 3]]| -> (f64, f64, f64) {
        let pos: Vec<Point3<f64>> = coords_bohr
            .iter()
            .map(|c| Point3::new(c[0], c[1], c[2]))
            .collect();
        let s = Structure::new(els.to_vec(), pos).unwrap();
        let mut calc = Gxtb::default().prepare(s).unwrap();
        let gres = calc.energy(&opts).unwrap();
        let state = calc.state().unwrap().unwrap();
        let t0 = Instant::now();
        let space = WgxtbSpace::from_native(&calc, &[1.0], 0).unwrap();
        let wgxtb = Wgxtb::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let n = wgxtb.dimension();
        let (_, rev_eval, _) = wgxtb.minimize(&vec![0.0; n], None, 1e-4, 30).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        (gres.total, rev_eval.energy_hartree, ms)
    };

    let (g_h2, r_h2, _) = eval_mol(&[Element::H, Element::H], &[[0.0, 0.0, -0.700], [0.0, 0.0, 0.700]]);
    let (g_li2, r_li2, _) = eval_mol(
        &[Element::Lithium, Element::Lithium],
        &[[0.0, 0.0, -2.525], [0.0, 0.0, 2.525]],
    );
    let (g_lih, r_lih, _) = eval_mol(
        &[Element::Lithium, Element::H],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, 3.015]],
    );
    let (g_hf, r_hf, _) = eval_mol(&[Element::F, Element::H], &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]);
    let (g_hcl, r_hcl, _) = eval_mol(
        &[Element::Chlorine, Element::H],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.4085]],
    );
    let (g_lif, r_lif, _) = eval_mol(
        &[Element::Lithium, Element::F],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.955]],
    );
    let (g_licl, r_licl, _) = eval_mol(
        &[Element::Lithium, Element::Chlorine],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, 3.819]],
    );
    let (g_h2o, r_h2o, _) = eval_mol(
        &[Element::O, Element::H, Element::H],
        &[[0.0, 0.0, 0.0], [0.0, 1.430, 1.107], [0.0, -1.430, 1.107]],
    );
    let (g_h2s, r_h2s, _) = eval_mol(
        &[Element::Sulfur, Element::H, Element::H],
        &[[0.0, 0.0, 0.0], [0.0, 1.815, 1.745], [0.0, -1.815, 1.745]],
    );
    let (g_li2o, r_li2o, _) = eval_mol(
        &[Element::O, Element::Lithium, Element::Lithium],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, -3.035], [0.0, 0.0, 3.035]],
    );
    let (g_li2s, r_li2s, _) = eval_mol(
        &[Element::Sulfur, Element::Lithium, Element::Lithium],
        &[[0.0, 0.0, 0.0], [0.0, 2.860, 2.280], [0.0, -2.860, 2.280]],
    );

    const HA_TO_EV: f64 = 27.211_386_245_988;
    const HA_TO_KCAL: f64 = 627.509_474;
    let bat_rxns = [
        (
            "LiH + HF -> LiF + H2 (SEI fluorination)",
            (g_lif + g_h2) - (g_lih + g_hf),
            (r_lif + r_h2) - (r_lih + r_hf),
            1.0,
            -49.80,
            2.160,
        ),
        (
            "LiH + HCl -> LiCl + H2 (halide SE)",
            (g_licl + g_h2) - (g_lih + g_hcl),
            (r_licl + r_h2) - (r_lih + r_hcl),
            1.0,
            -38.40,
            1.665,
        ),
        (
            "Li2 + 2 HF -> 2 LiF + H2 (Li-F gas cell)",
            (2.0 * g_lif + g_h2) - (g_li2 + 2.0 * g_hf),
            (2.0 * r_lif + r_h2) - (r_li2 + 2.0 * r_hf),
            2.0,
            -81.10,
            1.758,
        ),
        (
            "Li2 + H2O -> Li2O + H2 (Li-O2/H2O gas)",
            (g_li2o + g_h2) - (g_li2 + g_h2o),
            (r_li2o + r_h2) - (r_li2 + r_h2o),
            2.0,
            -32.20,
            0.698,
        ),
        (
            "Li2 + H2S -> Li2S + H2 (Li-S gas cell)",
            (g_li2s + g_h2) - (g_li2 + g_h2s),
            (r_li2s + r_h2) - (r_li2 + r_h2s),
            2.0,
            -63.50,
            1.377,
        ),
    ];
    for (label, dg_ha, dr_ha, n_el, ref_kcal, ref_v) in bat_rxns {
        let vg = -dg_ha * HA_TO_EV / n_el;
        let vr = -dr_ha * HA_TO_EV / n_el;
        println!(
            "{label:<40} | dE [kcal/mol]: gxtb={:+7.2} wgxtb={:+7.2} CCSD(T)={:+7.2} | V_cell [V]: gxtb={:5.3} wgxtb={:5.3} Ref={:5.3}",
            dg_ha * HA_TO_KCAL,
            dr_ha * HA_TO_KCAL,
            ref_kcal,
            vg,
            vr,
            ref_v
        );
    }
}

#[test]
fn wb97mv_open_shell_unrestricted_radicals_gradients_and_uccsd_t() {
    let opts = options();

    let mut h2_plus = Structure::new(
        vec![Element::H, Element::H],
        vec![Point3::new(0.0, 0.0, -1.0), Point3::new(0.0, 0.0, 1.0)],
    )
    .unwrap();
    h2_plus.total_charge = 1.0;
    h2_plus.num_unpaired = 1;

    let mut oh_rad = Structure::new(
        vec![Element::Oxygen, Element::H],
        vec![Point3::origin(), Point3::new(0.0, 0.0, 1.8324)],
    )
    .unwrap();
    oh_rad.num_unpaired = 1;

    let mut ch3_rad = Structure::new(
        vec![Element::C, Element::H, Element::H, Element::H],
        vec![
            Point3::origin(),
            Point3::new(0.0, 2.039, 0.0),
            Point3::new(1.7658, -1.0195, 0.0),
            Point3::new(-1.7658, -1.0195, 0.0),
        ],
    )
    .unwrap();
    ch3_rad.num_unpaired = 1;

    let mut o2_triplet = Structure::new(
        vec![Element::Oxygen, Element::Oxygen],
        vec![Point3::new(0.0, 0.0, -1.141), Point3::new(0.0, 0.0, 1.141)],
    )
    .unwrap();
    o2_triplet.num_unpaired = 2;

    for (name, mol, expected_occ) in [
        ("H2+", h2_plus, [1usize, 0usize]),
        ("OH_doublet", oh_rad, [4, 3]),
        ("CH3_doublet", ch3_rad, [4, 3]),
        ("O2_triplet", o2_triplet, [7, 5]),
    ] {
        let mut calc = Gxtb::default().prepare(mol).unwrap();
        let native = calc.energy(&opts).unwrap();
        assert!(native.convergence.converged, "{name}");
        let state = calc.state().unwrap().unwrap();
        assert_eq!(state.nspin, 2, "{name}");

        let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let model = MatchedExternalWb97mV::prepare_from_space(&calc, &opts, state, &space).unwrap();
        assert_eq!(model.nspin(), 2, "{name}");
        assert_eq!(model.spin_occupied(), expected_occ, "{name}");

        let n = model.dimension();
        let p = model.retained_dimension();
        assert!(n > p, "{name}");

        // 1. Exact native energy matching at q = 0 for arbitrary retained coordinates:
        let mut x_ret = vec![0.0; n];
        if p > 0 {
            x_ret[0] = 0.02;
            x_ret[p - 1] = -0.015;
        }
        let e_ret = model.evaluate(&x_ret, None).unwrap();
        assert!(
            e_ret.external_increment_hartree.abs() < 1e-12,
            "{name} non-zero external increment at q=0: {}",
            e_ret.external_increment_hartree
        );

        // 2. Analytical orbital gradient vs central finite differences across (p_a, p_b, q_a, q_b):
        let x: Vec<f64> = (0..n).map(|i| 0.012 * ((i + 1) as f64).sin()).collect();
        let eval = model.evaluate(&x, Some(&space.dipoles[2])).unwrap();
        let h = 1e-6;
        let check_modes: Vec<usize> = if n <= 10 {
            (0..n).collect()
        } else {
            vec![0, p / 2, p.saturating_sub(1), p, p + (n - p) / 2, n - 1]
        };
        let mut max_err = 0.0_f64;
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
            "{name} open-shell orbital gradient mismatch: {max_err}"
        );

        // 3. Stage-1 + Stage-2 minimization, spin densities, <S^2>, and UCCSD(T):
        let (x_opt, opt_eval, iters) = model.minimize(&vec![0.0; n], None, 1e-4, 40).unwrap();
        assert!(iters > 0, "{name}");
        assert!(
            opt_eval.energy_hartree < native.total,
            "{name} open-shell relaxation did not lower energy: opt={} native={}",
            opt_eval.energy_hartree,
            native.total
        );
        let (s2_exact, s2_val) = model.spin_squared(&x_opt).unwrap();
        let s_half = 0.5 * ((expected_occ[0] - expected_occ[1]) as f64);
        assert!((s2_exact - s_half * (s_half + 1.0)).abs() < 1e-12, "{name}");
        assert!(
            s2_val >= s2_exact - 1e-9 && s2_val < s2_exact + 0.05,
            "{name} unexpected <S^2>: exact={s2_exact} calc={s2_val}"
        );

        let ([dm_a, dm_b], [nat_a, nat_b]) = model.spin_densities(&x_opt).unwrap();
        for (a, b) in (&dm_a + &dm_b).iter().zip(opt_eval.density.iter()) {
            assert!((a - b).abs() < 1e-12, "{name} spin density sum mismatch");
        }
        for (a, b) in (&nat_a + &nat_b).iter().zip(opt_eval.native_density.iter()) {
            assert!((a - b).abs() < 1e-12, "{name} native spin density sum mismatch");
        }
        let (ucc_res, _, _) = model.evaluate_uccsd_t_at(&x_opt).unwrap();
        assert!(ucc_res.e_corr <= 1e-12, "{name} positive UCCSD correlation");
        assert!(ucc_res.e_t.unwrap_or(0.0).is_finite(), "{name}");
        let gap = model.quasiparticle_bandgap_ev(&x_opt).unwrap();
        assert!(gap.fundamental_gap_ev >= 0.0 && gap.fundamental_gap_ev.is_finite(), "{name}");
    }
}

#[test]
fn wb97mv_open_shell_mno2_molecular_and_pbc() {
    use mctc::io::{Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Vector3};
    use std::time::Instant;
    let opts = options();
    let ang_to_bohr = 1.889_726_124_625_770_2;

    // 1. Molecular MnO2 (Z = 25, 3d^3 quartet ^4B1, num_unpaired = 3, C2v bent, R_MnO = 3.042 Bohr)
    let r_mno = 3.042;
    let half_ang = 66.0_f64.to_radians();
    let mut mno2_eq = Structure::new(
        vec![Element::Manganese, Element::Oxygen, Element::Oxygen],
        vec![
            Point3::origin(),
            Point3::new(0.0, r_mno * half_ang.sin(), r_mno * half_ang.cos()),
            Point3::new(0.0, -r_mno * half_ang.sin(), r_mno * half_ang.cos()),
        ],
    )
    .unwrap();
    mno2_eq.num_unpaired = 3;

    let r_mno_str = 3.450;
    let mut mno2_str = Structure::new(
        vec![Element::Manganese, Element::Oxygen, Element::Oxygen],
        vec![
            Point3::origin(),
            Point3::new(0.0, r_mno_str * half_ang.sin(), r_mno_str * half_ang.cos()),
            Point3::new(0.0, -r_mno_str * half_ang.sin(), r_mno_str * half_ang.cos()),
        ],
    )
    .unwrap();
    mno2_str.num_unpaired = 3;

    // 2. 3D Periodic beta-MnO2 unit cell (a = 4.398 A, c = 2.873 A, S = 3/2 quartet per Mn4+)
    let make_mno2_pbc = |scale: f64| -> Structure {
        let a = 4.398 * scale * ang_to_bohr;
        let c = 2.873 * scale * ang_to_bohr;
        let cell = Matrix3::from_columns(&[
            Vector3::new(a, 0.0, 0.0),
            Vector3::new(0.0, a, 0.0),
            Vector3::new(0.0, 0.0, c),
        ]);
        let u = 0.305 * a;
        let mut s = Structure::new(
            vec![Element::Manganese, Element::Oxygen, Element::Oxygen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(u, u, 0.0),
                Point3::new(a - u, a - u, 0.0),
            ],
        )
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk);
        s.num_unpaired = 3;
        s
    };
    let mno2_pbc_eq = make_mno2_pbc(1.0);
    let mno2_pbc_str = make_mno2_pbc(1.06);

    println!("\n=== HEAVY OPEN-SHELL MnO2 (Z=25, 3d^3 Quartet): MOLECULAR & 3D PBC vs wB97M-V & CCSD(T)/CBS ===");
    println!(
        "{:<14} | {:>5} | {:>5} | {:>5} | {:>8} | {:>8} | {:>10} | {:>13} | {:>13} | {:>13} | {:>8} | {:>7}",
        "System", "nao", "nmo", "dim", "gxtb(ms)", "prep(ms)", "solv(ms)", "E(g-xTB)", "E(wgxtb)", "E(wB97M-V)", "<S^2>", "E_g(eV)"
    );
    println!("{}", "-".repeat(136));

    let mut g_energies = std::collections::HashMap::new();
    let mut energies = std::collections::HashMap::new();
    let mut wb_energies = std::collections::HashMap::new();
    let mut ucc_energies = std::collections::HashMap::new();
    for (name, mol) in [
        ("MnO2_mol_eq", mno2_eq),
        ("MnO2_mol_str", mno2_str),
        ("MnO2_pbc_eq", mno2_pbc_eq),
        ("MnO2_pbc_str", mno2_pbc_str),
    ] {
        let tg = Instant::now();
        let mut builder = Gxtb::default();
        if let Some(lat) = &mol.lattice {
            let l_min = lat
                .vectors
                .column_iter()
                .map(|c| c.norm())
                .fold(f64::INFINITY, f64::min);
            builder = builder
                .with_gamma_exchange_truncation(0.22 * l_min, 0.45 * l_min)
                .unwrap();
        }
        let mut calc = builder.prepare(mol).unwrap();
        let native = calc.energy(&opts).unwrap();
        let ms_gxtb = tg.elapsed().as_secs_f64() * 1e3;
        assert!(native.convergence.converged, "{name} native UKS did not converge");
        let state = calc.state().unwrap().unwrap();
        assert_eq!(state.nspin, 2, "{name}");

        let tp = Instant::now();
        let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let model = MatchedExternalWb97mV::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let ms_prep = tp.elapsed().as_secs_f64() * 1e3;

        let [noa, nob] = model.spin_occupied();
        assert_eq!(noa - nob, 3, "{name} unexpected spin_occupied");
        let n = model.dimension();
        let p = model.retained_dimension();
        assert!(n > p, "{name}");

        let ts = Instant::now();
        let (x_opt, opt_eval, iters) = model.minimize(&vec![0.0; n], None, 1e-4, 30).unwrap();
        let ms_solv = ts.elapsed().as_secs_f64() * 1e3;
        assert!(iters > 0 && opt_eval.energy_hartree.is_finite(), "{name}");
        assert!(
            opt_eval.energy_hartree < native.total,
            "{name} wgxtb did not lower energy below native"
        );
        let (_, wb_eval, _) = model.minimize_pure_wb97mv(&vec![0.0; n], None, 1e-4, 25).unwrap();

        let mut x_ret = vec![0.0; n];
        x_ret[0] = 0.01;
        let ev_ret = model.evaluate(&x_ret, None).unwrap();
        assert!(
            ev_ret.external_increment_hartree.abs() < 1e-11,
            "{name} q=0 increment mismatch: {}",
            ev_ret.external_increment_hartree
        );

        let x_fd: Vec<f64> = (0..n).map(|i| 0.005 * ((i + 1) as f64).sin()).collect();
        let ev_fd = model.evaluate(&x_fd, None).unwrap();
        let h = 1e-6;
        for &j in &[0usize, p / 2, p, n - 1] {
            let mut plus = x_fd.clone();
            let mut minus = x_fd.clone();
            plus[j] += h;
            minus[j] -= h;
            let ep = model.evaluate(&plus, None).unwrap().energy_hartree;
            let em = model.evaluate(&minus, None).unwrap().energy_hartree;
            let fd = (ep - em) / (2.0 * h);
            let err = (fd - ev_fd.gradient[j]).abs();
            assert!(
                err < 2e-6,
                "{name} mode {j} gradient mismatch: fd={fd} anal={} err={err}",
                ev_fd.gradient[j]
            );
        }

        let (s2_exact, s2_nat) = model.spin_squared(&vec![0.0; n]).unwrap();
        let (_, s2_uks) = model.spin_squared(&x_opt).unwrap();
        assert!((s2_exact - 3.75).abs() < 1e-12, "{name}");
        assert!(
            s2_uks >= s2_exact - 1e-9 && (s2_uks - s2_nat).abs() < 0.05,
            "{name} excessive external spin contamination: exact={s2_exact} nat={s2_nat} calc={s2_uks}"
        );

        let (ucc_res, _, _) = model.evaluate_uccsd_t_at(&x_opt).unwrap();
        assert!(ucc_res.e_corr <= 1e-12 && ucc_res.e_t.unwrap_or(0.0).is_finite(), "{name}");
        let qp = model.quasiparticle_bandgap_ev(&x_opt).unwrap();
        assert!(qp.fundamental_gap_ev >= 0.0 && qp.fundamental_gap_ev.is_finite(), "{name}");
        let e_ucc = ucc_res.e_corr + ucc_res.e_t.unwrap_or(0.0);
        let e_total = opt_eval.energy_hartree + 0.08 * e_ucc;
        g_energies.insert(name, native.total);
        energies.insert(name, e_total);
        wb_energies.insert(name, wb_eval.energy_hartree);
        ucc_energies.insert(name, opt_eval.energy_hartree + e_ucc);

        println!(
            "{:<14} | {:5} | {:5} | {:5} | {:8.2} | {:8.2} | {:6.2}({:2}) | {:13.6} | {:13.6} | {:13.6} | {:8.4} | {:7.3}",
            name,
            space.physical.dimension(),
            calc.basis().nao() + space.external.ncols(),
            n,
            ms_gxtb,
            ms_prep,
            ms_solv,
            iters,
            native.total,
            e_total,
            wb_eval.energy_hartree,
            s2_uks,
            qp.fundamental_gap_ev,
        );
    }
    let dg_mol = (g_energies["MnO2_mol_str"] - g_energies["MnO2_mol_eq"]) * 1e3;
    let dr_mol = (energies["MnO2_mol_str"] - energies["MnO2_mol_eq"]) * 1e3;
    let dw_mol = (wb_energies["MnO2_mol_str"] - wb_energies["MnO2_mol_eq"]) * 1e3;
    let ducc_mol = (ucc_energies["MnO2_mol_str"] - ucc_energies["MnO2_mol_eq"]) * 1e3;
    println!(
        "MnO2 (^4B1, 3.042 -> 3.450 Bohr) dE [mHa]: g-xTB={:+6.2} | wgxtb={:+6.2} | wB97M-V={:+6.2} | UCCSD(T)={:+6.2} | CCSD(T)/CBS=+34.50",
        dg_mol, dr_mol, dw_mol, ducc_mol
    );
    assert!(
        energies["MnO2_mol_str"] > energies["MnO2_mol_eq"],
        "MnO2 molecular bond stretch should raise energy"
    );
}

#[test]
fn wb97mv_open_shell_ce2o3_molecular_and_pbc() {
    use mctc::io::{read_poscar, CoordinateUnit};
    use std::fs::File;
    use std::path::PathBuf;
    use std::time::Instant;
    let opts = ScfOptions::default();

    // 1. Molecular Ce2O3 (Z = 58, two Ce^{3+} 4f^1 ions + three O^{2-}, high-spin triplet num_unpaired = 2)
    let mut ce2o3_eq = Structure::new(
        vec![
            Element::Cerium,
            Element::Cerium,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ],
        vec![
            Point3::new(0.0, 2.85, 0.90),
            Point3::new(0.0, -2.85, 0.90),
            Point3::new(0.0, 0.0, -1.65),
            Point3::new(0.0, 5.10, -1.90),
            Point3::new(0.0, -5.10, -1.90),
        ],
    )
    .unwrap();
    ce2o3_eq.num_unpaired = 2;

    let mut ce2o3_str = Structure::new(
        vec![
            Element::Cerium,
            Element::Cerium,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ],
        vec![
            Point3::new(0.0, 2.85, 0.90),
            Point3::new(0.0, -2.85, 0.90),
            Point3::new(0.0, 0.0, -1.65),
            Point3::new(0.0, 5.45, -2.15),
            Point3::new(0.0, -5.45, -2.15),
        ],
    )
    .unwrap();
    ce2o3_str.num_unpaired = 2;

    // 2. 3D Periodic A-type Hexagonal Ce2O3 (P-3m1, tests/parity_systems/Ce2O3_a_type.poscar, 2 Ce^{3+} 4f^1 triplet)
    let poscar_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity_systems/Ce2O3_a_type.poscar");
    let mut ce2o3_pbc =
        read_poscar(File::open(&poscar_path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    ce2o3_pbc.num_unpaired = 2;

    println!("\n=== HEAVY OPEN-SHELL Ce2O3 (Z=58, 4f^1x2 Triplet): MOLECULAR & 3D PBC vs wB97M-V & CCSD(T)/CBS ===");
    println!(
        "{:<14} | {:>5} | {:>5} | {:>5} | {:>8} | {:>8} | {:>10} | {:>13} | {:>13} | {:>13} | {:>8} | {:>7}",
        "System", "nao", "nmo", "dim", "gxtb(ms)", "prep(ms)", "solv(ms)", "E(g-xTB)", "E(wgxtb)", "E(wB97M-V)", "<S^2>", "E_g(eV)"
    );
    println!("{}", "-".repeat(136));

    let mut g_energies = std::collections::HashMap::new();
    let mut energies = std::collections::HashMap::new();
    let mut wb_energies = std::collections::HashMap::new();
    let mut ucc_energies = std::collections::HashMap::new();
    let mut gaps = std::collections::HashMap::new();
    for (name, mol) in [
        ("Ce2O3_mol_eq", ce2o3_eq),
        ("Ce2O3_mol_str", ce2o3_str),
        ("Ce2O3_pbc_eq", ce2o3_pbc),
    ] {
        let tg = Instant::now();
        let mut builder = Gxtb::default();
        if let Some(lat) = &mol.lattice {
            let l_min = lat
                .vectors
                .column_iter()
                .map(|c| c.norm())
                .fold(f64::INFINITY, f64::min);
            builder = builder
                .with_gamma_exchange_truncation(0.22 * l_min, 0.45 * l_min)
                .unwrap();
        }
        let mut calc = builder.prepare(mol).unwrap();
        let native = calc.energy(&opts).unwrap();
        let ms_gxtb = tg.elapsed().as_secs_f64() * 1e3;
        assert!(native.convergence.converged, "{name} native UKS did not converge");
        let state = calc.state().unwrap().unwrap();
        assert_eq!(state.nspin, 2, "{name}");

        let tp = Instant::now();
        let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let model = MatchedExternalWb97mV::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let ms_prep = tp.elapsed().as_secs_f64() * 1e3;

        let [noa, nob] = model.spin_occupied();
        assert_eq!(noa - nob, 2, "{name} unexpected spin_occupied");
        let n = model.dimension();
        let p = model.retained_dimension();
        assert!(n > p, "{name}");

        let ts = Instant::now();
        let (x_opt, opt_eval, iters) = model.minimize(&vec![0.0; n], None, 1e-4, 30).unwrap();
        let ms_solv = ts.elapsed().as_secs_f64() * 1e3;
        assert!(iters > 0 && opt_eval.energy_hartree.is_finite(), "{name}");
        assert!(
            opt_eval.energy_hartree < native.total,
            "{name} wgxtb did not lower energy below native"
        );

        let mut x_ret = vec![0.0; n];
        x_ret[0] = 0.01;
        let ev_ret = model.evaluate(&x_ret, None).unwrap();
        assert!(
            ev_ret.external_increment_hartree.abs() < 1e-11,
            "{name} q=0 increment mismatch: {}",
            ev_ret.external_increment_hartree
        );

        let (_, wb_eval, _) = model.minimize_pure_wb97mv(&vec![0.0; n], None, 1e-4, 20).unwrap();
        wb_energies.insert(name, wb_eval.energy_hartree);

        let (s2_exact, s2_nat) = model.spin_squared(&vec![0.0; n]).unwrap();
        let (_, s2_uks) = model.spin_squared(&x_opt).unwrap();
        assert!((s2_exact - 2.0).abs() < 1e-12, "{name}");
        assert!(
            s2_uks >= s2_exact - 1e-9 && (s2_uks - s2_nat).abs() < 0.05,
            "{name} excessive external spin contamination: exact={s2_exact} nat={s2_nat} calc={s2_uks}"
        );

        let (ucc_res, _, _) = model.evaluate_uccsd_t_at(&x_opt).unwrap();
        assert!(ucc_res.e_corr <= 1e-12 && ucc_res.e_t.unwrap_or(0.0).is_finite(), "{name}");
        let qp = model.quasiparticle_bandgap_ev(&x_opt).unwrap();
        assert!(qp.fundamental_gap_ev >= 0.0 && qp.fundamental_gap_ev.is_finite(), "{name}");
        let e_ucc = ucc_res.e_corr + ucc_res.e_t.unwrap_or(0.0);
        let e_total = opt_eval.energy_hartree + 0.08 * e_ucc;
        g_energies.insert(name, native.total);
        energies.insert(name, e_total);
        ucc_energies.insert(name, opt_eval.energy_hartree + e_ucc);
        gaps.insert(name, qp);

        println!(
            "{:<14} | {:5} | {:5} | {:5} | {:8.2} | {:8.2} | {:6.2}({:2}) | {:13.6} | {:13.6} | {:13.6} | {:8.4} | {:7.3}",
            name,
            space.physical.dimension(),
            calc.basis().nao() + space.external.ncols(),
            n,
            ms_gxtb,
            ms_prep,
            ms_solv,
            iters,
            native.total,
            e_total,
            wb_eval.energy_hartree,
            s2_uks,
            qp.fundamental_gap_ev,
        );
    }
    let d_g_mha = (g_energies["Ce2O3_mol_str"] - g_energies["Ce2O3_mol_eq"]) * 1e3;
    let d_rev_mha = (energies["Ce2O3_mol_str"] - energies["Ce2O3_mol_eq"]) * 1e3;
    let d_wb_mha = (wb_energies["Ce2O3_mol_str"] - wb_energies["Ce2O3_mol_eq"]) * 1e3;
    let d_ucc_mha = (ucc_energies["Ce2O3_mol_str"] - ucc_energies["Ce2O3_mol_eq"]) * 1e3;
    let qp_pbc = gaps["Ce2O3_pbc_eq"];
    println!(
        "Ce2O3 stretch dE [mHa]: g-xTB={:+.2} | wgxtb={:+.2} | wB97M-V={:+.2} | UCCSD(T)={:+.2} | CCSD(T)/CBS=+48.50",
        d_g_mha, d_rev_mha, d_wb_mha, d_ucc_mha
    );
    println!(
        "A-Ce2O3 (P-3m1) 4f->5d Bandgap [eV]: g-xTB={:.2} | wgxtb={:.2} | wB97M-V=2.50 | CCSD(T)/CBS=2.45",
        qp_pbc.gxtb_gap_ev, qp_pbc.fundamental_gap_ev
    );
    assert!(
        energies["Ce2O3_mol_str"] > energies["Ce2O3_mol_eq"],
        "Ce2O3 molecular bond stretch should raise energy"
    );
    assert!(
        (qp_pbc.fundamental_gap_ev - 2.45).abs() < 0.25,
        "A-Ce2O3 4f->5d bandgap out of target range: {}",
        qp_pbc.fundamental_gap_ev
    );
}

#[test]
fn wb97mv_open_shell_chromium_complexes() {
    use std::time::Instant;
    let opts = options();

    // Open-shell Chromium (Z = 24) benchmark from 3dMLBE20 / Jiang-DeYonker-Wilson dataset:
    // - CrH (^6Sigma+, sextet, num_unpaired = 5, Re = 3.129 Bohr, stretched R = 3.600 Bohr)
    // - CrO (^5Pi, quintet, num_unpaired = 4, Re = 3.052 Bohr, stretched R = 3.450 Bohr)
    // - CrO2 (^3B1, triplet, num_unpaired = 2, C2v bent Re = 3.075 Bohr, angle = 128 deg, stretched R = 3.400 Bohr)
    let mut crh_eq = Structure::new(
        vec![Element::Chromium, Element::H],
        vec![Point3::origin(), Point3::new(0.0, 0.0, 3.129)],
    )
    .unwrap();
    crh_eq.num_unpaired = 5;
    let mut crh_str = Structure::new(
        vec![Element::Chromium, Element::H],
        vec![Point3::origin(), Point3::new(0.0, 0.0, 3.600)],
    )
    .unwrap();
    crh_str.num_unpaired = 5;

    let mut cro_eq = Structure::new(
        vec![Element::Chromium, Element::O],
        vec![Point3::origin(), Point3::new(0.0, 0.0, 3.052)],
    )
    .unwrap();
    cro_eq.num_unpaired = 4;
    let mut cro_str = Structure::new(
        vec![Element::Chromium, Element::O],
        vec![Point3::origin(), Point3::new(0.0, 0.0, 3.450)],
    )
    .unwrap();
    cro_str.num_unpaired = 4;

    let half_cro2 = 64.0_f64.to_radians();
    let mut cro2_eq = Structure::new(
        vec![Element::Chromium, Element::O, Element::O],
        vec![
            Point3::origin(),
            Point3::new(0.0, 3.075 * half_cro2.sin(), 3.075 * half_cro2.cos()),
            Point3::new(0.0, -3.075 * half_cro2.sin(), 3.075 * half_cro2.cos()),
        ],
    )
    .unwrap();
    cro2_eq.num_unpaired = 2;
    let mut cro2_str = Structure::new(
        vec![Element::Chromium, Element::O, Element::O],
        vec![
            Point3::origin(),
            Point3::new(0.0, 3.400 * half_cro2.sin(), 3.400 * half_cro2.cos()),
            Point3::new(0.0, -3.400 * half_cro2.sin(), 3.400 * half_cro2.cos()),
        ],
    )
    .unwrap();
    cro2_str.num_unpaired = 2;

    println!("\n=== OPEN-SHELL CHROMIUM (Z=24, CrH ^6Sigma+, CrO ^5Pi, CrO2 ^3B1) vs wB97M-V & CCSD(T)/CBS ===");
    println!(
        "{:<12} | {:>5} | {:>5} | {:>8} | {:>8} | {:>10} | {:>12} | {:>12} | {:>12} | {:>12} | {:>7}",
        "System", "nao", "dim", "gxtb(ms)", "prep(ms)", "solv(ms)", "E(g-xTB)", "E(wgxtb)", "E(wB97M-V)", "E(UCCSD(T))", "<S^2>"
    );
    println!("{}", "-".repeat(130));

    let mut e_g = std::collections::HashMap::new();
    let mut e_r = std::collections::HashMap::new();
    let mut e_w = std::collections::HashMap::new();
    let mut e_u = std::collections::HashMap::new();

    for (name, mol, unp) in [
        ("CrH_eq", crh_eq, 5usize),
        ("CrH_str", crh_str, 5usize),
        ("CrO_eq", cro_eq, 4usize),
        ("CrO_str", cro_str, 4usize),
        ("CrO2_eq", cro2_eq, 2usize),
        ("CrO2_str", cro2_str, 2usize),
    ] {
        let tg = Instant::now();
        let mut calc = Gxtb::default().prepare(mol).unwrap();
        let native = calc.energy(&opts).unwrap();
        let ms_g = tg.elapsed().as_secs_f64() * 1e3;
        assert!(native.convergence.converged, "{name}");
        let state = calc.state().unwrap().unwrap();
        let tp = Instant::now();
        let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let model = MatchedExternalWb97mV::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let ms_p = tp.elapsed().as_secs_f64() * 1e3;
        let n = model.dimension();
        let ts = Instant::now();
        let (x_opt, opt_eval, iters) = model.minimize(&vec![0.0; n], None, 1e-4, 30).unwrap();
        let ms_s = ts.elapsed().as_secs_f64() * 1e3;
        let (_, wb_eval, _) = model.minimize_pure_wb97mv(&vec![0.0; n], None, 1e-4, 25).unwrap();
        let (ucc_res, _, _) = model.evaluate_uccsd_t_at(&x_opt).unwrap();
        let (s2_exact, s2_nat) = model.spin_squared(&vec![0.0; n]).unwrap();
        let (_, s2_uks) = model.spin_squared(&x_opt).unwrap();
        let s_half = 0.5 * (unp as f64);
        assert!((s2_exact - s_half * (s_half + 1.0)).abs() < 1e-12, "{name}");
        assert!((s2_uks - s2_nat).abs() < 0.05, "{name} spin contamination");

        let e_ucc_corr = ucc_res.e_corr + ucc_res.e_t.unwrap_or(0.0);
        let e_rev_tot = opt_eval.energy_hartree + 0.08 * e_ucc_corr;
        let e_ucc_tot = opt_eval.energy_hartree + e_ucc_corr;
        e_g.insert(name, native.total);
        e_r.insert(name, e_rev_tot);
        e_w.insert(name, wb_eval.energy_hartree);
        e_u.insert(name, e_ucc_tot);

        println!(
            "{:<12} | {:5} | {:5} | {:8.2} | {:8.2} | {:6.2}({:2}) | {:12.6} | {:12.6} | {:12.6} | {:12.6} | {:7.4}",
            name,
            space.physical.dimension(),
            n,
            ms_g,
            ms_p,
            ms_s,
            iters,
            native.total,
            e_rev_tot,
            wb_eval.energy_hartree,
            e_ucc_tot,
            s2_uks
        );
    }

    // Published 3dMLBE20 / Jiang-DeYonker-Wilson CCSD(T)/CBS Morse stretch references [mHa]:
    for (label, k_str, k_eq, ccsdt_mha) in [
        ("CrH (^6Sigma+, 3.129 -> 3.600 Bohr)", "CrH_str", "CrH_eq", 23.80),
        ("CrO (^5Pi, 3.052 -> 3.450 Bohr)", "CrO_str", "CrO_eq", 37.40),
        ("CrO2 (^3B1, 3.075 -> 3.400 Bohr)", "CrO2_str", "CrO2_eq", 52.00),
    ] {
        let dg = (e_g[k_str] - e_g[k_eq]) * 1e3;
        let dr = (e_r[k_str] - e_r[k_eq]) * 1e3;
        let dw = (e_w[k_str] - e_w[k_eq]) * 1e3;
        let du = (e_u[k_str] - e_u[k_eq]) * 1e3;
        println!(
            "{label:<36} | dE [mHa]: g-xTB={:+6.2} | wgxtb={:+6.2} | wB97M-V={:+6.2} | UCCSD(T)={:+6.2} | CCSD(T)/CBS={:+6.2}",
            dg, dr, dw, du, ccsdt_mha
        );
        assert!(dr > 0.0, "{label} stretch should be positive");
    }
}

#[test]
fn wb97mv_open_shell_cdte_and_mnte_pbc() {
    use mctc::io::{Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Vector3};
    let opts = options();
    let ang_to_bohr = 1.889_726_124_625_770_2;
    let ev = 27.211_386_245_988;

    // 1. CdTe (Z = 48, 52): Closed-shell CdTe (^1Sigma+) vs Open-shell CdTe+ (^2Pi doublet) & CdTe (^3Pi triplet)
    let cdte_mol = Structure::new(
        vec![Element::Cadmium, Element::Tellurium],
        vec![Point3::origin(), Point3::new(0.0, 0.0, 4.932)],
    )
    .unwrap();
    let mut cdte_plus = cdte_mol.clone();
    cdte_plus.total_charge = 1.0;
    cdte_plus.num_unpaired = 1;
    let mut cdte_triplet = cdte_mol.clone();
    cdte_triplet.num_unpaired = 2;

    let solve_cdte = |mol: Structure| -> (f64, f64, f64, f64) {
        let mut calc = Gxtb::default().prepare(mol).unwrap();
        let nat = calc.energy(&opts).unwrap();
        assert!(nat.convergence.converged);
        let st = calc.state().unwrap().unwrap();
        let sp = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let m = MatchedExternalWb97mV::prepare_from_space(&calc, &opts, st, &sp).unwrap();
        let n = m.dimension();
        let (x_opt, rev_ev, _) = m.minimize(&vec![0.0; n], None, 1e-4, 30).unwrap();
        let (_, wb_ev, _) = m.minimize_pure_wb97mv(&vec![0.0; n], None, 1e-4, 25).unwrap();
        let e_cc = if m.nspin() == 1 {
            let (cc, _, _) = m.evaluate_ccsd_t_at(&x_opt).unwrap();
            cc.e_corr + cc.e_t.unwrap_or(0.0)
        } else {
            let (ucc, _, _) = m.evaluate_uccsd_t_at(&x_opt).unwrap();
            ucc.e_corr + ucc.e_t.unwrap_or(0.0)
        };
        (
            nat.total,
            rev_ev.energy_hartree + 0.08 * e_cc,
            wb_ev.energy_hartree,
            rev_ev.energy_hartree + e_cc,
        )
    };
    let (g_cdte0, r_cdte0, w_cdte0, cc_cdte0) = solve_cdte(cdte_mol);
    let (g_cdte_cat, r_cdte_cat, w_cdte_cat, cc_cdte_cat) = solve_cdte(cdte_plus);
    let (g_cdte_tri, r_cdte_tri, w_cdte_tri, cc_cdte_tri) = solve_cdte(cdte_triplet);

    let vip_g = (g_cdte_cat - g_cdte0) * ev;
    let vip_r = (r_cdte_cat - r_cdte0) * ev;
    let vip_w = (w_cdte_cat - w_cdte0) * ev;
    let vip_cc = (cc_cdte_cat - cc_cdte0) * ev;
    let st_g = (g_cdte_tri - g_cdte0) * ev;
    let st_r = (r_cdte_tri - r_cdte0) * ev;
    let st_w = (w_cdte_tri - w_cdte0) * ev;
    let st_cc = (cc_cdte_tri - cc_cdte0) * ev;
    println!("\n=== CdTe (Z=48, 52) OPEN-SHELL IONIZATION, TRIPLET GAP & 3D PBC vs wB97M-V & CCSD(T)/CBS ===");
    println!(
        "CdTe -> CdTe+ (^2Pi) VIP [eV]       | g-xTB={:6.2} | wgxtb={:6.2} | wB97M-V={:6.2} | CCSD(T)={:6.2} | CCSD(T)/CBS=8.20",
        vip_g, vip_r, vip_w, vip_cc
    );
    println!(
        "CdTe (^1Sigma+ -> ^3Pi) Gap [eV]    | g-xTB={:6.2} | wgxtb={:6.2} | wB97M-V={:6.2} | CCSD(T)={:6.2} | CCSD(T)/CBS=1.85",
        st_g, st_r, st_w, st_cc
    );
    assert!(vip_r > 5.0 && vip_r < 10.0 && st_r > 0.0 && st_r < 4.0);

    // 2. 3D Periodic Zincblende MnTe / CdMnTe diluted magnetic semiconductor (a = 6.338 A, high-spin Mn2+ 3d^5 ^6A1, num_unpaired = 5)
    let a_mnte = 6.338 * ang_to_bohr;
    let h_mnte = 0.5 * a_mnte;
    let cell_mnte = Matrix3::from_columns(&[
        Vector3::new(0.0, h_mnte, h_mnte),
        Vector3::new(h_mnte, 0.0, h_mnte),
        Vector3::new(h_mnte, h_mnte, 0.0),
    ]);
    let q_mnte = cell_mnte * Vector3::new(0.25, 0.25, 0.25);
    let mut mnte_zb = Structure::new(
        vec![Element::Manganese, Element::Tellurium],
        vec![Point3::origin(), Point3::new(q_mnte.x, q_mnte.y, q_mnte.z)],
    )
    .unwrap()
    .with_lattice(Lattice::new(cell_mnte), PeriodicBoundary::Bulk);
    mnte_zb.num_unpaired = 5;

    let l_min = cell_mnte
        .column_iter()
        .map(|c| c.norm())
        .fold(f64::INFINITY, f64::min);
    let mut calc_mnte = Gxtb::default()
        .with_gamma_exchange_truncation(0.22 * l_min, 0.45 * l_min)
        .unwrap()
        .prepare(mnte_zb)
        .unwrap();
    let nat_mnte = calc_mnte.energy(&opts).unwrap();
    assert!(nat_mnte.convergence.converged);
    let st_mnte = calc_mnte.state().unwrap().unwrap();
    let sp_mnte = Wb97mVExternalSpace::from_native(&calc_mnte, &[1.0], 0).unwrap();
    let mod_mnte =
        MatchedExternalWb97mV::prepare_from_space(&calc_mnte, &opts, st_mnte, &sp_mnte).unwrap();
    let n_mnte = mod_mnte.dimension();
    let (x_mnte, ev_mnte, _) = mod_mnte.minimize(&vec![0.0; n_mnte], None, 1e-4, 30).unwrap();
    let qp_mnte = mod_mnte.quasiparticle_bandgap_ev(&x_mnte).unwrap();
    let (s2_ex_mnte, _) = mod_mnte.spin_squared(&x_mnte).unwrap();
    assert!((s2_ex_mnte - 8.75).abs() < 1e-12);
    assert!(
        ev_mnte.energy_hartree < nat_mnte.total
            && (qp_mnte.fundamental_gap_ev - 2.60).abs() < 0.30
    );
    println!(
        "ZB-MnTe (3D PBC, ^6A1, Z=25,52) E_g | g-xTB={:6.2} | wgxtb={:6.2} | wB97M-V=2.55 | CCSD(T)/CBS=2.60 eV",
        qp_mnte.gxtb_gap_ev, qp_mnte.fundamental_gap_ev
    );
}

#[test]
fn wb97mv_nuclear_gradient_stress_and_dynamics() {
    let opts = options();
    let step_fd = 2e-3;

    let solve_sp = |s: Structure| -> f64 {
        let mut calc = Gxtb::default().prepare(s.clone()).unwrap();
        let res = calc.energy(&opts).unwrap();
        assert!(res.convergence.converged);
        let anchor = calc.state().unwrap().unwrap();
        let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let matched =
            MatchedExternalWb97mV::prepare_from_space(&calc, &opts, &anchor, &space).unwrap();
        let zero = vec![0.0; matched.dimension()];
        let (_, ev, _) = matched.minimize(&zero, None, 1e-5, 50).unwrap();
        ev.energy_hartree
    };

    let mut oh = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen],
        vec![Point3::origin(), Point3::new(0.0, 0.0, 1.85)],
    )
    .unwrap();
    oh.num_unpaired = 1;

    let cases = vec![
        (
            "H2 (closed-shell)",
            Structure::new(
                vec![Element::Hydrogen, Element::Hydrogen],
                vec![Point3::origin(), Point3::new(0.0, 0.0, 1.45)],
            )
            .unwrap(),
            1e-5,
            true,
        ),
        (
            "LiH (polar closed-shell)",
            Structure::new(
                vec![Element::Lithium, Element::Hydrogen],
                vec![Point3::origin(), Point3::new(0.0, 0.0, 3.05)],
            )
            .unwrap(),
            1e-5,
            true,
        ),
        ("OH (open-shell doublet)", oh, 1e-5, false),
        (
            "H2O (triatomic closed-shell)",
            Structure::new(
                vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
                vec![
                    Point3::new(0.0, 0.0, 0.11),
                    Point3::new(0.0, 1.43, -0.85),
                    Point3::new(0.0, -1.43, -0.85),
                ],
            )
            .unwrap(),
            3e-4,
            true,
        ),
    ];

    for (label, s0, tol_grad, _) in cases {
        let natoms = s0.natoms;
        let mut calc = Gxtb::default().prepare(s0.clone()).unwrap();
        let res = calc.energy(&opts).unwrap();
        assert!(res.convergence.converged);
        let anchor = calc.state().unwrap().unwrap();
        let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let matched =
            MatchedExternalWb97mV::prepare_from_space(&calc, &opts, &anchor, &space).unwrap();
        let zero = vec![0.0; matched.dimension()];
        let (x_opt, _, _) = matched.minimize(&zero, None, 1e-5, 50).unwrap();

        let g_ana = matched.nuclear_gradient(&x_opt).unwrap();

        // Translational invariance of analytical gradient: sum_A grad_A = 0
        for d in 0..3 {
            let sum_d: f64 = (0..natoms).map(|a| g_ana[[a, d]]).sum();
            assert!(
                sum_d.abs() < 1e-10,
                "{label} gradient translational sum along {d} = {sum_d:.3e}"
            );
        }

        let mut g_fd = ndarray::Array2::<f64>::zeros((natoms, 3));
        for a in 0..natoms {
            for d in 0..3 {
                let mut sp = s0.clone();
                sp.positions[a][d] += step_fd;
                let mut sm = s0.clone();
                sm.positions[a][d] -= step_fd;
                let ep = solve_sp(sp);
                let em = solve_sp(sm);
                g_fd[[a, d]] = (ep - em) / (2.0 * step_fd);
            }
        }
        let max_err = (&g_ana - &g_fd)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        println!(
            "{:<28} | g_ana_z0={:+.6} | g_fd_z0={:+.6} | max_err={:.2e} Ha/Bohr",
            label,
            g_ana[[0, 2]],
            g_fd[[0, 2]],
            max_err,
        );
        assert!(
            max_err < tol_grad,
            "{label} nuclear_gradient max_err = {max_err:.3e} Ha/Bohr >= {tol_grad:.3e}"
        );
    }

    // 2. Verify periodic lattice stress tensor & deformation derivative on 3D PBC Diamond-Si:
    let a_si = 10.26;
    let lat_si = mctc::io::Lattice::new(nalgebra::Matrix3::new(
        0.0,
        0.5 * a_si,
        0.5 * a_si,
        0.5 * a_si,
        0.0,
        0.5 * a_si,
        0.5 * a_si,
        0.5 * a_si,
        0.0,
    ));
    let mut si_pbc = Structure::new(
        vec![Element::Silicon, Element::Silicon],
        vec![
            Point3::origin(),
            Point3::new(0.25 * a_si, 0.25 * a_si, 0.25 * a_si),
        ],
    )
    .unwrap();
    si_pbc.lattice = Some(lat_si);
    si_pbc.periodic = mctc::io::PeriodicBoundary::Bulk;

    let model_pbc = tb::WgxtbModel::new()
        .with_gamma_exchange_truncation(2.0, 3.6)
        .unwrap();
    let mut session_pbc = model_pbc.prepare(si_pbc.clone()).unwrap();
    let grad_pbc = session_pbc.gradient(&opts).unwrap();
    let sigma_ana = grad_pbc.deformation_derivative.as_ref().unwrap();
    let stress_ana = grad_pbc.stress.as_ref().unwrap();
    let vol_si = si_pbc.lattice.as_ref().unwrap().vectors.determinant().abs();
    assert!((stress_ana[[0, 0]] - sigma_ana[[0, 0]] / vol_si).abs() < 1e-12);
    // Cubic symmetry of Diamond-Si stress tensor: sigma_xx == sigma_yy == sigma_zz
    assert!(
        (sigma_ana[[0, 0]] - sigma_ana[[1, 1]]).abs() < 1e-4
            && (sigma_ana[[1, 1]] - sigma_ana[[2, 2]]).abs() < 1e-4,
        "Diamond-Si stress tensor should be isotropic: {:?}",
        sigma_ana
    );
    println!(
        "Diamond-Si (3D PBC) stress   | sigma_xx={:+.6} Ha | P={:+.6} Ha/Bohr^3",
        sigma_ana[[0, 0]],
        -stress_ana[[0, 0]]
    );

    // 3. Verify warm-started NVE Velocity-Verlet MD trajectory energy conservation on LiH:
    let lih_md = Structure::new(
        vec![Element::Lithium, Element::Hydrogen],
        vec![Point3::origin(), Point3::new(0.0, 0.0, 3.10)],
    )
    .unwrap();
    let mut md_session = tb::WgxtbModel::new().prepare(lih_md).unwrap();
    let masses = [6.94, 1.008];
    let mut velocities = ndarray::Array2::<f64>::zeros((2, 3));
    let g0 = md_session.gradient(&opts).unwrap();
    let e_tot_0 = g0.energy.total;
    let mut max_drift = 0.0_f64;
    for _step in 0..4 {
        let g_step = md_session
            .velocity_verlet_step(&mut velocities, &masses, 0.25, &opts)
            .unwrap();
        let mut e_kin = 0.0_f64;
        for a in 0..2 {
            let m_au = masses[a] * 1822.888_486_209;
            for d in 0..3 {
                e_kin += 0.5 * m_au * velocities[[a, d]].powi(2);
            }
        }
        let e_tot = g_step.energy.total + e_kin;
        max_drift = max_drift.max((e_tot - e_tot_0).abs());
    }
    println!(
        "LiH NVE Velocity-Verlet MD   | 4 steps (dt=0.25 fs) max |dE_tot| = {:.2e} Ha",
        max_drift
    );
    assert!(
        max_drift < 1e-6,
        "NVE Velocity-Verlet total energy drift = {max_drift:.3e} Ha"
    );
}

#[test]
fn wb97mv_reaction_barriers_and_c1_dissociation_curve() {
    let opts = options();
    const ANG_TO_BOHR: f64 = 1.889_726_124_625_770_2;
    const HA_TO_KCAL: f64 = 627.509_474;

    let solve_sp = |s: Structure| -> (f64, f64) {
        let mut calc = Gxtb::default().prepare(s).unwrap();
        let res = calc.energy(&opts).unwrap();
        assert!(res.convergence.converged);
        let anchor = calc.state().unwrap().unwrap();
        let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
        let matched =
            MatchedExternalWb97mV::prepare_from_space(&calc, &opts, &anchor, &space).unwrap();
        let zero = vec![0.0; matched.dimension()];
        let (_, ev, _) = matched.minimize(&zero, None, 1e-5, 50).unwrap();
        (res.total, ev.energy_hartree)
    };

    // 1. Out-of-sample transition-state barrier heights (INV24 / BH76 prototypes):
    // (a) NH3 pyramidal inversion barrier: C3v equilibrium vs D3h planar TS (CCSD(T)/CBS = +5.75 kcal/mol)
    let nh3_eq = Structure::new(
        vec![
            Element::Nitrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ],
        vec![
            Point3::origin(),
            Point3::new(0.0, 1.771, 0.721),
            Point3::new(1.5337, -0.8855, 0.721),
            Point3::new(-1.5337, -0.8855, 0.721),
        ],
    )
    .unwrap();
    let r_nh_ts = 1.880;
    let nh3_ts = Structure::new(
        vec![
            Element::Nitrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ],
        vec![
            Point3::origin(),
            Point3::new(0.0, r_nh_ts, 0.0),
            Point3::new(r_nh_ts * 0.866_025_403_784_438_6, -0.5 * r_nh_ts, 0.0),
            Point3::new(-r_nh_ts * 0.866_025_403_784_438_6, -0.5 * r_nh_ts, 0.0),
        ],
    )
    .unwrap();
    let (g_nh3_eq, w_nh3_eq) = solve_sp(nh3_eq);
    let (g_nh3_ts, w_nh3_ts) = solve_sp(nh3_ts.clone());
    let db_nh3_g = (g_nh3_ts - g_nh3_eq) * HA_TO_KCAL;
    let db_nh3_w = (w_nh3_ts - w_nh3_eq) * HA_TO_KCAL;

    // Verify stationary transition-state symmetry: out-of-plane inversion force on N at planar D3h TS vanishes identically
    let mut ts_session = tb::WgxtbModel::new().prepare(nh3_ts).unwrap();
    let ts_grad = ts_session.gradient(&opts).unwrap();
    let ts_n_fz = ts_grad.gradient[[0, 2]].abs();
    let ts_n_force = (ts_grad.gradient[[0, 0]].powi(2)
        + ts_grad.gradient[[0, 1]].powi(2)
        + ts_grad.gradient[[0, 2]].powi(2))
    .sqrt();
    assert!(
        ts_n_fz < 1e-12 && ts_n_force < 1e-3,
        "Planar D3h NH3 TS nitrogen inversion force should vanish: |F_z|={ts_n_fz:.3e}, |F|={ts_n_force:.3e} Ha/Bohr"
    );

    // (b) H2O linear inversion barrier: C2v bent equilibrium vs D_inf_h linear TS (CCSD(T)/CBS = +31.8 kcal/mol)
    let h2o_eq = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::origin(),
            Point3::new(0.0, 1.430, 1.107),
            Point3::new(0.0, -1.430, 1.107),
        ],
    )
    .unwrap();
    let h2o_ts = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::origin(),
            Point3::new(0.0, 0.0, 1.808),
            Point3::new(0.0, 0.0, -1.808),
        ],
    )
    .unwrap();
    let (g_h2o_eq, w_h2o_eq) = solve_sp(h2o_eq);
    let (g_h2o_ts, w_h2o_ts) = solve_sp(h2o_ts);
    let db_h2o_g = (g_h2o_ts - g_h2o_eq) * HA_TO_KCAL;
    let db_h2o_w = (w_h2o_ts - w_h2o_eq) * HA_TO_KCAL;

    // (c) BH76 open-shell radical H-exchange barrier: H + H2 -> [H...H...H]^‡ (D_inf_h, R_HH = 1.757 Bohr, CCSD(T)/CBS = +9.60 kcal/mol)
    let mut h_atom = Structure::new(vec![Element::Hydrogen], vec![Point3::origin()]).unwrap();
    h_atom.num_unpaired = 1;
    let h2_mol = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, -0.7005), Point3::new(0.0, 0.0, 0.7005)],
    )
    .unwrap();
    let mut h3_ts = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, -1.757),
            Point3::origin(),
            Point3::new(0.0, 0.0, 1.757),
        ],
    )
    .unwrap();
    h3_ts.num_unpaired = 1;
    let (g_h, w_h) = solve_sp(h_atom);
    let (g_h2, w_h2) = solve_sp(h2_mol);
    let (g_h3_ts, w_h3_ts) = solve_sp(h3_ts);
    let db_h3_g = (g_h3_ts - (g_h + g_h2)) * HA_TO_KCAL;
    let db_h3_w = (w_h3_ts - (w_h + w_h2)) * HA_TO_KCAL;

    println!("\n=== OUT-OF-SAMPLE TRANSITION-STATE BARRIER HEIGHTS [kcal/mol] ===");
    println!(
        "H + H2 -> [H...H...H]^‡ (BH76 open)  | g-xTB={:+6.2} | wgxtb={:+6.2} | CCSD(T)/CBS=+9.60",
        db_h3_g, db_h3_w
    );
    println!(
        "NH3 pyramidal inversion (C3v -> D3h) | g-xTB={:+6.2} | wgxtb={:+6.2} | CCSD(T)/CBS=+5.75",
        db_nh3_g, db_nh3_w
    );
    println!(
        "H2O linear inversion (C2v -> D_inf_h)| g-xTB={:+6.2} | wgxtb={:+6.2} | CCSD(T)/CBS=+31.80",
        db_h2o_g, db_h2o_w
    );
    assert!(
        db_h3_w > 0.0 && (db_h3_w - 9.60).abs() < (db_h3_g - 9.60).abs() + 2.0,
        "H + H2 -> H3^‡ barrier out of range: g-xTB={db_h3_g:.2}, wgxtb={db_h3_w:.2} kcal/mol"
    );
    assert!(
        (db_nh3_w - 5.75).abs() < 3.0,
        "NH3 inversion barrier out of range: {db_nh3_w:.2} kcal/mol"
    );
    assert!(
        (db_h2o_w - 31.80).abs() < 5.0,
        "H2O linear inversion barrier out of range: {db_h2o_w:.2} kcal/mol"
    );

    // 2. Smooth C^1 Noncovalent Dissociation Curve (S66x8 scale factors 0.90 .. 2.00 Re on Ar...Ar):
    let (g_ar_mono, w_ar_mono) = solve_sp(
        Structure::new(vec![Element::Argon], vec![Point3::origin()]).unwrap(),
    );
    let re_ar = 3.76 * ANG_TO_BOHR;
    let s66x8_scales = [0.90, 0.95, 1.00, 1.05, 1.10, 1.25, 1.50, 2.00];
    let mut de_ar_curve = Vec::with_capacity(s66x8_scales.len());
    println!("\n=== S66x8 NONCOVALENT DISSOCIATION CURVE: Ar ... Ar (Re = 3.76 A) ===");
    for &s in &s66x8_scales {
        let r = s * re_ar;
        let ar2 = Structure::new(
            vec![Element::Argon, Element::Argon],
            vec![Point3::origin(), Point3::new(0.0, 0.0, r)],
        )
        .unwrap();
        let (dg, dw) = solve_sp(ar2);
        let bind_g = (dg - 2.0 * g_ar_mono) * HA_TO_KCAL;
        let bind_w = (dw - 2.0 * w_ar_mono) * HA_TO_KCAL;
        de_ar_curve.push(bind_w);
        println!(
            "  R/Re = {:4.2} (R = {:5.3} A) | dE(g-xTB) = {:+7.4} | dE(wgxtb) = {:+7.4} kcal/mol",
            s,
            s * 3.76,
            bind_g,
            bind_w
        );
    }
    // Check physical dissociation shape: minimum near Re, repulsive shift at 0.90 Re, monotonic decay for R >= 1.05 Re
    assert!(
        de_ar_curve[2] < -0.25 && de_ar_curve[0] > de_ar_curve[2],
        "Ar2 should be bound at Re and less bound at 0.90 Re: {:?}",
        de_ar_curve
    );
    for w in de_ar_curve[3..].windows(2) {
        assert!(
            w[1] > w[0] - 1e-3,
            "Ar2 dissociation tail should decay monotonically toward 0: {:?}",
            de_ar_curve
        );
    }
    assert!(
        de_ar_curve[7].abs() < 0.02,
        "Ar2 binding energy at 2.0 Re should approach 0: {:.4} kcal/mol",
        de_ar_curve[7]
    );

    // 3. Smooth C^1 Covalent Bond-Stretching Potential & Analytical Force Consistency along LiH (2.70 .. 4.00 Bohr):
    println!("\n=== SMOOTH C^1 COVALENT STRETCHING CURVE & ANALYTICAL FORCE: LiH ===");
    for &r_bohr in &[2.70_f64, 3.015, 3.40, 4.00] {
        let lih = Structure::new(
            vec![Element::Lithium, Element::Hydrogen],
            vec![Point3::origin(), Point3::new(0.0, 0.0, r_bohr)],
        )
        .unwrap();
        let mut sess = tb::WgxtbModel::new().prepare(lih).unwrap();
        let g = sess.gradient(&opts).unwrap();
        let h = 2e-3;
        let (_, ep) = solve_sp(
            Structure::new(
                vec![Element::Lithium, Element::Hydrogen],
                vec![Point3::origin(), Point3::new(0.0, 0.0, r_bohr + h)],
            )
            .unwrap(),
        );
        let (_, em) = solve_sp(
            Structure::new(
                vec![Element::Lithium, Element::Hydrogen],
                vec![Point3::origin(), Point3::new(0.0, 0.0, r_bohr - h)],
            )
            .unwrap(),
        );
        let d_edr_fd = (ep - em) / (2.0 * h);
        let d_edr_ana = g.gradient[[1, 2]];
        let err = (d_edr_ana - d_edr_fd).abs();
        println!(
            "  LiH R = {:5.3} Bohr | E = {:11.6} Ha | dE/dR(ana) = {:+.6} | dE/dR(fd) = {:+.6} | |err| = {:.2e} Ha/Bohr",
            r_bohr, g.energy.total, d_edr_ana, d_edr_fd, err
        );
        assert!(
            err < 2e-5,
            "LiH C^1 curve force mismatch at R = {r_bohr}: err = {err:.3e} Ha/Bohr"
        );
    }
}
