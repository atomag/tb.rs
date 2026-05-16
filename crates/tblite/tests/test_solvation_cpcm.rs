//! Mirror of `ref/tblite/test/unit/test_solvation_cpcm.f90`.

mod common;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use tblite::solvation::{
    CpcmModel, DomainDecomposition, DomainDecompositionInput, LebedevOrder, SolvationModel, Solvent,
};

use common::mstore::get_structure;

fn cpcm_solvation(_mol: &Structure, feps: Real, nang: usize, _rscale: Real) -> CpcmModel {
    let mut solv = CpcmModel::new(Solvent::water());
    solv.parameters.epsilon = feps;
    solv.parameters.grid_order = match nang {
        26 => 7,
        110 => 17,
        other => panic!("unsupported translated CPCM nang {other}"),
    };
    solv
}

fn test_e(mol: &Structure, qat: &[Real], r#ref: Real) {
    let feps = 80.0;
    let rscale = 1.0;
    let nang = 110;
    let thr = Real::EPSILON.sqrt();
    let solv = cpcm_solvation(mol, feps, nang, rscale);
    let state = solv
        .calculate(mol, &Array1::from_vec(qat.to_vec()))
        .unwrap();

    let diff = (state.energy - r#ref).abs();
    assert!(
        diff <= thr,
        "Energy does not match reference: got {:.16e}, reference {:.16e}, diff {:.3e}",
        state.energy,
        r#ref,
        diff
    );
}

fn test_g(mol: &mut Structure, qat: &[Real]) {
    let feps = 80.0;
    let rscale = 1.0;
    let nang = 26;
    let step = 1.0e-4;
    let thr = Real::EPSILON.sqrt();
    let solv = cpcm_solvation(mol, feps, nang, rscale);
    let charges = Array1::from_vec(qat.to_vec());

    let mut numg = Array2::zeros((mol.natoms, 3));
    for ii in 0..mol.natoms {
        for ic in 0..3 {
            mol.positions[ii][ic] += step;
            let er = solv.calculate(mol, &charges).unwrap().energy;

            mol.positions[ii][ic] -= 2.0 * step;
            let el = solv.calculate(mol, &charges).unwrap().energy;

            mol.positions[ii][ic] += step;
            numg[[ii, ic]] = 0.5 * (er - el) / step;
        }
    }

    let gradient = solv.gradient(mol, &charges, None).unwrap();
    for ii in 0..mol.natoms {
        for ic in 0..3 {
            let diff = (gradient[[ii, ic]] - numg[[ii, ic]]).abs();
            assert!(
                diff <= thr,
                "Gradient does not match at atom {ii} axis {ic}: got {:.16e}, finite-diff {:.16e}, diff {:.3e}",
                gradient[[ii, ic]],
                numg[[ii, ic]],
                diff
            );
        }
    }
}

fn test_p(mol: &Structure, qat: &[Real]) {
    let feps = 80.0;
    let rscale = 1.0;
    let nang = 26;
    let step = 1.0e-4;
    let thr = 1.0e3 * Real::EPSILON.sqrt();
    let solv = cpcm_solvation(mol, feps, nang, rscale);
    let mut charges = Array1::from_vec(qat.to_vec());

    let mut vat = Array1::zeros(mol.natoms);
    for ii in 0..mol.natoms {
        charges[ii] += step;
        let er = solv.calculate(mol, &charges).unwrap().energy;

        charges[ii] -= 2.0 * step;
        let el = solv.calculate(mol, &charges).unwrap().energy;

        charges[ii] += step;
        vat[ii] = 0.5 * (er - el) / step;
    }

    let state = solv.calculate(mol, &charges).unwrap();
    let pot = solv
        .atom_potential(mol, &charges, Some(&state))
        .unwrap()
        .unwrap();
    for ii in 0..mol.natoms {
        let diff = (pot[ii] - vat[ii]).abs();
        assert!(
            diff <= thr,
            "Potential does not match at atom {ii}: got {:.16e}, finite-diff {:.16e}, diff {:.3e}",
            pot[ii],
            vat[ii],
            diff
        );
    }
}

fn cpcm_dd_two_sphere(lmax: usize) -> DomainDecomposition {
    let mut dd = DomainDecomposition::from_lebedev(
        DomainDecompositionInput {
            lmax,
            conv: 1.0e-10,
            eta: 0.1,
        },
        Array1::from_vec(vec![1.0, 1.1]),
        LebedevOrder::Order17,
    )
    .unwrap();
    let xyz = Array2::from_shape_vec((3, 2), vec![0.0, 1.55, 0.0, 0.15, 0.0, -0.05]).unwrap();
    dd.ddupdate(&xyz).unwrap();
    dd
}

#[test]
fn test_cpcm_dd_derivative_helpers_are_public() {
    let dd = cpcm_dd_two_sphere(1);
    let phi = Array1::from_iter((0..dd.ncav).map(|idx| 0.1 + 0.02 * idx as Real));
    let glm = Array2::zeros((dd.nylm, dd.nat));
    let mut sigma = Array2::zeros((dd.nylm, dd.nat));
    dd.solve_cosmo_direct(true, &phi, &glm, &mut sigma, false)
        .unwrap();

    let s = Array2::from_shape_fn((dd.nylm, dd.nat), |(ilm, iat)| {
        let atom_scale = if iat == 0 { 0.3 } else { -0.2 };
        atom_scale * (ilm as Real + 1.0)
    });
    let xi = Array2::from_shape_fn((dd.ngrid, dd.nat), |(ig, iat)| {
        dd.basis.column(ig).dot(&s.column(iat))
    });
    let mut phiexp = Array2::zeros((dd.ngrid, dd.nat));
    let mut icav = 0usize;
    for iat in 0..dd.nat {
        for ig in 0..dd.ngrid {
            if dd.ui[[ig, iat]] > 0.0 {
                phiexp[[ig, iat]] = phi[icav];
                icav += 1;
            }
        }
    }
    assert_eq!(icav, dd.ncav);

    let adj = dd.adjrhs(0, &xi).unwrap();
    let fxa = dd.fdoka(0, &sigma, &xi.column(0).to_owned()).unwrap();
    let fxb = dd.fdokb(0, &sigma, &xi).unwrap();
    let fxg = dd.fdoga(0, &xi, &phiexp).unwrap();

    assert_eq!(adj.len(), dd.nylm);
    assert!(adj.iter().all(|value| value.is_finite()));
    assert!(fxa
        .iter()
        .chain(fxb.iter())
        .chain(fxg.iter())
        .all(|value| value.is_finite()));
}

#[test]
fn test_cpcm_dd_jacobi_diis_is_public() {
    let dd = cpcm_dd_two_sphere(1);
    let phi = Array1::from_iter((0..dd.ncav).map(|idx| -0.2 + 0.02 * idx as Real));
    let state = dd.direct_state_from_phi(&phi).unwrap();
    let mut sigma = state.sigma_guess.clone();

    let solved = dd
        .jacobi_diis(
            &state.rhs,
            &mut sigma,
            80,
            1.0e-10,
            6,
            DomainDecomposition::lx,
            DomainDecomposition::ldm1x,
            DomainDecomposition::hnorm,
        )
        .unwrap();

    assert!(solved.converged);
    assert_eq!(sigma, solved.x);
}

#[test]
fn test_cpcm_dd_prtsph_is_public() {
    let dd = cpcm_dd_two_sphere(1);
    let values = Array2::from_shape_vec((dd.nylm, 1), vec![1.0, -2.0, 3.5, 4.25]).unwrap();

    let dumped = dd.prtsph("vlm", 1, 2, &values).unwrap();

    assert!(dumped.starts_with("   vlm (column    2)\n"));
    assert!(dumped.contains("   0   0    1.00000000\n"));
    assert!(dumped.contains("   1  -1   -2.00000000\n"));
    assert!(dumped.contains("   1   0    3.50000000\n"));
    assert!(dumped.contains("   1   1    4.25000000\n"));
}

#[test]
fn test_e_m01() {
    #[rustfmt::skip]
    let qat = [
         7.73347900345264E-1, 1.07626888948184E-1,-3.66999593831010E-1,
         4.92833325937897E-2,-1.83332156197733E-1, 2.33302086605469E-1,
         6.61837152062315E-2,-5.43944165050002E-1,-2.70264356583716E-1,
         2.66618968841682E-1, 2.62725033202480E-1,-7.15315510172571E-2,
        -3.73300777019193E-1, 3.84585237785621E-2,-5.05851088366940E-1,
         5.17677238544189E-1,
    ];

    let mol = get_structure("MB16-43", "01");
    test_e(&mol, &qat, -2.1546508620217987E-3);
}

#[test]
fn test_g_m02() {
    #[rustfmt::skip]
    let qat = [
         7.38394711236234E-2,-1.68354976558608E-1,-3.47642833746823E-1,
        -7.05489267186003E-1, 7.73548301641266E-1, 2.30207581365386E-1,
         1.02748501676354E-1, 9.47818107467040E-2, 2.44260351729187E-2,
         2.34984927037408E-1,-3.17839896393030E-1, 6.67112994818879E-1,
        -4.78119977010488E-1, 6.57536027459275E-2, 1.08259054549882E-1,
        -3.58215329983396E-1,
    ];

    let mut mol = get_structure("MB16-43", "02");
    test_g(&mut mol, &qat);
}

#[test]
fn test_p_m03() {
    #[rustfmt::skip]
    let qat = [
        -1.77788256288236E-1,-8.22943267808161E-1, 4.04578389873281E-2,
         5.79710531992282E-1, 6.99601887637659E-1, 6.84309612639107E-2,
        -3.42971414989811E-1, 4.64954031865410E-2, 6.77012204116428E-2,
         8.49931225363225E-2,-5.22285304699699E-1,-2.92515001764712E-1,
        -3.98375452377043E-1, 2.09769668297792E-1, 7.23140464830357E-1,
         3.65775987838250E-2,
    ];

    let mol = get_structure("MB16-43", "03");
    test_p(&mol, &qat);
}
