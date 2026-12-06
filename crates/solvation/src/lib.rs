//! Continuum-solvation numerical cores in atomic units.
//!
//! Geometry uses bohr; energies use hartree; charges use the proton charge;
//! surface tensions use hartree/bohr². This crate owns no XC functional,
//! Gaussian basis integrals, SCF driver, or GPU runtime.

pub mod alpb;
pub mod born;
pub mod cavity;
pub mod cds;
pub mod condensed;
pub mod ddcosmo;
mod dual;
pub mod electrostatics;
mod factor;
pub mod lebedev;
pub mod parameters;
pub mod pcm;
mod pcm_blocks;
pub mod radii;
pub mod sasa;
pub mod settings;
pub mod shift;
pub mod solvent;
pub mod source;
pub mod surface_energy;

pub use alpb::{AlpbSettings, BornKernel, PreparedAlpb};
pub use born::{BornParameters, BornRadii};
pub use cavity::{CavitySettings, SmoothCavity, Sphere, SurfaceGrid, SurfacePoint};
pub use cds::{CdsCoefficientTable, CdsSettings, PreparedCds};
pub use condensed::CondensedPcm;
pub use ddcosmo::{
    dfsw, dfsw_shifted, fsw, fsw_shifted, DdCosmoDielectric, DdCosmoSettings, DdPointSolution,
    DdSolveInfo, DdWorkspace, PreparedDdCosmo, DDCOSMO_TBLITE_ALPHA, DEFAULT_DDCOSMO_DIIS,
    DEFAULT_DDCOSMO_MAX_ITER,
};
pub use lebedev::{
    swig_lebedev_switch_width, swig_lebedev_zeta, LebedevGrid, LebedevOrder, GRID_SIZE,
};
pub use parameters::{
    canonical_parameter_solvent, lookup_alpb_parameters, lookup_cds_parameters,
    lookup_shift_parameters, parameterized_solvents, AlpbParameterRecord, CdsParameterRecord,
    ParameterFlavor, ParameterSet, ShiftParameterRecord,
};
pub use pcm::{PcmModel, PcmSolution, PreparedPcm};
pub use radii::{
    bondi_radius_bohr, cosmo_radius_bohr, d3_radius_bohr, modified_bondi_radius_bohr,
    MODIFIED_BONDI_BOHR, TBLITE_ANGSTROM_TO_BOHR, VDW_RADII_BONDI_ANGSTROM,
    VDW_RADII_COSMO_ANGSTROM, VDW_RADII_D3_ANGSTROM,
};
pub use sasa::{PreparedSasa, SasaSettings, SasaSwitch};
pub use settings::{CavityRadii, PcmSettings, SolvationSummary};
pub use shift::{ShiftSettings, SolutionState, AMBIENT_TEMPERATURE_K};
pub use solvent::{available_solvents, lookup_solvent, SolventData};
pub use source::{atomic_potential_map, FixedCharges, PotentialDerivatives, SurfaceSource};
pub use surface_energy::SurfaceEnergy;

use nalgebra::DMatrix;
use std::fmt;

/// Error type for continuum-solvation geometry, input, and linear-solver contracts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SolvationError {
    InvalidInput(String),
    ConvergenceFailed(String),
}

impl fmt::Display for SolvationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "{msg}"),
            Self::ConvergenceFailed(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for SolvationError {}

/// Result alias for continuum-solvation operations.
pub type SolvationResult<T> = std::result::Result<T, SolvationError>;

/// Amount of analytic Cartesian differentiation to perform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivativeOrder {
    Energy,
    Gradient,
    Hessian,
}

/// Geometry derivatives at the current immutable cavity geometry.
#[derive(Clone, Debug)]
pub struct SolvationEvaluation {
    pub energy: f64,
    /// `dE/dR`, in atom-major Cartesian order. Force is its negative.
    pub gradient: Option<Vec<[f64; 3]>>,
    /// `d²E/dR²`, with rows/columns ordered `x0, y0, z0, x1, y1, z1, ...`.
    pub hessian: Option<DMatrix<f64>>,
}

impl SolvationEvaluation {
    pub fn forces(&self) -> Option<Vec<[f64; 3]>> {
        self.gradient
            .as_ref()
            .map(|g| g.iter().map(|v| [-v[0], -v[1], -v[2]]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water_cavity() -> SmoothCavity {
        let spheres = vec![
            Sphere {
                center: [0.0, 0.0, 0.12],
                radius: 1.2 * MODIFIED_BONDI_BOHR[8],
            },
            Sphere {
                center: [0.0, 1.43, -0.96],
                radius: 1.2 * MODIFIED_BONDI_BOHR[1],
            },
            Sphere {
                center: [0.0, -1.43, -0.96],
                radius: 1.2 * MODIFIED_BONDI_BOHR[1],
            },
        ];
        SmoothCavity::new(
            spheres,
            CavitySettings {
                polar_points: 6,
                azimuthal_points: 12,
                ..CavitySettings::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn symmetric_response_models() {
        let cavity = water_cavity();
        let charges = FixedCharges::new(vec![-0.82, 0.41, 0.41]).unwrap();
        let pot_full = charges.potential(&cavity).unwrap();
        let active: Vec<usize> = cavity
            .points()
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.exposure > 0.0).then_some(i))
            .collect();
        let pot_act =
            nalgebra::DVector::from_iterator(active.len(), active.iter().map(|&i| pot_full[i]));

        for model in [
            PcmModel::Cpcm,
            PcmModel::Cosmo,
            PcmModel::IefPcm,
            PcmModel::SsVpe,
        ] {
            for eps in [4.81, 78.3553, f64::INFINITY] {
                let pcm = PreparedPcm::new(cavity.clone(), model, eps).unwrap();
                let q_mat = pcm.symmetric_active_response().unwrap();
                assert_eq!(q_mat.nrows(), active.len());
                assert_eq!(q_mat.ncols(), active.len());
                for r in 0..q_mat.nrows() {
                    for c in 0..r {
                        assert!((q_mat[(r, c)] - q_mat[(c, r)]).abs() < 1e-15);
                    }
                }
                let sol = pcm.solve(&pot_full).unwrap();
                let q_rxn = &q_mat * &pot_act;
                for (k, &idx) in active.iter().enumerate() {
                    assert!(
                        (q_rxn[k] - sol.reaction_charges[idx]).abs() < 1e-13,
                        "{model:?} eps={eps} idx={idx}"
                    );
                }
                let e_quad = 0.5 * pot_act.dot(&q_rxn);
                assert!((e_quad - sol.energy).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn charge_directional_response() {
        let cavity = water_cavity();
        let charges = [-0.76, 0.38, 0.38];
        let src = FixedCharges::new(charges.to_vec()).unwrap();
        let v0 = src.potential(&cavity).unwrap();
        let dir = [[0.2, -0.3, 0.1], [-0.4, 0.1, 0.2], [0.2, 0.2, -0.3]];
        let zero = [[0.0; 3]; 3];
        let dv = src.directional(&cavity, &dir, &zero).unwrap().a;

        for model in [
            PcmModel::Cpcm,
            PcmModel::Cosmo,
            PcmModel::IefPcm,
            PcmModel::SsVpe,
        ] {
            let pcm = PreparedPcm::new(cavity.clone(), model, 32.7).unwrap();
            let dq = pcm.reaction_charge_directional(&v0, &dv, &dir).unwrap();
            let h = 1e-6;
            let disp_cavity = |sgn: f64| {
                let spheres = cavity
                    .spheres()
                    .iter()
                    .enumerate()
                    .map(|(a, s)| Sphere {
                        center: std::array::from_fn(|k| s.center[k] + sgn * h * dir[a][k]),
                        radius: s.radius,
                    })
                    .collect();
                SmoothCavity::new(spheres, cavity.settings()).unwrap()
            };
            let cp = disp_cavity(1.0);
            let cm = disp_cavity(-1.0);
            let qp = PreparedPcm::new(cp.clone(), model, 32.7)
                .unwrap()
                .solve(&src.potential(&cp).unwrap())
                .unwrap()
                .reaction_charges;
            let qm = PreparedPcm::new(cm.clone(), model, 32.7)
                .unwrap()
                .solve(&src.potential(&cm).unwrap())
                .unwrap()
                .reaction_charges;
            for i in 0..dq.len() {
                let fd = (qp[i] - qm[i]) / (2.0 * h);
                assert!(
                    (dq[i] - fd).abs() < 1e-9,
                    "{model:?} point {i}: analytic={} fd={}",
                    dq[i],
                    fd
                );
            }
        }
    }

    #[test]
    fn operator_point_gradient() {
        let cavity = water_cavity();
        let charges = [-0.84, 0.42, 0.42];
        let src = FixedCharges::new(charges.to_vec()).unwrap();
        let v = src.potential(&cavity).unwrap();

        for model in [
            PcmModel::Cpcm,
            PcmModel::Cosmo,
            PcmModel::IefPcm,
            PcmModel::SsVpe,
        ] {
            let pcm = PreparedPcm::new(cavity.clone(), model, 78.3553).unwrap();
            let ref_eval = pcm
                .evaluate_fixed_charges(&charges, DerivativeOrder::Gradient)
                .unwrap();
            let ref_grad = ref_eval.gradient.unwrap();
            let (sol, mut grad) = pcm.surface_operator_gradient(&v).unwrap();
            pcm.add_point_gradient(&sol.reaction_charges, &charges, &mut grad)
                .unwrap();
            assert!((sol.energy - ref_eval.energy).abs() < 1e-15);
            for a in 0..3 {
                for k in 0..3 {
                    assert!(
                        (grad[a][k] - ref_grad[a][k]).abs() < 1e-14,
                        "{model:?} ({a},{k})"
                    );
                }
            }
        }
    }

    #[test]
    fn named_gxtb_pcm_uses_one_geometry_grid_for_all_properties() {
        let pcm = PcmSettings::gxtb_from_solvent(PcmModel::IefPcm, "water", true).unwrap();
        assert_eq!(pcm.cavity.grid, SurfaceGrid::Lebedev { points: 110 });
        assert_eq!(pcm.cds.unwrap().sasa.angular_points, 302);
        let pcm = PcmSettings::gxtb_from_solvent(PcmModel::Cpcm, "water", false).unwrap();
        assert!(pcm.cds.is_none());
        for flavor in [ParameterFlavor::Alpb, ParameterFlavor::Gbsa] {
            let born = AlpbSettings::from_solvent_full("water", flavor, ParameterSet::Standard)
                .unwrap();
            assert_eq!(born.cds.unwrap().sasa.angular_points, 302);
            assert!(AlpbSettings::from_solvent("water", flavor, ParameterSet::Standard)
                .unwrap().cds.is_none());
        }
        let dft = CdsSettings::from_solvent_cavitation_only(
            "water", ParameterFlavor::Alpb, ParameterSet::Standard,
        ).unwrap();
        assert_eq!(dft.sasa.angular_points, 230);
    }

    #[test]
    fn dielectric_limits_keep_the_adjoint_and_charge_response() {
        let cavity = water_cavity();
        let map = atomic_potential_map(&cavity);
        let column = map.column(0);
        let v = column.as_slice();
        for model in [
            PcmModel::Cpcm,
            PcmModel::Cosmo,
            PcmModel::IefPcm,
            PcmModel::SsVpe,
        ] {
            let vacuum = PreparedPcm::new(cavity.clone(), model, 1.).unwrap();
            let (sol, lambda) = vacuum.state_with_adjoint(v).unwrap();
            assert_eq!(sol.energy, 0.);
            assert!(lambda.iter().any(|x| x.abs() > 1e-4));
            let pcm = PreparedPcm::new(cavity.clone(), model, 1. + f64::EPSILON).unwrap();
            let reaction = pcm.solve(v).unwrap();
            let raw: f64 = v.iter().zip(reaction.charges).map(|(a, b)| a * b).sum();
            let projected = pcm.source_response(&map).unwrap()[(0, 0)];
            assert!(
                (projected / raw - 1.).abs() < 1e-12,
                "{model:?}: {projected:e} {raw:e}"
            );
        }
    }

    #[test]
    fn scaled_sources_preserve_finite_projections_and_diagnostics() {
        let cavity = water_cavity();
        let map = nalgebra::DMatrix::from_element(cavity.points().len(), 1, 1.);
        for model in [PcmModel::Cpcm, PcmModel::IefPcm, PcmModel::SsVpe] {
            let pcm = PreparedPcm::new(cavity.clone(), model, 78.).unwrap();
            let projection = pcm.source_response(&map).unwrap()[(0, 0)];
            let scale = (1.15e308_f64 / projection.abs()).sqrt();
            let big = pcm.source_response(&(&map * scale)).unwrap()[(0, 0)];
            assert!(big.is_finite());
            assert!((big / scale / scale / projection - 1.).abs() < 1e-12);
            let small = pcm.solve(&vec![1e-200; map.nrows()]).unwrap();
            assert!(small.reaction_charges.iter().any(|&x| x != 0.));
            assert!(pcm.solve_accuracy().relative_residual.unwrap().is_finite());
        }
    }

    #[test]
    fn double_layer_mixed_curvature_matches_directional_charge_response() {
        let cavity = water_cavity();
        let charges = [-0.84, 0.42, 0.42];
        let source = FixedCharges::new(charges.to_vec()).unwrap();
        let direction = [[0.2, -0.3, 0.1], [-0.1, 0.4, 0.2], [0.1, 0.2, -0.3]];
        let zero = [[0.; 3]; 3];
        let v = source.potential(&cavity).unwrap();
        let dv = source.directional(&cavity, &direction, &zero).unwrap();
        for model in [PcmModel::IefPcm, PcmModel::SsVpe] {
            let pcm = PreparedPcm::new(cavity.clone(), model, 78.3553).unwrap();
            let reaction = pcm.solve(&v).unwrap().reaction_charges;
            let tangent = pcm.reaction_charge_directional(&v, &dv.a, &direction).unwrap();
            let (_, mixed) = pcm.fixed_charge_curvature(&charges).unwrap();
            for j in 0..3 {
                let mut unit = vec![0.; 3];
                unit[j] = 1.;
                let basis = FixedCharges::new(unit).unwrap();
                let map = basis.directional(&cavity, &direction, &zero).unwrap();
                let reference: f64 = basis.potential(&cavity).unwrap().iter().zip(&tangent).map(|(v,t)| v*t).sum::<f64>()
                    + map.a.iter().zip(&reaction).map(|(v,q)| v*q).sum::<f64>();
                let actual: f64 = mixed.column(j).iter().zip(direction.iter().flatten()).map(|(m,x)| m*x).sum();
                assert!((actual - reference).abs() < 2e-13, "{model:?}: {actual} vs {reference}");
            }
        }
    }

    #[test]
    fn pcm_hessian_matches_discrete_directional_energy() {
        let cavity = water_cavity();
        let charges = [-0.84, 0.42, 0.42];
        let source = FixedCharges::new(charges.to_vec()).unwrap();
        let a = [[0.2, -0.3, 0.1], [-0.1, 0.4, 0.2], [0.1, 0.2, -0.3]];
        let b = [[0.5, 0.1, -0.3], [-0.2, 0.1, 0.4], [-0.2, 0.5, 0.1]];
        for model in [
            PcmModel::Cpcm,
            PcmModel::Cosmo,
            PcmModel::IefPcm,
            PcmModel::SsVpe,
        ] {
            let pcm = PreparedPcm::new(cavity.clone(), model, 78.3553).unwrap();
            let reference = pcm.directional(&source, &a, &b).unwrap().3;
            let h = pcm
                .evaluate_fixed_charges(&charges, DerivativeOrder::Hessian)
                .unwrap()
                .hessian
                .unwrap();
            let mut contraction = 0.;
            for x in 0..9 {
                for y in 0..9 {
                    contraction += a[x / 3][x % 3] * h[(x, y)] * b[y / 3][y % 3];
                }
            }
            assert!(reference.abs() > 1e-6);
            assert!(
                (contraction - reference).abs() < 2e-13,
                "{model:?}: {contraction} vs {reference}"
            );
        }
    }

    #[test]
    fn settings_radii_serde() {
        let s = PcmSettings::conductor(PcmModel::IefPcm, CavityRadii::default())
            .unwrap()
            .with_optical_dielectric(1.778)
            .unwrap();
        let json = serde_json::to_string(&s).unwrap();
        assert!(json.contains("\"conductor\""));
        let back: PcmSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
        assert!(back.dielectric.is_infinite());
        assert!(modified_bondi_radius_bohr(0).is_err());
        assert!(modified_bondi_radius_bohr(104).is_err());
        assert!((modified_bondi_radius_bohr(1).unwrap() * 0.52917721092 - 1.10).abs() < 1e-12);
        assert!((modified_bondi_radius_bohr(8).unwrap() * 0.52917721092 - 1.52).abs() < 1e-12);
        let resolved = CavityRadii::pyscf_default().resolve(&[8, 1, 1]).unwrap();
        assert_eq!(resolved.len(), 3);
        assert!(resolved[0] > resolved[1]);
    }

    #[test]
    fn directional_and_mixed() {
        let cavity = water_cavity();
        let src_a = FixedCharges::new(vec![-0.84, 0.42, 0.42]).unwrap();
        let src_b = FixedCharges::new(vec![0.35, -0.55, 0.20]).unwrap();
        let va = src_a.potential(&cavity).unwrap();
        let vb = src_b.potential(&cavity).unwrap();
        let dir = [[0.2, -0.3, 0.1], [-0.4, 0.1, 0.2], [0.2, 0.2, -0.3]];

        for model in [
            PcmModel::Cpcm,
            PcmModel::Cosmo,
            PcmModel::IefPcm,
            PcmModel::SsVpe,
        ] {
            let pcm = PreparedPcm::new(cavity.clone(), model, 78.3553).unwrap();
            let act = pcm.directional_action(&src_a, &dir).unwrap();
            let mut unit = [[0.0; 3]; 3];
            for x in 0..9 {
                unit[x / 3][x % 3] = 1.0;
                let (_, _, _, eab) = pcm.directional(&src_a, &dir, &unit).unwrap();
                assert!(
                    (act[x / 3][x % 3] - eab).abs() < 1e-14,
                    "{model:?} coord {x}: act={} ref={eab}",
                    act[x / 3][x % 3]
                );
                unit[x / 3][x % 3] = 0.0;
            }

            let (_, ga) = pcm.surface_operator_gradient(&va).unwrap();
            let (_, _, gaa) = pcm.mixed_surface_operator_gradient(&va, &va).unwrap();
            for a in 0..3 {
                for k in 0..3 {
                    assert!((gaa[a][k] - 2.0 * ga[a][k]).abs() < 1e-14);
                }
            }
            let (_, _, gab) = pcm.mixed_surface_operator_gradient(&va, &vb).unwrap();
            let (_, _, gba) = pcm.mixed_surface_operator_gradient(&vb, &va).unwrap();
            for a in 0..3 {
                for k in 0..3 {
                    assert!((gab[a][k] - gba[a][k]).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn lebedev_born_and_rotation() {
        let eps = 78.3553;
        let r = 3.0;
        let q = -1.0;
        let exact_born = -0.5 * (1.0 - 1.0 / eps) * q * q / r;
        let cav = SmoothCavity::new(
            vec![Sphere {
                center: [0.0; 3],
                radius: r,
            }],
            CavitySettings::lebedev(110).unwrap(),
        )
        .unwrap();
        let src = FixedCharges::new(vec![q]).unwrap();
        let e_cpcm = PreparedPcm::new(cav.clone(), PcmModel::Cpcm, eps)
            .unwrap()
            .evaluate(&src, DerivativeOrder::Energy)
            .unwrap()
            .energy;
        let e_ief = PreparedPcm::new(cav, PcmModel::IefPcm, eps)
            .unwrap()
            .evaluate(&src, DerivativeOrder::Energy)
            .unwrap()
            .energy;
        assert!(
            (e_cpcm - exact_born).abs() < 5e-5,
            "Lebedev(110) C-PCM Born: {e_cpcm} vs {exact_born}"
        );
        assert!(
            (e_ief - exact_born).abs() < 5e-5,
            "Lebedev(110) IEF-PCM Born: {e_ief} vs {exact_born}"
        );

        // Rotational stability on water: Lebedev(110) must be far tighter than coarse Product.
        let water_spheres = vec![
            Sphere {
                center: [0.0, 0.0, 0.12],
                radius: 1.2 * MODIFIED_BONDI_BOHR[8],
            },
            Sphere {
                center: [0.0, 1.43, -0.96],
                radius: 1.2 * MODIFIED_BONDI_BOHR[1],
            },
            Sphere {
                center: [0.0, -1.43, -0.96],
                radius: 1.2 * MODIFIED_BONDI_BOHR[1],
            },
        ];
        // Arbitrary 3D rotation matrix.
        let (sa, ca) = (0.71_f64).sin_cos();
        let (sb, cb) = (1.13_f64).sin_cos();
        let rot = |p: [f64; 3]| -> [f64; 3] {
            let x1 = ca * p[0] - sa * p[1];
            let y1 = sa * p[0] + ca * p[1];
            let z1 = p[2];
            [cb * x1 + sb * z1, y1, -sb * x1 + cb * z1]
        };
        let rot_spheres: Vec<Sphere> = water_spheres
            .iter()
            .map(|s| Sphere {
                center: rot(s.center),
                radius: s.radius,
            })
            .collect();
        let qs = FixedCharges::new(vec![-0.84, 0.42, 0.42]).unwrap();
        let leb = CavitySettings::lebedev(110).unwrap();
        let e1 = PreparedPcm::new(
            SmoothCavity::new(water_spheres, leb).unwrap(),
            PcmModel::IefPcm,
            eps,
        )
        .unwrap()
        .evaluate(&qs, DerivativeOrder::Energy)
        .unwrap()
        .energy;
        let e2 = PreparedPcm::new(
            SmoothCavity::new(rot_spheres, leb).unwrap(),
            PcmModel::IefPcm,
            eps,
        )
        .unwrap()
        .evaluate(&qs, DerivativeOrder::Energy)
        .unwrap()
        .energy;
        assert!(
            (e1 - e2).abs() < 2e-5,
            "Lebedev(110) rotational drift too large: {e1} vs {e2}"
        );
    }

    #[test]
    fn surface_energy_fast_derivatives() {
        let surf = SurfaceEnergy::new(vec![1.5e-4, 0.9e-4, 0.9e-4], -2.0e-5).unwrap();
        let dir = [[0.2, -0.3, 0.1], [-0.4, 0.1, 0.2], [0.2, 0.2, -0.3]];
        for settings in [
            CavitySettings {
                polar_points: 6,
                azimuthal_points: 12,
                ..CavitySettings::default()
            },
            CavitySettings::lebedev(50).unwrap(),
        ] {
            let cavity = SmoothCavity::new(
                vec![
                    Sphere {
                        center: [0.0, 0.0, 0.12],
                        radius: 1.2 * MODIFIED_BONDI_BOHR[8],
                    },
                    Sphere {
                        center: [0.0, 1.43, -0.96],
                        radius: 1.2 * MODIFIED_BONDI_BOHR[1],
                    },
                    Sphere {
                        center: [0.0, -1.43, -0.96],
                        radius: 1.2 * MODIFIED_BONDI_BOHR[1],
                    },
                ],
                settings,
            )
            .unwrap();
            let eval = surf.evaluate(&cavity, DerivativeOrder::Hessian).unwrap();
            let grad = eval.gradient.unwrap();
            let hess = eval.hessian.unwrap();
            let act = surf.directional_action(&cavity, &dir).unwrap();
            let zero = [[0.0; 3]; 3];
            let mut unit = [[0.0; 3]; 3];
            for x in 0..9 {
                unit[x / 3][x % 3] = 1.0;
                let (e0, ga, _, sab) = surf.directional_ab(&cavity, &unit, &dir).unwrap();
                assert!((eval.energy - e0).abs() < 1e-15);
                assert!(
                    (grad[x / 3][x % 3] - ga).abs() < 1e-14,
                    "grad({x}): {} vs {ga}",
                    grad[x / 3][x % 3]
                );
                assert!(
                    (act[x / 3][x % 3] - sab).abs() < 1e-14,
                    "hvp({x}): {} vs {sab}",
                    act[x / 3][x % 3]
                );
                let mut h_dot_d = 0.0;
                for y in 0..9 {
                    h_dot_d += hess[(x, y)] * dir[y / 3][y % 3];
                }
                assert!(
                    (h_dot_d - sab).abs() < 1e-14,
                    "hess({x}): {h_dot_d} vs {sab}"
                );
                let _ = zero;
                unit[x / 3][x % 3] = 0.0;
            }
        }
    }

    #[test]
    fn lebedev_serde_compat() {
        let legacy =
            r#"{"polar_points":8,"azimuthal_points":16,"switch_width":0.3,"gaussian_scale":4.9}"#;
        let parsed: CavitySettings = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed, CavitySettings::default());
        let dumped = serde_json::to_string(&parsed).unwrap();
        assert!(!dumped.contains("grid"));

        let leb = CavitySettings::lebedev(110).unwrap();
        let json = serde_json::to_string(&leb).unwrap();
        assert!(json.contains("Lebedev"));
        let back: CavitySettings = serde_json::from_str(&json).unwrap();
        assert_eq!(back, leb);
    }

    #[test]
    fn cds_and_shift_derivatives() {
        assert_eq!(
            parameterized_solvents(ParameterFlavor::Alpb, ParameterSet::Standard).len(),
            25
        );
        assert_eq!(
            parameterized_solvents(ParameterFlavor::Gbsa, ParameterSet::Standard).len(),
            14
        );

        let positions = [[0.0, 0.0, 0.12], [0.0, 1.43, -0.96], [0.0, -1.43, -0.96]];
        let numbers = [8u8, 1, 1];
        let charges = [-0.72, 0.36, 0.36];
        let dir = [[0.2, -0.3, 0.1], [-0.4, 0.1, 0.2], [0.2, 0.2, -0.3]];

        for switch in [SasaSwitch::Cubic, SasaSwitch::Quintic] {
            let cds_settings =
                CdsSettings::from_solvent("water", ParameterFlavor::Alpb, ParameterSet::Standard)
                    .unwrap()
                    .with_switch(switch);
            let cds = PreparedCds::new(&positions, &numbers, &cds_settings).unwrap();
            assert!(cds.has_hbond());

            // Verify H-bond diagonal kernel matches energy & potential.
            let g_diag = cds.hbond_kernel_diag();
            let e_hb = cds.hbond_energy(&charges).unwrap();
            let e_from_diag: f64 = 0.5
                * g_diag
                    .iter()
                    .zip(&charges)
                    .map(|(&g, &q)| g * q * q)
                    .sum::<f64>();
            assert!((e_hb - e_from_diag).abs() < 1e-15);

            // Finite-difference check on total (cavitation + H-bond) gradient.
            let eval = cds
                .evaluate_fixed_charges(Some(&charges), DerivativeOrder::Hessian)
                .unwrap();
            let grad = eval.gradient.unwrap();
            let hess = eval.hessian.unwrap();
            let h = 1e-6;
            for a in 0..3 {
                for k in 0..3 {
                    let mut pp = positions;
                    let mut pm = positions;
                    pp[a][k] += h;
                    pm[a][k] -= h;
                    let ep = PreparedCds::new(&pp, &numbers, &cds_settings)
                        .unwrap()
                        .evaluate_fixed_charges(Some(&charges), DerivativeOrder::Energy)
                        .unwrap()
                        .energy;
                    let em = PreparedCds::new(&pm, &numbers, &cds_settings)
                        .unwrap()
                        .evaluate_fixed_charges(Some(&charges), DerivativeOrder::Energy)
                        .unwrap()
                        .energy;
                    let fd = (ep - em) / (2.0 * h);
                    assert!(
                        (grad[a][k] - fd).abs() < 1e-8,
                        "{switch:?} grad({a},{k}): analytic={} fd={fd}",
                        grad[a][k]
                    );
                }
            }

            // Finite-difference check on cavitation directional Hessian action & Hessian.
            let cav_act = cds.cavitation_directional_action(&dir).unwrap();
            let cav_hess = cds.cavitation_hessian().unwrap();
            let mut pp = positions;
            let mut pm = positions;
            for a in 0..3 {
                for k in 0..3 {
                    pp[a][k] += h * dir[a][k];
                    pm[a][k] -= h * dir[a][k];
                }
            }
            let gp = PreparedCds::new(&pp, &numbers, &cds_settings)
                .unwrap()
                .cavitation_gradient()
                .unwrap();
            let gm = PreparedCds::new(&pm, &numbers, &cds_settings)
                .unwrap()
                .cavitation_gradient()
                .unwrap();
            for a in 0..3 {
                for k in 0..3 {
                    let fd = (gp[a][k] - gm[a][k]) / (2.0 * h);
                    assert!(
                        (cav_act[a][k] - fd).abs() < 1e-7,
                        "{switch:?} cav_hvp({a},{k}): analytic={} fd={fd}",
                        cav_act[a][k]
                    );
                    let mut h_dot = 0.0;
                    for b in 0..3 {
                        for l in 0..3 {
                            h_dot += cav_hess[(3 * a + k, 3 * b + l)] * dir[b][l];
                        }
                    }
                    assert!((h_dot - cav_act[a][k]).abs() < 1e-13);
                }
            }

            // Mixed H-bond geometry-charge response finite-difference check.
            let mixed = cds.hbond_mixed_geometry_charge_response(&charges).unwrap();
            for a in 0..3 {
                for k in 0..3 {
                    let mut pp = positions;
                    let mut pm = positions;
                    pp[a][k] += h;
                    pm[a][k] -= h;
                    let vp = PreparedCds::new(&pp, &numbers, &cds_settings)
                        .unwrap()
                        .hbond_potential(&charges)
                        .unwrap();
                    let vm = PreparedCds::new(&pm, &numbers, &cds_settings)
                        .unwrap()
                        .hbond_potential(&charges)
                        .unwrap();
                    for j in 0..3 {
                        let fd = (vp[j] - vm[j]) / (2.0 * h);
                        assert!(
                            (mixed[(3 * a + k, j)] - fd).abs() < 1e-8,
                            "{switch:?} mixed({a},{k},{j}): analytic={} fd={fd}",
                            mixed[(3 * a + k, j)]
                        );
                    }
                }
            }
            let _ = hess;
        }

        // Reference-state shift checks.
        let shift =
            ShiftSettings::from_solvent("water", ParameterFlavor::Alpb, ParameterSet::Standard)
                .unwrap();
        assert_eq!(shift.state_shift(), 0.0);
        assert!(shift.total_shift().is_finite() && shift.total_shift() != 0.0);
        let bar1mol = shift.with_state(SolutionState::Bar1Mol);
        assert!(bar1mol.state_shift() > 0.0);
        let ref_state = shift.with_state(SolutionState::Reference);
        assert!(ref_state.state_shift() > bar1mol.state_shift());
    }

    #[test]
    fn alpb_gbsa_gradients_mixed() {
        let positions = [[0.0, 0.0, 0.12], [0.0, 1.43, -0.96], [0.15, -1.41, -0.94]];
        let numbers = [8u8, 1, 1];
        // Test both neutral water and charged hydronium-like charges (activates A_det shape term).
        let charge_sets: [&[f64]; 2] = [&[-0.74, 0.37, 0.37], &[-0.30, 0.65, 0.65]];
        let h = 1e-6;

        for flavor in [ParameterFlavor::Alpb, ParameterFlavor::Gbsa] {
            let settings =
                AlpbSettings::from_solvent("water", flavor, ParameterSet::Standard).unwrap();
            let prep = PreparedAlpb::prepare(&positions, &numbers, &settings).unwrap();
            let gmat = prep.response_matrix();
            for i in 0..3 {
                for j in 0..i {
                    assert!((gmat[(i, j)] - gmat[(j, i)]).abs() < 1e-15);
                }
            }

            for charges in charge_sets {
                let eval = prep
                    .evaluate_fixed_charges(charges, DerivativeOrder::Gradient)
                    .unwrap();
                let grad = eval.gradient.unwrap();
                let mixed = prep.mixed_geometry_charge_response(charges).unwrap();

                // Reciprocity identity: 0.5 * sum_i q_i * (dV_i/dR) == dE/dR.
                for a in 0..3 {
                    for k in 0..3 {
                        let rec: f64 = (0..3)
                            .map(|i| 0.5 * charges[i] * mixed[(3 * a + k, i)])
                            .sum();
                        assert!(
                            (rec - grad[a][k]).abs() < 1e-13,
                            "{flavor:?} reciprocity ({a},{k}): {rec} vs {}",
                            grad[a][k]
                        );
                    }
                }

                // Finite differences for both gradient and mixed response.
                for a in 0..3 {
                    for k in 0..3 {
                        let mut pp = positions;
                        let mut pm = positions;
                        pp[a][k] += h;
                        pm[a][k] -= h;
                        let p_plus = PreparedAlpb::prepare(&pp, &numbers, &settings).unwrap();
                        let p_minus = PreparedAlpb::prepare(&pm, &numbers, &settings).unwrap();
                        let fd_e = (p_plus.energy(charges).unwrap()
                            - p_minus.energy(charges).unwrap())
                            / (2.0 * h);
                        assert!(
                            (grad[a][k] - fd_e).abs() < 1e-8,
                            "{flavor:?} grad({a},{k}): analytic={} fd={fd_e}",
                            grad[a][k]
                        );
                        let vp = p_plus.charge_potential(charges).unwrap();
                        let vm = p_minus.charge_potential(charges).unwrap();
                        for i in 0..3 {
                            let fd_v = (vp[i] - vm[i]) / (2.0 * h);
                            assert!(
                                (mixed[(3 * a + k, i)] - fd_v).abs() < 1e-8,
                                "{flavor:?} mixed({a},{k},{i}): analytic={} fd={fd_v}",
                                mixed[(3 * a + k, i)]
                            );
                        }
                    }
                }
            }
        }
    }
}
