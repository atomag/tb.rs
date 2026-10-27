//! Neutral mixed-spin LiC6 fixed-density regression for CPU-f64 Gamma exchange.
//!
//! The graphite center P=S^-1 has SP=PS=I. Here both spin densities contain
//! bounded, noncommuting metric-space perturbations. A twofold coherent lift
//! repeats every P block, doubles each nonzero metric occupation, and preserves
//! the same periodic density. Explicit occupations remain in [0,1]; electron
//! counts change (13,12)->(26,24), and spin excess changes 1->2.
//! This differs from independently optimized sampling roots, whose energies need
//! not agree. No SCF, relaxation, stability, or voltage assertion occurs here.
//!
//! The scalar/Fock owners match gxtb_graphite_gamma_density.rs at source SHA
//! f897802efefd01822abaf4afd4b74d0ef1bef9d4e7fb68b2032826d3bf7aa186.
//! KFOCK's public source boundary separates its dense cache from the shell
//! response; its physical scalar lowering is -S_mu,nu(v_mu+v_nu)/2.
//! See exchange/dense_fock.rs::source_generator_for_density_with_shell_charges
//! and Model::fixed_density_exchange_components_from_wavefunction_pre_scf_state.
//! Fourier normalization: https://pyscf.org/_modules/pyscf/pbc/tools/k2gamma.html
//! WS exchange has cell-dependent support. Its representation change is checked
//! against an independent SI153 prediction; all other covariance and all
//! fixed-cell derivatives retain their tolerances. Bulk accuracy is separate.
#![cfg(feature = "gxtb-audit")]

use mctc::io::{read_poscar, CoordinateUnit, Element, Structure};
use ndarray::{Array1, Array2};
use serde_json::{json, Value};
use std::{fs::File, path::PathBuf};
use tb::container::ContainerCache;
use tb::disp::d4::{D4Dispersion, RealspaceCutoff};
use tb::xtb::gxtb::exchange::{Fock as ExchangeFock, SourceGeneratorOutput};
use tb::xtb::gxtb::{GxtbCalculation, GxtbPeriodicSampling, Model, PreparedSystem};
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};

#[path = "support/gxtb_ws_replication.rs"]
mod ws_replication;

const MATRIX_TOLERANCE: f64 = 1e-8;
const ENERGY_TOLERANCE: f64 = 1e-8;
const FD_TOLERANCE: f64 = 2e-6;
const STEPS: [f64; 2] = [1e-4, 5e-5];

fn cutoff() -> RealspaceCutoff {
    RealspaceCutoff {
        cn: 30.0,
        disp2: 50.0,
        disp3: 25.0,
    }
}

fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    }
}

fn absmax(a: &Array2<f64>) -> f64 {
    assert!(a.iter().all(|x| x.is_finite()));
    a.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

fn difference(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    absmax(&(a - b))
}

fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn checked_eigen(a: &Array2<f64>) -> (Array1<f64>, Array2<f64>) {
    assert!(a.nrows() > 0 && a.nrows() == a.ncols());
    let scale = absmax(a).max(1.0);
    assert!(difference(a, &a.t().to_owned()) / scale < 1e-12);
    let (values, vectors) = tb::lapack::eigenvalues_eigenvectors(a).unwrap();
    assert!(values.iter().chain(vectors.iter()).all(|x| x.is_finite()));
    let residual = a.dot(&vectors) - vectors.dot(&Array2::from_diag(&values));
    let orthogonality = vectors.t().dot(&vectors) - Array2::<f64>::eye(a.nrows());
    assert!(
        absmax(&residual) / scale < 1e-11,
        "metric eigensolver residual"
    );
    assert!(
        absmax(&orthogonality) < 1e-10,
        "metric eigenvector orthogonality"
    );
    (values, vectors)
}

struct Metric {
    square_root: Array2<f64>,
    inverse_square_root: Array2<f64>,
}

impl Metric {
    fn new(s: &Array2<f64>) -> Self {
        let (values, vectors) = checked_eigen(s);
        let floor = 64.0 * f64::EPSILON * s.nrows() as f64 * absmax(s).max(1.0);
        assert!(
            values.iter().all(|&value| value > floor),
            "unresolved overlap metric"
        );
        let power = |exponent: f64| {
            let mut scaled = vectors.clone();
            for col in 0..s.nrows() {
                scaled
                    .column_mut(col)
                    .mapv_inplace(|v| v * values[col].powf(exponent));
            }
            scaled.dot(&vectors.t())
        };
        let square_root = power(0.5);
        let inverse_square_root = power(-0.5);
        assert!(difference(&square_root.dot(&square_root), s) < 1e-10);
        assert!(
            difference(
                &inverse_square_root.dot(s).dot(&inverse_square_root),
                &Array2::<f64>::eye(s.nrows())
            ) < 1e-10
        );
        Self {
            square_root,
            inverse_square_root,
        }
    }

    fn to_ao(&self, d: &Array2<f64>) -> Array2<f64> {
        self.inverse_square_root
            .dot(d)
            .dot(&self.inverse_square_root)
    }

    fn certify(&self, density: &[Array2<f64>], s: &Array2<f64>, copies: usize) -> Value {
        assert_eq!(density.len(), 2);
        let expected = [13.0 * copies as f64, 12.0 * copies as f64];
        let mut rows = Vec::new();
        let mut counts = [0.0; 2];
        for spin in 0..2 {
            let d = self.square_root.dot(&density[spin]).dot(&self.square_root);
            let (values, _) = checked_eigen(&d);
            let min = values.iter().copied().fold(f64::INFINITY, f64::min);
            let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                min >= -1e-8 && max <= 1.0 + 1e-8,
                "spin {spin} Pauli bounds [{min:e},{max:e}]"
            );
            counts[spin] = dot(&density[spin], s);
            assert!((counts[spin] - expected[spin]).abs() < 1e-8);
            assert!((d.diag().sum() - counts[spin]).abs() < 1e-8);
            rows.push(json!({"spin":spin,"minimum":min,"maximum":max,"electrons":counts[spin]}));
        }
        assert!((counts[0] + counts[1] - 25.0 * copies as f64).abs() < 1e-8);
        assert!((counts[0] - counts[1] - copies as f64).abs() < 1e-8);
        json!({"channels":rows,"electrons":counts[0]+counts[1],"spin_excess":counts[0]-counts[1]})
    }
}

struct Term {
    label: &'static str,
    energy: f64,
    fock: Vec<Array2<f64>>,
}

struct Snapshot {
    terms: Vec<Term>,
    atom_charges: Vec<Array1<f64>>,
    shell_charges: Vec<Array1<f64>>,
    source: Option<SourceGeneratorOutput>,
    runtime_fock_error: Option<f64>,
}

impl Snapshot {
    fn term(&self, label: &str) -> &Term {
        self.terms.iter().find(|term| term.label == label).unwrap()
    }
}

struct Context {
    structure: Structure,
    model: Model,
    prepared: PreparedSystem,
    calculation: GxtbCalculation,
    dispersion: D4Dispersion,
    dispersion_cache: ContainerCache,
    exchange: ExchangeFock,
    metric: Metric,
}

impl Context {
    fn new(structure: Structure) -> Self {
        let model = Model::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .unwrap();
        let calculation = Gxtb::default()
            .with_dispersion_cutoff(cutoff(), [5.0, 5.0])
            .unwrap()
            .prepare(structure.clone())
            .unwrap();
        let dispersion = D4Dispersion::from_gxtb(&structure)
            .with_cutoff(cutoff())
            .unwrap()
            .with_cutoff_widths([5.0, 5.0])
            .unwrap();
        let exchange = model
            .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
                &structure,
                &prepared.acp_basis,
                &prepared.state,
            )
            .unwrap();
        let metric = Metric::new(&prepared.scf_integrals.overlap);
        Self {
            structure,
            model,
            prepared,
            calculation,
            dispersion,
            dispersion_cache: ContainerCache::new(),
            exchange,
            metric,
        }
    }

    fn frozen_shell_exchange_energy(&mut self, density: &[Array2<f64>], q: &Array1<f64>) -> f64 {
        self.exchange
            .component_energy_for_density_with_shell_charges(
                &self.structure,
                &self.prepared.acp_basis,
                &self.prepared.scf_integrals.overlap,
                density,
                2,
                Some(q.view()),
            )
            .unwrap()
            .total
    }

    fn evaluate(&mut self, density: &[Array2<f64>], deep: bool) -> Snapshot {
        let p = &self.prepared;
        // Every evaluation regenerates scalar charge and magnetization sources.
        let state = self
            .model
            .fixed_density_wavefunction_from_density_channels(
                &self.structure,
                &p.acp_basis,
                &p.scf_integrals,
                density,
            )
            .unwrap();
        assert_eq!(state.nspin, 2);
        let electronic = self
            .model
            .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
                &self.structure,
                &p.acp_basis,
                &p.scf_integrals,
                &p.state,
                &p.one_electron,
                &state,
            )
            .unwrap();
        let q = state.qat[0].as_slice().unwrap();
        let repulsion = self
            .model
            .repulsion_energy_from_pre_scf_state_with_charges(
                &p.state,
                q,
                &mut self.model.new_cache(),
            )
            .unwrap();
        let mut repulsion_potential = vec![0.0; self.structure.natoms];
        self.model
            .repulsion_charge_potential_from_pre_scf_state_with_charges(
                &p.state,
                q,
                &mut self.model.new_cache(),
                &mut repulsion_potential,
            )
            .unwrap();
        let d4 = self
            .dispersion
            .d4srev_source_state_from_charge(
                &self.structure,
                &mut self.dispersion_cache,
                &state.qat[0],
            )
            .unwrap();
        let atom_fock = |potential: &[f64]| {
            Array2::from_shape_fn(density[0].dim(), |(i, j)| {
                -0.5 * p.scf_integrals.overlap[[i, j]]
                    * (potential[p.acp_basis.ao2at[i]] + potential[p.acp_basis.ao2at[j]])
            })
        };
        let repulsion_fock = atom_fock(&repulsion_potential);
        let d4_fock = atom_fock(d4.atom_potential.as_slice().unwrap());
        let full_fock = electronic
            .total_fock
            .iter()
            .map(|fock| fock + &repulsion_fock + &d4_fock)
            .collect::<Vec<_>>();
        let full_energy = electronic.total_energy
            + repulsion
            + d4.two_body_energy
            + d4.atm_energy
            + p.atomic_increment_energy;
        let runtime_fock_error = deep.then(|| {
            let ledger = self
                .calculation
                .fixed_density_full_ledger(&state, &options())
                .unwrap();
            let runtime = ledger.matrices.hamiltonian.as_ref().unwrap();
            assert_eq!(runtime.len(), 2);
            runtime
                .iter()
                .zip(&full_fock)
                .map(|(a, b)| difference(a, b))
                .fold(0.0, f64::max)
        });
        let source = deep.then(|| {
            self.exchange
                .source_generator_for_density_with_shell_charges(
                    &self.structure,
                    &p.acp_basis,
                    &p.scf_integrals.overlap,
                    density,
                    2,
                    Some(state.qsh[0].view()),
                )
                .unwrap()
        });
        let mut terms = [
            ("eht", electronic.eeht),
            ("h1_static", electronic.eh1_static),
            ("acp", electronic.eacp),
            ("tb1", electronic.e1),
            ("tb2", electronic.e2),
            ("tb3", electronic.e3),
            ("tb4", electronic.e4),
            ("aes", electronic.eaes),
            ("spin", electronic.espin),
            ("mfx_diagnostic_zero", electronic.emfx),
            ("ofx_diagnostic_zero", electronic.eofx),
            ("combined_exchange", electronic.ekfock),
        ]
        .into_iter()
        .map(|(label, component)| Term {
            label,
            energy: component.energy,
            fock: component.fock,
        })
        .collect::<Vec<_>>();
        terms.extend([
            Term {
                label: "current_charge_repulsion",
                energy: repulsion,
                fock: vec![repulsion_fock.clone(), repulsion_fock],
            },
            Term {
                label: "d4_pair",
                energy: d4.two_body_energy,
                fock: vec![d4_fock.clone(), d4_fock],
            },
            Term {
                label: "d4_atm",
                energy: d4.atm_energy,
                fock: vec![Array2::zeros(density[0].dim()); 2],
            },
            Term {
                label: "atomic_increment",
                energy: p.atomic_increment_energy,
                fock: vec![Array2::zeros(density[0].dim()); 2],
            },
            Term {
                label: "complete",
                energy: full_energy,
                fock: full_fock,
            },
        ]);
        assert!(terms.iter().all(|term| term.energy.is_finite()
            && term.fock.len() == 2
            && term.fock.iter().all(|f| f.iter().all(|v| v.is_finite()))));
        Snapshot {
            terms,
            atom_charges: state.qat,
            shell_charges: state.qsh,
            source,
            runtime_fock_error,
        }
    }
}

fn record(errors: &mut Vec<String>, label: impl Into<String>, error: f64, tolerance: f64) {
    if !error.is_finite() || error > tolerance {
        errors.push(format!(
            "{}: error={error:.12e}, tolerance={tolerance:.1e}",
            label.into()
        ));
    }
}

fn lift(a: &Array2<f64>) -> Array2<f64> {
    let n = a.nrows();
    Array2::from_shape_fn((2 * n, 2 * n), |(i, j)| a[[i % n, j % n]])
}

fn fold(a: &Array2<f64>) -> Array2<f64> {
    assert_eq!(a.nrows() % 2, 0);
    let n = a.nrows() / 2;
    Array2::from_shape_fn((n, n), |(i, j)| {
        (a[[i, j]] + a[[i + n, j]] + a[[i, j + n]] + a[[i + n, j + n]]) / 2.0
    })
}

fn translation_error(a: &Array2<f64>) -> f64 {
    let n = a.nrows() / 2;
    let mut error = 0.0_f64;
    for i in 0..2 * n {
        for j in 0..2 * n {
            error = error.max((a[[i, j]] - a[[(i + n) % (2 * n), (j + n) % (2 * n)]]).abs());
        }
    }
    error
}

fn metric_directions(ao_to_atom: &[usize]) -> [Array2<f64>; 4] {
    let n = ao_to_atom.len();
    let li_count = ao_to_atom.iter().filter(|&&atom| atom == 0).count();
    assert!(li_count > 0 && li_count < n);
    std::array::from_fn(|which| {
        let mut b = Array2::from_shape_fn((n, n), |(i, j)| {
            if which == 0 {
                if i != j {
                    0.0
                } else if ao_to_atom[i] == 0 {
                    1.0 / li_count as f64
                } else {
                    -1.0 / (n - li_count) as f64
                }
            } else {
                let symmetric = (((i + 1) * (j + 1)) as f64 * (0.21 + 0.17 * which as f64)).sin();
                if i == j {
                    symmetric + (i as f64 * 0.4).cos()
                } else {
                    symmetric
                }
            }
        });
        let mean = b.diag().sum() / n as f64;
        for i in 0..n {
            b[[i, i]] -= mean;
        }
        let norm = dot(&b, &b).sqrt();
        assert!(norm > 0.1);
        b.mapv_inplace(|value| value / norm);
        assert!(b.diag().sum().abs() < 1e-12);
        b
    })
}

fn centers(metric: &Metric, b: &[Array2<f64>; 4]) -> [Vec<Array2<f64>>; 2] {
    let n = b[0].nrows();
    [(0.008, 0.004), (-0.012, 0.006)].map(|(a, c)| {
        let alpha = Array2::<f64>::eye(n) * (13.0 / 28.0) + &b[0] * a + &b[1] * c;
        let beta = Array2::<f64>::eye(n) * (12.0 / 28.0) + &b[2] * a - &b[3] * c;
        vec![metric.to_ao(&alpha), metric.to_ao(&beta)]
    })
}

struct Direction {
    label: &'static str,
    density: Vec<Array2<f64>>,
}

fn directions(metric: &Metric, b: &[Array2<f64>; 4]) -> [Direction; 4] {
    let n = b[0].nrows();
    let d = b.each_ref().map(|v| metric.to_ao(v));
    [
        Direction {
            label: "alpha_only",
            density: vec![d[0].clone(), Array2::zeros((n, n))],
        },
        Direction {
            label: "beta_only",
            density: vec![Array2::zeros((n, n)), d[1].clone()],
        },
        Direction {
            label: "charge",
            density: vec![d[2].clone(), d[2].clone()],
        },
        Direction {
            label: "spin",
            density: vec![d[3].clone(), -&d[3]],
        },
    ]
}

fn source_focks(context: &Context, source: &SourceGeneratorOutput) -> Vec<Array2<f64>> {
    let p = &context.prepared;
    assert_eq!(source.vsh_exchange.ncols(), 2);
    (0..2)
        .map(|spin| {
            Array2::from_shape_fn((p.acp_basis.nao, p.acp_basis.nao), |(i, j)| {
                let magnetization_sign = if spin == 0 { 1.0 } else { -1.0 };
                let potential = |ao| {
                    let shell = p.acp_basis.ao2sh[ao];
                    source.vsh_exchange[[shell, 0]]
                        + magnetization_sign * source.vsh_exchange[[shell, 1]]
                };
                -0.5 * p.scf_integrals.overlap[[i, j]] * (potential(i) + potential(j))
            })
        })
        .collect()
}

fn certify_center(
    context: &Context,
    center: &Snapshot,
    density: &[Array2<f64>],
    copies: usize,
    index: usize,
    errors: &mut Vec<String>,
) {
    let s = &context.prepared.scf_integrals.overlap;
    let occupations = context.metric.certify(density, s, copies);
    record(
        errors,
        format!("center={index} copies={copies} physical Fock"),
        center.runtime_fock_error.unwrap(),
        1e-10,
    );
    record(
        errors,
        "neutral scalar charge",
        center.atom_charges[0].sum().abs(),
        1e-8,
    );
    record(
        errors,
        "magnetization scalar charge",
        (center.atom_charges[1].sum() + copies as f64).abs(),
        1e-8,
    );
    let mut noncommuting = 0.0_f64;
    let mut offdiagonal_sp = 0.0_f64;
    for p in density {
        let sp = s.dot(p);
        let ps = p.dot(s);
        noncommuting = noncommuting.max(difference(&sp, &ps));
        for i in 0..sp.nrows() {
            for j in 0..sp.ncols() {
                if i != j {
                    offdiagonal_sp = offdiagonal_sp.max(sp[[i, j]].abs());
                }
            }
        }
    }
    assert!(noncommuting > 1e-6, "center must not commute with overlap");
    assert!(offdiagonal_sp > 1e-5, "offdiagonal SP must be exercised");
    let source = center.source.as_ref().unwrap();
    let shell = source_focks(context, source);
    let combined = center.term("combined_exchange");
    let response_absmax = absmax(&source.vsh_exchange);
    assert!(
        response_absmax > 1e-9,
        "live KFOCK shell response must be nonzero"
    );
    assert!(
        difference(&source.kao_exchange[0], &source.kao_exchange[1]) > 1e-5,
        "spin-asymmetric dense exchange must be nonzero"
    );
    for spin in 0..2 {
        record(
            errors,
            format!("center={index} copies={copies} spin={spin} KFOCK direct+shell"),
            difference(
                &(&source.kao_exchange[spin] + &shell[spin]),
                &combined.fock[spin],
            ),
            1e-10,
        );
    }
    println!(
        "LIC6_GAMMA_MIXED_CENTER {}",
        json!({
            "center":index,"copies":copies,"occupations":occupations,
            "noncommuting_sp_ps_absmax":noncommuting,"offdiagonal_sp_absmax":offdiagonal_sp,
            "kfock_shell_response_absmax":response_absmax,
            "kfock_energy_hartree_per_input_cell":combined.energy/copies as f64,
            "complete_energy_hartree_per_input_cell":center.term("complete").energy/copies as f64,
            "physical_fock_absmax_error":center.runtime_fock_error,"scf_state":false
        })
    );
}

fn compare_representation(
    small: &Context,
    large: &Context,
    a: &Snapshot,
    b: &Snapshot,
    density: &[Array2<f64>],
    expanded: &[Array2<f64>],
    index: usize,
    errors: &mut Vec<String>,
) {
    let s = &small.prepared.scf_integrals.overlap;
    let big_s = &large.prepared.scf_integrals.overlap;
    record(
        errors,
        "overlap Gamma fold",
        difference(&fold(big_s), s),
        MATRIX_TOLERANCE,
    );
    record(
        errors,
        "overlap translation",
        translation_error(big_s),
        MATRIX_TOLERANCE,
    );
    for spin in 0..2 {
        let sp = s.dot(&density[spin]);
        let big_sp = big_s.dot(&expanded[spin]);
        record(
            errors,
            format!("spin={spin} SP blocks"),
            difference(&lift(&sp), &big_sp),
            MATRIX_TOLERANCE,
        );
        record(
            errors,
            format!("spin={spin} SPS blocks"),
            difference(&lift(&sp.dot(s)), &big_sp.dot(big_s)),
            MATRIX_TOLERANCE,
        );
        record(
            errors,
            "density translation",
            translation_error(&expanded[spin]),
            MATRIX_TOLERANCE,
        );
        for (label, qa, qb) in [
            ("atom", &a.atom_charges[spin], &b.atom_charges[spin]),
            ("shell", &a.shell_charges[spin], &b.shell_charges[spin]),
        ] {
            let error = qb
                .iter()
                .enumerate()
                .map(|(i, q)| (q - qa[i % qa.len()]).abs())
                .fold(0.0, f64::max);
            record(
                errors,
                format!("spin={spin} {label} replication"),
                error,
                MATRIX_TOLERANCE,
            );
        }
    }
    let (es,fs) = ws_replication::surface(&small.structure,&small.prepared.acp_basis,s,density);
    let (el,fl) = ws_replication::surface(&large.structure,&large.prepared.acp_basis,big_s,expanded);
    let predicted_energy = el/2.0-es;
    let predicted_fock:Vec<_> = (0..2).map(|spin|fold(&fl[spin])-&fs[spin]).collect();
    for (ta, tb) in a.terms.iter().zip(&b.terms) {
        assert_eq!(ta.label, tb.label);
        let size_dependent = matches!(ta.label,"combined_exchange"|"complete");
        let measured_energy = tb.energy/2.0-ta.energy;
        let energy_error = (measured_energy-if size_dependent {predicted_energy} else {0.0}).abs();
        let fock_errors = (0..2)
            .map(|spin| if size_dependent {difference(&(fold(&tb.fock[spin])-&ta.fock[spin]),&predicted_fock[spin])} else {difference(&ta.fock[spin], &fold(&tb.fock[spin]))})
            .collect::<Vec<_>>();
        record(
            errors,
            format!("center={index} {} energy", ta.label),
            energy_error,
            ENERGY_TOLERANCE,
        );
        for spin in 0..2 {
            record(
                errors,
                format!("center={index} spin={spin} {} Gamma Fock", ta.label),
                fock_errors[spin],
                MATRIX_TOLERANCE,
            );
            record(
                errors,
                format!("spin={spin} {} Fock translation", ta.label),
                translation_error(&tb.fock[spin]),
                MATRIX_TOLERANCE,
            );
        }
        println!(
            "LIC6_GAMMA_MIXED_REPLICATION {}",
            json!({
                "center":index,"component":ta.label,"energy_abs_error":energy_error,
                "folded_fock_abs_errors":fock_errors,
                "measured_size_delta_Ha":measured_energy,
                "predicted_ws_size_delta_Ha":if size_dependent {predicted_energy} else {0.0},
                "primitive_energy":ta.energy,"supercell_energy_per_input_cell":tb.energy/2.0
            })
        );
    }
    let sa = a.source.as_ref().unwrap();
    let sb = b.source.as_ref().unwrap();
    for col in 0..2 {
        for row in 0..sb.vsh_exchange.nrows() {
            record(
                errors,
                "replicated KFOCK shell handoff",
                (sb.vsh_exchange[[row, col]]
                    - sa.vsh_exchange[[row % sa.vsh_exchange.nrows(), col]])
                .abs(),
                MATRIX_TOLERANCE,
            );
        }
    }
    for spin in 0..2 {
        record(
            errors,
            "direct KFOCK Gamma fold",
            difference(&(fold(&sb.kao_exchange[spin])-&sa.kao_exchange[spin]), &predicted_fock[spin]),
            MATRIX_TOLERANCE,
        );
    }
}

fn density_finite_differences(
    context: &mut Context,
    center: &Snapshot,
    density: &[Array2<f64>],
    directions: &[Direction; 4],
    copies: usize,
    index: usize,
    errors: &mut Vec<String>,
) {
    let source = center.source.as_ref().unwrap();
    let shell_fock = source_focks(context, source);
    let ncell = copies as f64;
    let mut nonzero_shell_fd = 0.0_f64;
    for direction in directions {
        for d in &direction.density {
            record(
                errors,
                "direction particle conservation",
                dot(d, &context.prepared.scf_integrals.overlap).abs(),
                1e-8,
            );
        }
        for h in STEPS {
            let shifted = |sign: f64| {
                density
                    .iter()
                    .zip(&direction.density)
                    .map(|(p, d)| p + &(d * (sign * h)))
                    .collect::<Vec<_>>()
            };
            let plus_p = shifted(1.0);
            let minus_p = shifted(-1.0);
            context
                .metric
                .certify(&plus_p, &context.prepared.scf_integrals.overlap, copies);
            context
                .metric
                .certify(&minus_p, &context.prepared.scf_integrals.overlap, copies);
            let plus = context.evaluate(&plus_p, false);
            let minus = context.evaluate(&minus_p, false);
            let mut worst = 0.0_f64;
            for ((base, ep), em) in center.terms.iter().zip(&plus.terms).zip(&minus.terms) {
                let numerical = (ep.energy - em.energy) / (2.0 * h * ncell);
                let analytic = base
                    .fock
                    .iter()
                    .zip(&direction.density)
                    .map(|(f, d)| dot(f, d))
                    .sum::<f64>()
                    / ncell;
                let error = (numerical - analytic).abs();
                worst = worst.max(error);
                record(
                    errors,
                    format!(
                        "center={index} copies={copies} {} h={h:e} {} density FD",
                        direction.label, base.label
                    ),
                    error,
                    FD_TOLERANCE,
                );
            }
            // Independent partial derivative at fixed auxiliary q: this tests
            // the dense cache before adding dq/dP through the live shell handoff.
            let frozen_plus =
                context.frozen_shell_exchange_energy(&plus_p, &center.shell_charges[0]);
            let frozen_minus =
                context.frozen_shell_exchange_energy(&minus_p, &center.shell_charges[0]);
            let direct_fd = (frozen_plus - frozen_minus) / (2.0 * h * ncell);
            let direct_analytic = source
                .kao_exchange
                .iter()
                .zip(&direction.density)
                .map(|(f, d)| dot(f, d))
                .sum::<f64>()
                / ncell;
            record(
                errors,
                format!(
                    "center={index} copies={copies} {} KFOCK fixed-shell partial",
                    direction.label
                ),
                (direct_fd - direct_analytic).abs(),
                FD_TOLERANCE,
            );
            let full_exchange_fd = (plus.term("combined_exchange").energy
                - minus.term("combined_exchange").energy)
                / (2.0 * h * ncell);
            let shell_fd = full_exchange_fd - direct_fd;
            let shell_analytic = shell_fock
                .iter()
                .zip(&direction.density)
                .map(|(f, d)| dot(f, d))
                .sum::<f64>()
                / ncell;
            record(
                errors,
                format!(
                    "center={index} copies={copies} {} KFOCK shell response",
                    direction.label
                ),
                (shell_fd - shell_analytic).abs(),
                FD_TOLERANCE,
            );
            let delta_charge = &plus.shell_charges[0] - &minus.shell_charges[0];
            let delta_spin = &plus.shell_charges[1] - &minus.shell_charges[1];
            let charge_response = delta_charge
                .iter()
                .map(|q| q.abs() / (2.0 * h))
                .fold(0.0, f64::max);
            let spin_response = delta_spin
                .iter()
                .map(|q| q.abs() / (2.0 * h))
                .fold(0.0, f64::max);
            if direction.label == "spin" {
                record(errors, "pure-spin charge response", charge_response, 1e-8);
                record(
                    errors,
                    "pure-spin scalar KFOCK contribution",
                    shell_analytic.abs(),
                    1e-10,
                );
                assert!(
                    spin_response > 1e-3,
                    "pure-spin direction must change shell magnetization"
                );
            } else {
                assert!(
                    charge_response > 1e-3,
                    "charge direction must change shell charges"
                );
                nonzero_shell_fd = nonzero_shell_fd.max(shell_analytic.abs());
            }
            println!(
                "LIC6_GAMMA_MIXED_DENSITY_FD {}",
                json!({
                    "center":index,"copies":copies,"direction":direction.label,"step":h,
                    "worst_component_error_hartree_per_input_cell":worst,
                    "kfock_direct_fd":direct_fd,"kfock_direct_analytic":direct_analytic,
                    "kfock_shell_fd":shell_fd,"kfock_shell_analytic":shell_analytic,
                    "shell_charge_response_absmax":charge_response,"shell_spin_response_absmax":spin_response
                })
            );
        }
    }
    assert!(
        nonzero_shell_fd > 1e-6,
        "nonzero KFOCK shell chain rule must be exercised"
    );
    // A->B->A source/cache re-entry uses the same context after all perturbations.
    let repeat = context.evaluate(density, true);
    for (a, b) in center.terms.iter().zip(&repeat.terms) {
        record(
            errors,
            "density re-entry energy",
            (a.energy - b.energy).abs() / ncell,
            1e-10,
        );
        for spin in 0..2 {
            record(
                errors,
                "density re-entry Fock",
                difference(&a.fock[spin], &b.fock[spin]),
                1e-10,
            );
        }
    }
}

fn compare_relabel(
    original: &Snapshot,
    relabel: &Snapshot,
    copies: usize,
    errors: &mut Vec<String>,
) {
    record(
        errors,
        "relabel full runtime Fock",
        relabel.runtime_fock_error.unwrap(),
        1e-10,
    );
    for (a, b) in original.terms.iter().zip(&relabel.terms) {
        record(
            errors,
            format!("{} periodic-image relabel energy", a.label),
            (a.energy - b.energy).abs() / copies as f64,
            ENERGY_TOLERANCE,
        );
        for spin in 0..2 {
            record(
                errors,
                format!("{} spin={spin} periodic-image relabel Fock", a.label),
                difference(&a.fock[spin], &b.fock[spin]),
                MATRIX_TOLERANCE,
            );
        }
    }
}

#[test]
fn gxtb_lic6_gamma_mixed_spin_exchange_density_consistency() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic6.poscar");
    let mut input = read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    assert_eq!(input.natoms, 7);
    assert_eq!(input.elements[0], Element::Lithium);
    assert!(input.elements[1..]
        .iter()
        .all(|&element| element == Element::Carbon));
    assert_eq!(input.total_charge, 0.0);
    input.num_unpaired = 1;
    let grid = GxtbPeriodicSampling::new(&input, [2, 1, 1], 2, 14).unwrap();
    input = grid.input_cell().clone();
    let mut primitive = Context::new(input.clone());
    let mut repeated = Context::new(grid.supercell().clone());
    assert_eq!(primitive.prepared.acp_basis.nao, 28);
    assert_eq!(repeated.prepared.acp_basis.nao, 56);
    assert_eq!(primitive.structure.num_unpaired, 1);
    assert_eq!(repeated.structure.num_unpaired, 2);
    let relabel = |structure: &Structure| {
        let mut out = structure.clone();
        let lattice = structure.lattice.as_ref().unwrap().vectors;
        out.positions[0] += lattice.column(0);
        out.positions[2] -= lattice.column(2);
        out
    };
    let mut primitive_relabel = Context::new(relabel(&input));
    let mut repeated_relabel = Context::new(relabel(grid.supercell()));
    let b = metric_directions(&primitive.prepared.acp_basis.ao2at);
    let densities = centers(&primitive.metric, &b);
    let small_directions = directions(&primitive.metric, &b);
    let large_directions = small_directions.each_ref().map(|direction| Direction {
        label: direction.label,
        density: direction.density.iter().map(lift).collect(),
    });
    let mut errors = Vec::new();
    for (index, density) in densities.iter().enumerate() {
        let expanded = density.iter().map(lift).collect::<Vec<_>>();
        let a = primitive.evaluate(density, true);
        let b = repeated.evaluate(&expanded, true);
        certify_center(&primitive, &a, density, 1, index, &mut errors);
        certify_center(&repeated, &b, &expanded, 2, index, &mut errors);
        compare_representation(
            &primitive,
            &repeated,
            &a,
            &b,
            density,
            &expanded,
            index,
            &mut errors,
        );
        let shifted_a = primitive_relabel.evaluate(density, true);
        let shifted_b = repeated_relabel.evaluate(&expanded, true);
        compare_relabel(&a, &shifted_a, 1, &mut errors);
        compare_relabel(&b, &shifted_b, 2, &mut errors);
        density_finite_differences(
            &mut primitive,
            &a,
            density,
            &small_directions,
            1,
            index,
            &mut errors,
        );
        density_finite_differences(
            &mut repeated,
            &b,
            &expanded,
            &large_directions,
            2,
            index,
            &mut errors,
        );
    }
    println!(
        "LIC6_GAMMA_MIXED_RESULT {}",
        json!({
            "density_centers":2,"density_direction_families":4,"steps":STEPS,
            "copies":[1,2],"scf_performed":false,"physical_stability_certified":false,
            "failure_count":errors.len(),"failures":errors
        })
    );
    assert!(
        errors.is_empty(),
        "mixed-spin LiC6 density consistency failures:\n{}",
        errors.join("\n")
    );
}

struct BalancedSpinSnapshot {
    energy: f64,
    fock: Vec<Array2<f64>>,
    kfock_energy: f64,
    kfock_fock: Vec<Array2<f64>>,
    source: SourceGeneratorOutput,
    shell_charges: Array1<f64>,
}

fn balanced_spin_snapshot(context: &mut Context, density: &[Array2<f64>]) -> BalancedSpinSnapshot {
    let p = &context.prepared;
    let nspin = density.len();
    let state = context
        .model
        .fixed_density_wavefunction_from_density_channels(
            &context.structure,
            &p.acp_basis,
            &p.scf_integrals,
            density,
        )
        .unwrap();
    assert_eq!(state.nspin, nspin);
    let electronic = context
        .model
        .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            &context.structure,
            &p.acp_basis,
            &p.scf_integrals,
            &p.state,
            &p.one_electron,
            &state,
        )
        .unwrap();
    let repulsion = context
        .model
        .repulsion_energy_from_pre_scf_state_with_charges(
            &p.state,
            state.qat[0].as_slice().unwrap(),
            &mut context.model.new_cache(),
        )
        .unwrap();
    let d4 = context
        .dispersion
        .d4srev_source_state_from_charge(
            &context.structure,
            &mut context.dispersion_cache,
            &state.qat[0],
        )
        .unwrap();
    let source = context
        .exchange
        .source_generator_for_density_with_shell_charges(
            &context.structure,
            &p.acp_basis,
            &p.scf_integrals.overlap,
            density,
            nspin,
            Some(state.qsh[0].view()),
        )
        .unwrap();
    let ledger = context
        .calculation
        .fixed_density_full_ledger(&state, &options())
        .unwrap();
    let fock = ledger.matrices.hamiltonian.unwrap();
    assert_eq!(fock.len(), nspin);
    let energy = electronic.total_energy
        + repulsion
        + d4.two_body_energy
        + d4.atm_energy
        + p.atomic_increment_energy;
    assert!(energy.is_finite() && fock.iter().all(|f| f.iter().all(|v| v.is_finite())));
    BalancedSpinSnapshot {
        energy,
        fock,
        kfock_energy: electronic.ekfock.energy,
        kfock_fock: electronic.ekfock.fock,
        source,
        shell_charges: state.qsh[0].clone(),
    }
}

/// Same-spin exchange has Vx_R[P]=-K[P]/2 and Vx_U_sigma=-K[P_sigma].
/// At P_alpha=P_beta=P/2, linearity of K at identical charge-dependent
/// coefficients gives the same Fock and E_x=1/2 sum_sigma Tr(P_sigma Vx_sigma).
/// Charge sources and their chain-rule response also coincide; magnetization
/// vanishes. This source-backed identity fixes the relative spin factor, which
/// a common wrong scale in both an energy and its derivative could conceal.
/// Primary implementation references, accessed 2026-10-09:
/// https://pyscf.org/_modules/pyscf/scf/hf.html#get_veff
/// https://pyscf.org/_modules/pyscf/scf/uhf.html#get_veff
/// Their explicit spin-summed / per-spin density conventions agree with the
/// g-xTB SI153 same-spin contraction and the local public exchange source API.
/// Use even-electron Li2C12 cells so both representations have N_alpha=N_beta=25.
#[test]
fn gxtb_lic6_gamma_balanced_restricted_unrestricted_density_identity() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic6.poscar");
    let input = read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let mut errors = Vec::new();
    for mesh in [[2, 1, 1], [1, 1, 2]] {
        let grid = GxtbPeriodicSampling::new(&input, mesh, 0, 14).unwrap();
        let mut context = Context::new(grid.supercell().clone());
        assert_eq!(context.structure.num_unpaired, 0);
        let n = context.prepared.acp_basis.nao;
        assert_eq!(n, 56);
        let b = metric_directions(&context.prepared.acp_basis.ao2at);
        let metric_density =
            Array2::<f64>::eye(n) * (50.0 / n as f64) + &b[0] * 0.08 + &b[1] * 0.03;
        let density = context.metric.to_ao(&metric_density);
        let s = &context.prepared.scf_integrals.overlap;
        let actual_metric_density = context
            .metric
            .square_root
            .dot(&density)
            .dot(&context.metric.square_root);
        let (occupations, _) = checked_eigen(&actual_metric_density);
        let minimum = occupations.iter().copied().fold(f64::INFINITY, f64::min);
        let maximum = occupations
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(minimum > 0.0 && maximum < 2.0);
        assert!(minimum * 0.5 > 0.0 && maximum * 0.5 < 1.0);
        assert!((dot(&density, s) - 50.0).abs() < 1e-8);
        let noncommuting = difference(&s.dot(&density), &density.dot(s));
        assert!(
            noncommuting > 1e-5,
            "balanced spin fixture must be nonuniform"
        );
        let half = &density * 0.5;
        let restricted = balanced_spin_snapshot(&mut context, &[density]);
        let unrestricted = balanced_spin_snapshot(&mut context, &[half.clone(), half]);
        let shell_charge_error = restricted
            .shell_charges
            .iter()
            .zip(&unrestricted.shell_charges)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        record(
            &mut errors,
            format!("{mesh:?} identical charge sources"),
            shell_charge_error,
            1e-12,
        );
        let energy_error = (restricted.energy - unrestricted.energy).abs();
        let exchange_energy_error = (restricted.kfock_energy - unrestricted.kfock_energy).abs();
        record(
            &mut errors,
            format!("{mesh:?} R/U complete energy"),
            energy_error,
            1e-10,
        );
        record(
            &mut errors,
            format!("{mesh:?} R/U KFOCK energy"),
            exchange_energy_error,
            1e-10,
        );
        assert!(restricted.kfock_energy.abs() > 1e-3);
        assert_eq!(restricted.source.vsh_exchange.ncols(), 1);
        assert_eq!(unrestricted.source.vsh_exchange.ncols(), 2);
        let scalar_error = restricted
            .source
            .vsh_exchange
            .column(0)
            .iter()
            .zip(unrestricted.source.vsh_exchange.column(0))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let magnetization_source = unrestricted
            .source
            .vsh_exchange
            .column(1)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        record(
            &mut errors,
            format!("{mesh:?} R/U scalar shell handoff"),
            scalar_error,
            1e-10,
        );
        record(
            &mut errors,
            format!("{mesh:?} zero magnetization handoff"),
            magnetization_source,
            1e-12,
        );
        assert!(absmax(&restricted.source.vsh_exchange) > 1e-9);
        let p = &context.prepared;
        let restricted_shell_fock = Array2::from_shape_fn((n, n), |(i, j)| {
            -0.5 * p.scf_integrals.overlap[[i, j]]
                * (restricted.source.vsh_exchange[[p.acp_basis.ao2sh[i], 0]]
                    + restricted.source.vsh_exchange[[p.acp_basis.ao2sh[j], 0]])
        });
        let unrestricted_shell_focks = source_focks(&context, &unrestricted.source);
        record(
            &mut errors,
            format!("{mesh:?} restricted direct+shell closure"),
            difference(
                &(&restricted.source.kao_exchange[0] + &restricted_shell_fock),
                &restricted.kfock_fock[0],
            ),
            1e-10,
        );
        let mut fock_errors = Vec::new();
        let mut dense_exchange_errors = Vec::new();
        let mut shell_fock_errors = Vec::new();
        for spin in 0..2 {
            let fock_error = difference(&restricted.fock[0], &unrestricted.fock[spin]);
            let dense_error = difference(
                &restricted.source.kao_exchange[0],
                &unrestricted.source.kao_exchange[spin],
            );
            let shell_error = difference(&restricted_shell_fock, &unrestricted_shell_focks[spin]);
            record(
                &mut errors,
                format!("{mesh:?} spin={spin} R/U physical Fock"),
                fock_error,
                1e-10,
            );
            record(
                &mut errors,
                format!("{mesh:?} spin={spin} R/U direct KFOCK"),
                dense_error,
                1e-10,
            );
            record(
                &mut errors,
                format!("{mesh:?} spin={spin} R/U shell Fock"),
                shell_error,
                1e-10,
            );
            record(
                &mut errors,
                format!("{mesh:?} spin={spin} R/U combined KFOCK"),
                difference(&restricted.kfock_fock[0], &unrestricted.kfock_fock[spin]),
                1e-10,
            );
            record(
                &mut errors,
                format!("{mesh:?} spin={spin} unrestricted direct+shell closure"),
                difference(
                    &(&unrestricted.source.kao_exchange[spin] + &unrestricted_shell_focks[spin]),
                    &unrestricted.kfock_fock[spin],
                ),
                1e-10,
            );
            fock_errors.push(fock_error);
            dense_exchange_errors.push(dense_error);
            shell_fock_errors.push(shell_error);
        }
        println!(
            "LIC6_GAMMA_BALANCED_SPIN {}",
            json!({
                "mesh":mesh, "electrons":50, "spin_excess":0,
                "restricted_occupation_range":[minimum,maximum],
                "unrestricted_occupation_range":[0.5*minimum,0.5*maximum],
                "noncommuting_sp_ps_absmax":noncommuting,
                "same_shell_charge_abs_error":shell_charge_error,
                "complete_energy_abs_error":energy_error,
                "kfock_energy_abs_error":exchange_energy_error,
                "full_fock_abs_errors":fock_errors,
                "kfock_dense_abs_errors":dense_exchange_errors,
                "kfock_shell_fock_abs_errors":shell_fock_errors,
                "kfock_shell_source_abs_error":scalar_error,
                "magnetization_source_absmax":magnetization_source,
                "scf_performed":false, "physical_stability_certified":false
            })
        );
    }
    println!(
        "LIC6_GAMMA_BALANCED_SPIN_RESULT {}",
        json!({"failure_count":errors.len(),"failures":errors})
    );
    assert!(
        errors.is_empty(),
        "balanced restricted/unrestricted density failures:\n{}",
        errors.join("\n")
    );
}
