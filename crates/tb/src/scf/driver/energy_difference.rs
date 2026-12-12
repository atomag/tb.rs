// Cancellation-safe differences for supported CPU g-xTB orbital trials.
// The uncertainty is an empirical quadrature/contraction estimate, not an interval
// bound on every operation constructing the physical Fock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DensityEnergyDifferenceStatus {
    Resolved,
    Unresolved,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Copy)]
struct DensityEnergyDifference {
    delta: f64,
    uncertainty: f64,
    status: DensityEnergyDifferenceStatus,
    evaluations: usize,
}

impl DensityEnergyDifference {
    fn unavailable(status: DensityEnergyDifferenceStatus) -> Self {
        Self {
            delta: f64::NAN,
            uncertainty: f64::INFINITY,
            status,
            evaluations: 0,
        }
    }
}

fn density_difference_failure(reason: &str, detail: impl std::fmt::Display) {
    if diagnostic_env_var_os!("TB_DEBUG_TRAH").is_some() {
        eprintln!("DBG_TRAH_ENERGY_DIFFERENCE_FAILURE reason={reason} detail={detail}");
    }
}

fn compensated_density_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0.0_f64, 0.0);
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

fn density_difference_simpson(values: &[f64; 17], stride: usize) -> f64 {
    let panels = 16 / stride;
    compensated_density_sum((0..=panels).map(|i| {
        let weight = if i == 0 || i == panels {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        weight * values[i * stride]
    })) / (3.0 * panels as f64)
}

fn integrate_density_energy_difference(
    dimension: usize,
    max_evaluations: usize,
    mut sample: impl FnMut(f64) -> Result<(f64, f64, f64)>,
) -> DensityEnergyDifference {
    let mut values = [0.0; 17];
    let mut maximum_magnitude = 0.0_f64;
    let mut endpoint_disagreement = 0.0_f64;
    for i in 0..17 {
        if i >= max_evaluations {
            density_difference_failure("budget_exhausted", max_evaluations);
            return DensityEnergyDifference {
                evaluations: i,
                ..DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Unresolved)
            };
        }
        let (derivative, magnitude, disagreement) = match sample(i as f64 / 16.0) {
            Ok(value) => value,
            Err(error) => {
                density_difference_failure("sample_evaluation", &error);
                return DensityEnergyDifference {
                    evaluations: i + 1,
                    ..DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Failed)
                };
            }
        };
        if !derivative.is_finite()
            || !magnitude.is_finite()
            || magnitude < 0.0
            || !disagreement.is_finite()
            || disagreement < 0.0
        {
            density_difference_failure("invalid_sample", format_args!("index={i} derivative={derivative} magnitude={magnitude} disagreement={disagreement}"));
            return DensityEnergyDifference {
                evaluations: i + 1,
                ..DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Failed)
            };
        }
        values[i] = derivative;
        maximum_magnitude = maximum_magnitude.max(magnitude);
        endpoint_disagreement = endpoint_disagreement.max(disagreement);
    }
    let coarse = density_difference_simpson(&values, 4);
    let middle = density_difference_simpson(&values, 2);
    let delta = density_difference_simpson(&values, 1);
    let uncertainty = 2.0 * (delta - middle).abs().max((middle - coarse).abs())
        + 64.0 * f64::EPSILON * dimension as f64 * maximum_magnitude
        + endpoint_disagreement;
    let resolved = delta.is_finite()
        && uncertainty.is_finite()
        && delta.abs() > uncertainty
        && (delta - middle).abs().max((middle - coarse).abs()) < delta.abs() * 1.0e-6;
    DensityEnergyDifference {
        delta,
        uncertainty,
        evaluations: 17,
        status: if resolved {
            DensityEnergyDifferenceStatus::Resolved
        } else {
            DensityEnergyDifferenceStatus::Unresolved
        },
    }
}

fn trah_energy_difference_at_risk(input: TrahStepAcceptanceInput) -> bool {
    let scale = input.previous_energy.abs() + input.trial_energy.abs();
    let rounding_scale = 64.0 * f64::EPSILON * scale;
    input.previous_energy.is_finite()
        && input.trial_energy.is_finite()
        && ((input.trial_energy - input.previous_energy).abs() <= rounding_scale
            || input.predicted_reduction.abs() <= rounding_scale)
}

struct TrahDensityEnergyContext<'a, H: ScfMethodHooks + ?Sized> {
    hamiltonian: &'a CoreHamiltonian,
    structure: &'a Structure,
    basis: &'a BasisSet,
    h0: &'a Array2<f64>,
    overlap: &'a Array2<f64>,
    integrals: &'a crate::electronic::integrals::HamiltonianIntegrals,
    sparse_cache: &'a crate::electronic::integrals::SparseIntegralKernelCache,
    projection_cache: &'a crate::electronic::integrals::MullikenProjectionCache,
    method_hooks: &'a H,
    cn: Option<&'a [f64]>,
    dispersion: Option<&'a D4Dispersion>,
    external_electric_field: Option<[f64; 3]>,
    include_stabilizers: bool,
    unsupported_extra_owners: bool,
    dense_fock: Option<&'a mut dyn DenseFockContribution>,
}

fn fixed_density_endpoints_supported(base: &ElectronicState, trial: &ElectronicState) -> bool {
    base.kt == 0.0
        && trial.kt == 0.0
        && base.nspin == trial.nspin
        && matches!(base.nspin, 1 | 2)
        && base.focc.len() == trial.focc.len()
        && base.focc.iter().zip(&trial.focc).all(|(a, b)| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| x.is_finite() && y.is_finite() && x.to_bits() == y.to_bits())
        })
        && base.density.len() == base.nspin
        && trial.density.len() == base.nspin
        && base
            .density
            .iter()
            .zip(&trial.density)
            .all(|(a, b)| a.dim() == b.dim() && a.iter().chain(b.iter()).all(|x| x.is_finite()))
}

fn isolated_trah_density_energy_difference<H: ScfMethodHooks + ?Sized>(
    mut context: TrahDensityEnergyContext<'_, H>,
    base: &ElectronicState,
    trial: &ElectronicState,
    base_focks: &[Array2<f64>],
    trial_focks: &[Array2<f64>],
    max_evaluations: usize,
) -> DensityEnergyDifference {
    if !context.method_hooks.supports_density_energy_difference()
        || context.unsupported_extra_owners
        || !fixed_density_endpoints_supported(base, trial)
    {
        density_difference_failure(
            "unsupported_scope",
            format_args!(
                "method={} extra_owners={} fixed_endpoints={}",
                context.method_hooks.supports_density_energy_difference(),
                context.unsupported_extra_owners,
                fixed_density_endpoints_supported(base, trial)
            ),
        );
        return DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Unsupported);
    }
    // Clone the exact active exchange owner, preserving its options and topology.
    // No caller cache can be modified, even when a sample errors or exhausts budget.
    let Some(dense) = context
        .dense_fock
        .as_deref_mut()
        .and_then(|f| {
            f.as_any_mut()
                .downcast_ref::<crate::xtb::gxtb::exchange::Fock>()
        })
        .cloned()
    else {
        density_difference_failure(
            "unsupported_dense_owner",
            "requires active CPU g-xTB exchange Fock",
        );
        return DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Unsupported);
    };
    let mut dense = dense;
    dense.clear_transient_cache();
    let mut hooks = match context
        .method_hooks
        .fork_for_response(ScfMethodResponseInput {
            structure: context.structure,
            basis: context.basis,
            coordination_numbers: context.cn,
        }) {
        Ok(hooks) => hooks,
        Err(error) => {
            density_difference_failure("method_fork", &error);
            return DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Failed);
        }
    };
    let mut dispersion_cache = ContainerCache::new();
    if let Some(dispersion) = context.dispersion {
        if let Err(error) = dispersion.update(context.structure, &mut dispersion_cache) {
            density_difference_failure("dispersion_setup", &error);
            return DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Failed);
        }
    }
    let delta: Vec<_> = trial
        .density
        .iter()
        .zip(&base.density)
        .map(|(b, a)| b - a)
        .collect();
    let n = context.overlap.nrows();
    if base_focks.len() != base.nspin
        || trial_focks.len() != base.nspin
        || base
            .density
            .iter()
            .chain(base_focks)
            .chain(trial_focks)
            .any(|p| p.dim() != (n, n))
    {
        density_difference_failure(
            "endpoint_shape",
            "density/Fock channels differ from overlap",
        );
        return DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Unsupported);
    }
    integrate_density_energy_difference(n, max_evaluations, |t| {
        let mut state = if t == 1.0 {
            trial.clone()
        } else {
            base.clone()
        };
        if t != 0.0 && t != 1.0 {
            for spin in 0..base.nspin {
                state.density[spin] = &base.density[spin] + &delta[spin].mapv(|v| t * v);
            }
        }
        state.refresh_mulliken_channels_from_integrals_precomputed(
            context.integrals,
            context.sparse_cache,
            context.projection_cache,
        );
        if t == 0.0 || t == 1.0 {
            let source = if t == 0.0 { base } else { trial };
            let tolerance = 128.0 * f64::EPSILON * n as f64;
            let fresh = state
                .qat
                .iter()
                .flat_map(|v| v.iter())
                .chain(state.qsh.iter().flat_map(|v| v.iter()))
                .chain(state.dpat.iter().flat_map(|v| v.iter()))
                .chain(state.qpat.iter().flat_map(|v| v.iter()))
                .copied()
                .collect::<Vec<_>>();
            let original = source
                .qat
                .iter()
                .flat_map(|v| v.iter())
                .chain(source.qsh.iter().flat_map(|v| v.iter()))
                .chain(source.dpat.iter().flat_map(|v| v.iter()))
                .chain(source.qpat.iter().flat_map(|v| v.iter()))
                .copied()
                .collect::<Vec<_>>();
            let coherent = fresh.len() == original.len()
                && fresh.iter().zip(&original).all(|(x, y)| {
                    x.is_finite() && y.is_finite() && (x - y).abs() <= tolerance * (1.0 + x.abs())
                });
            if !coherent {
                return Err(Error::InvalidInput(
                    "density-energy endpoint populations disagree".into(),
                ));
            }
        }
        let mut raw = build_raw_focks_for_wavefunction_with_method_hooks(
            BaseFockLayout::Symmetric,
            &state,
            context.hamiltonian,
            false,
            true,
            context.structure,
            context.basis,
            context.h0,
            context.overlap,
            context.integrals,
            context.sparse_cache,
            None,
            None,
            None,
            hooks.as_mut(),
            context.cn,
            None,
            None,
            None,
            context.include_stabilizers,
            context.dispersion,
            context.external_electric_field,
            context.dispersion.map(|_| &mut dispersion_cache),
            None,
        )?;
        add_dense_fock_contribution_to_channels(
            &mut dense,
            context.structure,
            context.basis,
            context.overlap,
            &state.density,
            state.nspin,
            state.qsh.first().map(|q| q.view()),
            None,
            &mut raw.focks,
        )?;
        let mut terms = Vec::with_capacity(base.nspin * n * n);
        let mut endpoint_error = 0.0;
        for spin in 0..base.nspin {
            let f = &mut raw.focks[spin];
            for i in 0..n {
                for j in i + 1..n {
                    f[[j, i]] = f[[i, j]];
                }
            }
            terms.extend(f.iter().zip(&delta[spin]).map(|(f, p)| f * p));
            if t == 0.0 || t == 1.0 {
                let source = if t == 0.0 {
                    &base_focks[spin]
                } else {
                    &trial_focks[spin]
                };
                let mut disagreement = Vec::with_capacity(n * n);
                for ((fresh, original), dp) in f.iter().zip(source).zip(&delta[spin]) {
                    if !original.is_finite()
                        || (fresh - original).abs()
                            > 128.0 * f64::EPSILON * n as f64 * (1.0 + fresh.abs())
                    {
                        return Err(Error::InvalidInput(
                            "density-energy endpoint Focks disagree".into(),
                        ));
                    }
                    disagreement.push(((fresh - original) * dp).abs());
                }
                endpoint_error += compensated_density_sum(disagreement);
            }
        }
        let magnitude = compensated_density_sum(terms.iter().map(|v| v.abs()));
        Ok((compensated_density_sum(terms), magnitude, endpoint_error))
    })
}

fn trah_step_acceptance_for_density<H: ScfMethodHooks + ?Sized>(
    input: TrahStepAcceptanceInput,
    context: TrahDensityEnergyContext<'_, H>,
    base: Option<&ElectronicState>,
    trial: &ElectronicState,
    base_focks: Option<&[Array2<f64>]>,
    trial_focks: &[Array2<f64>],
) -> TrahStepAcceptanceDecision {
    if !context.method_hooks.supports_density_energy_difference()
        || trial.kt != 0.0
        || base.map(|state| state.kt != 0.0).unwrap_or(false)
        || !trah_energy_difference_at_risk(input)
    {
        return trah_step_acceptance(input);
    }
    let started = Instant::now();
    let estimate = match (base, base_focks) {
        (Some(base), Some(focks)) => {
            isolated_trah_density_energy_difference(context, base, trial, focks, trial_focks, 17)
        }
        _ => DensityEnergyDifference::unavailable(DensityEnergyDifferenceStatus::Unsupported),
    };
    if diagnostic_env_var_os!("TB_DEBUG_TRAH").is_some() {
        eprintln!(
            "DBG_TRAH_ENERGY_DIFFERENCE_TIME evaluations={} elapsed_seconds={:.9}",
            estimate.evaluations,
            started.elapsed().as_secs_f64()
        );
    }
    trah_step_acceptance_with_difference(input, Some(estimate))
}

#[cfg(test)]
mod density_energy_difference_tests {
    use super::*;

    fn input() -> TrahStepAcceptanceInput {
        TrahStepAcceptanceInput {
            previous_energy: -34.0,
            trial_energy: -34.0,
            previous_gradient: 1e-7,
            trial_gradient: 5e-8,
            predicted_reduction: 1e-15,
            step_norm: 1e-7,
            trust_radius: 0.4,
            trust_radius_hit: false,
        }
    }

    #[test]
    fn density_segment_analytic_signs_and_failures() {
        for dx in [-1e-8_f64, 1e-8, 0.0, 0.01] {
            let estimate = integrate_density_energy_difference(1, 17, |t| {
                let d = (2e-8 + 0.01 * t * dx) * dx;
                Ok((d, d.abs(), 0.0))
            });
            let exact = 2e-8 * dx + 0.005 * dx * dx;
            if dx == 0.0 {
                assert_eq!(estimate.status, DensityEnergyDifferenceStatus::Unresolved);
            } else {
                assert_eq!(estimate.status, DensityEnergyDifferenceStatus::Resolved);
                assert!((estimate.delta - exact).abs() <= estimate.uncertainty);
                assert_eq!(estimate.delta.is_sign_negative(), exact.is_sign_negative());
            }
        }
        let failed = integrate_density_energy_difference(1, 17, |_| {
            Err(Error::InvalidInput("injected".into()))
        });
        assert_eq!(failed.status, DensityEnergyDifferenceStatus::Failed);
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                integrate_density_energy_difference(1, 17, |_| Ok((value, 1.0, 0.0))).status,
                DensityEnergyDifferenceStatus::Failed
            );
        }
        let budget = integrate_density_energy_difference(1, 3, |_| Ok((1.0, 1.0, 0.0)));
        assert_eq!(budget.evaluations, 3);
        assert_eq!(budget.status, DensityEnergyDifferenceStatus::Unresolved);
    }

    #[test]
    fn density_energy_acceptance_interval_risk_and_model_quality() {
        // A resolved interval is accepted and recorded identically in the monitor;
        // ambiguous, unresolved or uphill differences are rejected.
        {
            let settings = input();
            let estimate = DensityEnergyDifference {
                delta: -1e-15,
                uncertainty: 1e-18,
                status: DensityEnergyDifferenceStatus::Resolved,
                evaluations: 17,
            };
            let accepted = trah_step_acceptance_with_difference(settings, Some(estimate));
            assert!(accepted.accept);
            assert_eq!(accepted.actual_reduction, -estimate.delta);
            let mut info = ScfInfo::new(2);
            record_trah_step_monitor(&mut info, 1, 0, settings, accepted);
            record_trah_step_monitor(&mut info, 1, 1, settings, accepted);
            assert_eq!(info.trah_step_history.len(), 2);
            for record in &info.trah_step_history {
                assert_eq!(record.actual_reduction, -estimate.delta);
                assert_eq!(record.ratio, accepted.ratio);
            }
            let ambiguous = DensityEnergyDifference {
                delta: -TRAH_ACCEPT_MIN_RATIO * 1e-15,
                uncertainty: 1e-18,
                ..estimate
            };
            assert!(!trah_step_acceptance_with_difference(settings, Some(ambiguous)).accept);
            for status in [
                DensityEnergyDifferenceStatus::Unsupported,
                DensityEnergyDifferenceStatus::Failed,
                DensityEnergyDifferenceStatus::Unresolved,
            ] {
                assert!(
                    !trah_step_acceptance_with_difference(
                        settings,
                        Some(DensityEnergyDifference { status, ..estimate })
                    )
                    .accept
                );
            }
            assert!(
                !trah_step_acceptance_with_difference(
                    settings,
                    Some(DensityEnergyDifference {
                        delta: 1e-15,
                        ..estimate
                    })
                )
                .accept
            );
        }
        // Tiny differences of either sign are at risk; large steps keep the direct ratio.
        {
            for delta in [-1e-14, 1e-14] {
                assert!(trah_energy_difference_at_risk(TrahStepAcceptanceInput {
                    trial_energy: -34.0 + delta,
                    ..input()
                }));
            }
            let large = TrahStepAcceptanceInput {
                trial_energy: -34.001,
                predicted_reduction: 0.001,
                ..input()
            };
            assert!(!trah_energy_difference_at_risk(large));
            let direct = trah_step_acceptance(large);
            let wrapped = trah_step_acceptance_with_difference(large, None);
            assert_eq!(direct.actual_reduction, wrapped.actual_reduction);
            assert_eq!(direct.ratio, wrapped.ratio);
            assert_eq!(direct.accept, wrapped.accept);
            assert!(direct.accept);
            assert_eq!(direct.next_trust_radius, large.trust_radius);
            let overflow = trah_step_acceptance(TrahStepAcceptanceInput {
                previous_energy: 1.0,
                trial_energy: 0.0,
                predicted_reduction: f64::MIN_POSITIVE * f64::EPSILON,
                trust_radius_hit: true,
                ..input()
            });
            assert!(overflow.accept && overflow.ratio == f64::INFINITY);
            assert!(overflow.next_trust_radius > input().trust_radius);
        }
        // Model-quality ambiguity shrinks or holds the radius instead of rejecting.
        {
            let settings = TrahStepAcceptanceInput {
                predicted_reduction: 1.0,
                trust_radius_hit: true,
                ..input()
            };
            let estimate = DensityEnergyDifference {
                delta: -TRAH_POOR_MODEL_RATIO,
                uncertainty: 0.01,
                status: DensityEnergyDifferenceStatus::Resolved,
                evaluations: 17,
            };
            let poor = trah_step_acceptance_with_difference(settings, Some(estimate));
            assert!(poor.accept);
            assert!(poor.next_trust_radius < settings.trust_radius);
            let good = trah_step_acceptance_with_difference(
                settings,
                Some(DensityEnergyDifference {
                    delta: -TRAH_GOOD_MODEL_RATIO,
                    ..estimate
                }),
            );
            assert!(good.accept);
            assert_eq!(good.next_trust_radius, settings.trust_radius);
            // Model-quality ambiguity is conservative radius control, not automatic rejection.
            // Acceptance ambiguity remains rejected by the lower-bound acceptance threshold.
        }
    }
}
