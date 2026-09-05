// Mixer construction, eigensolver range selection, occupation, gap, and level-shift policy.
// Included into scf::driver to retain private zero-cost boundaries.

fn build_mixer(settings: &MixerSettings, mixer_dim: usize) -> Box<dyn Mixer> {
    match settings {
        MixerSettings::None => Box::new(LinearMixer::new(mixer_dim, 1.0)),
        MixerSettings::Linear { alpha } => Box::new(LinearMixer::new(mixer_dim, *alpha)),
        MixerSettings::Broyden { memory, damping } => {
            Box::new(BroydenMixer::new(mixer_dim, *memory, *damping))
        }
        MixerSettings::AdaptiveBroyden {
            memory,
            damping,
            min_damping,
            max_damping,
            growth,
            shrink,
        } => Box::new(AdaptiveBroydenMixer::new(
            mixer_dim,
            *memory,
            *damping,
            *min_damping,
            *max_damping,
            *growth,
            *shrink,
        )),
        MixerSettings::Pulay {
            max_vectors,
            damping,
        } => Box::new(PulayMixer::new(mixer_dim, *max_vectors, *damping)),
        MixerSettings::Auto { memory, damping } => {
            let memory = BroydenMixer::cache_resident_auto_memory_limit(mixer_dim, *memory);
            Box::new(BroydenMixer::new(mixer_dim, memory, *damping))
        }
    }
}

fn range_i_nocc_target(wfn: &ElectronicState, ispin: usize) -> f64 {
    assert_eq!(
        wfn.nel.len(),
        2,
        "SCF range solver needs alpha and beta electron counts"
    );
    if wfn.nspin == 1 {
        wfn.nel[0].max(wfn.nel[1])
    } else {
        assert!(ispin < 2, "SCF spin index is out of range");
        wfn.nel[ispin]
    }
}

fn range_i_initial_iu(
    target: f64,
    temperature: f64,
    ncols: usize,
    eigensolver: ScfEigensolver,
) -> usize {
    let occupied = target.ceil().max(1.0) as usize;
    let frontier = if temperature > 0.0 {
        eigensolver.thermal_vector_frontier()
    } else if matches!(eigensolver, ScfEigensolver::Sygvd) {
        0
    } else {
        2
    };
    occupied.saturating_add(frontier).min(ncols).max(1)
}

fn range_i_grow_iu(target: f64, current: usize, ncols: usize) -> usize {
    let occupied = target.ceil().max(1.0) as usize;
    let frontier = current.saturating_sub(occupied).max(16);
    current.saturating_add(frontier).min(ncols)
}

fn range_i_boundary_focc(
    target: f64,
    temperature: f64,
    eigenvalues: &Array1<f64>,
    iu: usize,
    ncols: usize,
) -> Option<f64> {
    if temperature <= 0.0 || iu == 0 || iu >= ncols || eigenvalues.len() < ncols {
        return None;
    }
    get_fermi_occupation_at(target, temperature, eigenvalues, iu - 1)
}

fn range_i_boundary_active(
    target: f64,
    temperature: f64,
    eigenvalues: &Array1<f64>,
    iu: usize,
    ncols: usize,
) -> bool {
    range_i_boundary_focc(target, temperature, eigenvalues, iu, ncols)
        .map(|occ| !occ.is_finite() || occ.abs() > OCC_TAIL_CUTOFF)
        .unwrap_or(false)
}

fn scale_half_exposed_unrestricted_solver_eigenvalues(
    eigenvalues: &mut Array1<f64>,
    half_exposed_unrestricted_fock: bool,
) {
    if half_exposed_unrestricted_fock {
        eigenvalues.mapv_inplace(|value| 2.0 * value);
    }
}

fn resolve_auto_mixer(
    settings: &MixerSettings,
    mixer_dim: usize,
    use_generic_state_mixer: bool,
) -> MixerSettings {
    match settings {
        MixerSettings::Auto { memory, damping } => {
            if use_generic_state_mixer {
                MixerSettings::Broyden {
                    memory: BroydenMixer::cache_resident_auto_memory_limit(mixer_dim, *memory),
                    damping: *damping,
                }
            } else {
                MixerSettings::None
            }
        }
        other => other.clone(),
    }
}

fn wavefunction_min_homo_lumo_gap(wfn: &ElectronicState) -> Option<f64> {
    assert_eq!(
        wfn.nel.len(),
        2,
        "SCF gap analysis needs alpha and beta electron counts"
    );
    assert!(
        wfn.emo.len() >= wfn.nspin,
        "SCF gap analysis is missing an orbital-energy channel"
    );
    let mut gap: Option<f64> = None;
    for ispin in 0..wfn.nspin {
        let energies = &wfn.emo[ispin];
        let nel = if wfn.nspin == 1 {
            0.5 * wfn.nel.iter().sum::<f64>()
        } else {
            wfn.nel[ispin]
        };
        let nocc = nel.ceil() as usize;
        if nocc == 0 || nocc >= energies.len() {
            continue;
        }
        let candidate = energies[nocc] - energies[nocc - 1];
        if candidate.is_finite() && candidate >= 0.0 {
            gap = Some(gap.map_or(candidate, |old| old.min(candidate)));
        }
    }
    gap
}

fn apply_virtual_level_shift(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    previous_coeff: &Array2<f64>,
    previous_occ: &[f64],
    shift: f64,
) {
    if shift <= 0.0 {
        return;
    }
    assert_eq!(
        fock.dim(),
        overlap.dim(),
        "level-shift Fock and overlap shape mismatch"
    );
    assert_eq!(
        previous_coeff.nrows(),
        overlap.nrows(),
        "level-shift coefficient row count mismatch"
    );
    assert_eq!(
        previous_coeff.ncols(),
        previous_occ.len(),
        "level-shift occupation length mismatch"
    );
    let nao = fock.nrows();
    let norb = previous_coeff.ncols();
    if norb == 0 {
        return;
    }
    let sc = overlap.dot(previous_coeff);
    for iorb in 0..norb {
        let occ = previous_occ[iorb].clamp(0.0, 2.0);
        let virtual_weight = (1.0 - 0.5 * occ).clamp(0.0, 1.0);
        if virtual_weight <= 1.0e-12 {
            continue;
        }
        let scale = shift * virtual_weight;
        for mu in 0..nao {
            let left = sc[[mu, iorb]] * scale;
            if left.abs() <= 0.0 {
                continue;
            }
            for nu in 0..nao {
                fock[[mu, nu]] += left * sc[[nu, iorb]];
            }
        }
    }
}

fn previous_occupation_for_logical_spin(wfn: &ElectronicState, ispin: usize) -> Option<Vec<f64>> {
    if wfn.nspin == 1 {
        let alpha = wfn.focc.first()?;
        let beta = wfn.focc.get(1)?;
        if alpha.len() != beta.len() {
            return None;
        }
        Some(alpha.iter().zip(beta.iter()).map(|(a, b)| a + b).collect())
    } else {
        wfn.focc
            .get(ispin)
            .map(|occ| occ.iter().map(|value| 2.0 * value).collect())
    }
}
