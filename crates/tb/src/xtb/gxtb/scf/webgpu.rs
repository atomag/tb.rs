use super::super::charge::Expansion;
use super::super::multipole::Electrostatics;
use super::super::spin::Polarization;
use crate::error::{Error, Result};
use crate::scf::f32_native::{
    GxtbAesDampingF32, GxtbAesWeightsF32, GxtbFirstOrderSwitchF32, GxtbOneElectronResident,
    WebGpuContext,
};
use crate::scf::model::ScfMethodInput;
use ndarray::Array2;
use crate::xtb::gxtb_xtb_param_data as table;

// Keep the original shell sum for public restart data. Only electron counting
// uses the integer neutral valence of each element.
pub(crate) const ATOMIC_REFERENCE: [f64; table::MAX_ELEM] = {
    let mut atoms = [0.0; table::MAX_ELEM];
    let mut z = 0;
    while z < table::MAX_ELEM {
        let mut shell = 0;
        while shell < table::NSHELL[z] {
            atoms[z] += table::H0_REFERENCE_OCC[z][shell];
            shell += 1;
        }
        z += 1;
    }
    atoms
};

const VALENCE: [usize; table::MAX_ELEM] = {
    let mut values = [0; table::MAX_ELEM];
    let mut z = 0;
    while z < table::MAX_ELEM {
        values[z] = (ATOMIC_REFERENCE[z] + 0.5) as usize;
        z += 1;
    }
    values
};

pub(crate) fn molecular_valence(structure: &mctc::io::Structure) -> Result<usize> {
    let invalid = || Error::InvalidInput("invalid molecular electron count".into());
    let mut neutral = 0usize;
    for element in &structure.elements {
        let k = super::super::support::xtb_element_index(usize::from(element.atomic_number()))
            .ok_or_else(invalid)?;
        neutral = neutral.checked_add(VALENCE[k]).ok_or_else(invalid)?;
    }
    Ok(neutral)
}

pub(crate) fn molecular_electron_count(structure: &mctc::io::Structure) -> Result<usize> {
    let invalid = || Error::InvalidInput("invalid molecular electron count".into());
    let q = structure.total_charge;
    if !q.is_finite() { return Err(invalid()); }
    let bits = q.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    // Below half the spacing immediately below 1, the first nonzero
    // valence absorbs the entire charge. This includes neutral molecules.
    if exponent < -54 {
        return molecular_valence(structure);
    }
    // Above the u64 range, no atomic valence can change the packed value.
    // A signed sentinel preserves both the final clamp and usize saturation.
    let mut fraction = (52 - exponent).max(0) as u32;
    let significand = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
    let magnitude = if exponent >= 64 {
        1i128 << 64
    } else {
        i128::from(significand) << (exponent - 52).max(0)
    };
    let mut occupation = if q.is_sign_negative() { magnitude } else { -magnitude };
    for element in &structure.elements {
        let k = super::super::support::xtb_element_index(usize::from(element.atomic_number()))
            .ok_or_else(invalid)?;
        // Match reference_electron_occupation in atom order. Each sum rounds
        // to 53 significant bits, with ties to even. The signed shift gives
        // the lower neighbor even before a positive charge is neutralized.
        occupation += (VALENCE[k] as i128) << fraction;
        let discard = (128 - occupation.unsigned_abs().leading_zeros()).saturating_sub(53);
        if discard != 0 {
            let lower = occupation >> discard;
            let half = 1i128 << (discard - 1);
            let rest = occupation & (2 * half - 1);
            let rounded = lower + i128::from(rest > half || rest == half && lower & 1 != 0);
            let removed = discard.min(fraction);
            occupation = rounded << (discard - removed);
            fraction -= removed;
        }
    }
    // Only the final conversion to a nonnegative count rounds halves up.
    if occupation <= 0 { return Ok(0); }
    let half = (1i128 << fraction) >> 1;
    Ok(((occupation + half) >> fraction).min(usize::MAX as i128) as usize)
}

/// Pack table entries only. The device combines shell constants and evaluates all CN laws.
pub(crate) fn ensure_finite_potential_resident(
    context: &WebGpuContext,
    input: ScfMethodInput<'_>,
    one: &GxtbOneElectronResident,
    quadratic: Option<&Array2<f64>>,
) -> Result<bool> {
    use super::super::support::{shell_angular_from_ao_count, vdw_pair_radius, xtb_element_index};
    ensure_finite_structure(input)?;
    // A device restart can retain the magnetic channel without host shell charges.
    let spin = match input.wavefunction.nspin {
        1 => false,
        2 => true,
        _ => return Err(Error::InvalidInput("invalid molecular potential spin count".into())),
    };
    let basis = input.basis;
    let n = input.structure.natoms;
    let s = basis.nsh;
    if n == 0 || s == 0 || input.structure.elements.len() != n || basis.sh2at.len() != s
        || basis.ish_at.len() != n || basis.nsh_at.len() != n || basis.nao_sh.len() != s
        || one.nao != basis.nao() || quadratic.is_some_and(|q| q.dim() != (n, n))
    {
        return Err(Error::InvalidInput("invalid molecular potential dimensions".into()));
    }
    if context.finite_potential_matches(one, n, s, spin, quadratic) {
        return Ok(spin);
    }
    let index = |v| u32::try_from(v)
        .map_err(|_| Error::InvalidInput("molecular potential table exceeds u32".into()));
    let mut species = Vec::new();
    let mut types = [None; table::MAX_ELEM];
    let mut values = Vec::new();
    let mut laws = Vec::with_capacity(2 * n + 3 * s);
    let mut next = 0;
    for (atom, element) in input.structure.elements.iter().enumerate() {
        let z = usize::from(element.atomic_number());
        let k = xtb_element_index(z)
            .ok_or_else(|| Error::InvalidInput("missing molecular potential element".into()))?;
        let first = basis.ish_at[atom];
        let count = basis.nsh_at[atom];
        if first != next || count == 0 || count > table::NSHELL[k] || count > s - next
            || basis.sh2at[first..first + count].iter().any(|&a| a != atom)
        {
            return Err(Error::InvalidInput("invalid molecular potential shell map".into()));
        }
        next += count;
        let kind = *types[k].get_or_insert_with(|| {
            species.push(z);
            species.len() - 1
        });
        laws.push([index(first)?, index(count)?, index(kind)?, index(values.len())?]);
        laws.push([table::AES_DIPOLE_SCALE[k] as f32, table::REP_RVDW_SCALE[k] as f32,
                   table::WLL_SCALE[k] as f32, 0.0].map(f32::to_bits));
        if spin {
            let angular = |i| shell_angular_from_ao_count(basis.nao_sh[i], i, "spin");
            for i in first..next {
                for j in first..next {
                    let w = super::super::spin::gxtb_wb97mv_spin_constant(z, angular(i)?, angular(j)?)
                        .ok_or_else(|| Error::InvalidInput("missing molecular spin constant".into()))?;
                    values.push(w as f32);
                }
            }
        }
    }
    if next != s {
        return Err(Error::InvalidInput("incomplete molecular potential shell map".into()));
    }
    for (i, &atom) in basis.sh2at.iter().enumerate() {
        let k = usize::from(input.structure.elements[atom].atomic_number()) - 1;
        let l = i - basis.ish_at[atom];
        laws.extend(WebGpuContext::finite_shell_laws(k, l));
    }
    let radii = index(values.len())?;
    for (i, &z) in species.iter().enumerate() {
        for &other in &species[..=i] {
            values.push(vdw_pair_radius(z, other, "AES")? as f32);
        }
    }
    let extra = index(values.len())?;
    if let Some(kernel) = quadratic {
        values.extend(kernel.iter().map(|&v| v as f32));
    }
    index(values.len())?;
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput("nonfinite molecular potential input".into()));
    }
    context.prepare_finite_potential(
        one, n, &u32_vec(basis.sh2at.iter().copied(), "shell owner")?, spin,
        &laws, &values, radii, extra, quadratic,
    )?;
    Ok(spin)
}

fn f32_vec(values: impl IntoIterator<Item = f64>) -> Vec<f32> {
    values.into_iter().map(|value| value as f32).collect()
}

fn u32_vec(values: impl IntoIterator<Item = usize>, label: &str) -> Result<Vec<u32>> {
    values
        .into_iter()
        .map(|value| {
            u32::try_from(value)
                .map_err(|_| Error::InvalidInput(format!("{label} index exceeds u32")))
        })
        .collect()
}

fn ensure_finite_structure(input: ScfMethodInput<'_>) -> Result<()> {
    if input.structure.periodic != mctc::io::PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "native-f32 WebGPU g-xTB potential currently supports finite structures only"
                .to_string(),
        ));
    }
    Ok(())
}

fn hash_structure_and_slice(
    structure: &mctc::io::Structure,
    extra_f64: &[f64],
    extra_u64: &[u64],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    structure.natoms.hash(&mut hasher);
    structure.elements.hash(&mut hasher);
    for position in &structure.positions {
        position.x.to_bits().hash(&mut hasher);
        position.y.to_bits().hash(&mut hasher);
        position.z.to_bits().hash(&mut hasher);
    }
    if let Some(lattice) = structure.lattice.as_ref() {
        for value in lattice.vectors.iter() {
            value.to_bits().hash(&mut hasher);
        }
    }
    for &value in extra_f64 {
        value.to_bits().hash(&mut hasher);
    }
    for &value in extra_u64 {
        value.hash(&mut hasher);
    }
    hasher.finish()
}

/// Lift E = 1/2 Q^T G Q to the existing resident shell-charge quadratic.
/// Q_A = sum_{s on A} q_s, so this changes neither its energy nor AO potential.
pub(crate) fn ensure_potential_resident_with_quadratic(
    context: &WebGpuContext,
    aes: &Electrostatics,
    shell_tb: &mut Expansion,
    spin: &Polarization,
    input: ScfMethodInput<'_>,
    one:Option<&crate::scf::f32_native::GxtbOneElectronResident>,
    quadratic: Option<&Array2<f64>>,
) -> Result<bool> {
    let one = one.ok_or_else(|| Error::InvalidInput("resident TB needs one-electron buffers".into()))?;
    if input.structure.periodic != mctc::io::PeriodicBoundary::Bulk {
        return ensure_finite_potential_resident(context, input, one, quadratic);
    }
    let third_active = true;
    let spin_active = input.wavefunction.nspin > 1 && input.wavefunction.qsh.len() > 1;
    let nat = input.structure.natoms;
    if quadratic.is_some() {
        return Err(Error::InvalidInput("resident atomic charge quadratics require a finite molecule".into()));
    }
    let signature = hash_structure_and_slice(
        input.structure,
        shell_tb
            .first_order()
            .onsite_chemical_potential()
            .as_slice()
            .unwrap_or(&[]),
        &[
            input.basis.nsh as u64,
            u64::from(third_active),
            u64::from(spin_active),
        ],
    );
    if context.gxtb_potential_resident_matches(
        signature,
        input.basis.nsh,
        nat,
        third_active,
        spin_active,
    ) && context.gxtb_potential_quadratic_matches(quadratic) {
        return Ok(spin_active);
    }

    let shell_to_atom = u32_vec(input.basis.sh2at.iter().copied(), "shell-to-atom")?;
    let onsite = shell_tb
        .first_order()
        .onsite_chemical_potential()
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();
    let shell_hardness = {
        let hardness_table = shell_tb.second_order().shell_hardness();
        (0..input.basis.nsh)
            .map(|shell| {
                let atom = input.basis.sh2at[shell];
                let local = shell - input.basis.ish_at[atom];
                hardness_table[[local, atom]] as f32
            })
            .collect::<Vec<_>>()
    };
    let tb = {
        let reference_shell_charge = shell_tb
            .first_order()
            .reference_shell_charge()
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let charge = &shell_tb.second_order().effective_coulomb().charge;
        context.resident_tb_plan(
            input.structure,
            input.basis,
            &shell_hardness,
            &reference_shell_charge,
            charge.rcut as f32,
            charge.hubbard_screening.unwrap_or(0.0) as f32,
            shell_tb.translations(),
            one,
        )?
    };
    let third_gamma = third_active.then(|| {
        f32_vec(
            shell_tb
                .third_order()
                .shell_hubbard_derivatives()
                .iter()
                .copied(),
        )
    });
    let fourth_derivative = f32_vec(
        shell_tb
            .fourth_order()
            .shell_hubbard_derivatives(input.basis)?
            .iter()
            .copied(),
    );
    let spin_matrix = if spin_active {
        let nsh = input.basis.nsh;
        let mut matrix = vec![0.0_f32; nsh * nsh];
        for atom in 0..nat {
            let Some(wll) = spin.atom_wll(atom) else {
                continue;
            };
            let start = input.basis.ish_at[atom];
            for row in 0..wll.nrows() {
                for col in 0..wll.ncols() {
                    matrix[(start + row) * nsh + start + col] = wll[[row, col]] as f32;
                }
            }
        }
        Some(matrix)
    } else {
        None
    };
    let positions = input
        .structure
        .positions
        .iter()
        .map(|position| [position.x as f32, position.y as f32, position.z as f32])
        .collect::<Vec<_>>();
    let dipole_response = f32_vec(aes.dipole_response_scales().iter().copied());
    let reference_distances = f32_vec(aes.reference_distances().iter().copied());
    let d = aes.damping_parameters();
    let w = aes.fock_term_weights();
    let damping_f32 = GxtbAesDampingF32 {
        amplitudes: [d.k3 as f32, d.k5 as f32, d.k7 as f32, d.k9 as f32],
        slopes: [d.k3s as f32, d.k5s as f32, d.k7s as f32, d.k9s as f32],
    };
    let weights_f32 = GxtbAesWeightsF32 {
        charge_dipole: w.charge_dipole as f32,
        dipole_dipole: w.dipole_dipole as f32,
        charge_quadrupole: w.charge_quadrupole as f32,
        dipole_quadrupole: w.dipole_quadrupole as f32,
        quadrupole_quadrupole: w.quadrupole_quadrupole as f32,
    };
    context.prepare_gxtb_potential_resident_f32(
        signature,
        &shell_to_atom,
        &onsite,
        &[],
        GxtbFirstOrderSwitchF32::default(),
        &[],
        Some((&tb.output, tb.offsets[0], tb.offsets[1], tb.offsets[2])),
        third_gamma.as_deref(),
        None,
        &fourth_derivative,
        spin_matrix.as_deref(),
        &positions,
        &dipole_response,
        &reference_distances,
        damping_f32,
        weights_f32,
    )?;
    context.retain_gxtb_potential_quadratic(quadratic)?;
    context.install_periodic_potential(
        input.structure, &reference_distances, &dipole_response,
        damping_f32, weights_f32, input.basis, one, tb,
    )?;
    Ok(spin_active)
}
