use crate::basis::BasisSet;
use crate::container::InteractionList;
use crate::coulomb::{EffectiveCoulomb, ThirdOrderInteraction};
use crate::disp::r#type::DispersionType;
use crate::scf::info::{PotentialInfo, Resolution};
use crate::scf::mixer::Mixer;
use crate::spin::SpinPolarization;
use crate::wavefunction::Wavefunction;
#[cfg(test)]
use ndarray::Array1;

pub(crate) fn active_mixer_info(
    coulomb: Option<&EffectiveCoulomb>,
    third_order: Option<&ThirdOrderInteraction>,
    spin_polarization: Option<&SpinPolarization>,
    dispersion: Option<&dyn DispersionType>,
    interactions: Option<&InteractionList>,
) -> PotentialInfo {
    let mut info = PotentialInfo::default();
    if let Some(model) = coulomb {
        info = info.max(model.variable_info());
    }
    if let Some(model) = third_order {
        info = info.max(model.variable_info());
    }
    if let Some(model) = spin_polarization {
        info = info.max(model.variable_info());
    }
    if let Some(model) = dispersion {
        info = info.max(model.variable_info());
    }
    if let Some(models) = interactions {
        info = info.max(models.variable_info());
    }
    info
}

pub(crate) fn mixer_dimension(basis: &BasisSet, nat: usize, info: PotentialInfo) -> usize {
    let mut ndim = 0usize;
    match info.charge {
        Resolution::AtomResolved => ndim += nat,
        Resolution::ShellResolved => ndim += basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => {}
    }
    if info.dipole == Resolution::AtomResolved {
        ndim += 3 * nat;
    }
    if info.quadrupole == Resolution::AtomResolved {
        ndim += 6 * nat;
    }
    ndim
}

#[cfg(test)]
pub(crate) fn mixed_state_len(
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> usize {
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);
    let nspin = wfn.nspin.max(1);
    nspin * per_spin
}

pub(crate) fn mixer_set_from_wfn(
    mixer: &mut dyn Mixer,
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    for_each_mixed_state_segment(wfn, basis, nat, info, |offset, values| {
        mixer.set_segment(offset, values);
    });
}

pub(crate) fn mixer_diff_from_wfn(
    mixer: &mut dyn Mixer,
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    for_each_mixed_state_segment(wfn, basis, nat, info, |offset, values| {
        mixer.diff_segment(offset, values);
    });
    mixer.finalize_diff();
}

pub(crate) fn mixer_get_into_wfn(
    mixer: &dyn Mixer,
    wfn: &mut Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    write_mixed_state_segments(wfn, basis, nat, info, |offset, values| {
        mixer.write_segment(offset, values);
    });
}

pub(crate) fn for_each_mixed_state_segment<F>(
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mut visit: F,
) where
    F: FnMut(usize, &[f64]),
{
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);
    let nspin = wfn.nspin.max(1);

    for ispin in 0..nspin {
        let base = ispin * per_spin;
        let mut off = base;
        match info.charge {
            Resolution::AtomResolved => {
                if let Some(qat) = wfn.qat.get(ispin).and_then(|q| q.as_slice()) {
                    visit(off, qat);
                }
                off += charge_dim;
            }
            Resolution::ShellResolved => {
                if let Some(qsh) = wfn.qsh.get(ispin).and_then(|q| q.as_slice()) {
                    visit(off, qsh);
                }
                off += charge_dim;
            }
            Resolution::NotUsed | Resolution::OrbitalResolved => {}
        }

        if dipole_dim > 0 {
            if let Some(dpat) = wfn.dpat.get(ispin).and_then(|d| d.as_slice()) {
                visit(off, dpat);
            }
            off += dipole_dim;
        }

        if quadrupole_dim > 0 {
            if let Some(qpat) = wfn.qpat.get(ispin).and_then(|q| q.as_slice()) {
                visit(off, qpat);
            }
        }
    }
}

pub(crate) fn write_mixed_state_segments<F>(
    wfn: &mut Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mut write: F,
) where
    F: FnMut(usize, &mut [f64]),
{
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);
    let nspin = wfn.nspin.max(1);
    let shell_resolved = info.charge == Resolution::ShellResolved;

    for ispin in 0..nspin {
        let base = ispin * per_spin;
        let mut off = base;
        match info.charge {
            Resolution::AtomResolved => {
                if let Some(qat) = wfn.qat.get_mut(ispin).and_then(|q| q.as_slice_mut()) {
                    write(off, qat);
                }
                off += charge_dim;
            }
            Resolution::ShellResolved => {
                if let Some(qsh) = wfn.qsh.get_mut(ispin).and_then(|q| q.as_slice_mut()) {
                    write(off, qsh);
                }
                off += charge_dim;
            }
            Resolution::NotUsed | Resolution::OrbitalResolved => {}
        }

        if dipole_dim > 0 {
            if let Some(dpat) = wfn.dpat.get_mut(ispin).and_then(|d| d.as_slice_mut()) {
                write(off, dpat);
            }
            off += dipole_dim;
        }

        if quadrupole_dim > 0 {
            if let Some(qpat) = wfn.qpat.get_mut(ispin).and_then(|q| q.as_slice_mut()) {
                write(off, qpat);
            }
        }
    }

    if shell_resolved {
        recompute_atomic_charges_from_shell(wfn, basis);
    }
}

#[cfg(test)]
pub(crate) fn pack_mixed_state_into(
    mixed: &mut Array1<f64>,
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);
    let nspin = wfn.nspin.max(1);
    debug_assert_eq!(mixed.len(), nspin * per_spin);
    mixed.fill(0.0);

    for ispin in 0..nspin {
        let base = ispin * per_spin;
        let mut off = base;
        match info.charge {
            Resolution::AtomResolved => {
                if let Some(qat) = wfn.qat.get(ispin) {
                    let ncopy = charge_dim.min(qat.len());
                    for iat in 0..ncopy {
                        mixed[off + iat] = qat[iat];
                    }
                }
                off += charge_dim;
            }
            Resolution::ShellResolved => {
                if let Some(qsh) = wfn.qsh.get(ispin) {
                    let ncopy = charge_dim.min(qsh.len());
                    for ish in 0..ncopy {
                        mixed[off + ish] = qsh[ish];
                    }
                }
                off += charge_dim;
            }
            Resolution::NotUsed | Resolution::OrbitalResolved => {}
        }

        if dipole_dim > 0 {
            if let Some(dpat) = wfn.dpat.get(ispin) {
                let ncomp = 3.min(dpat.nrows());
                let nat_eff = nat.min(dpat.ncols());
                for ic in 0..ncomp {
                    for iat in 0..nat_eff {
                        mixed[off + ic * nat + iat] = dpat[[ic, iat]];
                    }
                }
            }
            off += dipole_dim;
        }

        if quadrupole_dim > 0 {
            if let Some(qpat) = wfn.qpat.get(ispin) {
                let ncomp = 6.min(qpat.nrows());
                let nat_eff = nat.min(qpat.ncols());
                for ic in 0..ncomp {
                    for iat in 0..nat_eff {
                        mixed[off + ic * nat + iat] = qpat[[ic, iat]];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn pack_mixed_state(
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> Array1<f64> {
    let mut mixed = Array1::zeros(mixed_state_len(wfn, basis, nat, info));
    pack_mixed_state_into(&mut mixed, wfn, basis, nat, info);
    mixed
}

#[cfg(test)]
pub(crate) fn unpack_mixed_state(
    wfn: &mut Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mixed: &Array1<f64>,
) {
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);

    match info.charge {
        Resolution::AtomResolved => {
            for ispin in 0..wfn.qat.len() {
                if let Some(qat) = wfn.qat.get_mut(ispin) {
                    qat.fill(0.0);
                    let base = ispin * per_spin;
                    if base >= mixed.len() {
                        continue;
                    }
                    let ncopy = charge_dim.min(qat.len()).min(mixed.len() - base);
                    for iat in 0..ncopy {
                        qat[iat] = mixed[base + iat];
                    }
                }
            }
        }
        Resolution::ShellResolved => {
            for ispin in 0..wfn.qsh.len() {
                if let Some(qsh) = wfn.qsh.get_mut(ispin) {
                    qsh.fill(0.0);
                    let base = ispin * per_spin;
                    if base >= mixed.len() {
                        continue;
                    }
                    let ncopy = charge_dim.min(qsh.len()).min(mixed.len() - base);
                    for ish in 0..ncopy {
                        qsh[ish] = mixed[base + ish];
                    }
                }
            }
            recompute_atomic_charges_from_shell(wfn, basis);
        }
        Resolution::NotUsed | Resolution::OrbitalResolved => {}
    }

    for ispin in 0..wfn.dpat.len() {
        let base = ispin * per_spin;
        let mut off = base + charge_dim;
        if let Some(d) = wfn.dpat.get_mut(ispin) {
            d.fill(0.0);
            if dipole_dim > 0 {
                let ncomp = 3.min(d.nrows());
                let nat_eff = nat.min(d.ncols());
                let ncopy = mixed.len().saturating_sub(off);
                for ic in 0..ncomp {
                    for iat in 0..nat_eff {
                        let idx = ic * nat + iat;
                        if idx < ncopy {
                            d[[ic, iat]] = mixed[off + idx];
                        }
                    }
                }
            }
        }
        off += dipole_dim;

        if let Some(q) = wfn.qpat.get_mut(ispin) {
            q.fill(0.0);
            if quadrupole_dim > 0 {
                let ncomp = 6.min(q.nrows());
                let nat_eff = nat.min(q.ncols());
                let ncopy = mixed.len().saturating_sub(off);
                for ic in 0..ncomp {
                    for iat in 0..nat_eff {
                        let idx = ic * nat + iat;
                        if idx < ncopy {
                            q[[ic, iat]] = mixed[off + idx];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::scf::info::{PotentialInfo, Resolution};
    use crate::wavefunction::Wavefunction;
    use mctc::io::Element;
    use nalgebra::Point3;
    use ndarray::Array1;

    #[test]
    fn test_pack_unpack_mixed_state_roundtrips_all_spin_channels() {
        let structure = mctc::io::Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nat = structure.natoms;

        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 2);
        wfn.qsh[0] = Array1::from_vec(vec![0.2, 0.4]);
        wfn.qsh[1] = Array1::from_vec(vec![-0.6, 0.2]);
        wfn.dpat[0][[0, 0]] = 0.1;
        wfn.dpat[0][[2, 1]] = 0.3;
        wfn.dpat[1][[0, 0]] = -0.4;
        wfn.dpat[1][[1, 1]] = 0.2;
        wfn.qpat[0][[0, 0]] = 0.5;
        wfn.qpat[0][[5, 1]] = -0.1;
        wfn.qpat[1][[1, 0]] = -0.7;
        wfn.qpat[1][[4, 1]] = 0.6;
        recompute_atomic_charges_from_shell(&mut wfn, &basis);

        let info = PotentialInfo::shell_resolved()
            .with_dipole(Resolution::AtomResolved)
            .with_quadrupole(Resolution::AtomResolved);
        let mixed = pack_mixed_state(&wfn, &basis, nat, info);
        assert_eq!(mixed.len(), wfn.nspin * (basis.nsh() + 9 * nat));

        let mut restored = Wavefunction::new(&basis, &structure).unwrap();
        restored.initialize_occupation(2, 2);
        unpack_mixed_state(&mut restored, &basis, nat, info, &mixed);

        assert_eq!(restored.qsh[0], wfn.qsh[0]);
        assert_eq!(restored.qsh[1], wfn.qsh[1]);
        assert_eq!(restored.qat[0], wfn.qat[0]);
        assert_eq!(restored.qat[1], wfn.qat[1]);
        assert_eq!(restored.dpat[0], wfn.dpat[0]);
        assert_eq!(restored.dpat[1], wfn.dpat[1]);
        assert_eq!(restored.qpat[0], wfn.qpat[0]);
        assert_eq!(restored.qpat[1], wfn.qpat[1]);
    }

    #[test]
    fn test_pack_unpack_mixed_state_atom_charge_only_uses_qat() {
        let structure = mctc::io::Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 1);
        wfn.qat[0] = Array1::from_vec(vec![0.25, -0.25]);
        wfn.qsh[0] = Array1::from_vec(vec![9.0, 9.0]);

        let info = PotentialInfo::atom_resolved();
        let mixed = pack_mixed_state(&wfn, &basis, structure.natoms, info);
        assert_eq!(mixed.len(), structure.natoms);
        assert_eq!(mixed[0], 0.25);
        assert_eq!(mixed[1], -0.25);

        let mut restored = Wavefunction::new(&basis, &structure).unwrap();
        restored.initialize_occupation(2, 1);
        unpack_mixed_state(&mut restored, &basis, structure.natoms, info, &mixed);

        assert_eq!(restored.qat[0], wfn.qat[0]);
        assert!(restored.qsh[0].iter().all(|v| v.abs() < 1.0e-12));
    }

    #[test]
    fn test_mixer_dimension_matches_tblite_channel_layout() {
        let structure = mctc::io::Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nat = structure.natoms;

        assert_eq!(
            mixer_dimension(&basis, nat, PotentialInfo::atom_resolved()),
            nat
        );
        assert_eq!(
            mixer_dimension(&basis, nat, PotentialInfo::shell_resolved()),
            basis.nsh()
        );
        assert_eq!(
            mixer_dimension(
                &basis,
                nat,
                PotentialInfo::shell_resolved()
                    .with_dipole(Resolution::AtomResolved)
                    .with_quadrupole(Resolution::AtomResolved),
            ),
            basis.nsh() + 9 * nat
        );
    }
}

pub(crate) fn recompute_atomic_charges_from_shell(wfn: &mut Wavefunction, basis: &BasisSet) {
    if wfn.qsh.is_empty() || wfn.qat.is_empty() {
        return;
    }

    let nspin = wfn.nspin.min(wfn.qat.len()).min(wfn.qsh.len());
    for ispin in 0..wfn.qat.len() {
        if let Some(qat) = wfn.qat.get_mut(ispin) {
            qat.fill(0.0);
            if ispin >= nspin {
                continue;
            }
            let Some(qsh) = wfn.qsh.get(ispin) else {
                continue;
            };
            let nsh = basis.sh2at.len().min(qsh.len());
            for ish in 0..nsh {
                let iat = basis.sh2at[ish];
                if iat < qat.len() {
                    qat[iat] += qsh[ish];
                }
            }
        }
    }
}
