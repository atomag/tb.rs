use crate::basis::BasisSet;
use crate::container::InteractionList;
use crate::coulomb::{EffectiveCoulomb, ThirdOrderInteraction};
use crate::disp::D4Dispersion;
use crate::electronic::ElectronicState;
use crate::scf::info::{PotentialInfo, Resolution};
use crate::scf::mixer::Mixer;
use crate::spin::SpinPolarization;
use ndarray::{s, Array1};

pub(crate) fn active_mixer_info(
    coulomb: Option<&EffectiveCoulomb>,
    third_order: Option<&ThirdOrderInteraction>,
    spin_polarization: Option<&SpinPolarization>,
    dispersion: Option<&D4Dispersion>,
    interactions: Option<&InteractionList>,
    shell_tb_active: bool,
    atom_multipole_active: bool,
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
    if shell_tb_active {
        info = info.max(PotentialInfo::shell_resolved());
    }
    if atom_multipole_active {
        info = info.max(
            PotentialInfo::atom_resolved()
                .with_dipole(Resolution::AtomResolved)
                .with_quadrupole(Resolution::AtomResolved),
        );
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

pub(crate) fn mixed_state_len(
    wfn: &ElectronicState,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> usize {
    mixed_state_layout(basis, nat, info, wfn.nspin.max(1)).len()
}

pub(crate) fn mixed_state_vector_from_wfn(
    wfn: &ElectronicState,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> Array1<f64> {
    let mut vector = Array1::<f64>::zeros(mixed_state_len(wfn, basis, nat, info));
    for_each_mixed_state_segment(wfn, basis, nat, info, |offset, values| {
        let end = offset + values.len();
        assert!(
            end <= vector.len(),
            "mixed-state segment exceeds its layout"
        );
        for (slot, value) in vector
            .slice_mut(s![offset..end])
            .iter_mut()
            .zip(values.iter().copied())
        {
            *slot = value;
        }
    });
    vector
}

pub(crate) fn mixer_set_from_wfn(
    mixer: &mut dyn Mixer,
    wfn: &ElectronicState,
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
    wfn: &ElectronicState,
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
    wfn: &mut ElectronicState,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    write_mixed_state_segments(wfn, basis, nat, info, |offset, values| {
        mixer.write_segment(offset, values);
    });
}

pub(crate) fn for_each_mixed_state_segment<F>(
    wfn: &ElectronicState,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mut visit: F,
) where
    F: FnMut(usize, &[f64]),
{
    let layout = mixed_state_layout(basis, nat, info, wfn.nspin.max(1));

    if layout.charge_dim > 0 {
        for ispin in 0..layout.nspin {
            let offset = layout.charge_offset(ispin);
            match info.charge {
                Resolution::AtomResolved => {
                    let values = wfn.qat[ispin]
                        .as_slice()
                        .expect("atomic charges must be contiguous");
                    visit_sized_segment(offset, layout.charge_dim, values, &mut visit);
                }
                Resolution::ShellResolved => {
                    let values = wfn.qsh[ispin]
                        .as_slice()
                        .expect("shell charges must be contiguous");
                    visit_sized_segment(offset, layout.charge_dim, values, &mut visit);
                }
                Resolution::NotUsed | Resolution::OrbitalResolved => {}
            }
        }
    }

    if layout.dipole_dim > 0 {
        for ispin in 0..layout.nspin {
            let offset = layout.dipole_offset(ispin);
            let values = pack_fortran_moment(&wfn.dpat[ispin], 3, nat);
            visit(offset, &values);
        }
    }

    if layout.quadrupole_dim > 0 {
        for ispin in 0..layout.nspin {
            let offset = layout.quadrupole_offset(ispin);
            let values = pack_fortran_moment(&wfn.qpat[ispin], 6, nat);
            visit(offset, &values);
        }
    }
}

pub(crate) fn write_mixed_state_segments<F>(
    wfn: &mut ElectronicState,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mut write: F,
) where
    F: FnMut(usize, &mut [f64]),
{
    let layout = mixed_state_layout(basis, nat, info, wfn.nspin.max(1));
    let shell_resolved = info.charge == Resolution::ShellResolved;

    if layout.charge_dim > 0 {
        for ispin in 0..layout.nspin {
            let offset = layout.charge_offset(ispin);
            match info.charge {
                Resolution::AtomResolved => {
                    write_sized_vector_segment(
                        &mut wfn.qat[ispin],
                        offset,
                        layout.charge_dim,
                        &mut write,
                    );
                }
                Resolution::ShellResolved => {
                    write_sized_vector_segment(
                        &mut wfn.qsh[ispin],
                        offset,
                        layout.charge_dim,
                        &mut write,
                    );
                }
                Resolution::NotUsed | Resolution::OrbitalResolved => {}
            }
        }
    }

    if shell_resolved {
        recompute_atomic_charges_from_shell(wfn, basis);
    }

    if layout.dipole_dim > 0 {
        for ispin in 0..layout.nspin {
            let mut values = vec![0.0; layout.dipole_dim];
            write(layout.dipole_offset(ispin), &mut values);
            unpack_fortran_moment(&mut wfn.dpat[ispin], 3, nat, &values);
        }
    }

    if layout.quadrupole_dim > 0 {
        for ispin in 0..layout.nspin {
            let mut values = vec![0.0; layout.quadrupole_dim];
            write(layout.quadrupole_offset(ispin), &mut values);
            unpack_fortran_moment(&mut wfn.qpat[ispin], 6, nat, &values);
        }
    }
}

#[derive(Clone, Copy)]
struct MixedStateLayout {
    charge_dim: usize,
    dipole_dim: usize,
    quadrupole_dim: usize,
    nspin: usize,
}

impl MixedStateLayout {
    fn charge_offset(self, ispin: usize) -> usize {
        ispin * self.charge_dim
    }

    fn dipole_base(self) -> usize {
        self.nspin * self.charge_dim
    }

    fn dipole_offset(self, ispin: usize) -> usize {
        self.dipole_base() + ispin * self.dipole_dim
    }

    fn quadrupole_base(self) -> usize {
        self.dipole_base() + self.nspin * self.dipole_dim
    }

    fn quadrupole_offset(self, ispin: usize) -> usize {
        self.quadrupole_base() + ispin * self.quadrupole_dim
    }

    fn len(self) -> usize {
        self.nspin * (self.charge_dim + self.dipole_dim + self.quadrupole_dim).max(1)
    }
}

fn mixed_state_layout(
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    nspin: usize,
) -> MixedStateLayout {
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
    MixedStateLayout {
        charge_dim,
        dipole_dim,
        quadrupole_dim,
        nspin,
    }
}

fn visit_sized_segment<F>(offset: usize, len: usize, values: &[f64], visit: &mut F)
where
    F: FnMut(usize, &[f64]),
{
    if len == 0 {
        return;
    }
    assert_eq!(
        values.len(),
        len,
        "mixed-state source segment has the wrong size"
    );
    visit(offset, values);
}

fn write_sized_vector_segment<F>(
    vector: &mut ndarray::Array1<f64>,
    offset: usize,
    len: usize,
    write: &mut F,
) where
    F: FnMut(usize, &mut [f64]),
{
    if len == 0 {
        return;
    }
    assert_eq!(
        vector.len(),
        len,
        "mixed-state destination segment has the wrong size"
    );
    let values = vector
        .as_slice_mut()
        .expect("mixed-state destination must be contiguous");
    write(offset, values);
}

fn pack_fortran_moment(matrix: &ndarray::Array2<f64>, ncomp: usize, nat: usize) -> Vec<f64> {
    assert_eq!(
        matrix.dim(),
        (ncomp, nat),
        "mixed-state moment matrix has the wrong shape"
    );
    let mut values = vec![0.0; ncomp * nat];
    for iat in 0..nat {
        for ic in 0..ncomp {
            values[iat * ncomp + ic] = matrix[[ic, iat]];
        }
    }
    values
}

fn unpack_fortran_moment(
    matrix: &mut ndarray::Array2<f64>,
    ncomp: usize,
    nat: usize,
    values: &[f64],
) {
    assert_eq!(
        matrix.dim(),
        (ncomp, nat),
        "mixed-state moment matrix has the wrong shape"
    );
    assert_eq!(
        values.len(),
        ncomp * nat,
        "mixed-state moment segment has the wrong size"
    );
    for iat in 0..nat {
        for ic in 0..ncomp {
            let idx = iat * ncomp + ic;
            matrix[[ic, iat]] = values[idx];
        }
    }
}

#[cfg(test)]
pub(crate) fn pack_mixed_state_into(
    mixed: &mut Array1<f64>,
    wfn: &ElectronicState,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    assert_eq!(
        mixed.len(),
        mixed_state_len(wfn, basis, nat, info),
        "mixed-state output length mismatch"
    );
    for_each_mixed_state_segment(wfn, basis, nat, info, |offset, values| {
        let end = offset + values.len();
        assert!(end <= mixed.len(), "mixed-state segment exceeds output");
        mixed
            .as_slice_mut()
            .expect("mixed-state output must be contiguous")[offset..end]
            .copy_from_slice(values);
    });
}

#[cfg(test)]
pub(crate) fn pack_mixed_state(
    wfn: &ElectronicState,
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
    wfn: &mut ElectronicState,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mixed: &Array1<f64>,
) {
    assert_eq!(
        mixed.len(),
        mixed_state_len(wfn, basis, nat, info),
        "mixed-state input length mismatch"
    );
    write_mixed_state_segments(wfn, basis, nat, info, |offset, values| {
        let end = offset + values.len();
        assert!(end <= mixed.len(), "mixed-state segment exceeds input");
        values.copy_from_slice(
            &mixed
                .as_slice()
                .expect("mixed-state input must be contiguous")[offset..end],
        );
    });
}

pub(crate) fn recompute_atomic_charges_from_shell(wfn: &mut ElectronicState, basis: &BasisSet) {
    let nspin = wfn.nspin.max(1);
    assert_eq!(
        wfn.qsh.len(),
        nspin,
        "shell-charge channel count mismatch during atom-charge reconstruction"
    );
    assert_eq!(
        wfn.qat.len(),
        nspin,
        "atom-charge channel count mismatch during shell-charge reconstruction"
    );
    for ispin in 0..nspin {
        let qsh = &wfn.qsh[ispin];
        let qat = &mut wfn.qat[ispin];
        assert_eq!(
            qsh.len(),
            basis.sh2at.len(),
            "shell-charge length does not match shell-to-atom map"
        );
        qat.fill(0.0);
        for (ish, &iat) in basis.sh2at.iter().enumerate() {
            assert!(
                iat < qat.len(),
                "shell-to-atom index {iat} is out of range for {} atoms",
                qat.len()
            );
            qat[iat] += qsh[ish];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::electronic::ElectronicState;
    use crate::scf::info::{PotentialInfo, Resolution};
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

        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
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

        let mut restored = ElectronicState::new(&basis, &structure).unwrap();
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
    fn test_pack_mixed_state_uses_fortran_set_mixer_order() {
        let structure = mctc::io::Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nat = structure.natoms;

        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 2);
        wfn.qsh[0] = Array1::from_vec(vec![10.0, 11.0]);
        wfn.qsh[1] = Array1::from_vec(vec![20.0, 21.0]);
        for ispin in 0..2 {
            for iat in 0..nat {
                for ic in 0..3 {
                    wfn.dpat[ispin][[ic, iat]] =
                        100.0 + 100.0 * ispin as f64 + 10.0 * iat as f64 + ic as f64;
                }
                for ic in 0..6 {
                    wfn.qpat[ispin][[ic, iat]] =
                        1000.0 + 1000.0 * ispin as f64 + 10.0 * iat as f64 + ic as f64;
                }
            }
        }

        let info = PotentialInfo::shell_resolved()
            .with_dipole(Resolution::AtomResolved)
            .with_quadrupole(Resolution::AtomResolved);
        let mixed = pack_mixed_state(&wfn, &basis, nat, info);

        let expected = Array1::from_vec(vec![
            // Fortran `set_mixer`: all qsh, flattened as qsh(nsh,nspin).
            10.0, 11.0, 20.0, 21.0, // Then dpat(3,nat,nspin), component index fastest.
            100.0, 101.0, 102.0, 110.0, 111.0, 112.0, 200.0, 201.0, 202.0, 210.0, 211.0,
            212.0, // Then qpat(6,nat,nspin), component index fastest.
            1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0, 1010.0, 1011.0, 1012.0, 1013.0, 1014.0,
            1015.0, 2000.0, 2001.0, 2002.0, 2003.0, 2004.0, 2005.0, 2010.0, 2011.0, 2012.0, 2013.0,
            2014.0, 2015.0,
        ]);
        assert_eq!(mixed, expected);
    }

    #[test]
    fn test_pack_unpack_mixed_state_atom_charge_only_uses_qat() {
        let structure = mctc::io::Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 1);
        wfn.qat[0] = Array1::from_vec(vec![0.25, -0.25]);
        wfn.qsh[0] = Array1::from_vec(vec![9.0, 9.0]);

        let info = PotentialInfo::atom_resolved();
        let mixed = pack_mixed_state(&wfn, &basis, structure.natoms, info);
        assert_eq!(mixed.len(), structure.natoms);
        assert_eq!(mixed[0], 0.25);
        assert_eq!(mixed[1], -0.25);

        let mut restored = ElectronicState::new(&basis, &structure).unwrap();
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
