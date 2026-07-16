use crate::basis::BasisSet;
use crate::container::InteractionList;
use crate::coulomb::{EffectiveCoulomb, ThirdOrderInteraction};
use crate::disp::r#type::DispersionType;
use crate::scf::info::{PotentialInfo, Resolution};
use crate::scf::mixer::Mixer;
use crate::spin::SpinPolarization;
use crate::wavefunction::Wavefunction;
use ndarray::{s, Array1};

pub(crate) fn active_mixer_info(
    coulomb: Option<&EffectiveCoulomb>,
    third_order: Option<&ThirdOrderInteraction>,
    spin_polarization: Option<&SpinPolarization>,
    dispersion: Option<&dyn DispersionType>,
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

#[cfg(test)]
pub(crate) fn mixed_state_len(
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> usize {
    mixed_state_layout(basis, nat, info, wfn.nspin.max(1)).len()
}

pub(crate) fn mixed_state_vector_from_wfn(
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> Array1<f64> {
    let mut vector = Array1::<f64>::zeros(mixer_dimension(basis, nat, info));
    for_each_mixed_state_segment(wfn, basis, nat, info, |offset, values| {
        let end = offset + values.len();
        if end <= vector.len() {
            for (slot, value) in vector
                .slice_mut(s![offset..end])
                .iter_mut()
                .zip(values.iter().copied())
            {
                *slot = value;
            }
        }
    });
    vector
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
    let layout = mixed_state_layout(basis, nat, info, wfn.nspin.max(1));

    if layout.charge_dim > 0 {
        for ispin in 0..layout.nspin {
            let offset = layout.charge_offset(ispin);
            match info.charge {
                Resolution::AtomResolved => {
                    let values = wfn.qat.get(ispin).and_then(|q| q.as_slice());
                    visit_sized_segment(offset, layout.charge_dim, values, &mut visit);
                }
                Resolution::ShellResolved => {
                    let values = wfn.qsh.get(ispin).and_then(|q| q.as_slice());
                    visit_sized_segment(offset, layout.charge_dim, values, &mut visit);
                }
                Resolution::NotUsed | Resolution::OrbitalResolved => {}
            }
        }
    }

    if layout.dipole_dim > 0 {
        for ispin in 0..layout.nspin {
            let offset = layout.dipole_offset(ispin);
            let values = wfn
                .dpat
                .get(ispin)
                .map(|dpat| pack_fortran_moment(dpat, 3, nat))
                .unwrap_or_else(|| vec![0.0; layout.dipole_dim]);
            visit(offset, &values);
        }
    }

    if layout.quadrupole_dim > 0 {
        for ispin in 0..layout.nspin {
            let offset = layout.quadrupole_offset(ispin);
            let values = wfn
                .qpat
                .get(ispin)
                .map(|qpat| pack_fortran_moment(qpat, 6, nat))
                .unwrap_or_else(|| vec![0.0; layout.quadrupole_dim]);
            visit(offset, &values);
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
    let layout = mixed_state_layout(basis, nat, info, wfn.nspin.max(1));
    let shell_resolved = info.charge == Resolution::ShellResolved;

    if layout.charge_dim > 0 {
        for ispin in 0..layout.nspin {
            let offset = layout.charge_offset(ispin);
            match info.charge {
                Resolution::AtomResolved => {
                    if let Some(qat) = wfn.qat.get_mut(ispin) {
                        write_sized_vector_segment(qat, offset, layout.charge_dim, &mut write);
                    }
                }
                Resolution::ShellResolved => {
                    if let Some(qsh) = wfn.qsh.get_mut(ispin) {
                        write_sized_vector_segment(qsh, offset, layout.charge_dim, &mut write);
                    }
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
            if let Some(dpat) = wfn.dpat.get_mut(ispin) {
                let mut values = vec![0.0; layout.dipole_dim];
                write(layout.dipole_offset(ispin), &mut values);
                unpack_fortran_moment(dpat, 3, nat, &values);
            }
        }
    }

    if layout.quadrupole_dim > 0 {
        for ispin in 0..layout.nspin {
            if let Some(qpat) = wfn.qpat.get_mut(ispin) {
                let mut values = vec![0.0; layout.quadrupole_dim];
                write(layout.quadrupole_offset(ispin), &mut values);
                unpack_fortran_moment(qpat, 6, nat, &values);
            }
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

    #[cfg(test)]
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

fn visit_sized_segment<F>(offset: usize, len: usize, values: Option<&[f64]>, visit: &mut F)
where
    F: FnMut(usize, &[f64]),
{
    if len == 0 {
        return;
    }
    let Some(values) = values else {
        let zeros = vec![0.0; len];
        visit(offset, &zeros);
        return;
    };
    if values.len() >= len {
        visit(offset, &values[..len]);
    } else {
        let mut padded = vec![0.0; len];
        padded[..values.len()].copy_from_slice(values);
        visit(offset, &padded);
    }
}

fn write_sized_vector_segment<F>(
    vector: &mut ndarray::Array1<f64>,
    offset: usize,
    len: usize,
    write: &mut F,
) where
    F: FnMut(usize, &mut [f64]),
{
    vector.fill(0.0);
    if len == 0 {
        return;
    }
    if let Some(values) = vector.as_slice_mut() {
        if values.len() >= len {
            write(offset, &mut values[..len]);
            return;
        }
    }
    let mut padded = vec![0.0; len];
    write(offset, &mut padded);
    for (slot, value) in vector.iter_mut().zip(padded.into_iter()) {
        *slot = value;
    }
}

fn pack_fortran_moment(matrix: &ndarray::Array2<f64>, ncomp: usize, nat: usize) -> Vec<f64> {
    let mut values = vec![0.0; ncomp * nat];
    let ncomp_eff = ncomp.min(matrix.nrows());
    let nat_eff = nat.min(matrix.ncols());
    for iat in 0..nat_eff {
        for ic in 0..ncomp_eff {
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
    matrix.fill(0.0);
    let ncomp_eff = ncomp.min(matrix.nrows());
    let nat_eff = nat.min(matrix.ncols());
    for iat in 0..nat_eff {
        for ic in 0..ncomp_eff {
            let idx = iat * ncomp + ic;
            if idx < values.len() {
                matrix[[ic, iat]] = values[idx];
            }
        }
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
    mixed.fill(0.0);
    debug_assert_eq!(mixed.len(), mixed_state_len(wfn, basis, nat, info));
    for_each_mixed_state_segment(wfn, basis, nat, info, |offset, values| {
        if offset < mixed.len() {
            let ncopy = values.len().min(mixed.len() - offset);
            for idx in 0..ncopy {
                mixed[offset + idx] = values[idx];
            }
        }
    });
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
    write_mixed_state_segments(wfn, basis, nat, info, |offset, values| {
        values.fill(0.0);
        if offset < mixed.len() {
            let ncopy = values.len().min(mixed.len() - offset);
            for idx in 0..ncopy {
                values[idx] = mixed[offset + idx];
            }
        }
    });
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
    fn test_pack_mixed_state_uses_fortran_set_mixer_order() {
        let structure = mctc::io::Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nat = structure.natoms;

        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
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
