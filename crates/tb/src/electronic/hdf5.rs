//! Native HDF5 wavefunction archive support routed through `atomio::electronic`.

use std::borrow::Cow;
use std::path::Path;

use crate::basis::BasisSet;
use crate::electronic::restart::RestartData;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use atomio::hdf5::{File, FileBuilder, GroupBuilder};
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{Array1, Array2};

const SCHEMA_VERSION: u64 = 1;
const FORMAT_NAME: &str = "ctb-wavefunction";

#[cfg(feature = "pyscf-checkpoint")]
mod pyscf;

#[derive(Default)]
pub struct WavefunctionArchiveInfo<'a> {
    pub total_energy_hartree: Option<f64>,
    pub electronvolt_per_hartree: Option<f64>,
    pub overlap: Option<&'a Array2<f64>>,
    pub initial_magnetic_moments: Option<&'a [f64]>,
}

fn invalid_field(field: &str, message: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!(
        "native HDF5 wavefunction field '{field}' {message}"
    ))
}

fn invalid_archive(path: &Path, field: &str, message: impl std::fmt::Display) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!(
            "native HDF5 wavefunction '{}' dataset '{}' {message}",
            path.display(),
            field
        ),
    ))
}

fn hdf5_read_error(path: &Path, field: &str, action: &str, error: impl std::fmt::Display) -> Error {
    invalid_archive(path, field, format!("failed to {action}: {error}"))
}

fn map_atomio_err(error: atomio::Error) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        error.to_string(),
    ))
}

fn read_f64_values(
    file: &File,
    archive: &Path,
    field: &str,
    expected_rank: usize,
) -> Result<(Vec<f64>, Vec<usize>)> {
    atomio::electronic::read_f64_values(file, archive, field, expected_rank)
        .map_err(map_atomio_err)
}

fn read_f64_scalar(file: &File, archive: &Path, field: &str) -> Result<f64> {
    atomio::electronic::read_f64_scalar(file, archive, field).map_err(map_atomio_err)
}

fn read_u64_scalar(file: &File, archive: &Path, field: &str) -> Result<u64> {
    atomio::electronic::read_u64_scalar(file, archive, field).map_err(map_atomio_err)
}

fn read_string_scalar(file: &File, archive: &Path, field: &str) -> Result<String> {
    atomio::electronic::read_string_scalar(file, archive, field).map_err(map_atomio_err)
}

fn read_f64_vector(file: &File, archive: &Path, field: &str) -> Result<Vec<f64>> {
    atomio::electronic::read_f64_vector(file, archive, field).map_err(map_atomio_err)
}

fn read_vector_channels(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<Vec<f64>>, [usize; 2])> {
    atomio::electronic::read_vector_channels(file, archive, field).map_err(map_atomio_err)
}

fn read_matrix_channels(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<Vec<Vec<f64>>>, [usize; 3])> {
    atomio::electronic::read_matrix_channels(file, archive, field).map_err(map_atomio_err)
}

fn read_vector_arrays(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<Array1<f64>>, [usize; 2])> {
    let (values, shape) = read_f64_values(file, archive, field, 2)?;
    if shape.iter().any(|&extent| extent == 0) {
        return Err(invalid_archive(
            archive,
            field,
            format!("has an empty dimension in shape {shape:?}"),
        ));
    }
    let data = if shape[0] == 1 {
        vec![Array1::from(values)]
    } else {
        values
            .chunks_exact(shape[1])
            .map(|channel| Array1::from(channel.to_vec()))
            .collect()
    };
    Ok((data, [shape[0], shape[1]]))
}

fn read_matrix_arrays(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<Array2<f64>>, [usize; 3])> {
    let (values, shape) =
        atomio::electronic::read_matrix_channels_flat(file, archive, field).map_err(map_atomio_err)?;
    let channel_len = shape[1] * shape[2];
    let data = if shape[0] == 1 {
        vec![Array2::from_shape_vec((shape[1], shape[2]), values).map_err(|e| {
            invalid_archive(archive, field, format!("failed to build matrix: {e}"))
        })?]
    } else {
        values
            .chunks_exact(channel_len)
            .map(|channel| {
                Array2::from_shape_vec((shape[1], shape[2]), channel.to_vec()).map_err(|e| {
                    invalid_archive(archive, field, format!("failed to build matrix: {e}"))
                })
            })
            .collect::<Result<Vec<_>>>()?
    };
    Ok((data, shape))
}

fn require_shape(archive: &Path, field: &str, actual: &[usize], expected: &[usize]) -> Result<()> {
    if actual != expected {
        return Err(invalid_archive(
            archive,
            field,
            format!("has shape {actual:?}, expected {expected:?}"),
        ));
    }
    Ok(())
}

fn require_write_shape(field: &str, actual: &[usize], expected: &[usize]) -> Result<()> {
    if actual != expected {
        return Err(invalid_field(
            field,
            format!("has shape {actual:?}, expected {expected:?}"),
        ));
    }
    Ok(())
}

fn validate_wavefunction_for_write(
    wavefunction: &ElectronicState,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<()> {
    if [wavefunction.kt, wavefunction.nocc, wavefunction.nuhf]
        .iter()
        .any(|x| !x.is_finite())
        || wavefunction
            .nel
            .iter()
            .chain(&wavefunction.n0at)
            .chain(&wavefunction.n0sh)
            .any(|x| !x.is_finite())
        || wavefunction
            .emo
            .iter()
            .chain(&wavefunction.focc)
            .chain(&wavefunction.qat)
            .chain(&wavefunction.qsh)
            .any(|array| array.iter().any(|x| !x.is_finite()))
        || wavefunction
            .coeff
            .iter()
            .chain(&wavefunction.density)
            .chain(&wavefunction.dpat)
            .chain(&wavefunction.qpat)
            .any(|array| array.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid_field("wavefunction", "contains nonfinite values"));
    }
    let nspin = wavefunction.nspin;
    let nao = basis.nao();
    let nsh = basis.nsh();
    let nat = structure.natoms;
    if !(1..=2).contains(&nspin) {
        return Err(invalid_field(
            "nspin",
            format!("is {nspin}, expected one or two spin channels"),
        ));
    }
    require_write_shape("nel", &[wavefunction.nel.len()], &[2])?;
    require_write_shape("n0at", &[wavefunction.n0at.len()], &[nat])?;
    require_write_shape("n0sh", &[wavefunction.n0sh.len()], &[nsh])?;

    let derived_nocc: f64 = wavefunction.nel.iter().sum();
    let derived_nuhf = wavefunction.nel[0] - wavefunction.nel[1];
    let tolerance = 1.0e-10;
    if (wavefunction.nocc - derived_nocc).abs()
        > tolerance * wavefunction.nocc.abs().max(derived_nocc.abs()).max(1.0)
    {
        return Err(invalid_field(
            "nocc",
            format!(
                "is {}, inconsistent with electron counts totaling {derived_nocc}",
                wavefunction.nocc
            ),
        ));
    }
    if (wavefunction.nuhf - derived_nuhf).abs()
        > tolerance * wavefunction.nuhf.abs().max(derived_nuhf.abs()).max(1.0)
    {
        return Err(invalid_field(
            "nuhf",
            format!(
                "is {}, inconsistent with spin counts differing by {derived_nuhf}",
                wavefunction.nuhf
            ),
        ));
    }

    for (field, actual, expected) in [
        ("density", wavefunction.density.len(), nspin),
        ("coeff", wavefunction.coeff.len(), nspin),
        ("emo", wavefunction.emo.len(), nspin),
        ("focc", wavefunction.focc.len(), nspin.max(2)),
        ("qat", wavefunction.qat.len(), nspin),
        ("qsh", wavefunction.qsh.len(), nspin),
        ("dpat", wavefunction.dpat.len(), nspin),
        ("qpat", wavefunction.qpat.len(), nspin),
    ] {
        if actual != expected {
            return Err(invalid_field(
                field,
                format!("has {actual} channels, expected {expected}"),
            ));
        }
    }
    for (index, matrix) in wavefunction.density.iter().enumerate() {
        require_write_shape(
            &format!("density[{index}]"),
            &[matrix.nrows(), matrix.ncols()],
            &[nao, nao],
        )?;
    }
    for (index, matrix) in wavefunction.coeff.iter().enumerate() {
        require_write_shape(
            &format!("coeff[{index}]"),
            &[matrix.nrows(), matrix.ncols()],
            &[nao, nao],
        )?;
    }
    for (field, channels, length) in [
        ("emo", &wavefunction.emo, nao),
        ("focc", &wavefunction.focc, nao),
        ("qat", &wavefunction.qat, nat),
        ("qsh", &wavefunction.qsh, nsh),
    ] {
        for (index, channel) in channels.iter().enumerate() {
            require_write_shape(&format!("{field}[{index}]"), &[channel.len()], &[length])?;
        }
    }
    for (field, channels, rows) in [
        ("dpat", &wavefunction.dpat, 3),
        ("qpat", &wavefunction.qpat, 6),
    ] {
        for (index, matrix) in channels.iter().enumerate() {
            require_write_shape(
                &format!("{field}[{index}]"),
                &[matrix.nrows(), matrix.ncols()],
                &[rows, nat],
            )?;
        }
    }

    require_write_shape("structure.elements", &[structure.elements.len()], &[nat])?;
    require_write_shape("structure.positions", &[structure.positions.len()], &[nat])?;
    if let Some(charges) = &structure.charges {
        require_write_shape("structure.charges", &[charges.len()], &[nat])?;
    }
    if structure.periodic != PeriodicBoundary::None && structure.lattice.is_none() {
        return Err(invalid_field(
            "structure.lattice",
            "is missing for a periodic structure",
        ));
    }
    Ok(())
}

fn flatten_vectors<'a>(field: &str, channels: &'a [Array1<f64>]) -> Result<(Cow<'a, [f64]>, usize)> {
    let first = channels
        .first()
        .ok_or_else(|| invalid_field(field, "has no channels"))?;
    let len = first.len();
    if channels.iter().any(|channel| channel.len() != len) {
        return Err(invalid_field(field, "has inconsistent channel lengths"));
    }
    if channels.len() == 1 {
        if let Some(slice) = first.as_slice() {
            return Ok((Cow::Borrowed(slice), len));
        }
    }
    let mut flat = Vec::with_capacity(channels.len() * len);
    for channel in channels {
        if let Some(slice) = channel.as_slice() {
            flat.extend_from_slice(slice);
        } else {
            flat.extend(channel.iter().copied());
        }
    }
    Ok((Cow::Owned(flat), len))
}

fn flatten_matrices<'a>(
    field: &str,
    channels: &'a [Array2<f64>],
) -> Result<(Cow<'a, [f64]>, usize, usize)> {
    let first = channels
        .first()
        .ok_or_else(|| invalid_field(field, "has no channels"))?;
    let (rows, columns) = first.dim();
    if channels
        .iter()
        .any(|channel| channel.dim() != (rows, columns))
    {
        return Err(invalid_field(field, "has inconsistent channel shapes"));
    }
    if channels.len() == 1 {
        if let Some(slice) = first.as_slice() {
            return Ok((Cow::Borrowed(slice), rows, columns));
        }
    }
    let mut flat = Vec::with_capacity(channels.len() * rows * columns);
    for channel in channels {
        if let Some(slice) = channel.as_slice() {
            flat.extend_from_slice(slice);
        } else {
            flat.extend(channel.iter().copied());
        }
    }
    Ok((Cow::Owned(flat), rows, columns))
}

fn write_vector_channels(
    group: &mut GroupBuilder,
    field: &str,
    channels: &[Array1<f64>],
) -> Result<()> {
    let (values, len) = flatten_vectors(field, channels)?;
    group
        .create_dataset(field)
        .with_f64_data(&values)
        .with_shape(&[channels.len() as u64, len as u64]);
    Ok(())
}

fn write_matrix_channels(
    group: &mut GroupBuilder,
    field: &str,
    channels: &[Array2<f64>],
) -> Result<()> {
    let (values, rows, columns) = flatten_matrices(field, channels)?;
    group
        .create_dataset(field)
        .with_f64_data(&values)
        .with_shape(&[channels.len() as u64, rows as u64, columns as u64]);
    Ok(())
}

fn populate_scf_group(
    mut scf: GroupBuilder,
    wavefunction: &ElectronicState,
    order: &[usize],
    convention: &str,
    periodic_gamma_kpoint: bool,
    info: &WavefunctionArchiveInfo<'_>,
) -> Result<GroupBuilder> {
    if wavefunction.nspin == 0 {
        return Err(invalid_field("nspin", "must be at least one"));
    }
    if wavefunction.emo.len() != wavefunction.nspin
        || wavefunction.coeff.len() != wavefunction.nspin
    {
        return Err(invalid_field(
            "scf",
            "does not contain one energy/coefficient set per logical spin channel",
        ));
    }

    let (energies, nmo) = flatten_vectors("emo", &wavefunction.emo)?;
    let (nao, coefficient_nmo) = wavefunction.coeff[0].dim();
    if coefficient_nmo != nmo {
        return Err(invalid_field(
            "coeff",
            format!("has {coefficient_nmo} columns but orbital energies have length {nmo}"),
        ));
    }

    let is_identity_order = order.len() == nao
        && order
            .iter()
            .enumerate()
            .all(|(expected, &actual)| expected == actual);
    let coefficients: Cow<'_, [f64]> = if is_identity_order {
        flatten_matrices("coeff", &wavefunction.coeff)?.0
    } else {
        Cow::Owned(
            wavefunction
                .coeff
                .iter()
                .flat_map(|matrix| {
                    order
                        .iter()
                        .flat_map(move |&row| (0..nmo).map(move |band| matrix[[row, band]]))
                })
                .collect(),
        )
    };

    let occupations = (0..wavefunction.nspin)
        .map(|spin| {
            wavefunction
                .logical_occupation(spin)
                .ok_or_else(|| invalid_field("focc", format!("has no logical spin channel {spin}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let (occupations, occupation_nmo) = flatten_vectors("focc", &occupations)?;
    if occupation_nmo != nmo {
        return Err(invalid_field(
            "focc",
            format!("has length {occupation_nmo} but orbital energies have length {nmo}"),
        ));
    }

    let orbital_shape = if wavefunction.nspin == 1 {
        vec![nmo as u64]
    } else {
        vec![wavefunction.nspin as u64, nmo as u64]
    };
    let coefficient_shape = if wavefunction.nspin == 1 {
        vec![nao as u64, nmo as u64]
    } else {
        vec![wavefunction.nspin as u64, nao as u64, nmo as u64]
    };

    atomio::electronic::write_orbitals(
        &mut scf,
        atomio::electronic::Orbitals {
            total_energy: info.total_energy_hartree,
            orbital_shape: &orbital_shape,
            coefficient_shape: &coefficient_shape,
            energies: atomio::electronic::Values::Real(&energies),
            occupations: atomio::electronic::Values::Real(&occupations),
            coefficients: atomio::electronic::Values::Real(&coefficients),
        },
    )
    .map_err(|e| invalid_field("scf", e))?;
    let density: Cow<'_, [f64]> = if is_identity_order {
        flatten_matrices("density", &wavefunction.density)?.0
    } else {
        Cow::Owned(
            wavefunction
                .density
                .iter()
                .flat_map(|matrix| {
                    order
                        .iter()
                        .flat_map(move |&row| order.iter().map(move |&column| matrix[[row, column]]))
                })
                .collect(),
        )
    };
    let permutation = order.iter().map(|&row| row as u64).collect::<Vec<_>>();
    let spin_convention = if wavefunction.nspin == 1 {
        "shared_orbitals_total_occupation"
    } else {
        "alpha_beta"
    };
    let overlap_values: Option<Cow<'_, [f64]>> = if let Some(overlap) = info.overlap {
        if overlap.dim() != (nao, nao) || overlap.iter().any(|x| !x.is_finite()) {
            return Err(invalid_field(
                "overlap",
                "must be a finite square AO matrix",
            ));
        }
        Some(if is_identity_order {
            if let Some(slice) = overlap.as_slice() {
                Cow::Borrowed(slice)
            } else {
                Cow::Owned(overlap.iter().copied().collect())
            }
        } else {
            Cow::Owned(
                order
                    .iter()
                    .flat_map(|&row| order.iter().map(move |&column| overlap[[row, column]]))
                    .collect(),
            )
        })
    } else {
        None
    };

    if let Some(energy) = info.total_energy_hartree {
        if !energy.is_finite() {
            return Err(invalid_field("e_tot", "is not finite"));
        }
        if let Some(conversion) = info.electronvolt_per_hartree {
            if !conversion.is_finite() || conversion <= 0.0 {
                return Err(invalid_field(
                    "electronvolt_per_hartree",
                    "must be positive and finite",
                ));
            }
        }
    }

    let axes = if wavefunction.nspin == 1 {
        "ao,band"
    } else {
        "spin,ao,band"
    };
    let overlap_shape = [nao as u64, nao as u64];
    atomio::electronic::write_scf_metadata(
        &mut scf,
        atomio::electronic::ScfMetadata {
            density: &density,
            density_shape: &coefficient_shape,
            density_source: "retained_native_density",
            ao_permutation: &permutation,
            ao_convention: convention,
            coefficient_axes: axes,
            spin_convention,
            density_representation: "valence_only",
            total_energy_hartree: info.total_energy_hartree,
            electronvolt_per_hartree: info.electronvolt_per_hartree,
            overlap: overlap_values
                .as_deref()
                .map(|vals| (vals, overlap_shape.as_slice())),
            periodic_gamma_kpoint,
        },
    )
    .map_err(|e| invalid_field("scf", e))?;
    write_vector_channels(&mut scf, "mo_occ_alpha_beta", &wavefunction.focc)?;
    Ok(scf)
}

fn populate_wavefunction_group(
    mut group: GroupBuilder,
    wavefunction: &ElectronicState,
) -> Result<GroupBuilder> {
    group
        .create_dataset("kt")
        .with_f64_data(&[wavefunction.kt])
        .with_shape(&[]);
    group
        .create_dataset("nocc")
        .with_f64_data(&[wavefunction.nocc])
        .with_shape(&[]);
    group
        .create_dataset("nuhf")
        .with_f64_data(&[wavefunction.nuhf])
        .with_shape(&[]);
    group
        .create_dataset("nspin")
        .with_u64_data(&[wavefunction.nspin as u64])
        .with_shape(&[]);
    group
        .create_dataset("nel")
        .with_f64_data(&wavefunction.nel)
        .with_shape(&[wavefunction.nel.len() as u64]);
    group
        .create_dataset("n0at")
        .with_f64_data(&wavefunction.n0at)
        .with_shape(&[wavefunction.n0at.len() as u64]);
    group
        .create_dataset("n0sh")
        .with_f64_data(&wavefunction.n0sh)
        .with_shape(&[wavefunction.n0sh.len() as u64]);
    write_matrix_channels(&mut group, "density", &wavefunction.density)?;
    write_matrix_channels(&mut group, "coeff", &wavefunction.coeff)?;
    write_vector_channels(&mut group, "emo", &wavefunction.emo)?;
    write_vector_channels(&mut group, "focc", &wavefunction.focc)?;
    write_vector_channels(&mut group, "qat", &wavefunction.qat)?;
    write_vector_channels(&mut group, "qsh", &wavefunction.qsh)?;
    write_matrix_channels(&mut group, "dpat", &wavefunction.dpat)?;
    write_matrix_channels(&mut group, "qpat", &wavefunction.qpat)?;
    Ok(group)
}

fn populate_structure_group(mut group: GroupBuilder, structure: &Structure) -> GroupBuilder {
    let atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as u64)
        .collect::<Vec<_>>();
    let coordinates = structure
        .positions
        .iter()
        .flat_map(|position| [position.x, position.y, position.z])
        .collect::<Vec<_>>();
    let periodicity = match structure.periodic {
        PeriodicBoundary::None => 0,
        PeriodicBoundary::Chain => 1,
        PeriodicBoundary::Slab => 2,
        PeriodicBoundary::Bulk => 3,
    };

    group
        .create_dataset("atomic_numbers")
        .with_u64_data(&atomic_numbers)
        .with_shape(&[structure.natoms as u64]);
    group
        .create_dataset("coordinates_bohr")
        .with_f64_data(&coordinates)
        .with_shape(&[structure.natoms as u64, 3]);
    group
        .create_dataset("total_charge")
        .with_f64_data(&[structure.total_charge])
        .with_shape(&[]);
    group
        .create_dataset("num_unpaired")
        .with_u64_data(&[structure.num_unpaired as u64])
        .with_shape(&[]);
    group
        .create_dataset("periodicity")
        .with_u8_data(&[periodicity])
        .with_shape(&[]);
    if let Some(charges) = &structure.charges {
        group
            .create_dataset("atomic_charges")
            .with_f64_data(charges)
            .with_shape(&[charges.len() as u64]);
    }
    if let Some(lattice) = &structure.lattice {
        group
            .create_dataset("lattice_layout")
            .with_vlen_strings(&["cartesian_component,lattice_vector"])
            .with_shape(&[]);
        let lattice_vectors = (0..3)
            .flat_map(|row| (0..3).map(move |column| lattice.vectors[(row, column)]))
            .collect::<Vec<_>>();
        group
            .create_dataset("lattice_vectors")
            .with_f64_data(&lattice_vectors)
            .with_shape(&[3, 3]);
    }
    group
}

fn populate_basis_group(
    mut group: GroupBuilder,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<GroupBuilder> {
    let shells = (0..structure.natoms)
        .flat_map(|atom| basis.get_atom_shells(atom))
        .collect::<Vec<_>>();
    if shells.len() != basis.nsh() {
        return Err(invalid_field(
            "basis",
            format!(
                "exposes {} shells through atom metadata but reports {} shells",
                shells.len(),
                basis.nsh()
            ),
        ));
    }

    let mut primitive_offsets = Vec::with_capacity(shells.len() + 1);
    let mut primitive_exponents = Vec::new();
    let mut contraction_coefficients = Vec::new();
    primitive_offsets.push(0_u64);
    for shell in &shells {
        if shell.cgto.exponents.len() != shell.cgto.coefficients.len() {
            return Err(invalid_field(
                "basis",
                "has inconsistent primitive exponent/coefficient lengths",
            ));
        }
        primitive_exponents.extend_from_slice(&shell.cgto.exponents);
        contraction_coefficients.extend_from_slice(&shell.cgto.coefficients);
        primitive_offsets.push(primitive_exponents.len() as u64);
    }

    let ao_to_atom = basis
        .ao2at
        .iter()
        .map(|&value| value as u64)
        .collect::<Vec<_>>();
    let ao_to_shell = basis
        .ao2sh
        .iter()
        .map(|&value| value as u64)
        .collect::<Vec<_>>();
    let shell_to_atom = basis
        .sh2at
        .iter()
        .map(|&value| value as u64)
        .collect::<Vec<_>>();
    let shell_angular_momentum = shells
        .iter()
        .map(|shell| shell.cgto.angular as u64)
        .collect::<Vec<_>>();
    let shell_ao_offset = shells
        .iter()
        .map(|shell| shell.ao_offset as u64)
        .collect::<Vec<_>>();
    let shell_nfunc = shells
        .iter()
        .map(|shell| shell.nfunc as u64)
        .collect::<Vec<_>>();

    for (name, values) in [
        ("ao_to_atom", &ao_to_atom),
        ("ao_to_shell", &ao_to_shell),
        ("shell_to_atom", &shell_to_atom),
        ("shell_angular_momentum", &shell_angular_momentum),
        ("shell_ao_offset", &shell_ao_offset),
        ("shell_nfunc", &shell_nfunc),
        ("primitive_offsets", &primitive_offsets),
    ] {
        group
            .create_dataset(name)
            .with_u64_data(values)
            .with_shape(&[values.len() as u64]);
    }
    group
        .create_dataset("primitive_exponents")
        .with_f64_data(&primitive_exponents)
        .with_shape(&[primitive_exponents.len() as u64]);
    group
        .create_dataset("contraction_coefficients")
        .with_f64_data(&contraction_coefficients)
        .with_shape(&[contraction_coefficients.len() as u64]);
    group
        .create_dataset("integral_cutoff")
        .with_f64_data(&[basis.intcut])
        .with_shape(&[]);
    Ok(group)
}

pub(super) fn write_wavefunction(
    path: &Path,
    wavefunction: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<()> {
    build_wavefunction(
        wavefunction,
        structure,
        basis,
        &WavefunctionArchiveInfo::default(),
    )?
    .write(path)
    .map_err(|error| {
        Error::External(format!(
            "failed to write native HDF5 wavefunction {}: {error}",
            path.display()
        ))
    })
}

pub(super) fn wavefunction_to_bytes(
    wavefunction: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Vec<u8>> {
    wavefunction_with_info(
        wavefunction,
        structure,
        basis,
        &WavefunctionArchiveInfo::default(),
    )
}

pub(super) fn wavefunction_with_info(
    wavefunction: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
    info: &WavefunctionArchiveInfo<'_>,
) -> Result<Vec<u8>> {
    build_wavefunction(wavefunction, structure, basis, info)?
        .finish()
        .map_err(|error| Error::External(format!("failed to encode HDF5 wavefunction: {error}")))
}

fn build_wavefunction(
    wavefunction: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
    info: &WavefunctionArchiveInfo<'_>,
) -> Result<FileBuilder> {
    validate_wavefunction_for_write(wavefunction, basis, structure)?;
    let mut file = FileBuilder::new();
    #[cfg_attr(not(feature = "pyscf-checkpoint"), allow(unused_mut))]
    let mut order = (0..basis.nao()).collect::<Vec<_>>();
    #[cfg_attr(not(feature = "pyscf-checkpoint"), allow(unused_mut))]
    let mut convention = "native_tb_real_spherical";
    #[cfg(feature = "pyscf-checkpoint")]
    if structure.periodic == PeriodicBoundary::None {
        order = pyscf::ao_order(basis)?;
        convention = "pyscf_real_spherical";
        let mol = pyscf::molecule_data(structure, basis, wavefunction)?;
        file.create_dataset("mol")
            .with_vlen_strings(&[&mol])
            .with_shape(&[]);
    }
    let scf = file.create_group("scf");
    let scf = populate_scf_group(
        scf,
        wavefunction,
        &order,
        convention,
        structure.periodic != PeriodicBoundary::None,
        info,
    )?;
    file.add_group(scf.finish());

    let mut native = file.create_group("tb");
    native
        .create_dataset("schema_version")
        .with_u64_data(&[SCHEMA_VERSION])
        .with_shape(&[]);
    native
        .create_dataset("format")
        .with_vlen_strings(&[FORMAT_NAME])
        .with_shape(&[]);
    native
        .create_dataset("exchange_schema")
        .with_vlen_strings(&["atomli-tb-electronic-v1"])
        .with_shape(&[]);
    native
        .create_dataset("ao_convention")
        .with_vlen_strings(&["native_tb_real_spherical"])
        .with_shape(&[]);
    native
        .create_dataset("density_representation")
        .with_vlen_strings(&["valence_only"])
        .with_shape(&[]);
    native
        .create_dataset("length_unit")
        .with_vlen_strings(&["bohr"])
        .with_shape(&[]);
    native
        .create_dataset("energy_unit")
        .with_vlen_strings(&["hartree"])
        .with_shape(&[]);
    let wavefunction_group = native.create_group("wavefunction");
    native.add_group(populate_wavefunction_group(wavefunction_group, wavefunction)?.finish());
    let structure_group = native.create_group("structure");
    let mut structure_group = populate_structure_group(structure_group, structure);
    if let Some(moments) = info.initial_magnetic_moments {
        if moments.len() != structure.natoms || moments.iter().any(|x| !x.is_finite()) {
            return Err(invalid_field(
                "initial_magnetic_moments",
                "must be finite and match the atom count",
            ));
        }
        structure_group
            .create_dataset("initial_magnetic_moments")
            .with_f64_data(moments)
            .with_shape(&[moments.len() as u64]);
    }
    native.add_group(structure_group.finish());
    let basis_group = native.create_group("basis");
    native.add_group(populate_basis_group(basis_group, basis, structure)?.finish());
    file.add_group(native.finish());

    Ok(file)
}

fn load_native_restart(path: &Path) -> Result<NativeRestartData> {
    let file = File::open(path).map_err(|error| {
        Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "failed to open native HDF5 wavefunction '{}': {error}",
                path.display()
            ),
        ))
    })?;

    parse_native_restart(file, path)
}

fn validate_archive_target(file: &File, basis: &BasisSet, structure: &Structure) -> Result<()> {
    let path = Path::new("<wavefunction>");
    let compare_u64 = |field: &str, expected: Vec<u64>| -> Result<()> {
        let data = file
            .dataset(field)
            .map_err(|e| hdf5_read_error(path, field, "open", e))?;
        let values = data
            .read_u64()
            .map_err(|e| hdf5_read_error(path, field, "read integers", e))?;
        if values != expected {
            return Err(invalid_archive(
                path,
                field,
                "does not match the target structure or AO layout",
            ));
        }
        Ok(())
    };
    let compare_f64 = |field: &str, shape: &[usize], expected: Vec<f64>| -> Result<()> {
        let (values, actual) = read_f64_values(file, path, field, shape.len())?;
        require_shape(path, field, &actual, shape)?;
        if values.len() != expected.len()
            || values
                .iter()
                .zip(expected)
                .any(|(a, b)| (a - b).abs() > 1.0e-12 * a.abs().max(b.abs()).max(1.0))
        {
            return Err(invalid_archive(
                path,
                field,
                "does not match the target geometry, basis, or charge",
            ));
        }
        Ok(())
    };
    compare_u64(
        "tb/structure/atomic_numbers",
        structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as u64)
            .collect(),
    )?;
    compare_u64(
        "tb/structure/num_unpaired",
        vec![structure.num_unpaired as u64],
    )?;
    let periodicity = match structure.periodic {
        PeriodicBoundary::None => 0,
        PeriodicBoundary::Chain => 1,
        PeriodicBoundary::Slab => 2,
        PeriodicBoundary::Bulk => 3,
    };
    compare_u64("tb/structure/periodicity", vec![periodicity])?;
    compare_f64(
        "tb/structure/coordinates_bohr",
        &[structure.natoms, 3],
        structure
            .positions
            .iter()
            .flat_map(|p| [p.x, p.y, p.z])
            .collect(),
    )?;
    compare_f64(
        "tb/structure/total_charge",
        &[],
        vec![structure.total_charge],
    )?;
    if structure.periodic != PeriodicBoundary::None {
        let lattice = structure.lattice.as_ref().ok_or_else(|| {
            invalid_archive(
                path,
                "tb/structure/lattice_vectors",
                "target periodic cell is missing",
            )
        })?;
        compare_f64(
            "tb/structure/lattice_vectors",
            &[3, 3],
            (0..3)
                .flat_map(|i| (0..3).map(move |j| lattice.vectors[(i, j)]))
                .collect(),
        )?;
    }
    for (field, indices) in [
        ("ao_to_atom", &basis.ao2at),
        ("ao_to_shell", &basis.ao2sh),
        ("shell_to_atom", &basis.sh2at),
        ("shell_ao_offset", &basis.iao_sh),
        ("shell_nfunc", &basis.nao_sh),
    ] {
        compare_u64(
            &format!("tb/basis/{field}"),
            indices.iter().map(|&i| i as u64).collect(),
        )?;
    }
    let mut offsets = vec![0u64];
    let mut exponents = Vec::new();
    let mut coefficients = Vec::new();
    let mut angular = Vec::new();
    for shell in 0..basis.nsh() {
        let cgto = basis.shell_cgto(shell)?;
        angular.push(cgto.angular as u64);
        exponents.extend_from_slice(&cgto.exponents);
        coefficients.extend_from_slice(&cgto.coefficients);
        offsets.push(exponents.len() as u64);
    }
    compare_u64("tb/basis/shell_angular_momentum", angular)?;
    compare_u64("tb/basis/primitive_offsets", offsets)?;
    compare_f64(
        "tb/basis/primitive_exponents",
        &[exponents.len()],
        exponents,
    )?;
    compare_f64(
        "tb/basis/contraction_coefficients",
        &[coefficients.len()],
        coefficients,
    )?;
    Ok(())
}

struct NativeRestartData {
    restart: RestartData,
}

fn parse_native_wavefunction(
    file: File,
    path: &Path,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<ElectronicState> {
    let schema_version = read_u64_scalar(&file, path, "tb/schema_version")?;
    if schema_version != SCHEMA_VERSION {
        return Err(invalid_archive(
            path,
            "tb/schema_version",
            format!("is {schema_version}, supported version is {SCHEMA_VERSION}"),
        ));
    }
    let format = read_string_scalar(&file, path, "tb/format")?;
    if format != FORMAT_NAME {
        return Err(invalid_archive(
            path,
            "tb/format",
            format!("is '{format}', expected '{FORMAT_NAME}'"),
        ));
    }

    let prefix = "tb/wavefunction";
    let kt = read_f64_scalar(&file, path, &format!("{prefix}/kt"))?;
    let nocc = read_f64_scalar(&file, path, &format!("{prefix}/nocc"))?;
    let nuhf = read_f64_scalar(&file, path, &format!("{prefix}/nuhf"))?;
    let nspin_u64 = read_u64_scalar(&file, path, &format!("{prefix}/nspin"))?;
    let nspin = usize::try_from(nspin_u64).map_err(|_| {
        invalid_archive(
            path,
            &format!("{prefix}/nspin"),
            format!("value {nspin_u64} cannot be represented on this platform"),
        )
    })?;
    if !(1..=2).contains(&nspin) {
        return Err(invalid_archive(
            path,
            &format!("{prefix}/nspin"),
            format!("is {nspin}, expected one or two spin channels"),
        ));
    }

    let nel = read_f64_vector(&file, path, &format!("{prefix}/nel"))?;
    require_shape(path, &format!("{prefix}/nel"), &[nel.len()], &[2])?;
    let n0at = read_f64_vector(&file, path, &format!("{prefix}/n0at"))?;
    let n0sh = read_f64_vector(&file, path, &format!("{prefix}/n0sh"))?;
    let (density, density_shape) = read_matrix_arrays(&file, path, &format!("{prefix}/density"))?;
    let (coeff, coeff_shape) = read_matrix_arrays(&file, path, &format!("{prefix}/coeff"))?;
    let (emo, emo_shape) = read_vector_arrays(&file, path, &format!("{prefix}/emo"))?;
    let (focc, focc_shape) = read_vector_arrays(&file, path, &format!("{prefix}/focc"))?;
    let (qat, qat_shape) = read_vector_arrays(&file, path, &format!("{prefix}/qat"))?;
    let (qsh, qsh_shape) = read_vector_arrays(&file, path, &format!("{prefix}/qsh"))?;
    let (dpat, dpat_shape) = read_matrix_arrays(&file, path, &format!("{prefix}/dpat"))?;
    let (qpat, qpat_shape) = read_matrix_arrays(&file, path, &format!("{prefix}/qpat"))?;

    let nao = density_shape[1];
    let nmo = coeff_shape[2];
    let natoms = n0at.len();
    let nshells = n0sh.len();
    require_shape(
        path,
        &format!("{prefix}/density"),
        &density_shape,
        &[nspin, nao, nao],
    )?;
    require_shape(
        path,
        &format!("{prefix}/coeff"),
        &coeff_shape,
        &[nspin, nao, nmo],
    )?;
    require_shape(path, &format!("{prefix}/emo"), &emo_shape, &[nspin, nmo])?;
    require_shape(
        path,
        &format!("{prefix}/focc"),
        &focc_shape,
        &[nspin.max(2), nmo],
    )?;
    require_shape(path, &format!("{prefix}/qat"), &qat_shape, &[nspin, natoms])?;
    require_shape(
        path,
        &format!("{prefix}/qsh"),
        &qsh_shape,
        &[nspin, nshells],
    )?;
    require_shape(
        path,
        &format!("{prefix}/dpat"),
        &dpat_shape,
        &[nspin, 3, natoms],
    )?;
    require_shape(
        path,
        &format!("{prefix}/qpat"),
        &qpat_shape,
        &[nspin, 6, natoms],
    )?;

    let derived_nocc: f64 = nel.iter().sum();
    let derived_nuhf = nel[0] - nel[1];
    let tolerance = 1.0e-10;
    if (nocc - derived_nocc).abs() > tolerance * nocc.abs().max(derived_nocc.abs()).max(1.0) {
        return Err(invalid_archive(
            path,
            &format!("{prefix}/nocc"),
            format!("is {nocc}, inconsistent with electron counts totaling {derived_nocc}"),
        ));
    }
    if (nuhf - derived_nuhf).abs() > tolerance * nuhf.abs().max(derived_nuhf.abs()).max(1.0) {
        return Err(invalid_archive(
            path,
            &format!("{prefix}/nuhf"),
            format!("is {nuhf}, inconsistent with spin counts differing by {derived_nuhf}"),
        ));
    }

    Ok(ElectronicState::from_loaded_channels(
        basis, structure, kt, nocc, nuhf, nspin, nel, n0at, n0sh, density, coeff, emo, focc, qat,
        qsh, dpat, qpat,
    ))
}

fn parse_native_restart(file: File, path: &Path) -> Result<NativeRestartData> {
    let schema_version = read_u64_scalar(&file, path, "tb/schema_version")?;
    if schema_version != SCHEMA_VERSION {
        return Err(invalid_archive(
            path,
            "tb/schema_version",
            format!("is {schema_version}, supported version is {SCHEMA_VERSION}"),
        ));
    }
    let format = read_string_scalar(&file, path, "tb/format")?;
    if format != FORMAT_NAME {
        return Err(invalid_archive(
            path,
            "tb/format",
            format!("is '{format}', expected '{FORMAT_NAME}'"),
        ));
    }

    let prefix = "tb/wavefunction";
    let kt = read_f64_scalar(&file, path, &format!("{prefix}/kt"))?;
    let nocc = read_f64_scalar(&file, path, &format!("{prefix}/nocc"))?;
    let nuhf = read_f64_scalar(&file, path, &format!("{prefix}/nuhf"))?;
    let nspin_u64 = read_u64_scalar(&file, path, &format!("{prefix}/nspin"))?;
    let nspin = usize::try_from(nspin_u64).map_err(|_| {
        invalid_archive(
            path,
            &format!("{prefix}/nspin"),
            format!("value {nspin_u64} cannot be represented on this platform"),
        )
    })?;
    if !(1..=2).contains(&nspin) {
        return Err(invalid_archive(
            path,
            &format!("{prefix}/nspin"),
            format!("is {nspin}, expected one or two spin channels"),
        ));
    }

    let nel = read_f64_vector(&file, path, &format!("{prefix}/nel"))?;
    require_shape(path, &format!("{prefix}/nel"), &[nel.len()], &[2])?;
    let n0at = read_f64_vector(&file, path, &format!("{prefix}/n0at"))?;
    let n0sh = read_f64_vector(&file, path, &format!("{prefix}/n0sh"))?;
    let (density, density_shape) = read_matrix_channels(&file, path, &format!("{prefix}/density"))?;
    let (coeff, coeff_shape) = read_matrix_channels(&file, path, &format!("{prefix}/coeff"))?;
    let (emo, emo_shape) = read_vector_channels(&file, path, &format!("{prefix}/emo"))?;
    let (focc, focc_shape) = read_vector_channels(&file, path, &format!("{prefix}/focc"))?;
    let (qat, qat_shape) = read_vector_channels(&file, path, &format!("{prefix}/qat"))?;
    let (qsh, qsh_shape) = read_vector_channels(&file, path, &format!("{prefix}/qsh"))?;
    let (dpat, dpat_shape) = read_matrix_channels(&file, path, &format!("{prefix}/dpat"))?;
    let (qpat, qpat_shape) = read_matrix_channels(&file, path, &format!("{prefix}/qpat"))?;

    let nao = density_shape[1];
    let nmo = coeff_shape[2];
    let natoms = n0at.len();
    let nshells = n0sh.len();
    require_shape(
        path,
        &format!("{prefix}/density"),
        &density_shape,
        &[nspin, nao, nao],
    )?;
    require_shape(
        path,
        &format!("{prefix}/coeff"),
        &coeff_shape,
        &[nspin, nao, nmo],
    )?;
    require_shape(path, &format!("{prefix}/emo"), &emo_shape, &[nspin, nmo])?;
    require_shape(
        path,
        &format!("{prefix}/focc"),
        &focc_shape,
        &[nspin.max(2), nmo],
    )?;
    require_shape(path, &format!("{prefix}/qat"), &qat_shape, &[nspin, natoms])?;
    require_shape(
        path,
        &format!("{prefix}/qsh"),
        &qsh_shape,
        &[nspin, nshells],
    )?;
    require_shape(
        path,
        &format!("{prefix}/dpat"),
        &dpat_shape,
        &[nspin, 3, natoms],
    )?;
    require_shape(
        path,
        &format!("{prefix}/qpat"),
        &qpat_shape,
        &[nspin, 6, natoms],
    )?;

    let derived_nocc: f64 = nel.iter().sum();
    let derived_nuhf = nel[0] - nel[1];
    let tolerance = 1.0e-10;
    if (nocc - derived_nocc).abs() > tolerance * nocc.abs().max(derived_nocc.abs()).max(1.0) {
        return Err(invalid_archive(
            path,
            &format!("{prefix}/nocc"),
            format!("is {nocc}, inconsistent with electron counts totaling {derived_nocc}"),
        ));
    }
    if (nuhf - derived_nuhf).abs() > tolerance * nuhf.abs().max(derived_nuhf.abs()).max(1.0) {
        return Err(invalid_archive(
            path,
            &format!("{prefix}/nuhf"),
            format!("is {nuhf}, inconsistent with spin counts differing by {derived_nuhf}"),
        ));
    }

    Ok(NativeRestartData {
        restart: RestartData {
            kt,
            nel,
            n0at,
            n0sh,
            density,
            coeff,
            emo,
            focc,
            qat,
            qsh,
            dpat,
            qpat,
        },
    })
}

fn validate_runtime_shape(
    path: &Path,
    wavefunction: &ElectronicState,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<()> {
    let nao = basis.nao();
    let nsh = basis.nsh();
    let nat = structure.natoms;
    if wavefunction.n0at.len() != nat {
        return Err(invalid_archive(
            path,
            "tb/wavefunction/n0at",
            format!("has length {}, expected {nat}", wavefunction.n0at.len()),
        ));
    }
    if wavefunction.n0sh.len() != nsh {
        return Err(invalid_archive(
            path,
            "tb/wavefunction/n0sh",
            format!("has length {}, expected {nsh}", wavefunction.n0sh.len()),
        ));
    }

    for (field, actual, expected) in [
        ("density", wavefunction.density.len(), wavefunction.nspin),
        ("coeff", wavefunction.coeff.len(), wavefunction.nspin),
        ("emo", wavefunction.emo.len(), wavefunction.nspin),
        ("focc", wavefunction.focc.len(), wavefunction.nspin.max(2)),
        ("qat", wavefunction.qat.len(), wavefunction.nspin),
        ("qsh", wavefunction.qsh.len(), wavefunction.nspin),
        ("dpat", wavefunction.dpat.len(), wavefunction.nspin),
        ("qpat", wavefunction.qpat.len(), wavefunction.nspin),
    ] {
        if actual != expected {
            return Err(invalid_archive(
                path,
                &format!("tb/wavefunction/{field}"),
                format!("has {actual} channels, expected {expected}"),
            ));
        }
    }
    for (index, matrix) in wavefunction.density.iter().enumerate() {
        require_shape(
            path,
            &format!("tb/wavefunction/density[{index}]"),
            &[matrix.nrows(), matrix.ncols()],
            &[nao, nao],
        )?;
    }
    for (index, matrix) in wavefunction.coeff.iter().enumerate() {
        require_shape(
            path,
            &format!("tb/wavefunction/coeff[{index}]"),
            &[matrix.nrows(), matrix.ncols()],
            &[nao, nao],
        )?;
    }
    for (field, channels, length) in [
        ("emo", &wavefunction.emo, nao),
        ("focc", &wavefunction.focc, nao),
        ("qat", &wavefunction.qat, nat),
        ("qsh", &wavefunction.qsh, nsh),
    ] {
        for (index, channel) in channels.iter().enumerate() {
            require_shape(
                path,
                &format!("tb/wavefunction/{field}[{index}]"),
                &[channel.len()],
                &[length],
            )?;
        }
    }
    for (field, channels, rows) in [
        ("dpat", &wavefunction.dpat, 3),
        ("qpat", &wavefunction.qpat, 6),
    ] {
        for (index, matrix) in channels.iter().enumerate() {
            require_shape(
                path,
                &format!("tb/wavefunction/{field}[{index}]"),
                &[matrix.nrows(), matrix.ncols()],
                &[rows, nat],
            )?;
        }
    }
    Ok(())
}

pub(super) fn load_wavefunction(
    path: &Path,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<ElectronicState> {
    let file = File::open(path).map_err(|error| {
        Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "failed to open native HDF5 wavefunction '{}': {error}",
                path.display()
            ),
        ))
    })?;
    let wavefunction = parse_native_wavefunction(file, path, basis, structure)?;
    validate_runtime_shape(path, &wavefunction, basis, structure)?;
    Ok(wavefunction)
}

/// Decode a native HDF5 wavefunction after checking it against the target
/// basis and structure.
pub(super) fn wavefunction_from_bytes(
    bytes: Vec<u8>,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<ElectronicState> {
    let file = File::from_bytes(bytes)
        .map_err(|e| Error::External(format!("invalid HDF5 wavefunction: {e}")))?;
    validate_archive_target(&file, basis, structure)?;
    let path = Path::new("<wavefunction>");
    let state = parse_native_wavefunction(file, path, basis, structure)?;
    validate_runtime_shape(path, &state, basis, structure)?;
    for matrix in &state.density {
        for i in 0..matrix.nrows() {
            for j in 0..matrix.ncols() {
                if (matrix[[i, j]] - matrix[[j, i]]).abs()
                    > 1.0e-10 * matrix[[i, j]].abs().max(matrix[[j, i]].abs()).max(1.0)
                {
                    return Err(invalid_archive(
                        path,
                        "tb/wavefunction/density",
                        "must be symmetric",
                    ));
                }
            }
        }
    }
    Ok(state)
}

pub(super) fn load_restart_data(path: &Path) -> Result<RestartData> {
    Ok(load_native_restart(path)?.restart)
}
