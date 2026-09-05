//! Native HDF5 wavefunction archive support.
//!
//! The pure-Rust HDF5 boundary follows the writer proven in
//! `../qc.rs/src/tools/chkfile.rs`; the schema itself is owned by ctb.rs.

use std::path::Path;

use crate::basis::BasisSet;
use crate::electronic::restart::RestartData;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use hdf5_lite::{File, FileBuilder, GroupBuilder};
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{Array1, Array2};

const SCHEMA_VERSION: u64 = 1;
const FORMAT_NAME: &str = "ctb-wavefunction";

struct NativeRestartData {
    restart: RestartData,
    nocc: f64,
    nuhf: f64,
    nspin: usize,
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

fn read_shape(file: &File, archive: &Path, field: &str) -> Result<Vec<usize>> {
    file.dataset(field)
        .map_err(|error| hdf5_read_error(archive, field, "open", error))?
        .shape()
        .map_err(|error| hdf5_read_error(archive, field, "read shape", error))?
        .into_iter()
        .map(|extent| {
            usize::try_from(extent).map_err(|_| {
                invalid_archive(
                    archive,
                    field,
                    format!("extent {extent} cannot be represented on this platform"),
                )
            })
        })
        .collect()
}

fn expected_element_count(path: &Path, field: &str, shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |count, &extent| {
        count.checked_mul(extent).ok_or_else(|| {
            invalid_archive(
                path,
                field,
                format!("shape {shape:?} overflows element count"),
            )
        })
    })
}

fn read_f64_values(
    file: &File,
    archive: &Path,
    field: &str,
    expected_rank: usize,
) -> Result<(Vec<f64>, Vec<usize>)> {
    let shape = read_shape(file, archive, field)?;
    if shape.len() != expected_rank {
        return Err(invalid_archive(
            archive,
            field,
            format!("has rank {}, expected {expected_rank}", shape.len()),
        ));
    }
    let values = file
        .dataset(field)
        .map_err(|error| hdf5_read_error(archive, field, "open", error))?
        .read_f64()
        .map_err(|error| hdf5_read_error(archive, field, "read f64 data", error))?;
    let expected = expected_element_count(archive, field, &shape)?;
    if values.len() != expected {
        return Err(invalid_archive(
            archive,
            field,
            format!(
                "contains {} values but shape {shape:?} requires {expected}",
                values.len()
            ),
        ));
    }
    Ok((values, shape))
}

fn read_f64_scalar(file: &File, archive: &Path, field: &str) -> Result<f64> {
    let (values, _) = read_f64_values(file, archive, field, 0)?;
    Ok(values[0])
}

fn read_u64_scalar(file: &File, archive: &Path, field: &str) -> Result<u64> {
    let shape = read_shape(file, archive, field)?;
    if !shape.is_empty() {
        return Err(invalid_archive(
            archive,
            field,
            format!("has rank {}, expected scalar", shape.len()),
        ));
    }
    let values = file
        .dataset(field)
        .map_err(|error| hdf5_read_error(archive, field, "open", error))?
        .read_u64()
        .map_err(|error| hdf5_read_error(archive, field, "read u64 data", error))?;
    if values.len() != 1 {
        return Err(invalid_archive(
            archive,
            field,
            format!("contains {} values for its scalar shape", values.len()),
        ));
    }
    Ok(values[0])
}

fn read_string_scalar(file: &File, archive: &Path, field: &str) -> Result<String> {
    let shape = read_shape(file, archive, field)?;
    if !shape.is_empty() {
        return Err(invalid_archive(
            archive,
            field,
            format!("has rank {}, expected scalar", shape.len()),
        ));
    }
    let values = file
        .dataset(field)
        .map_err(|error| hdf5_read_error(archive, field, "open", error))?
        .read_string()
        .map_err(|error| hdf5_read_error(archive, field, "read string data", error))?;
    if values.len() != 1 {
        return Err(invalid_archive(
            archive,
            field,
            format!("contains {} values for its scalar shape", values.len()),
        ));
    }
    Ok(values.into_iter().next().unwrap())
}

fn read_f64_vector(file: &File, archive: &Path, field: &str) -> Result<Vec<f64>> {
    let (values, shape) = read_f64_values(file, archive, field, 1)?;
    if shape[0] == 0 {
        return Err(invalid_archive(archive, field, "must not be empty"));
    }
    Ok(values)
}

fn read_vector_channels(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<Vec<f64>>, [usize; 2])> {
    let (values, shape) = read_f64_values(file, archive, field, 2)?;
    if shape.iter().any(|&extent| extent == 0) {
        return Err(invalid_archive(
            archive,
            field,
            format!("has an empty dimension in shape {shape:?}"),
        ));
    }
    let data = values
        .chunks_exact(shape[1])
        .map(|channel| channel.to_vec())
        .collect();
    Ok((data, [shape[0], shape[1]]))
}

fn read_matrix_channels(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<Vec<Vec<f64>>>, [usize; 3])> {
    let (values, shape) = read_f64_values(file, archive, field, 3)?;
    if shape.iter().any(|&extent| extent == 0) {
        return Err(invalid_archive(
            archive,
            field,
            format!("has an empty dimension in shape {shape:?}"),
        ));
    }
    let channel_len = shape[1].checked_mul(shape[2]).ok_or_else(|| {
        invalid_archive(
            archive,
            field,
            format!("shape {shape:?} overflows channel size"),
        )
    })?;
    let data = values
        .chunks_exact(channel_len)
        .map(|channel| {
            channel
                .chunks_exact(shape[2])
                .map(|row| row.to_vec())
                .collect()
        })
        .collect();
    Ok((data, [shape[0], shape[1], shape[2]]))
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

fn flatten_vectors(field: &str, channels: &[Array1<f64>]) -> Result<(Vec<f64>, usize)> {
    let first = channels
        .first()
        .ok_or_else(|| invalid_field(field, "has no channels"))?;
    let len = first.len();
    if channels.iter().any(|channel| channel.len() != len) {
        return Err(invalid_field(field, "has inconsistent channel lengths"));
    }
    Ok((
        channels
            .iter()
            .flat_map(|channel| channel.iter().copied())
            .collect(),
        len,
    ))
}

fn flatten_matrices(field: &str, channels: &[Array2<f64>]) -> Result<(Vec<f64>, usize, usize)> {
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
    Ok((
        channels
            .iter()
            .flat_map(|channel| channel.iter().copied())
            .collect(),
        rows,
        columns,
    ))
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
    let (coefficients, nao, coefficient_nmo) = flatten_matrices("coeff", &wavefunction.coeff)?;
    if coefficient_nmo != nmo {
        return Err(invalid_field(
            "coeff",
            format!("has {coefficient_nmo} columns but orbital energies have length {nmo}"),
        ));
    }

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

    scf.create_dataset("mo_energy")
        .with_f64_data(&energies)
        .with_shape(&orbital_shape);
    scf.create_dataset("mo_occ")
        .with_f64_data(&occupations)
        .with_shape(&orbital_shape);
    scf.create_dataset("mo_coeff")
        .with_f64_data(&coefficients)
        .with_shape(&coefficient_shape);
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
    validate_wavefunction_for_write(wavefunction, basis, structure)?;
    let mut file = FileBuilder::new();
    let scf = file.create_group("scf");
    file.add_group(populate_scf_group(scf, wavefunction)?.finish());

    let mut native = file.create_group("tb");
    native
        .create_dataset("schema_version")
        .with_u64_data(&[SCHEMA_VERSION])
        .with_shape(&[]);
    native
        .create_dataset("format")
        .with_vlen_strings(&[FORMAT_NAME])
        .with_shape(&[]);
    let wavefunction_group = native.create_group("wavefunction");
    native.add_group(populate_wavefunction_group(wavefunction_group, wavefunction)?.finish());
    let structure_group = native.create_group("structure");
    native.add_group(populate_structure_group(structure_group, structure).finish());
    let basis_group = native.create_group("basis");
    native.add_group(populate_basis_group(basis_group, basis, structure)?.finish());
    file.add_group(native.finish());

    file.write(path).map_err(|error| {
        Error::External(format!(
            "failed to write native HDF5 wavefunction {}: {error}",
            path.display()
        ))
    })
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
        nocc,
        nuhf,
        nspin,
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
    let native = load_native_restart(path)?;
    let mut wavefunction = native.restart.to_wavefunction(basis, structure)?;
    wavefunction.nocc = native.nocc;
    wavefunction.nuhf = native.nuhf;
    wavefunction.nspin = native.nspin;
    validate_runtime_shape(path, &wavefunction, basis, structure)?;
    Ok(wavefunction)
}

pub(super) fn load_restart_data(path: &Path) -> Result<RestartData> {
    Ok(load_native_restart(path)?.restart)
}
