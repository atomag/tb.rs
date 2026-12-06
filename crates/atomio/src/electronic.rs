//! Shared PySCF SCF datasets accept real arrays or serialized complex arrays.

use crate::{invalid, Result};
use hdf5_lite::{make_f64_type, CompoundTypeBuilder, DatasetBuilder, File, GroupBuilder};
use std::path::Path;

pub enum Values<'a> {
    Real(&'a [f64]),
    RealBytes(Vec<u8>),
    ComplexBytes(Vec<u8>),
}

pub struct Orbitals<'a> {
    pub total_energy: Option<f64>,
    pub orbital_shape: &'a [u64],
    pub coefficient_shape: &'a [u64],
    pub energies: Values<'a>,
    pub occupations: Values<'a>,
    pub coefficients: Values<'a>,
}

fn count(shape: &[u64]) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &m| {
        usize::try_from(m)
            .ok()
            .filter(|&m| m > 0)
            .and_then(|m| n.checked_mul(m))
            .ok_or_else(|| {
                invalid("electronic array dimensions must be positive and fit in memory")
            })
    })
}

impl Values<'_> {
    fn validate(&self, count: usize, complex: bool) -> Result<()> {
        let valid = match self {
            Self::Real(values) => values.len() == count && values.iter().all(|x| x.is_finite()),
            Self::RealBytes(bytes) | Self::ComplexBytes(bytes) => {
                let stride = if matches!(self, Self::ComplexBytes(_)) {
                    16
                } else {
                    8
                };
                (complex || stride == 8)
                    && count.checked_mul(stride) == Some(bytes.len())
                    && bytes
                        .chunks_exact(8)
                        .all(|v| f64::from_le_bytes(v.try_into().unwrap()).is_finite())
            }
        };
        if !valid {
            return Err(invalid(
                "electronic array values or datatype do not match their dimensions",
            ));
        }
        Ok(())
    }

    fn write(self, dataset: &mut DatasetBuilder, count: usize, shape: &[u64]) {
        match self {
            Self::Real(values) => {
                dataset.with_f64_data(values);
            }
            Self::RealBytes(bytes) => {
                dataset.with_raw_data(make_f64_type(), bytes, count as u64);
            }
            Self::ComplexBytes(bytes) => {
                let datatype = CompoundTypeBuilder::new()
                    .f64_field("r")
                    .f64_field("i")
                    .build();
                dataset.with_compound_data(datatype, bytes, count as u64);
            }
        }
        dataset.with_shape(shape);
    }
}

pub fn write_orbitals(group: &mut GroupBuilder, orbitals: Orbitals<'_>) -> Result<()> {
    let n = orbitals.orbital_shape.len();
    if n == 0
        || orbitals.coefficient_shape.len() != n + 1
        || orbitals.coefficient_shape[..n - 1] != orbitals.orbital_shape[..n - 1]
        || orbitals.coefficient_shape[n] != orbitals.orbital_shape[n - 1]
        || orbitals.total_energy.is_some_and(|x| !x.is_finite())
    {
        return Err(invalid(
            "SCF arrays require matching spin, k-point, and band axes",
        ));
    }
    let n_orbitals = count(orbitals.orbital_shape)?;
    let n_coefficients = count(orbitals.coefficient_shape)?;
    orbitals.energies.validate(n_orbitals, false)?;
    orbitals.occupations.validate(n_orbitals, false)?;
    orbitals.coefficients.validate(n_coefficients, true)?;
    if let Some(energy) = orbitals.total_energy {
        group
            .create_dataset("e_tot")
            .with_f64_data(&[energy])
            .with_shape(&[]);
    }
    orbitals.energies.write(
        group.create_dataset("mo_energy"),
        n_orbitals,
        orbitals.orbital_shape,
    );
    orbitals.occupations.write(
        group.create_dataset("mo_occ"),
        n_orbitals,
        orbitals.orbital_shape,
    );
    orbitals.coefficients.write(
        group.create_dataset("mo_coeff"),
        n_coefficients,
        orbitals.coefficient_shape,
    );
    Ok(())
}

pub struct ScfMetadata<'a> {
    pub density: &'a [f64],
    pub density_shape: &'a [u64],
    pub density_source: &'a str,
    pub ao_permutation: &'a [u64],
    pub ao_convention: &'a str,
    pub coefficient_axes: &'a str,
    pub spin_convention: &'a str,
    pub density_representation: &'a str,
    pub total_energy_hartree: Option<f64>,
    pub electronvolt_per_hartree: Option<f64>,
    pub overlap: Option<(&'a [f64], &'a [u64])>,
    pub periodic_gamma_kpoint: bool,
}

pub fn write_scf_metadata(group: &mut GroupBuilder, meta: ScfMetadata<'_>) -> Result<()> {
    group
        .create_dataset("density")
        .with_f64_data(meta.density)
        .with_shape(meta.density_shape);
    group
        .create_dataset("density_source")
        .with_vlen_strings(&[meta.density_source])
        .with_shape(&[]);
    group
        .create_dataset("ao_permutation")
        .with_u64_data(meta.ao_permutation)
        .with_shape(&[meta.ao_permutation.len() as u64]);
    group
        .create_dataset("spin_convention")
        .with_vlen_strings(&[meta.spin_convention])
        .with_shape(&[]);
    group
        .create_dataset("energy_unit")
        .with_vlen_strings(&["hartree"])
        .with_shape(&[]);
    group
        .create_dataset("density_representation")
        .with_vlen_strings(&[meta.density_representation])
        .with_shape(&[]);
    if let Some(energy) = meta.total_energy_hartree {
        if !energy.is_finite() {
            return Err(invalid("SCF total energy is not finite"));
        }
        if let Some(conversion) = meta.electronvolt_per_hartree {
            if !conversion.is_finite() || conversion <= 0.0 {
                return Err(invalid(
                    "electronvolt_per_hartree must be positive and finite",
                ));
            }
            group
                .create_dataset("electronvolt_per_hartree")
                .with_f64_data(&[conversion])
                .with_shape(&[]);
            group
                .create_dataset("e_tot_ev")
                .with_f64_data(&[energy * conversion])
                .with_shape(&[]);
        }
    }
    if let Some((overlap, shape)) = meta.overlap {
        group
            .create_dataset("overlap")
            .with_f64_data(overlap)
            .with_shape(shape);
    }
    group
        .create_dataset("ao_convention")
        .with_vlen_strings(&[meta.ao_convention])
        .with_shape(&[]);
    group
        .create_dataset("coefficient_axes")
        .with_vlen_strings(&[meta.coefficient_axes])
        .with_shape(&[]);
    if meta.periodic_gamma_kpoint {
        group
            .create_dataset("kpoints_scaled")
            .with_f64_data(&[0.0; 3])
            .with_shape(&[1, 3]);
        group
            .create_dataset("kpoint_weights")
            .with_f64_data(&[1.0])
            .with_shape(&[1]);
    }
    Ok(())
}

fn archive_error(archive: &Path, field: &str, message: impl std::fmt::Display) -> crate::Error {
    invalid(format!(
        "native HDF5 wavefunction '{}' dataset '{}' {message}",
        archive.display(),
        field
    ))
}

fn read_error(
    archive: &Path,
    field: &str,
    action: &str,
    error: impl std::fmt::Display,
) -> crate::Error {
    archive_error(archive, field, format!("failed to {action}: {error}"))
}

pub fn read_shape(file: &File, archive: &Path, field: &str) -> Result<Vec<usize>> {
    file.dataset(field)
        .map_err(|error| read_error(archive, field, "open", error))?
        .shape()
        .map_err(|error| read_error(archive, field, "read shape", error))?
        .into_iter()
        .map(|extent| {
            usize::try_from(extent).map_err(|_| {
                archive_error(
                    archive,
                    field,
                    format!("extent {extent} cannot be represented on this platform"),
                )
            })
        })
        .collect()
}

pub fn read_f64_values(
    file: &File,
    archive: &Path,
    field: &str,
    expected_rank: usize,
) -> Result<(Vec<f64>, Vec<usize>)> {
    let shape = read_shape(file, archive, field)?;
    if shape.len() != expected_rank {
        return Err(archive_error(
            archive,
            field,
            format!("has rank {}, expected {expected_rank}", shape.len()),
        ));
    }
    let values = file
        .dataset(field)
        .map_err(|error| read_error(archive, field, "open", error))?
        .read_f64()
        .map_err(|error| read_error(archive, field, "read f64 data", error))?;
    let expected = shape.iter().try_fold(1_usize, |count, &extent| {
        count.checked_mul(extent).ok_or_else(|| {
            archive_error(
                archive,
                field,
                format!("shape {shape:?} overflows element count"),
            )
        })
    })?;
    if values.len() != expected {
        return Err(archive_error(
            archive,
            field,
            format!(
                "contains {} values but shape {shape:?} requires {expected}",
                values.len()
            ),
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(archive_error(archive, field, "contains nonfinite values"));
    }
    Ok((values, shape))
}

pub fn read_f64_scalar(file: &File, archive: &Path, field: &str) -> Result<f64> {
    let (values, _) = read_f64_values(file, archive, field, 0)?;
    Ok(values[0])
}

pub fn read_u64_scalar(file: &File, archive: &Path, field: &str) -> Result<u64> {
    let shape = read_shape(file, archive, field)?;
    if !shape.is_empty() {
        return Err(archive_error(
            archive,
            field,
            format!("has rank {}, expected scalar", shape.len()),
        ));
    }
    let values = file
        .dataset(field)
        .map_err(|error| read_error(archive, field, "open", error))?
        .read_u64()
        .map_err(|error| read_error(archive, field, "read u64 data", error))?;
    if values.len() != 1 {
        return Err(archive_error(
            archive,
            field,
            format!("contains {} values for its scalar shape", values.len()),
        ));
    }
    Ok(values[0])
}

pub fn read_string_scalar(file: &File, archive: &Path, field: &str) -> Result<String> {
    let shape = read_shape(file, archive, field)?;
    if !shape.is_empty() {
        return Err(archive_error(
            archive,
            field,
            format!("has rank {}, expected scalar", shape.len()),
        ));
    }
    let values = file
        .dataset(field)
        .map_err(|error| read_error(archive, field, "open", error))?
        .read_string()
        .map_err(|error| read_error(archive, field, "read string data", error))?;
    if values.len() != 1 {
        return Err(archive_error(
            archive,
            field,
            format!("contains {} values for its scalar shape", values.len()),
        ));
    }
    Ok(values.into_iter().next().unwrap())
}

pub fn read_f64_vector(file: &File, archive: &Path, field: &str) -> Result<Vec<f64>> {
    let (values, shape) = read_f64_values(file, archive, field, 1)?;
    if shape[0] == 0 {
        return Err(archive_error(archive, field, "must not be empty"));
    }
    Ok(values)
}

pub fn read_vector_channels(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<Vec<f64>>, [usize; 2])> {
    let (values, shape) = read_f64_values(file, archive, field, 2)?;
    if shape.iter().any(|&extent| extent == 0) {
        return Err(archive_error(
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

pub fn read_matrix_channels_flat(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<f64>, [usize; 3])> {
    let (values, shape) = read_f64_values(file, archive, field, 3)?;
    if shape.iter().any(|&extent| extent == 0) {
        return Err(archive_error(
            archive,
            field,
            format!("has an empty dimension in shape {shape:?}"),
        ));
    }
    shape[1].checked_mul(shape[2]).ok_or_else(|| {
        archive_error(
            archive,
            field,
            format!("shape {shape:?} overflows channel size"),
        )
    })?;
    Ok((values, [shape[0], shape[1], shape[2]]))
}

pub fn read_matrix_channels(
    file: &File,
    archive: &Path,
    field: &str,
) -> Result<(Vec<Vec<Vec<f64>>>, [usize; 3])> {
    let (values, shape) = read_matrix_channels_flat(file, archive, field)?;
    let channel_len = shape[1] * shape[2];
    let data = values
        .chunks_exact(channel_len)
        .map(|channel| {
            channel
                .chunks_exact(shape[2])
                .map(|row| row.to_vec())
                .collect()
        })
        .collect();
    Ok((data, shape))
}
