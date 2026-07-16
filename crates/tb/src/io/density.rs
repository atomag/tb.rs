//! AO density and basis archive output shared by xTB methods.

use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::io::numpy::{save_npz_archive, NpzArray};
use crate::wavefunction::Wavefunction;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::Array2;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityArchiveMode {
    Full,
    MetadataOnly,
}

pub fn write_density_archive(
    path: impl AsRef<Path>,
    structure: &Structure,
    basis: &BasisSet,
    wavefunction: &Wavefunction,
    mode: DensityArchiveMode,
) -> Result<()> {
    validate_density_archive(structure, basis, wavefunction, mode)?;
    let nao = basis.nao();
    let nsh = basis.nsh();
    let mut entries = Vec::new();
    if mode == DensityArchiveMode::Full {
        let mut density = Vec::with_capacity(nao * nao * wavefunction.density.len());
        let mut total_density = Array2::<Real>::zeros((nao, nao));
        for (spin, channel) in wavefunction.density.iter().enumerate() {
            debug_assert_eq!(
                channel.dim(),
                (nao, nao),
                "validated density channel {spin}"
            );
            total_density += channel;
            density.extend(flatten_matrix_fortran(channel));
        }
        entries.push(NpzArray::f64(
            "density",
            density,
            vec![nao, nao, wavefunction.density.len()],
        ));
        entries.push(NpzArray::f64(
            "total_density",
            flatten_matrix_fortran(&total_density),
            vec![nao, nao],
        ));
    }

    let shell_arrays = shell_basis_arrays(basis)?;
    entries.extend([
        NpzArray::f64(
            "positions",
            flatten_positions_fortran(structure),
            vec![structure.natoms, 3],
        ),
        NpzArray::f64("lattice", flatten_lattice_fortran(structure), vec![3, 3]),
        NpzArray::i32("periodic", vec![periodic_code(structure.periodic)], vec![1]),
        NpzArray::i32("nat", vec![usize_to_i32("nat", structure.natoms)?], vec![1]),
        NpzArray::i32("nao", vec![usize_to_i32("nao", nao)?], vec![1]),
        NpzArray::i32("nsh", vec![usize_to_i32("nsh", nsh)?], vec![1]),
        NpzArray::i32(
            "nspin",
            vec![usize_to_i32("nspin", wavefunction.density.len())?],
            vec![1],
        ),
        NpzArray::i32(
            "atomic_numbers",
            structure
                .elements
                .iter()
                .enumerate()
                .map(|(atom, element)| {
                    usize_to_i32(
                        &format!("atomic_numbers[{atom}]"),
                        element.atomic_number() as usize,
                    )
                })
                .collect::<Result<Vec<_>>>()?,
            vec![structure.natoms],
        ),
        NpzArray::i32(
            "ao_to_atom",
            usize_slice_to_i32("ao_to_atom", &basis.ao2at)?,
            vec![nao],
        ),
        NpzArray::i32(
            "ao_to_shell",
            usize_slice_to_i32("ao_to_shell", &basis.ao2sh)?,
            vec![nao],
        ),
        NpzArray::i32(
            "shell_to_atom",
            usize_slice_to_i32("shell_to_atom", &basis.sh2at)?,
            vec![nsh],
        ),
        NpzArray::i32("shell_l", shell_arrays.shell_l, vec![nsh]),
        NpzArray::i32("shell_nprim", shell_arrays.shell_nprim, vec![nsh]),
        NpzArray::i32("shell_ao_offset", shell_arrays.shell_ao_offset, vec![nsh]),
        NpzArray::i32("shell_nfunc", shell_arrays.shell_nfunc, vec![nsh]),
        NpzArray::f64(
            "shell_exponents",
            shell_arrays.shell_exponents,
            vec![nsh, shell_arrays.max_nprim],
        ),
        NpzArray::f64(
            "shell_coefficients",
            shell_arrays.shell_coefficients,
            vec![nsh, shell_arrays.max_nprim],
        ),
    ]);
    save_npz_archive(path.as_ref(), &entries)?;
    Ok(())
}

/// Validate an AO density archive without opening an output file.
pub fn validate_density_archive(
    structure: &Structure,
    basis: &BasisSet,
    wavefunction: &Wavefunction,
    mode: DensityArchiveMode,
) -> Result<()> {
    if structure.elements.len() != structure.natoms
        || structure.positions.len() != structure.natoms
        || basis.nsh_at.len() != structure.natoms
        || basis.ish_at.len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "density archive structure and basis atom mappings are inconsistent".to_string(),
        ));
    }
    if wavefunction.density.is_empty() {
        return Err(Error::InvalidInput(
            "wavefunction has no density channels".to_string(),
        ));
    }
    if mode == DensityArchiveMode::Full {
        let nao = basis.nao();
        for (spin, channel) in wavefunction.density.iter().enumerate() {
            if channel.dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "density channel {spin} has shape {:?}, expected ({nao}, {nao})",
                    channel.dim()
                )));
            }
        }
    }
    shell_basis_arrays(basis).map(|_| ())
}

fn flatten_matrix_fortran(matrix: &Array2<Real>) -> Vec<Real> {
    let mut values = Vec::with_capacity(matrix.len());
    for column in 0..matrix.ncols() {
        for row in 0..matrix.nrows() {
            values.push(matrix[[row, column]]);
        }
    }
    values
}

fn flatten_positions_fortran(structure: &Structure) -> Vec<Real> {
    let mut values = Vec::with_capacity(structure.natoms * 3);
    for axis in 0..3 {
        for position in &structure.positions {
            values.push([position.x, position.y, position.z][axis]);
        }
    }
    values
}

fn flatten_lattice_fortran(structure: &Structure) -> Vec<Real> {
    let mut values = Vec::with_capacity(9);
    for column in 0..3 {
        for row in 0..3 {
            values.push(
                structure
                    .lattice
                    .as_ref()
                    .map(|lattice| lattice.vectors[(row, column)])
                    .unwrap_or(0.0),
            );
        }
    }
    values
}

fn periodic_code(periodic: PeriodicBoundary) -> i32 {
    match periodic {
        PeriodicBoundary::None => 0,
        PeriodicBoundary::Chain => 1,
        PeriodicBoundary::Slab => 2,
        PeriodicBoundary::Bulk => 3,
    }
}

fn usize_slice_to_i32(name: &str, values: &[usize]) -> Result<Vec<i32>> {
    values
        .iter()
        .enumerate()
        .map(|(index, &value)| usize_to_i32(&format!("{name}[{index}]"), value))
        .collect()
}

fn usize_to_i32(name: &str, value: usize) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| Error::InvalidInput(format!("{name} value {value} exceeds i32 range")))
}

struct ShellBasisArrays {
    shell_l: Vec<i32>,
    shell_nprim: Vec<i32>,
    shell_ao_offset: Vec<i32>,
    shell_nfunc: Vec<i32>,
    shell_exponents: Vec<Real>,
    shell_coefficients: Vec<Real>,
    max_nprim: usize,
}

fn shell_basis_arrays(basis: &BasisSet) -> Result<ShellBasisArrays> {
    let nsh = basis.nsh();
    let mut max_nprim = 0usize;
    let mut shell_l = Vec::with_capacity(nsh);
    let mut shell_nprim = Vec::with_capacity(nsh);
    let mut shell_ao_offset = Vec::with_capacity(nsh);
    let mut shell_nfunc = Vec::with_capacity(nsh);
    let mut exponents_by_shell = Vec::with_capacity(nsh);
    let mut coefficients_by_shell = Vec::with_capacity(nsh);
    for shell in 0..nsh {
        let cgto = basis.shell_cgto(shell)?;
        max_nprim = max_nprim.max(cgto.nprim);
        shell_l.push(usize_to_i32("shell_l", cgto.angular)?);
        shell_nprim.push(usize_to_i32("shell_nprim", cgto.nprim)?);
        shell_ao_offset.push(usize_to_i32("shell_ao_offset", basis.iao_sh[shell])?);
        shell_nfunc.push(usize_to_i32("shell_nfunc", basis.nao_sh[shell])?);
        exponents_by_shell.push(cgto.exponents.clone());
        coefficients_by_shell.push(cgto.coefficients.clone());
    }

    let mut shell_exponents = Vec::with_capacity(nsh * max_nprim);
    let mut shell_coefficients = Vec::with_capacity(nsh * max_nprim);
    for primitive in 0..max_nprim {
        for shell in 0..nsh {
            shell_exponents.push(
                exponents_by_shell[shell]
                    .get(primitive)
                    .copied()
                    .unwrap_or(0.0),
            );
            shell_coefficients.push(
                coefficients_by_shell[shell]
                    .get(primitive)
                    .copied()
                    .unwrap_or(0.0),
            );
        }
    }
    Ok(ShellBasisArrays {
        shell_l,
        shell_nprim,
        shell_ao_offset,
        shell_nfunc,
        shell_exponents,
        shell_coefficients,
        max_nprim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::numpy::{load_npz_i4, load_npz_rdp_2d, load_npz_rdp_3d};
    use crate::xtb::calculator::XtbCalculator;
    use mctc::io::Element;
    use nalgebra::Point3;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn water_state() -> (Structure, XtbCalculator, Wavefunction) {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.96, 0.0, 0.0),
                Point3::new(-0.24, 0.93, 0.0),
            ],
        )
        .unwrap();
        let calculator = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wavefunction = Wavefunction::new(&calculator.basis, &structure).unwrap();
        wavefunction.initialize_occupation(structure.nelectrons(), 1);
        wavefunction.coeff[0] = Array2::eye(calculator.basis.nao());
        wavefunction.update_density();
        (structure, calculator, wavefunction)
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "ctb-density-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn full_archive_contains_density_geometry_and_basis_arrays() {
        let (structure, calculator, wavefunction) = water_state();
        let path = temp_path("full.npz");
        write_density_archive(
            &path,
            &structure,
            &calculator.basis,
            &wavefunction,
            DensityArchiveMode::Full,
        )
        .unwrap();

        let (density, nspin, nao_rows, nao_cols) = load_npz_rdp_3d(&path, "density").unwrap();
        assert_eq!(
            (nspin, nao_rows, nao_cols),
            (1, calculator.basis.nao(), calculator.basis.nao())
        );
        assert_eq!(
            density.len(),
            calculator.basis.nao() * calculator.basis.nao()
        );
        let (_, total_rows, total_cols) = load_npz_rdp_2d(&path, "total_density").unwrap();
        assert_eq!(
            (total_rows, total_cols),
            (calculator.basis.nao(), calculator.basis.nao())
        );
        assert_eq!(load_npz_i4(&path, "atomic_numbers").unwrap(), vec![8, 1, 1]);
        assert_eq!(
            load_npz_i4(&path, "shell_l").unwrap().len(),
            calculator.basis.nsh()
        );
        assert_eq!(
            load_npz_i4(&path, "shell_nprim").unwrap().len(),
            calculator.basis.nsh()
        );
        let (_, atoms, axes) = load_npz_rdp_2d(&path, "positions").unwrap();
        assert_eq!((atoms, axes), (3, 3));

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn metadata_archive_omits_density_payloads() {
        let (structure, calculator, wavefunction) = water_state();
        let path = temp_path("metadata.npz");
        write_density_archive(
            &path,
            &structure,
            &calculator.basis,
            &wavefunction,
            DensityArchiveMode::MetadataOnly,
        )
        .unwrap();

        assert!(load_npz_rdp_3d(&path, "density").is_err());
        assert!(load_npz_rdp_2d(&path, "total_density").is_err());
        assert_eq!(load_npz_i4(&path, "nspin").unwrap(), vec![1]);
        assert_eq!(load_npz_i4(&path, "atomic_numbers").unwrap(), vec![8, 1, 1]);

        let _ = std::fs::remove_file(path);
    }
}
