use crate::basis::BasisSet;
use crate::electronic::{save_wavefunction, ElectronicState};
use crate::error::{Error, Result};
use crate::fields::{validate_field_basis, FieldEvaluator, FieldKind};
use crate::io::cube::{automatic_cube_grid, write_field_cube};
use crate::io::density::{validate_density_archive, write_density_archive, DensityArchiveMode};
use crate::io::molden::{validate_molden, write_molden};
use atomio::cube::CubeGridSettings;
use mctc::io::Structure;
use std::path::{Component, Path, PathBuf};
use std::{fs::File, io::BufWriter, io::Write};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CubeArtifactKind {
    TotalDensity,
    SpinDensity,
    Orbital { spin: usize, orbital: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeArtifactRequest {
    pub path: PathBuf,
    pub kind: CubeArtifactKind,
}

#[derive(Debug, Clone, Default)]
pub struct XtbArtifactRequest {
    pub wavefunction: Option<PathBuf>,
    pub density_archive: Option<PathBuf>,
    pub molden: Option<PathBuf>,
    pub cubes: Vec<CubeArtifactRequest>,
    pub cube_grid: CubeGridSettings,
}

impl XtbArtifactRequest {
    pub fn validate(
        &self,
        basis: &BasisSet,
        structure: &Structure,
        wavefunction: &ElectronicState,
    ) -> Result<()> {
        self.cube_grid
            .validate()
            .map_err(|error| Error::InvalidInput(error.to_string()))?;
        let nao = basis.nao();
        if structure.natoms == 0 {
            return Err(Error::InvalidInput(
                "cannot write xTB artifacts for an empty structure".to_string(),
            ));
        }

        let mut paths = Vec::<(&str, &Path)>::new();
        paths.extend(
            [
                self.wavefunction
                    .as_ref()
                    .map(|path| ("wavefunction", path)),
                self.density_archive
                    .as_ref()
                    .map(|path| ("density archive", path)),
                self.molden.as_ref().map(|path| ("Molden", path)),
            ]
            .into_iter()
            .flatten()
            .map(|(name, path)| (name, path.as_path())),
        );
        paths.extend(self.cubes.iter().map(|cube| ("cube", cube.path.as_path())));
        validate_output_path_collisions(paths)?;
        let needs_orbitals = self.wavefunction.is_some()
            || self.molden.is_some()
            || self
                .cubes
                .iter()
                .any(|cube| matches!(cube.kind, CubeArtifactKind::Orbital { .. }));
        if needs_orbitals && wavefunction.has_unsolved_orbitals() {
            return Err(Error::InvalidInput(
                "orbital artifacts need virtual orbitals; take the state from the calculation's state()".into(),
            ));
        }

        if self.density_archive.is_some() {
            validate_density_archive(structure, basis, wavefunction, DensityArchiveMode::Full)?;
        }
        if self.molden.is_some() {
            validate_molden(structure, basis, wavefunction)?;
        }
        if !self.cubes.is_empty() {
            validate_field_basis(structure, basis)?;
            automatic_cube_grid(structure, self.cube_grid)?;
        }

        for cube in &self.cubes {
            match cube.kind {
                CubeArtifactKind::TotalDensity => {
                    validate_density_channels(wavefunction, nao)?;
                }
                CubeArtifactKind::SpinDensity => {
                    validate_density_channels(wavefunction, nao)?;
                    if wavefunction.density.len() == 1 {
                        let ([coeff], [alpha, beta]) =
                            (wavefunction.coeff.as_slice(), wavefunction.focc.as_slice())
                        else {
                            return Err(Error::InvalidInput(
                                "restricted spin density needs spatial orbitals and both occupations".into(),
                            ));
                        };
                        if coeff.nrows() != nao || alpha.len() != coeff.ncols() || beta.len() != coeff.ncols() {
                            return Err(Error::InvalidInput("invalid retained spin orbital dimensions".into()));
                        }
                    }
                }
                CubeArtifactKind::Orbital { spin, orbital } => {
                    let coefficients = wavefunction.coeff.get(spin).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "orbital cube spin channel {spin} is out of range"
                        ))
                    })?;
                    if coefficients.nrows() != nao {
                        return Err(Error::InvalidInput(format!(
                            "orbital coefficient row count {} does not match basis size {nao}",
                            coefficients.nrows()
                        )));
                    }
                    if orbital >= coefficients.ncols() {
                        return Err(Error::InvalidInput(format!(
                            "orbital index {orbital} is out of range for {} orbitals",
                            coefficients.ncols()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn write(
        &self,
        basis: &BasisSet,
        structure: &Structure,
        wavefunction: &ElectronicState,
    ) -> Result<()> {
        self.validate(basis, structure, wavefunction)?;
        if let Some(path) = &self.wavefunction {
            save_wavefunction(path, wavefunction, structure, basis)?;
        }
        if let Some(path) = &self.density_archive {
            write_density_archive(
                path,
                structure,
                basis,
                wavefunction,
                DensityArchiveMode::Full,
            )?;
        }
        if let Some(path) = &self.molden {
            let mut writer = artifact_writer(path)?;
            write_molden(
                &mut writer,
                structure,
                basis,
                wavefunction,
                "tb.rs shared xTB output",
            )?;
            writer.flush()?;
        }

        if self.cubes.is_empty() {
            return Ok(());
        }
        let grid = automatic_cube_grid(structure, self.cube_grid)?;
        let mut evaluator = FieldEvaluator::new(structure, basis, wavefunction)?;
        for cube in &self.cubes {
            let mut writer = artifact_writer(&cube.path)?;
            match cube.kind {
                CubeArtifactKind::TotalDensity => write_field_cube(
                    &mut writer,
                    &mut evaluator,
                    &grid,
                    FieldKind::Density,
                    "tb.rs total electron density",
                    "values in electron/bohr^3; coordinates in bohr",
                )?,
                CubeArtifactKind::SpinDensity => {
                    write_field_cube(
                        &mut writer,
                        &mut evaluator,
                        &grid,
                        FieldKind::SpinDensity,
                        "tb.rs spin density",
                        "alpha minus beta; coordinates in bohr",
                    )?;
                }
                CubeArtifactKind::Orbital { spin, orbital } => {
                    write_field_cube(
                        &mut writer,
                        &mut evaluator,
                        &grid,
                        FieldKind::Orbital {
                            spin,
                            band: orbital,
                        },
                        &format!("tb.rs molecular orbital spin={spin} orbital={orbital}"),
                        "orbital amplitude; coordinates in bohr",
                    )?;
                }
            }
            writer.flush()?;
        }
        Ok(())
    }
}

fn artifact_writer(path: &Path) -> Result<BufWriter<File>> {
    File::create(path)
        .map(BufWriter::new)
        .map_err(|error| Error::External(format!("failed to create {}: {error}", path.display())))
}

fn validate_density_channels(wavefunction: &ElectronicState, nao: usize) -> Result<()> {
    if wavefunction.density.is_empty() {
        return Err(Error::InvalidInput(
            "density cube requires wavefunction density channels".to_string(),
        ));
    }
    for (spin, density) in wavefunction.density.iter().enumerate() {
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "density channel {spin} has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
    }
    Ok(())
}

pub fn validate_output_path_collisions<'a>(
    outputs: impl IntoIterator<Item = (&'a str, &'a Path)>,
) -> Result<()> {
    let mut paths = Vec::<(&str, PathBuf)>::new();
    for (name, path) in outputs {
        let normalized = normalize_path(path)?;
        if let Some((previous, _)) = paths
            .iter()
            .find(|(_, previous_path)| *previous_path == normalized)
        {
            return Err(Error::InvalidInput(format!(
                "output path collision between {previous} and {name}: {}",
                path.display()
            )));
        }
        paths.push((name, normalized));
    }
    Ok(())
}

fn normalize_path(path: &Path) -> Result<PathBuf> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::Normal(part) => normalized.push(part),
        }
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::ElectronicState;
    use crate::xtb::gfn2::{Gfn2, Gfn2Calculation};
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "ctb-xtb-artifacts-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn hydrogen() -> (Structure, Gfn2Calculation, ElectronicState) {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calculation = Gfn2::default().prepare(structure.clone()).unwrap();
        let state = ElectronicState::new(calculation.basis(), &structure).unwrap();
        (structure, calculation, state)
    }

    #[test]
    fn artifact_request_rejects_duplicate_paths_before_writing() {
        let (structure, calculator, wavefunction) = hydrogen();
        let request = XtbArtifactRequest {
            wavefunction: Some(PathBuf::from("same.npz")),
            density_archive: Some(PathBuf::from("same.npz")),
            ..XtbArtifactRequest::default()
        };

        let error = request
            .validate(calculator.basis(), &structure, &wavefunction)
            .unwrap_err();
        assert!(error.to_string().contains("output path collision"));
    }

    #[test]
    fn periodic_fields_supported_and_missing_lattice_rejected() {
        let (structure, calculator, wavefunction) = hydrogen();
        let periodic_structure = structure.clone().with_lattice(
            mctc::io::Lattice::new(nalgebra::Matrix3::identity() * 10.0),
            mctc::io::PeriodicBoundary::Bulk,
        );
        let directory = temp_dir();
        let request = XtbArtifactRequest {
            wavefunction: Some(directory.join("state.h5")),
            cubes: vec![CubeArtifactRequest {
                path: directory.join("density.cube"),
                kind: CubeArtifactKind::TotalDensity,
            }],
            cube_grid: CubeGridSettings {
                spacing: 2.5,
                padding: 1.0,
            },
            ..XtbArtifactRequest::default()
        };
        assert!(FieldEvaluator::new(&periodic_structure, calculator.basis(), &wavefunction).is_ok());
        request
            .write(calculator.basis(), &periodic_structure, &wavefunction)
            .unwrap();
        assert!(directory.join("state.h5").exists());
        assert!(directory.join("density.cube").exists());

        let mut missing_lattice = periodic_structure;
        missing_lattice.lattice = None;
        assert!(FieldEvaluator::new(&missing_lattice, calculator.basis(), &wavefunction).is_err());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn artifact_request_validates_spin_and_orbital_cube_channels() {
        let (structure, calculator, wavefunction) = hydrogen();
        let spin_request = XtbArtifactRequest {
            cubes: vec![CubeArtifactRequest {
                path: PathBuf::from("spin.cube"),
                kind: CubeArtifactKind::SpinDensity,
            }],
            ..XtbArtifactRequest::default()
        };
        spin_request.validate(calculator.basis(), &structure, &wavefunction).unwrap();
        let mut missing_beta = wavefunction.clone();
        missing_beta.focc.truncate(1);
        assert!(spin_request.validate(calculator.basis(), &structure, &missing_beta).is_err());

        let orbital_request = XtbArtifactRequest {
            cubes: vec![CubeArtifactRequest {
                path: PathBuf::from("orbital.cube"),
                kind: CubeArtifactKind::Orbital {
                    spin: 0,
                    orbital: calculator.basis().nao(),
                },
            }],
            ..XtbArtifactRequest::default()
        };
        let error = orbital_request
            .validate(calculator.basis(), &structure, &wavefunction)
            .unwrap_err();
        assert!(error.to_string().contains("orbital index"));
    }

    #[test]
    fn shared_artifact_writer_emits_every_requested_format() {
        let (structure, calculator, mut wavefunction) = hydrogen();
        wavefunction.nuhf = 0.0;
        wavefunction.initialize_occupation(2, 2);
        wavefunction.focc[0][0] = 1.0;
        wavefunction.focc[1][0] = 1.0;
        let directory = temp_dir();
        let request = XtbArtifactRequest {
            wavefunction: Some(directory.join("state.h5")),
            density_archive: Some(directory.join("density.npz")),
            molden: Some(directory.join("orbitals.molden")),
            cubes: vec![
                CubeArtifactRequest {
                    path: directory.join("density.cube"),
                    kind: CubeArtifactKind::TotalDensity,
                },
                CubeArtifactRequest {
                    path: directory.join("spin.cube"),
                    kind: CubeArtifactKind::SpinDensity,
                },
                CubeArtifactRequest {
                    path: directory.join("orbital.cube"),
                    kind: CubeArtifactKind::Orbital {
                        spin: 0,
                        orbital: 0,
                    },
                },
            ],
            cube_grid: CubeGridSettings {
                spacing: 2.0,
                padding: 1.0,
            },
        };

        request
            .write(calculator.basis(), &structure, &wavefunction)
            .unwrap();

        for filename in [
            "state.h5",
            "density.npz",
            "orbitals.molden",
            "density.cube",
            "spin.cube",
            "orbital.cube",
        ] {
            let metadata = std::fs::metadata(directory.join(filename)).unwrap();
            assert!(metadata.len() > 0, "empty artifact {filename}");
        }
        let molden = std::fs::read_to_string(directory.join("orbitals.molden")).unwrap();
        assert!(molden.starts_with("[Molden Format]"));
        let archive = atomio::hdf5::File::open(directory.join("state.h5")).unwrap();
        assert_eq!(
            archive
                .dataset("tb/basis/ao_to_atom")
                .unwrap()
                .read_u64()
                .unwrap(),
            calculator
                .basis()
                .ao2at
                .iter()
                .map(|&atom| atom as u64)
                .collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn artifact_preflight_rejects_malformed_molden_before_creating_any_file() {
        let (structure, calculator, mut wavefunction) = hydrogen();
        let directory = temp_dir();
        wavefunction.coeff[0] = ndarray::Array2::zeros((calculator.basis().nao() - 1, 1));
        let request = XtbArtifactRequest {
            wavefunction: Some(directory.join("state.npz")),
            molden: Some(directory.join("orbitals.molden")),
            ..XtbArtifactRequest::default()
        };

        assert!(request
            .write(calculator.basis(), &structure, &wavefunction)
            .is_err());
        assert!(!directory.join("state.npz").exists());
        assert!(!directory.join("orbitals.molden").exists());
        let _ = std::fs::remove_dir_all(directory);
    }
}
