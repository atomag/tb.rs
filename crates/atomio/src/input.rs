//! TOML describes a job. Calculator owners validate their own method settings.

use crate::{invalid, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobInput {
    pub version: u32,
    pub task: String,
    pub geometry: GeometryInput,
    pub calculator: toml::Table,
    pub output: OutputInput,
    #[serde(default)]
    pub restart: Option<RestartInput>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryInput {
    pub file: PathBuf,
    pub format: Option<String>,
    pub frame: Option<isize>,
    pub charge: Option<f64>,
    pub multiplicity: Option<u64>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputInput {
    #[serde(default)]
    pub file: PathBuf,
    pub density: Option<DensityInput>,
    #[serde(default)]
    pub trajectory: crate::output::Settings,
    #[serde(default)]
    pub checkpoint: Option<CheckpointInput>,
    #[serde(default)]
    pub console: crate::output::Settings,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointInput {
    pub file: PathBuf,
    #[serde(default)]
    pub io: crate::output::Settings,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DensityInput {
    #[serde(default = "default_density_file")]
    pub file: PathBuf,
    pub shape: [usize; 3],
    #[serde(default = "default_margin")]
    pub margin: f64,
    #[serde(default)]
    pub spin_density: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestartInput {
    pub file: PathBuf,
}

fn default_margin() -> f64 {
    3.0
}

fn default_density_file() -> PathBuf {
    "chg.cube".into()
}

fn resolve(base: &Path, file: &mut PathBuf) -> Result<()> {
    if file.as_os_str().is_empty() {
        return Err(invalid("input paths must not be empty"));
    }
    if file.is_relative() {
        *file = base.join(&*file);
    }
    Ok(())
}

fn require_hdf5(path: &Path) -> Result<()> {
    if !matches!(
        path.extension().and_then(|x| x.to_str()),
        Some("h5" | "hdf5")
    ) {
        return Err(invalid(
            "output and restart files require an HDF5 extension (.h5)",
        ));
    }
    Ok(())
}

impl JobInput {
    pub fn from_toml(text: &str, base: &Path) -> Result<Self> {
        let mut input: Self = toml::from_str(text)?;
        if input.version != 1 || !matches!(input.task.as_str(), "singlepoint" | "optimize" | "md") {
            return Err(invalid("unsupported input version or task"));
        }
        if !matches!(
            input.calculator.get("engine").and_then(toml::Value::as_str),
            Some("qc" | "tb" | "mlip")
        ) {
            return Err(invalid("calculator.engine must be qc, tb, or mlip"));
        }
        if input.geometry.multiplicity == Some(0)
            || input.geometry.charge.is_some_and(|x| !x.is_finite())
        {
            return Err(invalid(
                "charge must be finite and multiplicity must be positive",
            ));
        }
        if let Some(density) = &input.output.density {
            if density.shape.contains(&0)
                || !density.margin.is_finite()
                || density.margin <= 0.0
                || density
                    .shape
                    .iter()
                    .try_fold(1usize, |n, &m| n.checked_mul(m))
                    .is_none()
            {
                return Err(invalid(
                    "density requires positive dimensions and a positive finite margin",
                ));
            }
        }
        let electronic =
            input.calculator.get("engine").and_then(toml::Value::as_str) != Some("mlip");
        if input.output.file.as_os_str().is_empty() {
            input.output.file = match input.task.as_str() {
                "md" => "md.traj",
                "optimize" => "opt.traj",
                _ if !electronic => "results.traj",
                _ => "wfn.h5",
            }
            .into();
        }
        resolve(base, &mut input.geometry.file)?;
        resolve(base, &mut input.output.file)?;
        if input.task == "singlepoint" && electronic {
            require_hdf5(&input.output.file)?;
        } else if !matches!(
            input.output.file.extension().and_then(|v| v.to_str()),
            Some("traj" | "h5" | "hdf5" | "xyz" | "extxyz")
        ) {
            return Err(invalid(
                "trajectory output requires .traj, .h5, .xyz, or .extxyz",
            ));
        }
        if let Some(density) = &mut input.output.density {
            resolve(base, &mut density.file)?;
            if !matches!(
                density.file.extension().and_then(|v| v.to_str()),
                Some("cube" | "cub" | "h5" | "hdf5")
            ) {
                return Err(invalid("density output requires .cube or .h5"));
            }
            if density.file == input.output.file || density.file == input.geometry.file {
                return Err(invalid(
                    "density output must differ from geometry and primary output",
                ));
            }
        }
        input.output.trajectory.validate()?;
        input.output.console.validate()?;
        if let Some(checkpoint) = &mut input.output.checkpoint {
            checkpoint.io.validate()?;
            resolve(base, &mut checkpoint.file)?;
            require_hdf5(&checkpoint.file)?;
            if checkpoint.file == input.output.file || checkpoint.file == input.geometry.file {
                return Err(invalid(
                    "checkpoint output must differ from trajectory and geometry files",
                ));
            }
        }
        if let Some(restart) = &mut input.restart {
            resolve(base, &mut restart.file)?;
            require_hdf5(&restart.file)?;
        }
        if input.geometry.file == input.output.file {
            return Err(invalid("output must differ from the geometry input file"));
        }
        Ok(input)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let absolute = std::fs::canonicalize(path)?;
        Self::from_toml(
            &std::fs::read_to_string(&absolute)?,
            absolute.parent().unwrap(),
        )
    }
}
