use crate::optimize::{
    dot, max_abs, Optimizable, OptimizerCore, OptimizerRunResult, OptimizerTraceEntry,
};
use crate::{Error, Result};
use mctc::env::Real;
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const DEFAULT_MAXSTEP_BOHR: Real = 0.2 / 0.529_177_210_92;

#[derive(Debug)]
pub struct Bfgs {
    max_steps: usize,
    fmax: Real,
    maxstep_bohr: Real,
    alpha: Real,
    hessian: Option<DMatrix<Real>>,
    pos0: Option<Vec<Real>>,
    forces0: Option<Vec<Real>>,
    log: Option<OptimizerLog>,
}

pub type BFGS = Bfgs;

#[derive(Debug)]
pub struct OptimizerLog {
    writer: BufWriter<File>,
}

#[derive(Debug, Clone)]
pub struct BfgsRestart {
    pub max_steps: usize,
    pub fmax: Real,
    pub maxstep_bohr: Real,
    pub alpha: Real,
    pub hessian: Option<Vec<Vec<Real>>>,
    pub pos0: Option<Vec<Real>>,
    pub forces0: Option<Vec<Real>>,
}

impl Default for Bfgs {
    fn default() -> Self {
        Self::new()
    }
}

impl Bfgs {
    pub fn new() -> Self {
        Self {
            max_steps: 250,
            fmax: 1.0e-4,
            maxstep_bohr: DEFAULT_MAXSTEP_BOHR,
            alpha: 70.0,
            hessian: None,
            pos0: None,
            forces0: None,
            log: None,
        }
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_fmax(mut self, fmax: Real) -> Self {
        self.fmax = fmax;
        self
    }

    pub fn with_maxstep_bohr(mut self, maxstep_bohr: Real) -> Self {
        self.maxstep_bohr = maxstep_bohr;
        self
    }

    pub fn with_maxstep_angstrom(mut self, maxstep_angstrom: Real) -> Self {
        self.maxstep_bohr = maxstep_angstrom / 0.529_177_210_92;
        self
    }

    pub fn with_alpha(mut self, alpha: Real) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_log(mut self, log: OptimizerLog) -> Self {
        self.log = Some(log);
        self
    }

    pub fn from_restart(restart: BfgsRestart) -> Self {
        let hessian = restart.hessian.map(|rows| {
            let nrows = rows.len();
            let ncols = rows.first().map_or(0, Vec::len);
            let values = rows.into_iter().flatten().collect::<Vec<_>>();
            DMatrix::from_row_slice(nrows, ncols, &values)
        });
        Self {
            max_steps: restart.max_steps,
            fmax: restart.fmax,
            maxstep_bohr: restart.maxstep_bohr,
            alpha: restart.alpha,
            hessian,
            pos0: restart.pos0,
            forces0: restart.forces0,
            log: None,
        }
    }

    pub fn restart(&self) -> BfgsRestart {
        BfgsRestart {
            max_steps: self.max_steps,
            fmax: self.fmax,
            maxstep_bohr: self.maxstep_bohr,
            alpha: self.alpha,
            hessian: self.hessian.as_ref().map(|hessian| {
                (0..hessian.nrows())
                    .map(|row| {
                        (0..hessian.ncols())
                            .map(|col| hessian[(row, col)])
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            }),
            pos0: self.pos0.clone(),
            forces0: self.forces0.clone(),
        }
    }

    pub fn run<O: Optimizable>(&mut self, optimizable: &mut O) -> Result<OptimizerRunResult> {
        if self.max_steps == 0 {
            return Err(Error::InvalidInput(
                "BFGS max_steps must be positive".to_string(),
            ));
        }
        if self.fmax <= 0.0 {
            return Err(Error::InvalidInput(
                "BFGS fmax must be positive".to_string(),
            ));
        }
        if self.maxstep_bohr <= 0.0 {
            return Err(Error::InvalidInput(
                "BFGS maxstep must be positive".to_string(),
            ));
        }
        if self.alpha <= 0.0 {
            return Err(Error::InvalidInput(
                "BFGS alpha must be positive".to_string(),
            ));
        }

        let ndofs = optimizable.ndofs();
        if self.hessian.is_none() {
            self.hessian = Some(DMatrix::identity(ndofs, ndofs) * self.alpha);
        }
        if let Some(log) = self.log.as_mut() {
            log.write_header()?;
        }

        let mut trace = Vec::new();
        let mut gradient = optimizable.get_gradient()?;
        OptimizerCore::validate_x_len(ndofs, gradient.len(), "BFGS gradient")?;
        let mut fmax = OptimizerCore::max_gradient_norm(optimizable, &gradient);
        if optimizable.converged(&gradient, self.fmax) {
            let energy = optimizable.get_value()?;
            return Ok(OptimizerRunResult {
                converged: true,
                steps: 0,
                final_energy: energy,
                final_fmax: fmax,
                trace,
            });
        }

        let mut steps = 0;
        for step in 0..self.max_steps {
            let pos = optimizable.get_x();
            let (dpos, max_step) = self.prepare_step(optimizable, &pos, &gradient)?;
            let new_pos = pos
                .iter()
                .zip(dpos.iter())
                .map(|(position, displacement)| position + displacement)
                .collect::<Vec<_>>();
            optimizable.set_x(&new_pos)?;

            steps = step + 1;
            gradient = optimizable.get_gradient()?;
            fmax = OptimizerCore::max_gradient_norm(optimizable, &gradient);
            let energy = optimizable.get_value()?;
            trace.push(OptimizerTraceEntry {
                step: steps,
                energy,
                fmax,
                max_step,
            });
            if let Some(log) = self.log.as_mut() {
                log.write_step(steps, energy, fmax, max_step)?;
            }
            if optimizable.converged(&gradient, self.fmax) {
                return Ok(OptimizerRunResult {
                    converged: true,
                    steps,
                    final_energy: energy,
                    final_fmax: fmax,
                    trace,
                });
            }
        }

        let final_energy = optimizable.get_value()?;
        Ok(OptimizerRunResult {
            converged: false,
            steps,
            final_energy,
            final_fmax: fmax,
            trace,
        })
    }

    fn prepare_step<O: Optimizable>(
        &mut self,
        optimizable: &O,
        pos: &[Real],
        gradient: &[Real],
    ) -> Result<(Vec<Real>, Real)> {
        let forces = gradient.iter().map(|value| -*value).collect::<Vec<_>>();
        self.update(pos, &forces)?;

        let hessian = self
            .hessian
            .as_ref()
            .expect("BFGS Hessian initialized before prepare_step");
        let eig = SymmetricEigen::new(hessian.clone());
        let gradient_vector = DVector::from_column_slice(gradient);
        let projected = eig.eigenvectors.transpose() * gradient_vector;
        let mut scaled = projected;
        for (value, omega) in scaled.iter_mut().zip(eig.eigenvalues.iter()) {
            *value = -*value / omega.abs();
        }
        let raw_step = eig.eigenvectors * scaled;
        let mut dpos = raw_step.as_slice().to_vec();
        let steplengths = optimizable.gradient_norms(&dpos);
        let max_step = steplengths.into_iter().fold(0.0, Real::max);
        if max_step >= self.maxstep_bohr {
            let scale = self.maxstep_bohr / max_step;
            for value in &mut dpos {
                *value *= scale;
            }
            Ok((dpos, self.maxstep_bohr))
        } else {
            Ok((dpos, max_step))
        }
    }

    fn update(&mut self, pos: &[Real], forces: &[Real]) -> Result<()> {
        let hessian = self
            .hessian
            .as_mut()
            .expect("BFGS Hessian initialized before update");

        let Some(pos0) = self.pos0.as_ref() else {
            self.pos0 = Some(pos.to_vec());
            self.forces0 = Some(forces.to_vec());
            return Ok(());
        };
        let forces0 = self
            .forces0
            .as_ref()
            .expect("BFGS forces0 is initialized together with pos0");

        let dpos = pos
            .iter()
            .zip(pos0.iter())
            .map(|(position, old)| position - old)
            .collect::<Vec<_>>();
        if max_abs(&dpos) < 1.0e-7 {
            return Ok(());
        }

        let dforces = forces
            .iter()
            .zip(forces0.iter())
            .map(|(force, old)| force - old)
            .collect::<Vec<_>>();
        let a = dot(&dpos, &dforces);
        let dpos_vector = DVector::from_column_slice(&dpos);
        let dg = hessian.clone() * &dpos_vector;
        let b = dot(&dpos, dg.as_slice());

        let dforces_vector = DVector::from_column_slice(&dforces);
        *hessian -= (&dforces_vector * dforces_vector.transpose()) / a + (&dg * dg.transpose()) / b;

        self.pos0 = Some(pos.to_vec());
        self.forces0 = Some(forces.to_vec());
        Ok(())
    }
}

impl OptimizerLog {
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            writer: BufWriter::new(File::create(path)?),
        })
    }

    fn write_header(&mut self) -> Result<()> {
        writeln!(
            self.writer,
            "step energy_hartree fmax_hartree_per_bohr maxstep_bohr"
        )?;
        self.writer.flush()?;
        Ok(())
    }

    fn write_step(&mut self, step: usize, energy: Real, fmax: Real, max_step: Real) -> Result<()> {
        writeln!(
            self.writer,
            "{step} {energy:.16e} {fmax:.16e} {max_step:.16e}"
        )?;
        self.writer.flush()?;
        Ok(())
    }
}

impl BfgsRestart {
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut writer = BufWriter::new(File::create(path)?);
        writeln!(writer, "ase-rs-bfgs-restart-v1")?;
        writeln!(writer, "max_steps {}", self.max_steps)?;
        writeln!(writer, "fmax {:.17e}", self.fmax)?;
        writeln!(writer, "maxstep_bohr {:.17e}", self.maxstep_bohr)?;
        writeln!(writer, "alpha {:.17e}", self.alpha)?;
        write_vector(&mut writer, "pos0", self.pos0.as_deref())?;
        write_vector(&mut writer, "forces0", self.forces0.as_deref())?;
        if let Some(hessian) = self.hessian.as_ref() {
            let nrows = hessian.len();
            let ncols = hessian.first().map_or(0, Vec::len);
            writeln!(writer, "hessian {nrows} {ncols}")?;
            for row in hessian {
                writeln!(
                    writer,
                    "{}",
                    row.iter()
                        .map(|value| format!("{value:.17e}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                )?;
            }
        } else {
            writeln!(writer, "hessian none")?;
        }
        writer.flush()?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        let mut lines = BufReader::new(file).lines();
        let header = next_line(&mut lines, "BFGS restart header")?;
        if header.trim() != "ase-rs-bfgs-restart-v1" {
            return Err(Error::InvalidInput(format!(
                "invalid BFGS restart header: {header}"
            )));
        }
        let max_steps = parse_named_usize(&next_line(&mut lines, "max_steps")?, "max_steps")?;
        let fmax = parse_named_real(&next_line(&mut lines, "fmax")?, "fmax")?;
        let maxstep_bohr =
            parse_named_real(&next_line(&mut lines, "maxstep_bohr")?, "maxstep_bohr")?;
        let alpha = parse_named_real(&next_line(&mut lines, "alpha")?, "alpha")?;
        let pos0 = parse_vector_line(&next_line(&mut lines, "pos0")?, "pos0")?;
        let forces0 = parse_vector_line(&next_line(&mut lines, "forces0")?, "forces0")?;
        let hessian_line = next_line(&mut lines, "hessian")?;
        let hessian = if hessian_line.trim() == "hessian none" {
            None
        } else {
            let fields = hessian_line.split_whitespace().collect::<Vec<_>>();
            if fields.len() != 3 || fields[0] != "hessian" {
                return Err(Error::InvalidInput(format!(
                    "invalid hessian restart line: {hessian_line}"
                )));
            }
            let nrows = parse_usize(fields[1], "hessian nrows")?;
            let ncols = parse_usize(fields[2], "hessian ncols")?;
            let mut rows = Vec::with_capacity(nrows);
            for _ in 0..nrows {
                let row = next_line(&mut lines, "hessian row")?
                    .split_whitespace()
                    .map(|token| parse_real(token, "hessian value"))
                    .collect::<Result<Vec<_>>>()?;
                if row.len() != ncols {
                    return Err(Error::InvalidInput(format!(
                        "hessian row length mismatch: got {}, expected {ncols}",
                        row.len()
                    )));
                }
                rows.push(row);
            }
            Some(rows)
        };
        Ok(Self {
            max_steps,
            fmax,
            maxstep_bohr,
            alpha,
            hessian,
            pos0,
            forces0,
        })
    }
}

fn write_vector<W: Write>(writer: &mut W, label: &str, values: Option<&[Real]>) -> Result<()> {
    match values {
        Some(values) => {
            writeln!(
                writer,
                "{label} {} {}",
                values.len(),
                values
                    .iter()
                    .map(|value| format!("{value:.17e}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            )?;
        }
        None => writeln!(writer, "{label} none")?,
    }
    Ok(())
}

fn next_line<I>(lines: &mut I, context: &str) -> Result<String>
where
    I: Iterator<Item = std::io::Result<String>>,
{
    lines
        .next()
        .ok_or_else(|| Error::InvalidInput(format!("missing {context} line")))?
        .map_err(Error::from)
}

fn parse_named_usize(line: &str, name: &str) -> Result<usize> {
    let fields = line.split_whitespace().collect::<Vec<_>>();
    if fields.len() != 2 || fields[0] != name {
        return Err(Error::InvalidInput(format!("invalid {name} line: {line}")));
    }
    parse_usize(fields[1], name)
}

fn parse_named_real(line: &str, name: &str) -> Result<Real> {
    let fields = line.split_whitespace().collect::<Vec<_>>();
    if fields.len() != 2 || fields[0] != name {
        return Err(Error::InvalidInput(format!("invalid {name} line: {line}")));
    }
    parse_real(fields[1], name)
}

fn parse_vector_line(line: &str, name: &str) -> Result<Option<Vec<Real>>> {
    let fields = line.split_whitespace().collect::<Vec<_>>();
    if fields.len() == 2 && fields[0] == name && fields[1] == "none" {
        return Ok(None);
    }
    if fields.len() < 2 || fields[0] != name {
        return Err(Error::InvalidInput(format!("invalid {name} line: {line}")));
    }
    let len = parse_usize(fields[1], name)?;
    if fields.len() != len + 2 {
        return Err(Error::InvalidInput(format!(
            "{name} length mismatch: got {}, expected {len}",
            fields.len().saturating_sub(2)
        )));
    }
    fields[2..]
        .iter()
        .map(|token| parse_real(token, name))
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn parse_usize(token: &str, context: &str) -> Result<usize> {
    token
        .parse::<usize>()
        .map_err(|err| Error::InvalidInput(format!("{context}: {err}")))
}

fn parse_real(token: &str, context: &str) -> Result<Real> {
    token
        .parse::<Real>()
        .map_err(|err| Error::InvalidInput(format!("{context}: {err}")))
}
