//! Geometry-only analytical response operators for the resident Gamma-point model.
//!
//! A term is `coefficient * source[left] * source[right]`. Geometry producers
//! supply coefficients, never a live density or potential. Accepted electronic
//! sources and all contractions are evaluated by the calculation-owned device.
//! CN and effective-charge Jacobians are a separate linear program, avoiding
//! expansion of every AO-pair term across all nuclear coordinates.

use crate::error::{Error, Result};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sources {
    pub nao: usize,
    pub nsh: usize,
    pub nat: usize,
    pub nref: usize,
    pub density: usize,
    pub weighted_density: usize,
    pub scalar_potential: usize,
    pub dipole_potential: usize,
    pub quadrupole_potential: usize,
    pub shell_charge: usize,
    pub squared_shell_charge: usize,
    pub switched_shell_charge: usize,
    pub atom_charge: usize,
    pub dipole: usize,
    pub quadrupole: usize,
    pub repulsion_scale: usize,
    pub repulsion_cn_scale: usize,
    pub d4_weight: usize,
    pub d4_cn_weight: usize,
    pub len: usize,
}

impl Sources {
    pub fn new(nao: usize, nsh: usize, nat: usize, nref: usize) -> Result<Self> {
        if nao == 0 || nsh == 0 || nat == 0 || nsh > nao {
            return Err(Error::InvalidInput("invalid resident response dimensions".into()));
        }
        let square = nao.checked_mul(nao).ok_or_else(extent_error)?;
        let triple = nat.checked_mul(3).ok_or_else(extent_error)?;
        let sextuple = nat.checked_mul(6).ok_or_else(extent_error)?;
        // Slot zero is the exact constant one, including in the Jacobian pass.
        let mut next = 1usize;
        let mut allocate = |count: usize| -> Result<usize> {
            let start = next;
            next = next.checked_add(count).ok_or_else(extent_error)?;
            if next > u32::MAX as usize { return Err(extent_error()); }
            Ok(start)
        };
        let density = allocate(square)?;
        let weighted_density = allocate(square)?;
        let scalar_potential = allocate(nsh)?;
        let dipole_potential = allocate(triple)?;
        let quadrupole_potential = allocate(sextuple)?;
        let shell_charge = allocate(nsh)?;
        let squared_shell_charge = allocate(nsh)?;
        let switched_shell_charge = allocate(nsh)?;
        let atom_charge = allocate(nat)?;
        let dipole = allocate(triple)?;
        let quadrupole = allocate(sextuple)?;
        let repulsion_scale = allocate(nat)?;
        let repulsion_cn_scale = allocate(nat)?;
        let d4_weight = allocate(nref)?;
        let d4_cn_weight = allocate(nref)?;
        Ok(Self {
            nao, nsh, nat, nref, density, weighted_density, scalar_potential,
            dipole_potential, quadrupole_potential, shell_charge,
            squared_shell_charge, switched_shell_charge, atom_charge, dipole,
            quadrupole, repulsion_scale, repulsion_cn_scale, d4_weight,
            d4_cn_weight, len: next,
        })
    }

    pub fn p(self, row: usize, col: usize) -> usize {
        debug_assert!(row < self.nao && col < self.nao);
        self.density + row * self.nao + col
    }

    pub fn w(self, row: usize, col: usize) -> usize {
        debug_assert!(row < self.nao && col < self.nao);
        self.weighted_density + row * self.nao + col
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rows {
    pub nat: usize,
    pub pre_gradient: usize,
    pub post_gradient: usize,
    pub post_sigma: usize,
    pub pre_cn: usize,
    pub post_cn: usize,
    pub d4_cn: usize,
    pub normal_qeff: usize,
    pub h0_qeff: usize,
    pub anisotropy_adjoint: usize,
    pub len: usize,
}

impl Rows {
    pub fn new(nat: usize) -> Result<Self> {
        let len = nat.checked_mul(14).and_then(|n| n.checked_add(10))
            .filter(|&n| n <= u32::MAX as usize).ok_or_else(extent_error)?;
        if nat == 0 { return Err(extent_error()); }
        let pre_gradient = 1;
        let post_gradient = pre_gradient + 3 * nat;
        let post_sigma = post_gradient + 3 * nat;
        let pre_cn = post_sigma + 9;
        let post_cn = pre_cn + nat;
        let d4_cn = post_cn + nat;
        let normal_qeff = d4_cn + nat;
        let h0_qeff = normal_qeff + nat;
        let anisotropy_adjoint = h0_qeff + nat;
        debug_assert_eq!(anisotropy_adjoint + 3 * nat, len);
        Ok(Self {
            nat, pre_gradient, post_gradient, post_sigma, pre_cn, post_cn,
            d4_cn, normal_qeff, h0_qeff, anisotropy_adjoint, len,
        })
    }

    pub fn final_len(self) -> usize { 1 + 3 * self.nat + 9 }
}

fn extent_error() -> Error {
    Error::InvalidInput("resident response extent is empty or exceeds the device index range".into())
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Term {
    pub sources: [u32; 2],
    pub coefficient: [f32; 2],
}

#[derive(Debug, Clone)]
pub(crate) struct Program {
    pub source_count: usize,
    pub offsets: Vec<u32>,
    pub terms: Vec<Term>,
}

impl Program {
    pub fn row_count(&self) -> usize { self.offsets.len() - 1 }

    pub fn validate(&self) -> Result<()> {
        if self.source_count == 0 || self.source_count > u32::MAX as usize
            || self.offsets.len() < 2 || self.offsets[0] != 0
            || self.offsets.last().copied().map(|n| n as usize) != Some(self.terms.len())
            || self.offsets.windows(2).any(|w| w[0] > w[1])
            || self.terms.iter().any(|term| {
                term.sources.iter().any(|&i| i as usize >= self.source_count)
                    || term.coefficient.iter().any(|v| !v.is_finite())
            })
        {
            return Err(Error::InvalidInput("invalid resident analytical response program".into()));
        }
        Ok(())
    }

    /// Independent scalar oracle; it is not compiled into production execution.
    #[cfg(test)]
    pub fn evaluate(&self, sources: &[f64]) -> Vec<f64> {
        assert_eq!(sources.len(), self.source_count);
        self.offsets.windows(2).map(|range| {
            self.terms[range[0] as usize..range[1] as usize].iter().map(|t| {
                (f64::from(t.coefficient[0]) + f64::from(t.coefficient[1]))
                    * sources[t.sources[0] as usize] * sources[t.sources[1] as usize]
            }).sum()
        }).collect()
    }
}

/// Canonical sparse accumulation folds explicit images before device upload.
/// The key order is fixed, not dependent on hash seeds or host thread scheduling.
#[derive(Debug)]
pub(crate) struct Builder {
    source_count: usize,
    rows: Vec<BTreeMap<(u32, u32), f64>>,
}

impl Builder {
    pub fn new(source_count: usize, row_count: usize) -> Result<Self> {
        if source_count == 0 || row_count == 0
            || source_count > u32::MAX as usize || row_count > u32::MAX as usize
        { return Err(extent_error()); }
        Ok(Self { source_count, rows: vec![BTreeMap::new(); row_count] })
    }

    pub fn add(&mut self, row: usize, left: usize, right: usize, coefficient: f64) -> Result<()> {
        if row >= self.rows.len() || left >= self.source_count || right >= self.source_count
            || !coefficient.is_finite()
        {
            return Err(Error::InvalidInput(format!(
                "invalid resident response term row={row} left={left} right={right} coefficient={coefficient}"
            )));
        }
        if coefficient == 0.0 { return Ok(()); }
        let key = (left.min(right) as u32, left.max(right) as u32);
        let value = self.rows[row].entry(key).or_default();
        *value += coefficient;
        if !value.is_finite() {
            return Err(Error::Numerical("resident geometry response coefficient overflow".into()));
        }
        Ok(())
    }

    pub fn linear(&mut self, row: usize, source: usize, coefficient: f64) -> Result<()> {
        self.add(row, 0, source, coefficient)
    }

    pub fn gradient_column(
        &mut self, row_base: usize, left: usize, right: usize,
        gradient: ndarray::ArrayView2<'_, f64>, scale: f64,
    ) -> Result<()> {
        if gradient.ncols() != 3 {
            return Err(Error::InvalidInput("resident gradient column must have three axes".into()));
        }
        for atom in 0..gradient.nrows() {
            for axis in 0..3 {
                self.add(row_base + 3 * atom + axis, left, right, scale * gradient[[atom, axis]])?;
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<Program> {
        let mut offsets = Vec::with_capacity(self.rows.len() + 1);
        let mut terms = Vec::new();
        offsets.push(0);
        for row in self.rows {
            for ((left, right), coefficient) in row {
                if coefficient == 0.0 { continue; }
                let high = coefficient as f32;
                let low = (coefficient - f64::from(high)) as f32;
                if !high.is_finite() || !low.is_finite() {
                    return Err(Error::Numerical("resident geometry coefficient exceeds native precision".into()));
                }
                if terms.len() == u32::MAX as usize { return Err(extent_error()); }
                terms.push(Term { sources: [left, right], coefficient: [high, low] });
            }
            offsets.push(terms.len() as u32);
        }
        let program = Program { source_count: self.source_count, offsets, terms };
        program.validate()?;
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_response_geometry_program_is_bilinear_and_deterministic() {
        let mut builder = Builder::new(4, 3).unwrap();
        builder.linear(0, 0, 1.0).unwrap();
        builder.add(1, 1, 2, 1.0 / 3.0).unwrap();
        builder.add(1, 2, 1, 2.0 / 3.0).unwrap();
        builder.linear(1, 3, -2.0).unwrap();
        builder.add(2, 3, 3, 1.0e-12).unwrap();
        builder.linear(2, 1, 7.0).unwrap();
        builder.linear(2, 1, -7.0).unwrap();
        let program = builder.finish().unwrap();
        assert_eq!(program.terms.len(), 4);
        let result = program.evaluate(&[1.0, 0.37, -0.21, 0.19]);
        assert!((result[1] - (0.37 * -0.21 - 2.0 * 0.19)).abs() < 1.0e-15);
        assert!((result[2] - 0.19 * 0.19 * 1.0e-12).abs() < 1.0e-27);
    }

    #[test]
    fn resident_response_extents_and_nonfinite_terms_are_rejected() {
        assert!(Sources::new(usize::MAX, 1, 1, 1).is_err());
        assert!(Sources::new(2, 3, 1, 0).is_err());
        assert!(Rows::new(usize::MAX).is_err());
        let mut builder = Builder::new(2, 2).unwrap();
        assert!(builder.add(2, 0, 0, 1.0).is_err());
        assert!(builder.add(1, 0, 2, 1.0).is_err());
        assert!(builder.add(1, 0, 1, f64::NAN).is_err());
        assert!(builder.add(1, 0, 1, f64::INFINITY).is_err());
        let sources = Sources::new(34, 14, 6, 18).unwrap();
        assert_eq!(sources.density, 1);
        assert_eq!(sources.weighted_density, 1 + 34 * 34);
        assert_eq!(sources.d4_cn_weight + 18, sources.len);
        let rows = Rows::new(6).unwrap();
        assert_eq!(rows.h0_qeff + 6, rows.anisotropy_adjoint);
        assert_eq!(rows.anisotropy_adjoint + 18, rows.len);
        assert_eq!(rows.final_len(), 28);
    }
}
