use crate::{Atoms, Error, Result};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use nalgebra::Vector3;

#[derive(Debug, Clone, PartialEq)]
pub struct NeighborPair {
    pub i: usize,
    pub j: usize,
    pub distance: Real,
    pub vector: Vector3<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NeighborList {
    cutoff: Real,
    bothways: bool,
    pairs: Vec<NeighborPair>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rdf {
    pub radii: Vec<Real>,
    pub counts: Vec<Real>,
}

impl NeighborList {
    pub fn new(cutoff: Real) -> Self {
        Self {
            cutoff,
            bothways: false,
            pairs: Vec::new(),
        }
    }

    pub fn with_bothways(mut self, bothways: bool) -> Self {
        self.bothways = bothways;
        self
    }

    pub fn build(mut self, atoms: &Atoms) -> Result<Self> {
        if self.cutoff <= 0.0 {
            return Err(Error::InvalidInput(
                "neighbor cutoff must be positive".to_string(),
            ));
        }
        self.pairs.clear();
        for i in 0..atoms.len() {
            for j in (i + 1)..atoms.len() {
                let vector = displacement(atoms, i, j, true)?;
                let distance = vector.norm();
                if distance <= self.cutoff {
                    self.pairs.push(NeighborPair {
                        i,
                        j,
                        distance,
                        vector,
                    });
                    if self.bothways {
                        self.pairs.push(NeighborPair {
                            i: j,
                            j: i,
                            distance,
                            vector: -vector,
                        });
                    }
                }
            }
        }
        Ok(self)
    }

    pub fn pairs(&self) -> &[NeighborPair] {
        &self.pairs
    }
}

pub fn distance(atoms: &Atoms, i: usize, j: usize) -> Result<Real> {
    Ok(displacement(atoms, i, j, false)?.norm())
}

pub fn distance_mic(atoms: &Atoms, i: usize, j: usize) -> Result<Real> {
    Ok(displacement(atoms, i, j, true)?.norm())
}

pub fn displacement(atoms: &Atoms, i: usize, j: usize, mic: bool) -> Result<Vector3<Real>> {
    validate_index(atoms, i)?;
    validate_index(atoms, j)?;
    let vector = atoms.positions()[j] - atoms.positions()[i];
    if mic {
        minimum_image_vector(atoms, vector)
    } else {
        Ok(vector)
    }
}

pub fn minimum_image_vector(atoms: &Atoms, vector: Vector3<Real>) -> Result<Vector3<Real>> {
    let Some(cell) = atoms.cell() else {
        return Ok(vector);
    };
    let inverse = cell.try_inverse().ok_or_else(|| {
        Error::InvalidInput("minimum-image convention requires a non-singular cell".to_string())
    })?;
    let mut scaled = inverse * vector;
    let axes = pbc_axes(atoms.pbc());
    for axis in 0..3 {
        if axes[axis] {
            scaled[axis] -= scaled[axis].round();
        }
    }
    Ok(cell * scaled)
}

pub fn angle(atoms: &Atoms, i: usize, j: usize, k: usize) -> Result<Real> {
    let v1 = displacement(atoms, j, i, true)?;
    let v2 = displacement(atoms, j, k, true)?;
    let denom = v1.norm() * v2.norm();
    if denom <= 0.0 {
        return Err(Error::InvalidInput(
            "angle is undefined for coincident atoms".to_string(),
        ));
    }
    Ok((v1.dot(&v2) / denom).clamp(-1.0, 1.0).acos().to_degrees())
}

pub fn dihedral(atoms: &Atoms, i: usize, j: usize, k: usize, l: usize) -> Result<Real> {
    let b0 = -displacement(atoms, i, j, true)?;
    let b1 = displacement(atoms, j, k, true)?;
    let b2 = displacement(atoms, k, l, true)?;
    let b1_norm = b1.norm();
    if b1_norm <= 0.0 {
        return Err(Error::InvalidInput(
            "dihedral is undefined for coincident central atoms".to_string(),
        ));
    }
    let b1_unit = b1 / b1_norm;
    let v = b0 - b0.dot(&b1_unit) * b1_unit;
    let w = b2 - b2.dot(&b1_unit) * b1_unit;
    let x = v.dot(&w);
    let y = b1_unit.cross(&v).dot(&w);
    Ok(y.atan2(x).to_degrees())
}

pub fn coordination_numbers(atoms: &Atoms, cutoff: Real) -> Result<Vec<usize>> {
    let list = NeighborList::new(cutoff).build(atoms)?;
    let mut counts = vec![0usize; atoms.len()];
    for pair in list.pairs() {
        counts[pair.i] += 1;
        counts[pair.j] += 1;
    }
    Ok(counts)
}

pub fn rdf(atoms: &Atoms, rmax: Real, bin_width: Real) -> Result<Rdf> {
    if rmax <= 0.0 || bin_width <= 0.0 {
        return Err(Error::InvalidInput(
            "rdf rmax and bin_width must be positive".to_string(),
        ));
    }
    let nbins = (rmax / bin_width).ceil() as usize;
    let mut counts = vec![0.0; nbins];
    for i in 0..atoms.len() {
        for j in (i + 1)..atoms.len() {
            let r = distance_mic(atoms, i, j)?;
            if r < rmax {
                let bin = (r / bin_width).floor() as usize;
                if bin < counts.len() {
                    counts[bin] += 1.0;
                }
            }
        }
    }
    let radii = (0..nbins)
        .map(|bin| (bin as Real + 0.5) * bin_width)
        .collect();
    Ok(Rdf { radii, counts })
}

fn validate_index(atoms: &Atoms, index: usize) -> Result<()> {
    if index >= atoms.len() {
        return Err(Error::InvalidInput(format!(
            "atom index {index} out of bounds for {} atoms",
            atoms.len()
        )));
    }
    Ok(())
}

fn pbc_axes(pbc: PeriodicBoundary) -> [bool; 3] {
    match pbc {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}
