//! Chemical connectivity and residue identity. Coordinates belong to the structure.
use crate::{invalid, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AtomRecord {
    pub id: u64,
    pub name: String,
    pub label_name: String,
    pub residue: Option<usize>,
    pub formal_charge: Option<i32>,
    pub aromatic: bool,
    pub stereo: Option<String>,
    pub altloc: String,
    pub occupancy: f64,
    pub b_factor: f64,
    pub hetero: bool,
    pub source_serial: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Residue {
    pub name: String,
    pub chain: String,
    pub sequence: String,
    pub insertion: String,
    pub segment: u32,
    pub label_chain: String,
    pub label_sequence: String,
    pub variant: Option<String>,
}

impl Residue {
    pub fn key(&self) -> String {
        format!(
            "{}:{}{}:{}",
            self.chain, self.sequence, self.insertion, self.segment
        )
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BondKind {
    #[default]
    Covalent,
    Disulfide,
    Coordination,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bond {
    pub i: usize,
    pub j: usize,
    pub order: f64,
    #[serde(default)]
    pub aromatic: bool,
    #[serde(default)]
    pub kind: BondKind,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub stereo: Option<String>,
}

impl Bond {
    pub fn new(i: usize, j: usize, order: f64, source: &str) -> Self {
        Self {
            i: i.min(j),
            j: i.max(j),
            order,
            aromatic: false,
            kind: BondKind::Covalent,
            source: source.into(),
            stereo: None,
        }
    }

    pub fn remapped(&self, i: usize, j: usize) -> Self {
        let mut bond = self.clone();
        bond.i = i.min(j);
        bond.j = i.max(j);
        if i > j {
            if let Some(stereo) = &self.stereo {
                if matches!(stereo.as_str(), "1" | "4" | "6") {
                    bond.stereo = Some(format!("{stereo}:reverse"));
                } else if let Some(code) = stereo.strip_suffix(":reverse") {
                    if matches!(code, "1" | "4" | "6") {
                        bond.stereo = Some(code.into());
                    }
                }
            }
        }
        bond
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Topology {
    #[serde(default)]
    pub next_atom_id: u64,
    pub atoms: Vec<AtomRecord>,
    pub residues: Vec<Residue>,
    pub bonds: Vec<Bond>,
    #[serde(default)]
    pub records: Vec<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl Topology {
    pub fn empty_atoms(n: usize) -> Self {
        Self {
            atoms: (0..n)
                .map(|i| AtomRecord {
                    id: i as u64,
                    occupancy: 1.0,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    pub fn validate(&self, n: usize) -> Result<()> {
        if self.atoms.len() != n {
            return Err(invalid("topology atom count differs from geometry"));
        }
        let mut ids = BTreeSet::new();
        for atom in &self.atoms {
            if !ids.insert(atom.id)
                || atom.residue.is_some_and(|r| r >= self.residues.len())
                || !atom.occupancy.is_finite()
                || atom.occupancy < 0.0
                || !atom.b_factor.is_finite()
            {
                return Err(invalid(
                    "invalid atom identity, residue, occupancy, or displacement factor",
                ));
            }
        }
        let mut pairs = BTreeSet::new();
        for b in &self.bonds {
            if b.i >= n
                || b.j >= n
                || b.i >= b.j
                || !b.order.is_finite()
                || b.order <= 0.0
                || !pairs.insert((b.i, b.j))
            {
                return Err(invalid("invalid or duplicate topology bond"));
            }
        }
        Ok(())
    }

    pub fn add_bond(&mut self, bond: Bond) {
        if let Some(old) = self
            .bonds
            .iter_mut()
            .find(|b| b.i == bond.i && b.j == bond.j)
        {
            *old = bond;
        } else {
            self.bonds.push(bond);
        }
    }

    pub fn next_id(&self) -> Result<u64> {
        self.atoms
            .iter()
            .map(|a| a.id)
            .max()
            .map_or(Ok(self.next_atom_id), |n| {
                n.checked_add(1)
                    .map(|n| n.max(self.next_atom_id))
                    .ok_or_else(|| invalid("atom identity space exhausted"))
            })
    }

    pub fn select(&self, indices: &[usize]) -> Result<Self> {
        self.validate(self.atoms.len())?;
        let selected: BTreeSet<_> = indices.iter().copied().collect();
        for &i in indices {
            if self
                .atoms
                .get(i)
                .is_some_and(|a| a.stereo.as_deref().is_some_and(|s| s.starts_with("MDL:")))
            {
                let changed_order = indices.windows(2).any(|w| w[0] >= w[1]);
                let cut_neighbor = self.bonds.iter().any(|b| {
                    (b.i == i && !selected.contains(&b.j)) || (b.j == i && !selected.contains(&b.i))
                });
                if changed_order || cut_neighbor {
                    return Err(invalid("MDL atom parity requires a complete neighborhood and the original atom order"));
                }
            }
        }
        let mut out = Self {
            next_atom_id: self.next_id()?,
            records: self.records.clone(),
            metadata: self.metadata.clone(),
            ..Default::default()
        };
        let mut residues = BTreeMap::new();
        let mut copies: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut used = BTreeSet::new();
        let mut next = self.next_id()?;
        for &i in indices {
            let mut a = self
                .atoms
                .get(i)
                .ok_or_else(|| invalid("topology selection index is out of range"))?
                .clone();
            if !used.insert(a.id) {
                a.id = next;
                next = next
                    .checked_add(1)
                    .ok_or_else(|| invalid("atom identity space exhausted"))?;
            }
            if let Some(r) = a.residue {
                a.residue = Some(*residues.entry(r).or_insert_with(|| {
                    out.residues.push(self.residues[r].clone());
                    out.residues.len() - 1
                }));
            }
            copies.entry(i).or_default().push(out.atoms.len());
            out.atoms.push(a);
        }
        for b in &self.bonds {
            if let (Some(left), Some(right)) = (copies.get(&b.i), copies.get(&b.j)) {
                // Selection copies each endpoint's connectivity. Replicas use `repeated`.
                for (&i, &j) in left.iter().flat_map(|i| right.iter().map(move |j| (i, j))) {
                    out.bonds.push(b.remapped(i, j));
                }
            }
        }
        out.next_atom_id = next;
        out.validate(indices.len())?;
        Ok(out)
    }

    pub fn append(&mut self, other: &Self) -> Result<()> {
        self.validate(self.atoms.len())?;
        other.validate(other.atoms.len())?;
        let offset = self.atoms.len();
        let residue_offset = self.residues.len();
        let next = self.next_id()?;
        let mut rhs = other.clone();
        for (i, a) in rhs.atoms.iter_mut().enumerate() {
            a.id = next
                .checked_add(i as u64)
                .ok_or_else(|| invalid("atom identity space exhausted"))?;
            a.residue = a.residue.map(|r| r + residue_offset);
        }
        // Separate appended chains even when both files use the same chain identifier.
        let segment_offset = self
            .residues
            .iter()
            .map(|r| r.segment)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| invalid("chain segment space exhausted"))?;
        for r in &mut rhs.residues {
            r.segment = r
                .segment
                .checked_add(segment_offset)
                .ok_or_else(|| invalid("chain segment space exhausted"))?;
        }
        for b in &mut rhs.bonds {
            b.i += offset;
            b.j += offset;
        }
        self.atoms.extend(rhs.atoms);
        self.residues.extend(rhs.residues);
        self.bonds.extend(rhs.bonds);
        Ok(())
    }

    pub fn formal_charge(&self) -> Option<i32> {
        self.atoms
            .iter()
            .try_fold(0i32, |sum, atom| sum.checked_add(atom.formal_charge?))
    }

    pub fn repeated(&self, count: usize, atom_major: bool) -> Result<Self> {
        self.validate(self.atoms.len())?;
        let mut out = Self::default();
        let n = self.atoms.len();
        let nr = self.residues.len();
        let next = self.next_id()?;
        let segment_stride = self
            .residues
            .iter()
            .map(|r| r.segment)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| invalid("chain segment space exhausted"))?;
        let index = |image: usize, atom: usize| {
            if atom_major {
                atom * count + image
            } else {
                image * n + atom
            }
        };
        out.atoms = vec![
            AtomRecord::default();
            n.checked_mul(count)
                .ok_or_else(|| invalid("topology replica count overflow"))?
        ];
        for image in 0..count {
            for r in &self.residues {
                let mut r = r.clone();
                r.segment = r
                    .segment
                    .checked_add(
                        segment_stride
                            .checked_mul(
                                u32::try_from(image).map_err(|_| invalid("too many replicas"))?,
                            )
                            .ok_or_else(|| invalid("chain segment overflow"))?,
                    )
                    .ok_or_else(|| invalid("chain segment overflow"))?;
                out.residues.push(r);
            }
            for (i, a) in self.atoms.iter().enumerate() {
                let mut a = a.clone();
                if image > 0 {
                    a.id = next
                        .checked_add(((image - 1) * n + i) as u64)
                        .ok_or_else(|| invalid("atom identity space exhausted"))?;
                }
                a.residue = a.residue.map(|r| r + image * nr);
                out.atoms[index(image, i)] = a;
            }
            for b in &self.bonds {
                let mut b = b.clone();
                b.i = index(image, b.i);
                b.j = index(image, b.j);
                out.bonds.push(b);
            }
        }
        out.validate(out.atoms.len())?;
        Ok(out)
    }
}
