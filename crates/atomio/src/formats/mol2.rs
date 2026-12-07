//! Tripos MOL2 geometry, topology, and partial charges.
use super::MolecularFrame;
use crate::topology::{AtomRecord, Bond, BondKind, Residue, Topology};
use crate::{invalid, Result};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

const NAME: &str = "mol2.name";
const MOLECULE_TYPE: &str = "mol2.molecule_type";
const CHARGE_TYPE: &str = "mol2.charge_type";
const CRYSTAL_GROUP: &str = "mol2.crystal_group";
const AMIDE_SOURCE: &str = "mol2:am";

fn element_of_type(sybyl: &str) -> Result<&'static str> {
    let head = sybyl.split('.').next().unwrap_or_default();
    super::gaussian::ELEMENTS[1..]
        .iter()
        .copied()
        .find(|s| s.eq_ignore_ascii_case(head))
        .ok_or_else(|| invalid(format!("MOL2 atom type {sybyl:?} has no supported element")))
}

fn is_aromatic_type(sybyl: &str) -> bool {
    sybyl
        .split_once('.')
        .is_some_and(|(_, suffix)| suffix.eq_ignore_ascii_case("ar"))
}

/// Read the geometry and topology of each molecule.
pub fn read(text: &str) -> Result<Vec<MolecularFrame>> {
    Ok(read_with_charges(text)?
        .into_iter()
        .map(|(frame, _)| frame)
        .collect())
}

/// Read each molecule with its partial charges, if the file gives a charge model.
pub fn read_with_charges(text: &str) -> Result<Vec<(MolecularFrame, Option<Vec<f64>>)>> {
    let mut frames = Vec::new();
    let mut sections = BTreeMap::new();
    let mut section = "";
    let mut continuation = None::<String>;
    for line in text.lines().map(str::trim) {
        if let Some(name) = line.strip_prefix("@<TRIPOS>") {
            if continuation.is_some() {
                return Err(invalid(format!("unfinished MOL2 record before {name}")));
            }
            if name == "MOLECULE" && !sections.is_empty() {
                frames.push(read_molecule(&sections)?);
                sections.clear();
            }
            if name != "MOLECULE" && sections.is_empty() {
                return Err(invalid("MOL2 record before @<TRIPOS>MOLECULE"));
            }
            section = name;
            if matches!(
                name,
                "MOLECULE" | "ATOM" | "BOND" | "SUBSTRUCTURE" | "CRYSIN"
            ) && sections.insert(name, Vec::new()).is_some()
            {
                return Err(invalid(format!("duplicate MOL2 {name} section")));
            }
        } else if !line.starts_with('#') {
            if let Some(records) = sections.get_mut(section) {
                if let Some(part) = line.strip_suffix('\\') {
                    let record = continuation.get_or_insert_with(String::new);
                    record.push_str(part.trim_end());
                    record.push(' ');
                } else if !line.is_empty() {
                    let record = match continuation.take() {
                        Some(mut record) => {
                            record.push_str(line);
                            Cow::Owned(record)
                        }
                        None => Cow::Borrowed(line),
                    };
                    records.push(record);
                } else if section == "MOLECULE" && continuation.is_none() {
                    records.push(Cow::Borrowed(line));
                }
            }
        }
    }
    if continuation.is_some() {
        return Err(invalid("unfinished MOL2 record at end of file"));
    }
    if sections.is_empty() {
        return Err(invalid("MOL2 contains no molecules"));
    }
    frames.push(read_molecule(&sections)?);
    Ok(frames)
}

fn positive_id(token: &str, what: &str) -> Result<usize> {
    token
        .parse()
        .ok()
        .filter(|n| *n != 0)
        .ok_or_else(|| invalid(format!("invalid MOL2 {what} ID {token:?}")))
}

fn number(token: &str, what: &str) -> Result<f64> {
    token
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("invalid MOL2 {what} {token:?}")))
}

fn read_molecule(
    m: &BTreeMap<&str, Vec<Cow<'_, str>>>,
) -> Result<(MolecularFrame, Option<Vec<f64>>)> {
    let header = &m["MOLECULE"];
    let [name, counts, molecule_type, charge_type, ..] = header.as_slice() else {
        return Err(invalid(
            "MOL2 requires a name, counts, molecule type, and charge type",
        ));
    };
    if molecule_type.is_empty() || charge_type.is_empty() {
        return Err(invalid(
            "MOL2 molecule type and charge type must be present",
        ));
    }
    let counts: Vec<usize> = counts
        .split_whitespace()
        .map(|v| v.parse())
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| invalid("invalid mol2 counts line"))?;
    let natoms = *counts
        .first()
        .ok_or_else(|| invalid("mol2 counts line is empty"))?;
    let records = |section| m.get(section).map_or(&[][..], Vec::as_slice);
    let atoms = records("ATOM");
    let bonds = records("BOND");
    let substructures = records("SUBSTRUCTURE");
    if natoms == 0 || atoms.len() != natoms || counts.get(1).is_some_and(|nb| *nb != bonds.len()) {
        return Err(invalid("mol2 atom or bond count differs from its records"));
    }
    let mut frame = MolecularFrame {
        symbols: Vec::with_capacity(natoms),
        positions: Vec::with_capacity(natoms),
        cell: None,
        topology: Topology::default(),
    };
    frame.topology.metadata.extend([
        (NAME.into(), name.to_string()),
        (MOLECULE_TYPE.into(), molecule_type.to_string()),
        (CHARGE_TYPE.into(), charge_type.to_string()),
    ]);
    let mut charges =
        (!charge_type.eq_ignore_ascii_case("NO_CHARGES")).then(|| Vec::with_capacity(natoms));
    let mut ids = BTreeMap::new();
    let mut residues = BTreeMap::new();
    for (i, line) in atoms.iter().enumerate() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() < 6 {
            return Err(invalid(format!("invalid mol2 atom record {line:?}")));
        }
        if ids.insert(positive_id(t[0], "atom")?, i).is_some() {
            return Err(invalid(format!("duplicate mol2 atom id {}", t[0])));
        }
        let p = [
            number(t[2], "coordinate")?,
            number(t[3], "coordinate")?,
            number(t[4], "coordinate")?,
        ];
        let subst_id: usize = t
            .get(6)
            .map_or(Ok(0), |id| id.parse())
            .map_err(|_| invalid(format!("invalid MOL2 substructure ID in {line:?}")))?;
        let residue = (subst_id != 0).then(|| {
            *residues.entry(subst_id).or_insert_with(|| {
                frame.topology.residues.push(Residue {
                    name: t.get(7).copied().unwrap_or("MOL").into(),
                    sequence: subst_id.to_string(),
                    ..Default::default()
                });
                frame.topology.residues.len() - 1
            })
        });
        let charge = t.get(8).map(|q| number(q, "partial charge")).transpose()?;
        if let Some(values) = &mut charges {
            values.push(
                charge
                    .ok_or_else(|| invalid(format!("missing MOL2 partial charge in {line:?}")))?,
            );
        } else if charge.is_some_and(|q| q != 0.0) {
            return Err(invalid(
                "MOL2 NO_CHARGES conflicts with a nonzero partial charge",
            ));
        }
        frame.topology.atoms.push(AtomRecord {
            id: i as u64,
            name: t[1].to_string(),
            label_name: t[5].to_string(),
            source_serial: t[0].to_string(),
            residue,
            aromatic: is_aromatic_type(t[5]),
            occupancy: 1.0,
            hetero: true,
            ..Default::default()
        });
        frame.symbols.push(element_of_type(t[5])?.into());
        frame.positions.push(p);
    }
    let atom = |id: &str| {
        ids.get(&positive_id(id, "atom")?)
            .copied()
            .ok_or_else(|| invalid(format!("MOL2 record references unknown atom {id}")))
    };
    let mut subst_ids = BTreeSet::new();
    for line in substructures {
        let t: Vec<_> = line.split_whitespace().collect();
        let [id, name, root, ..] = t.as_slice() else {
            return Err(invalid(format!(
                "invalid MOL2 substructure record {line:?}"
            )));
        };
        let id = positive_id(id, "substructure")?;
        if !subst_ids.insert(id) {
            return Err(invalid(format!("duplicate MOL2 substructure ID {id}")));
        }
        let root = atom(root)?;
        let index = *residues
            .get(&id)
            .ok_or_else(|| invalid(format!("MOL2 substructure {id} contains no atoms")))?;
        if frame.topology.atoms[root].residue != Some(index) {
            return Err(invalid(format!(
                "MOL2 substructure {id} has an unrelated root atom"
            )));
        }
        let residue = &mut frame.topology.residues[index];
        residue.name = (*name).into();
        if let Some(chain) = t.get(5).filter(|&&chain| chain != "****") {
            residue.chain = (*chain).into();
        }
    }
    if !substructures.is_empty() && counts.get(2).is_some_and(|&n| n != substructures.len()) {
        return Err(invalid("MOL2 substructure count differs from its records"));
    }
    let mut bond_ids = BTreeSet::new();
    for line in bonds {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() < 4 {
            return Err(invalid(format!("invalid mol2 bond record {line:?}")));
        }
        if !bond_ids.insert(positive_id(t[0], "bond")?) {
            return Err(invalid(format!("duplicate MOL2 bond ID {}", t[0])));
        }
        let (i, j) = (atom(t[1])?, atom(t[2])?);
        let (order, source) = match t[3].to_ascii_lowercase().as_str() {
            "1" => (1.0, "file"),
            "am" => (1.0, AMIDE_SOURCE),
            "2" => (2.0, "file"),
            "3" => (3.0, "file"),
            "ar" => (1.5, "file"),
            "nc" => continue,
            other => return Err(invalid(format!("unsupported mol2 bond type {other:?}"))),
        };
        let mut bond = Bond::new(i, j, order, source);
        bond.aromatic = order == 1.5;
        frame.topology.bonds.push(bond);
    }
    if m.contains_key("CRYSIN") {
        let fields: Vec<_> = records("CRYSIN")
            .iter()
            .flat_map(|line| line.split_whitespace())
            .collect();
        let [a, b, c, alpha, beta, gamma, group, setting] = fields.as_slice() else {
            return Err(invalid(
                "MOL2 CRYSIN requires six cell parameters, a space group, and a setting",
            ));
        };
        let mut cell = [0.0; 6];
        for (value, token) in cell.iter_mut().zip([a, b, c, alpha, beta, gamma]) {
            *value = number(token, "cell parameter")?;
        }
        frame.cell = Some(super::pdb::cell_from_parameters(cell)?);
        let group = positive_id(group, "space group")?;
        let setting = positive_id(setting, "space group setting")?;
        frame
            .topology
            .metadata
            .insert(CRYSTAL_GROUP.into(), format!("{group} {setting}"));
    }
    frame.validate()?;
    Ok((frame, charges))
}

fn neighbor(bond: &Bond, atom: usize) -> usize {
    if bond.i == atom {
        bond.j
    } else {
        bond.i
    }
}

fn is_amide(f: &MolecularFrame, carbonyls: &[bool], bond: &Bond) -> bool {
    bond.order == 1.0
        && !bond.aromatic
        && ((carbonyls[bond.i] && f.symbols[bond.j] == "N")
            || (carbonyls[bond.j] && f.symbols[bond.i] == "N"))
}

/// Infer a SYBYL type from the atom and its bonded neighbors.
fn sybyl_type(f: &MolecularFrame, i: usize, bonds: &[&Bond], carbonyls: &[bool]) -> String {
    let symbol = f.symbols[i].as_str();
    let aromatic =
        f.topology.atoms[i].aromatic || bonds.iter().any(|b| b.aromatic || b.order == 1.5);
    let doubles = bonds
        .iter()
        .filter(|b| !b.aromatic && b.order == 2.0)
        .count();
    let triples = bonds
        .iter()
        .filter(|b| !b.aromatic && b.order == 3.0)
        .count();
    let double_to = |element: &str| {
        bonds
            .iter()
            .filter(|b| !b.aromatic && b.order == 2.0 && f.symbols[neighbor(b, i)] == element)
            .count()
    };
    let suffix = match symbol {
        "C" if aromatic => "ar",
        "C" if triples > 0 || doubles >= 2 => "1",
        "C" if doubles == 1 => "2",
        "C" => "3",
        "N" if aromatic => "ar",
        "N" if triples > 0 || doubles >= 2 => "1",
        "N" if doubles == 1 => "2",
        "N" if bonds.len() == 4 || f.topology.atoms[i].formal_charge == Some(1) => "4",
        "N" if bonds.iter().any(|b| is_amide(f, carbonyls, b)) => "am",
        "N" => "3",
        "O" if doubles == 1 => "2",
        "O" => "3",
        "S" if double_to("O") == 2 => "o2",
        "S" if double_to("O") == 1 && bonds.len() >= 3 => "o",
        "S" if doubles == 1 => "2",
        "S" => "3",
        "P" => "3",
        _ => return symbol.to_string(),
    };
    format!("{symbol}.{suffix}")
}

/// Write the geometry and topology without partial charges.
pub fn write(f: &MolecularFrame) -> Result<String> {
    write_with_charges(f, None)
}

/// Write partial charges with the stored MOL2 charge type, or `USER_CHARGES`.
pub fn write_with_charges(f: &MolecularFrame, charges: Option<&[f64]>) -> Result<String> {
    f.validate()?;
    if f.symbols.is_empty() {
        return Err(invalid("MOL2 molecule must contain atoms"));
    }
    if charges.is_some_and(|values| {
        values.len() != f.symbols.len() || values.iter().any(|v| !v.is_finite())
    }) {
        return Err(invalid("MOL2 needs one finite partial charge per atom"));
    }
    let mut roots = vec![None; f.topology.residues.len()];
    for (i, atom) in f.topology.atoms.iter().enumerate() {
        if let Some(residue) = atom.residue {
            roots[residue].get_or_insert(i + 1);
        }
    }
    let metadata = &f.topology.metadata;
    let name = metadata.get(NAME).map_or("MOL", String::as_str);
    let molecule_type = metadata.get(MOLECULE_TYPE).map_or("SMALL", String::as_str);
    let charge_type = match charges {
        None => "NO_CHARGES",
        Some(_) => metadata
            .get(CHARGE_TYPE)
            .filter(|kind| !kind.eq_ignore_ascii_case("NO_CHARGES"))
            .map_or("USER_CHARGES", String::as_str),
    };
    if name.contains(['\r', '\n'])
        || name.starts_with(['@', '#'])
        || !single_token(molecule_type)
        || !single_token(charge_type)
    {
        return Err(invalid(
            "invalid MOL2 molecule name, molecule type, or charge type",
        ));
    }
    let from_mol2 = metadata.contains_key(MOLECULE_TYPE);
    let cell_axes = f.cell.map(crystal_axes).transpose()?;
    let mut adjacency = vec![Vec::new(); f.symbols.len()];
    let mut carbonyls = vec![false; f.symbols.len()];
    for bond in &f.topology.bonds {
        adjacency[bond.i].push(bond);
        adjacency[bond.j].push(bond);
        if bond.order == 2.0 && !bond.aromatic {
            for (i, j) in [(bond.i, bond.j), (bond.j, bond.i)] {
                if f.symbols[i] == "C" && matches!(f.symbols[j].as_str(), "O" | "S") {
                    carbonyls[i] = true;
                }
            }
        }
    }
    let mut out = format!(
        "@<TRIPOS>MOLECULE\n{name}\n{:5} {:5} {:5} 0 0\n{molecule_type}\n{charge_type}\n\n@<TRIPOS>ATOM\n",
        f.symbols.len(),
        f.topology.bonds.len(),
        roots.iter().flatten().count(),
    );
    for (i, (s, p)) in f.symbols.iter().zip(&f.positions).enumerate() {
        let record = &f.topology.atoms[i];
        let atom_name = if record.name.is_empty() {
            format!("{s}{}", i + 1)
        } else {
            record.name.clone()
        };
        if !single_token(&atom_name) {
            return Err(invalid("MOL2 atom names must be single tokens"));
        }
        if !super::gaussian::ELEMENTS[1..].contains(&s.as_str()) {
            return Err(invalid(format!("MOL2 does not support element {s:?}")));
        }
        let atom_type = if from_mol2
            && single_token(&record.label_name)
            && element_of_type(&record.label_name).is_ok_and(|element| element == s)
            && (!matches!(s.as_str(), "C" | "N")
                || is_aromatic_type(&record.label_name)
                    == (record.aromatic
                        || adjacency[i].iter().any(|b| b.aromatic || b.order == 1.5)))
        {
            record.label_name.clone()
        } else {
            sybyl_type(f, i, &adjacency[i], &carbonyls)
        };
        let p = cell_axes.map_or(*p, |axes| axes.map(|axis| dot(axis, *p)));
        out.push_str(&format!(
            "{:7} {atom_name:<8} {:16.10} {:16.10} {:16.10} {atom_type:<6}",
            i + 1,
            p[0],
            p[1],
            p[2],
        ));
        if let Some(index) = record.residue {
            let name = &f.topology.residues[index].name;
            if !single_token(name) {
                return Err(invalid("MOL2 substructure names must be single tokens"));
            }
            out.push_str(&format!(" {} {name}", index + 1));
        } else if charges.is_some() {
            out.push_str(" 0 ****");
        }
        if let Some(values) = charges {
            out.push_str(&format!(" {}", values[i]));
        }
        out.push('\n');
    }
    out.push_str("@<TRIPOS>BOND\n");
    for (k, b) in f.topology.bonds.iter().enumerate() {
        if b.kind == BondKind::Coordination {
            return Err(invalid("mol2 coordination bonds are unsupported"));
        }
        let kind = match b.order {
            _ if b.aromatic => "ar",
            1.5 => "ar",
            1.0 if b.source == AMIDE_SOURCE || (!from_mol2 && is_amide(f, &carbonyls, b)) => "am",
            1.0 => "1",
            2.0 => "2",
            3.0 => "3",
            order => return Err(invalid(format!("unsupported MOL2 bond order {order}"))),
        };
        out.push_str(&format!("{:6} {:5} {:5} {kind}\n", k + 1, b.i + 1, b.j + 1));
    }
    if roots.iter().any(Option::is_some) {
        out.push_str("@<TRIPOS>SUBSTRUCTURE\n");
        for (i, root) in roots.into_iter().enumerate() {
            if let Some(root) = root {
                let residue = &f.topology.residues[i];
                out.push_str(&format!("{} {} {root}", i + 1, residue.name));
                if !residue.chain.is_empty() {
                    if !single_token(&residue.chain) {
                        return Err(invalid("MOL2 chain names must be single tokens"));
                    }
                    out.push_str(&format!(" RESIDUE 0 {}", residue.chain));
                }
                out.push('\n');
            }
        }
    }
    if let Some(cell) = f.cell {
        let [a, b, c, alpha, beta, gamma] = super::pdb::cell_parameters(cell);
        let group = metadata.get(CRYSTAL_GROUP).map_or("1 1", String::as_str);
        let fields: Vec<_> = group.split_whitespace().collect();
        let [group, setting] = fields.as_slice() else {
            return Err(invalid("MOL2 CRYSIN needs a space group and setting"));
        };
        let group = positive_id(group, "space group")?;
        let setting = positive_id(setting, "space group setting")?;
        out.push_str(&format!(
            "@<TRIPOS>CRYSIN\n{a} {b} {c} {alpha} {beta} {gamma} {group} {setting}\n"
        ));
    }
    Ok(out)
}

fn single_token(s: &str) -> bool {
    !s.is_empty() && !s.contains(char::is_whitespace)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// CRYSIN gives a canonical cell. Rotate positions into its Cartesian axes.
fn crystal_axes([a, b, c]: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let unit = |v: [f64; 3]| {
        let length = dot(v, v).sqrt();
        v.map(|value| value / length)
    };
    let x = unit(a);
    let z = unit(cross(a, b));
    if dot(c, z) <= 0.0 {
        return Err(invalid("MOL2 CRYSIN requires a right-handed cell"));
    }
    Ok([x, cross(z, x), z])
}

/// Return true if the MOL2 header identified a partial charge model.
pub fn has_charge_model(topology: &Topology) -> bool {
    topology
        .metadata
        .get(CHARGE_TYPE)
        .is_some_and(|kind| !kind.eq_ignore_ascii_case("NO_CHARGES"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACETAMIDE: &str = "@<TRIPOS>MOLECULE\nacetamide\n 4 3 1 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n      1 C1          0.0000    0.0000    0.0000 C.3     1  ACT1        0.0000\n      2 C2          1.5200    0.0000    0.0000 C.2     1  ACT1        0.0000\n      3 O3          2.1300    1.0500    0.0000 O.2     1  ACT1        0.0000\n      4 N4          2.1500   -1.1800    0.0000 N.am    1  ACT1        0.0000\n@<TRIPOS>BOND\n     1     1     2    1\n     2     2     3    2\n     3     2     4   am\n";

    #[test]
    fn reads_atoms_types_bonds_and_continued_records() -> Result<()> {
        // reads atoms types and bonds
        {
            let frames = read(ACETAMIDE)?;
            assert_eq!(frames.len(), 1);
            let f = &frames[0];
            assert_eq!(f.symbols, ["C", "C", "O", "N"]);
            assert_eq!(f.positions[3], [2.15, -1.18, 0.0]);
            let bonds: Vec<_> = f
                .topology
                .bonds
                .iter()
                .map(|b| (b.i, b.j, b.order))
                .collect();
            assert_eq!(bonds, [(0, 1, 1.0), (1, 2, 2.0), (1, 3, 1.0)]);
            assert_eq!(f.topology.residues[0].name, "ACT1");
        }
        // reads continued atom and bond records
        {
            let text = ACETAMIDE
                .replace("N.am    1", "N.am \\\r\n  1")
                .replace("4   am", "4 \\\r\n  am");
            assert_eq!(read(&text)?, read(ACETAMIDE)?);
            let truncated = text.trim_end_matches("  am\n");
            assert!(read(truncated)
                .unwrap_err()
                .to_string()
                .contains("unfinished MOL2 record"));
        }
        // non connected entries do not create bonds
        {
            let text = "@<TRIPOS>MOLECULE\nhelium pair\n2 1\nSMALL\nNO_CHARGES\n@<TRIPOS>ATOM\n1 He1 0 0 0 He\n2 He2 3 0 0 He\n@<TRIPOS>BOND\n1 1 2 nc\n";
            let frame = read(text)?.remove(0);
            assert!(frame.topology.bonds.is_empty());
            assert!(frame.topology.residues.is_empty());
            assert!(frame.topology.atoms.iter().all(|a| a.residue.is_none()));
            assert!(read(&text.replace("3 0 0 He", "3 0 0 Zz")).is_err());
        }
        Ok(())
    }

    #[test]
    fn round_trips_types_charges_substructures_cells_and_aromatic_rings() -> Result<()> {
        // round trips and derives sybyl types
        {
            let mut f = read(ACETAMIDE)?.remove(0);
            f.topology.metadata.remove(MOLECULE_TYPE);
            let text = write(&f)?;
            let types: Vec<_> = text
                .lines()
                .skip_while(|l| !l.starts_with("@<TRIPOS>ATOM"))
                .skip(1)
                .take(4)
                .map(|l| l.split_whitespace().nth(5).unwrap().to_string())
                .collect();
            assert_eq!(types, ["C.3", "C.2", "O.2", "N.am"]);
            assert!(text.lines().any(|line| line.ends_with(" am")));
            let back = read(&text)?.remove(0);
            assert_eq!(back.symbols, f.symbols);
            assert_eq!(back.positions, f.positions);
            assert_eq!(back.topology.bonds, f.topology.bonds);
        }
        // preserves substructures nondefault sybyl types and charges
        {
            let text = "@<TRIPOS>MOLECULE\nAcetate\n3 2 1 0 0\nSMALL\nUSER_CHARGES\n@<TRIPOS>ATOM\n10 C1 0 0 0 C.2 7 ACE 0.123456789\n30 O2 1 0 0 O.co2 7 ACE -0.5\n20 O3 0 1 0 o.co2 7 ACE -0.623456789\n@<TRIPOS>BOND\n3 10 30 2\n9 10 20 1\n@<TRIPOS>SUBSTRUCTURE\n7 ACE 10 RESIDUE 0 B\n";
            let (frame, charges) = read_with_charges(text)?.remove(0);
            let charges = charges.unwrap();
            assert_eq!(charges, [0.123456789, -0.5, -0.623456789]);
            assert_eq!(frame.topology.residues[0].chain, "B");
            assert_eq!(frame.topology.atoms[1].formal_charge, None);
            let written = write_with_charges(&frame, Some(&charges))?;
            assert!(written.contains(" O.co2"));
            assert!(written.contains(" o.co2"));
            let (back, back_charges) = read_with_charges(&written)?.remove(0);
            assert_eq!(back_charges.unwrap(), charges);
            assert_eq!(back.topology.residues[0].name, "ACE");
            assert_eq!(back.topology.residues[0].chain, "B");
            assert!(read(&text.replace("USER_CHARGES", "NO_CHARGES")).is_err());
            assert!(read(&text.replace("20 O3", "010 O3")).is_err());
        }
        // crystal positions rotate with the cell
        {
            let frame = MolecularFrame {
                symbols: vec!["Na".into()],
                positions: vec![[-2.0, 1.0, 3.0]],
                cell: Some([[0.0, 4.0, 0.0], [-5.0, 0.0, 0.0], [0.0, 0.0, 6.0]]),
                topology: Topology::empty_atoms(1),
            };
            let back = read(&write(&frame)?)?.remove(0);
            assert_eq!(back.positions[0], [1.0, 2.0, 3.0]);
            assert_eq!(
                super::super::pdb::cell_parameters(back.cell.unwrap()),
                [4.0, 5.0, 6.0, 90.0, 90.0, 90.0]
            );
        }
        // aromatic bonds and multiple molecules
        {
            let mut ring = MolecularFrame {
                symbols: vec!["C".into(); 6],
                positions: (0..6)
                    .map(|k| {
                        let a = k as f64 * std::f64::consts::PI / 3.0;
                        [1.39 * a.cos(), 1.39 * a.sin(), 0.0]
                    })
                    .collect(),
                cell: None,
                topology: Topology::empty_atoms(6),
            };
            for k in 0..6 {
                let mut b = Bond::new(k, (k + 1) % 6, 1.5, "file");
                b.aromatic = true;
                ring.topology.bonds.push(b);
            }
            let text = format!("{}{}", write(&ring)?, write(&ring)?);
            assert!(text.contains(" C.ar "));
            let frames = read(&text)?;
            assert_eq!(frames.len(), 2);
            assert!(frames[1]
                .topology
                .bonds
                .iter()
                .all(|b| b.aromatic && b.order == 1.5));
            assert!(
                read("@<TRIPOS>MOLECULE\nx\n1 0\nSMALL\n\n@<TRIPOS>ATOM\n1 D1 0 0 0 Du\n").is_err()
            );
        }
        Ok(())
    }
}
