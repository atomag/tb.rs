use super::MolecularFrame;
use crate::topology::{AtomRecord, Bond, BondKind, Residue, Topology};
use crate::{invalid, Result};
use std::collections::{BTreeMap, BTreeSet};

fn field(line: &str, a: usize, b: usize) -> &str {
    line.get(a..b.min(line.len())).unwrap_or("").trim()
}
fn number(line: &str, a: usize, b: usize, default: Option<f64>) -> Result<f64> {
    let value = field(line, a, b);
    if value.is_empty() {
        return default.ok_or_else(|| invalid("missing PDB coordinate"));
    }
    let v: f64 = value
        .parse()
        .map_err(|_| invalid(format!("invalid PDB number: {value}")))?;
    if !v.is_finite() {
        return Err(invalid("nonfinite PDB number"));
    }
    Ok(v)
}

pub fn cell_from_parameters(p: [f64; 6]) -> Result<[[f64; 3]; 3]> {
    let [a, b, c, alpha, beta, gamma] = p;
    let (alpha, beta, gamma) = (alpha.to_radians(), beta.to_radians(), gamma.to_radians());
    let cy = (alpha.cos() - beta.cos() * gamma.cos()) / gamma.sin();
    let cz2 = 1.0 - beta.cos().powi(2) - cy * cy;
    if [a, b, c].iter().any(|v| !v.is_finite() || *v <= 0.0) || !cz2.is_finite() || cz2 <= 0.0 {
        return Err(invalid("invalid crystallographic cell"));
    }
    Ok([
        [a, 0.0, 0.0],
        [b * gamma.cos(), b * gamma.sin(), 0.0],
        [c * beta.cos(), c * cy, c * cz2.sqrt()],
    ])
}

pub fn cell_parameters(cell: [[f64; 3]; 3]) -> [f64; 6] {
    let norm = |v: [f64; 3]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
    let angle = |a: [f64; 3], b: [f64; 3]| {
        (a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (norm(a) * norm(b)))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    };
    [
        norm(cell[0]),
        norm(cell[1]),
        norm(cell[2]),
        angle(cell[1], cell[2]),
        angle(cell[0], cell[2]),
        angle(cell[0], cell[1]),
    ]
}

pub fn read(text: &str) -> Result<Vec<MolecularFrame>> {
    let mut frames = Vec::new();
    let mut frame = MolecularFrame {
        symbols: vec![],
        positions: vec![],
        cell: None,
        topology: Topology::default(),
    };
    let mut residues = BTreeMap::new();
    let mut segments: BTreeMap<String, u32> = BTreeMap::new();
    let mut connections = Vec::new();
    let mut model_connections = Vec::new();
    let mut current_connections = Vec::new();
    let mut in_model = false;
    let mut cell = None;
    let mut records = Vec::new();
    let mut model_records = Vec::new();
    let mut current_records = Vec::new();
    let mut last_chain = String::new();
    for line in text.lines() {
        if !line.is_ascii() {
            return Err(invalid("PDB records require ASCII text"));
        }
        match field(line, 0, 6) {
            "MODEL" | "ENDMDL" => {
                if !frame.symbols.is_empty() {
                    frames.push(frame.clone());
                    model_connections.push(std::mem::take(&mut current_connections));
                    model_records.push(std::mem::take(&mut current_records));
                    frame.symbols.clear();
                    frame.positions.clear();
                    frame.topology = Topology::default();
                    residues.clear();
                }
                in_model = field(line, 0, 6) == "MODEL";
                segments.clear();
            }
            "ATOM" | "HETATM" => {
                let name = field(line, 12, 16).to_string();
                let mut symbol = field(line, 76, 78).to_string();
                if symbol.is_empty() {
                    let raw = line.get(12..16).unwrap_or("");
                    let letters: String = name
                        .chars()
                        .skip_while(|c| c.is_ascii_digit())
                        .take_while(|c| c.is_ascii_alphabetic())
                        .collect();
                    symbol = letters
                        .chars()
                        .take(
                            if raw.starts_with(' ')
                                || raw.chars().next().is_some_and(|c| c.is_ascii_digit())
                            {
                                1
                            } else {
                                2
                            },
                        )
                        .collect();
                }
                if symbol.is_empty() {
                    return Err(invalid("PDB atom has no element"));
                }
                symbol = symbol[..1].to_ascii_uppercase() + &symbol[1..].to_ascii_lowercase();
                let chain = field(line, 21, 22).to_string();
                last_chain = chain.clone();
                let residue = Residue {
                    name: field(line, 17, 20).into(),
                    chain: chain.clone(),
                    label_chain: chain.clone(),
                    sequence: field(line, 22, 26).into(),
                    insertion: field(line, 26, 27).into(),
                    segment: *segments.get(&chain).unwrap_or(&0),
                    ..Default::default()
                };
                let key = (residue.key(), residue.name.clone());
                let r = *residues.entry(key).or_insert_with(|| {
                    frame.topology.residues.push(residue);
                    frame.topology.residues.len() - 1
                });
                let charge = field(line, 78, 80);
                let formal_charge = if charge.is_empty() {
                    None
                } else {
                    let (digits, sign) = charge.split_at(charge.len() - 1);
                    let q: i32 = digits
                        .parse()
                        .map_err(|_| invalid("invalid PDB formal charge"))?;
                    Some(match sign {
                        "+" => q,
                        "-" => -q,
                        _ => return Err(invalid("invalid PDB charge sign")),
                    })
                };
                frame.topology.atoms.push(AtomRecord {
                    id: frame.symbols.len() as u64,
                    name,
                    residue: Some(r),
                    formal_charge,
                    altloc: field(line, 16, 17).into(),
                    occupancy: number(line, 54, 60, Some(1.0))?,
                    b_factor: number(line, 60, 66, Some(0.0))?,
                    hetero: field(line, 0, 6) == "HETATM",
                    source_serial: field(line, 6, 11).into(),
                    ..Default::default()
                });
                frame.symbols.push(symbol);
                frame.positions.push([
                    number(line, 30, 38, None)?,
                    number(line, 38, 46, None)?,
                    number(line, 46, 54, None)?,
                ]);
            }
            "TER" => {
                let chain = if line.len() > 21 {
                    field(line, 21, 22).to_string()
                } else {
                    last_chain.clone()
                };
                *segments.entry(chain).or_default() += 1;
            }
            "CONECT" => {
                let source = field(line, 6, 11).to_string();
                for start in (11..31).step_by(5) {
                    let target = field(line, start, start + 5);
                    if !target.is_empty() {
                        if in_model {
                            current_connections.push((source.clone(), target.to_string()));
                        } else {
                            connections.push((source.clone(), target.to_string()));
                        }
                    }
                }
            }
            "CRYST1" => {
                let parsed = cell_from_parameters([
                    number(line, 6, 15, None)?,
                    number(line, 15, 24, None)?,
                    number(line, 24, 33, None)?,
                    number(line, 33, 40, None)?,
                    number(line, 40, 47, None)?,
                    number(line, 47, 54, None)?,
                ])?;
                if cell.is_some_and(|old| old != parsed) {
                    return Err(invalid(
                        "PDB models require one shared crystallographic cell",
                    ));
                }
                cell = Some(parsed);
            }
            "HELIX" | "SHEET" | "TITLE" | "SEQRES" | "SSBOND" | "LINK" => {
                if in_model {
                    current_records.push(line.to_string());
                } else {
                    records.push(line.to_string());
                }
            }
            _ => (),
        }
    }
    if !frame.symbols.is_empty() {
        frames.push(frame);
        model_connections.push(current_connections);
        model_records.push(current_records);
    }
    if frames.is_empty() {
        return Err(invalid("PDB contains no atoms"));
    }
    for (model, frame) in frames.iter_mut().enumerate() {
        frame.cell = cell;
        let frame_records: Vec<_> = records
            .iter()
            .chain(&model_records[model])
            .cloned()
            .collect();
        frame.topology.records = frame_records.clone();
        let serials: BTreeMap<_, _> = frame
            .topology
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| (a.source_serial.clone(), i))
            .collect();
        let mut counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (a, b) in connections.iter().chain(&model_connections[model]) {
            if let (Some(&i), Some(&j)) = (serials.get(a), serials.get(b)) {
                if i != j {
                    *counts.entry((i, j)).or_default() += 1;
                }
            }
        }
        let mut pairs = BTreeSet::new();
        let mut bonds = BTreeMap::new();
        for (&(i, j), &count) in &counts {
            if pairs.insert((i.min(j), i.max(j))) {
                let b = Bond::new(
                    i,
                    j,
                    count.max(*counts.get(&(j, i)).unwrap_or(&0)) as f64,
                    "file",
                );
                bonds.insert((b.i, b.j), b);
            }
        }
        let mut identities: BTreeMap<_, Vec<usize>> = BTreeMap::new();
        for (i, a) in frame.topology.atoms.iter().enumerate() {
            let r = &frame.topology.residues[a.residue.unwrap()];
            identities
                .entry((
                    r.chain.clone(),
                    r.sequence.clone(),
                    r.insertion.clone(),
                    a.name.clone(),
                ))
                .or_default()
                .push(i);
        }
        for line in &frame_records {
            if line.starts_with("SSBOND") || line.starts_with("LINK") {
                for symmetry in [field(line, 59, 65), field(line, 66, 72)] {
                    if !symmetry.is_empty() && symmetry != "1555" {
                        return Err(invalid(
                            "PDB symmetry links require an explicit crystal image",
                        ));
                    }
                }
            }
            let endpoints = if line.starts_with("SSBOND") {
                Some((
                    (
                        field(line, 15, 16),
                        field(line, 17, 21),
                        field(line, 21, 22),
                        "SG",
                        "",
                    ),
                    (
                        field(line, 29, 30),
                        field(line, 31, 35),
                        field(line, 35, 36),
                        "SG",
                        "",
                    ),
                    BondKind::Disulfide,
                ))
            } else if line.starts_with("LINK") {
                Some((
                    (
                        field(line, 21, 22),
                        field(line, 22, 26),
                        field(line, 26, 27),
                        field(line, 12, 16),
                        field(line, 16, 17),
                    ),
                    (
                        field(line, 51, 52),
                        field(line, 52, 56),
                        field(line, 56, 57),
                        field(line, 42, 46),
                        field(line, 46, 47),
                    ),
                    BondKind::Covalent,
                ))
            } else {
                None
            };
            if let Some((a, b, kind)) = endpoints {
                let find = |a: (&str, &str, &str, &str, &str)| {
                    identities
                        .get(&(a.0.into(), a.1.into(), a.2.into(), a.3.into()))
                        .into_iter()
                        .flatten()
                        .copied()
                        .filter(|&i| a.4.is_empty() || frame.topology.atoms[i].altloc == a.4)
                        .collect::<Vec<_>>()
                };
                for i in find(a) {
                    for j in find(b) {
                        if i == j {
                            continue;
                        }
                        let ai = &frame.topology.atoms[i];
                        let aj = &frame.topology.atoms[j];
                        if !ai.altloc.is_empty() && !aj.altloc.is_empty() && ai.altloc != aj.altloc
                        {
                            continue;
                        }
                        let metal = |s: &str| {
                            matches!(
                                s,
                                "Ca" | "Mg" | "Zn" | "Fe" | "Cu" | "Mn" | "Co" | "Ni" | "Na" | "K"
                            )
                        };
                        let disulfide = ai.name == "SG"
                            && aj.name == "SG"
                            && frame.symbols[i] == "S"
                            && frame.symbols[j] == "S";
                        let mut bond = Bond::new(i, j, 1.0, "file");
                        bond.kind = if metal(&frame.symbols[i]) || metal(&frame.symbols[j]) {
                            BondKind::Coordination
                        } else if disulfide {
                            BondKind::Disulfide
                        } else {
                            kind
                        };
                        bonds.insert((bond.i, bond.j), bond);
                    }
                }
            }
        }
        frame.topology.bonds = bonds.into_values().collect();
        frame.validate()?;
    }
    Ok(frames)
}

pub fn write(frame: &MolecularFrame) -> Result<String> {
    frame.validate()?;
    if frame.symbols.len() > 99999 {
        return Err(invalid("PDB atom serial limit exceeded; use mmCIF"));
    }
    let mut out = String::new();
    if let Some(cell) = frame.cell {
        let [a, b, c, al, be, ga] = cell_parameters(cell);
        out.push_str(&format!(
            "CRYST1{a:9.3}{b:9.3}{c:9.3}{al:7.2}{be:7.2}{ga:7.2} P 1           1\n"
        ));
    }
    for record in &frame.topology.records {
        if !record.starts_with("SSBOND") && !record.starts_with("LINK") {
            out.push_str(record);
            out.push('\n');
        }
    }
    let fallback = Residue {
        name: "MOL".into(),
        sequence: "1".into(),
        ..Default::default()
    };
    let mut previous: Option<(&str, u32)> = None;
    let mut groups = BTreeMap::new();
    for a in &frame.topology.atoms {
        let r = a
            .residue
            .map(|r| &frame.topology.residues[r])
            .unwrap_or(&fallback);
        let next = groups.len();
        groups.entry((r.chain.as_str(), r.segment)).or_insert(next);
    }
    let mut order: Vec<_> = (0..frame.symbols.len()).collect();
    order.sort_by_key(|&i| {
        let a = &frame.topology.atoms[i];
        let r = a
            .residue
            .map(|r| &frame.topology.residues[r])
            .unwrap_or(&fallback);
        (groups[&(r.chain.as_str(), r.segment)], a.residue, i)
    });
    let mut serials = vec![0; order.len()];
    for (serial, &i) in order.iter().enumerate() {
        serials[i] = serial + 1;
    }
    for i in order {
        let symbol = &frame.symbols[i];
        let p = &frame.positions[i];
        let a = &frame.topology.atoms[i];
        let r = a
            .residue
            .map(|r| &frame.topology.residues[r])
            .unwrap_or(&fallback);
        if previous.is_some_and(|old| old != (r.chain.as_str(), r.segment)) {
            out.push_str("TER\n");
        }
        previous = Some((&r.chain, r.segment));
        let seq: i32 = r
            .sequence
            .parse()
            .map_err(|_| invalid("PDB requires numeric residue IDs; use mmCIF"))?;
        let name = if a.name.is_empty() {
            format!("{symbol}{}", i + 1)
        } else {
            a.name.clone()
        };
        if name.len() > 4
            || r.name.len() > 3
            || r.chain.len() > 1
            || r.insertion.len() > 1
            || a.altloc.len() > 1
            || !(-999..=9999).contains(&seq)
            || p.iter().any(|x| *x < -999.999 || *x > 9999.999)
        {
            return Err(invalid("PDB field limit exceeded; use mmCIF"));
        }
        let atom_name = if symbol.len() == 1 && name.len() < 4 {
            format!(" {name:<3}")
        } else {
            format!("{name:<4}")
        };
        let charge = match a.formal_charge {
            Some(q) if q != 0 && q.abs() < 10 => {
                format!("{}{}", q.abs(), if q > 0 { '+' } else { '-' })
            }
            Some(q) if q.abs() >= 10 => return Err(invalid("PDB charge limit exceeded")),
            _ => "  ".into(),
        };
        let rec = if a.hetero { "HETATM" } else { "ATOM  " };
        let [x, y, z] = p;
        out.push_str(&format!("{rec}{:5} {atom_name}{:1}{:>3} {:1}{seq:4}{:1}   {x:8.3}{y:8.3}{z:8.3}{:6.2}{:6.2}          {symbol:>2}{charge}\n",serials[i],a.altloc,r.name,r.chain,r.insertion,a.occupancy,a.b_factor));
    }
    for b in &frame.topology.bonds {
        if b.kind != BondKind::Covalent {
            let mut record = vec![b' '; 80];
            record[..6].copy_from_slice(b"LINK  ");
            for (index, start) in [(b.i, 12usize), (b.j, 42usize)] {
                let a = &frame.topology.atoms[index];
                let r = a
                    .residue
                    .map(|r| &frame.topology.residues[r])
                    .unwrap_or(&fallback);
                let name = if a.name.is_empty() {
                    format!("{}{}", frame.symbols[index], index + 1)
                } else {
                    a.name.clone()
                };
                for (offset, width, value) in [
                    (start, 4, name),
                    (start + 4, 1, a.altloc.clone()),
                    (start + 5, 3, r.name.clone()),
                    (start + 9, 1, r.chain.clone()),
                    (start + 10, 4, format!("{:>4}", r.sequence)),
                    (start + 14, 1, r.insertion.clone()),
                ] {
                    if value.len() > width || !value.is_ascii() {
                        return Err(invalid("PDB LINK field limit exceeded"));
                    }
                    record[offset..offset + value.len()].copy_from_slice(value.as_bytes());
                }
            }
            out.push_str(std::str::from_utf8(&record).unwrap());
            out.push('\n');
            continue;
        }
        let repeats = if b.order == 1.5 { 1 } else { b.order as usize };
        out.push_str(&format!("CONECT{:5}", serials[b.i]));
        for _ in 0..repeats {
            out.push_str(&format!("{:5}", serials[b.j]));
        }
        out.push('\n');
    }
    out.push_str("END\n");
    Ok(out)
}
