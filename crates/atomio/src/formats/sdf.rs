use super::MolecularFrame;
use crate::topology::{AtomRecord, Bond, Residue, Topology};
use crate::{invalid, Result};

pub fn read(text: &str) -> Result<Vec<MolecularFrame>> {
    let mut out = vec![];
    for (record, block) in text
        .split("$$$$")
        .enumerate()
        .filter(|(_, s)| !s.trim().is_empty())
    {
        let block = if record > 0 {
            block
                .strip_prefix("\r\n")
                .or_else(|| block.strip_prefix('\n'))
                .unwrap_or(block)
        } else {
            block
        };
        let lines: Vec<&str> = block.lines().collect();
        if lines.len() < 4 || lines[3].contains("V3000") {
            return Err(invalid("SDF requires V2000 records"));
        }
        let field = |line: &str, a: usize, b: usize| -> Result<String> {
            Ok(line
                .get(a..b)
                .ok_or_else(|| invalid("truncated SDF record"))?
                .trim()
                .to_string())
        };
        let n: usize = field(lines[3], 0, 3)?
            .parse()
            .map_err(|_| invalid("invalid SDF atom count"))?;
        let nb: usize = field(lines[3], 3, 6)?
            .parse()
            .map_err(|_| invalid("invalid SDF bond count"))?;
        if lines.len() < 4 + n + nb {
            return Err(invalid("truncated SDF molecule"));
        }
        let mut f = MolecularFrame {
            symbols: vec![],
            positions: vec![],
            cell: None,
            topology: Topology {
                residues: vec![Residue {
                    name: if lines[0].trim().is_empty() {
                        "MOL".into()
                    } else {
                        lines[0].trim().into()
                    },
                    sequence: "1".into(),
                    ..Default::default()
                }],
                ..Default::default()
            },
        };
        for (i, line) in lines[4..4 + n].iter().enumerate() {
            let mut p = [0.0; 3];
            for (k, v) in p.iter_mut().enumerate() {
                *v = field(line, k * 10, k * 10 + 10)?
                    .parse()
                    .map_err(|_| invalid("invalid SDF coordinate"))?;
            }
            let s = field(line, 31, 34)?;
            let code: i32 = field(line, 36, 39)?
                .parse()
                .map_err(|_| invalid("invalid SDF charge"))?;
            let charge = match code {
                0 => 0,
                1..=3 => 4 - code,
                5..=7 => 4 - code,
                4 => return Err(invalid("SDF radicals require an explicit electronic state")),
                _ => return Err(invalid("invalid SDF charge code")),
            };
            let parity: u8 = field(line, 39, 42)?
                .parse()
                .map_err(|_| invalid("invalid SDF atom parity"))?;
            if parity > 3 {
                return Err(invalid("unsupported SDF atom parity"));
            }
            f.topology.atoms.push(AtomRecord {
                id: i as u64,
                name: format!("{s}{}", i + 1),
                residue: Some(0),
                formal_charge: Some(charge),
                stereo: (parity != 0).then(|| format!("MDL:{parity}")),
                occupancy: 1.0,
                hetero: true,
                ..Default::default()
            });
            f.symbols.push(s);
            f.positions.push(p);
        }
        for line in &lines[4 + n..4 + n + nb] {
            let i: usize = field(line, 0, 3)?
                .parse()
                .map_err(|_| invalid("invalid SDF bond"))?;
            let j: usize = field(line, 3, 6)?
                .parse()
                .map_err(|_| invalid("invalid SDF bond"))?;
            let order: u8 = field(line, 6, 9)?
                .parse()
                .map_err(|_| invalid("invalid SDF bond order"))?;
            if i == 0 || j == 0 || !(1..=4).contains(&order) {
                return Err(invalid("invalid SDF bond"));
            }
            let mut b = Bond::new(
                i - 1,
                j - 1,
                if order == 4 { 1.5 } else { order as f64 },
                "file",
            );
            b.aromatic = order == 4;
            let stereo: u8 = field(line, 9, 12)?
                .parse()
                .map_err(|_| invalid("invalid SDF bond stereo"))?;
            if ![0, 1, 3, 4, 6].contains(&stereo) {
                return Err(invalid("unsupported SDF bond stereo"));
            }
            b.stereo = (stereo != 0).then(|| {
                if i > j && matches!(stereo, 1 | 4 | 6) {
                    format!("{stereo}:reverse")
                } else {
                    stereo.to_string()
                }
            });
            f.topology.bonds.push(b);
        }
        for line in &lines[4 + n + nb..] {
            if line.starts_with("M  RAD") {
                return Err(invalid(
                    "SDF radical states require an explicit supported electronic-state import",
                ));
            }
            if line.starts_with("M  CHG") {
                let v: Vec<_> = line.split_whitespace().collect();
                let count: usize = v
                    .get(2)
                    .ok_or_else(|| invalid("invalid SDF M CHG"))?
                    .parse()
                    .map_err(|_| invalid("invalid SDF M CHG"))?;
                if v.len() != 3 + 2 * count {
                    return Err(invalid("invalid SDF charge pairs"));
                }
                for pair in v[3..].chunks_exact(2) {
                    let i: usize = pair[0]
                        .parse()
                        .map_err(|_| invalid("invalid SDF charge index"))?;
                    let q: i32 = pair[1].parse().map_err(|_| invalid("invalid SDF charge"))?;
                    if i == 0 || i > n {
                        return Err(invalid("SDF charge index is out of range"));
                    }
                    f.topology.atoms[i - 1].formal_charge = Some(q);
                }
            }
        }
        if let Some(at) = lines
            .iter()
            .position(|line| line.trim() == "> <ATOMLI_ATOM_STEREO>")
        {
            let values: std::collections::BTreeMap<usize, String> = serde_json::from_str(
                lines
                    .get(at + 1)
                    .ok_or_else(|| invalid("missing SDF stereo values"))?,
            )
            .map_err(|e| invalid(e.to_string()))?;
            for (i, value) in values {
                f.topology
                    .atoms
                    .get_mut(i)
                    .ok_or_else(|| invalid("SDF stereo index is out of range"))?
                    .stereo = Some(value);
            }
        }
        f.validate()?;
        out.push(f);
    }
    if out.is_empty() {
        return Err(invalid("SDF contains no molecules"));
    }
    Ok(out)
}

pub fn write(f: &MolecularFrame) -> Result<String> {
    f.validate()?;
    if f.symbols.len() > 999 || f.topology.bonds.len() > 999 {
        return Err(invalid("SDF V2000 count limit exceeded"));
    }
    let mut out = format!(
        "MOL\n  Atomli\n\n{:3}{:3}  0  0  0  0            999 V2000\n",
        f.symbols.len(),
        f.topology.bonds.len()
    );
    for ((s, p), a) in f.symbols.iter().zip(&f.positions).zip(&f.topology.atoms) {
        let parity = a
            .stereo
            .as_ref()
            .and_then(|s| s.strip_prefix("MDL:"))
            .unwrap_or("0");
        out.push_str(&format!(
            "{:10.4}{:10.4}{:10.4} {s:<3} 0  0{parity:>3}  0  0  0  0  0  0  0  0  0\n",
            p[0], p[1], p[2]
        ));
    }
    for b in &f.topology.bonds {
        if b.kind == crate::topology::BondKind::Coordination {
            return Err(invalid("SDF V2000 coordination export is unsupported"));
        }
        let raw = b.stereo.as_deref().unwrap_or("0");
        let stereo = raw.strip_suffix(":reverse").unwrap_or(raw);
        if !["0", "1", "3", "4", "6"].contains(&stereo) {
            return Err(invalid("unsupported SDF bond stereo"));
        }
        let (i, j) = if raw.ends_with(":reverse") {
            (b.j, b.i)
        } else {
            (b.i, b.j)
        };
        let order = if b.aromatic {
            4
        } else if [1.0, 2.0, 3.0].contains(&b.order) {
            b.order as usize
        } else {
            return Err(invalid("unsupported SDF bond order"));
        };
        out.push_str(&format!(
            "{:3}{:3}{order:3}{stereo:>3}  0  0  0\n",
            i + 1,
            j + 1
        ));
    }
    let charges: Vec<_> = f
        .topology
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.formal_charge.filter(|q| *q != 0).map(|q| (i + 1, q)))
        .collect();
    for batch in charges.chunks(8) {
        out.push_str(&format!("M  CHG{:3}", batch.len()));
        for (i, q) in batch {
            out.push_str(&format!("{i:4}{q:4}"));
        }
        out.push('\n');
    }
    out.push_str("M  END\n");
    let stereo: std::collections::BTreeMap<_, _> = f
        .topology
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            a.stereo
                .as_ref()
                .filter(|s| !s.starts_with("MDL:"))
                .map(|s| (i, s))
        })
        .collect();
    if !stereo.is_empty() {
        out.push_str("> <ATOMLI_ATOM_STEREO>\n");
        out.push_str(&serde_json::to_string(&stereo)?);
        out.push_str("\n\n");
    }
    out.push_str("$$$$\n");
    Ok(out)
}
