use super::{pdb, MolecularFrame};
use crate::topology::{AtomRecord, Bond, BondKind, Residue, Topology};
use crate::{invalid, Result};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Default)]
pub struct CifData {
    pub scalars: BTreeMap<String, String>,
    pub tables: Vec<Vec<BTreeMap<String, String>>>,
}

/// Quotes and semicolon fields retain their contents, including reserved words.
pub fn parse(text: &str) -> Result<CifData> {
    let bytes = text.as_bytes();
    let mut pos = 0;
    let mut tokens: Vec<(String, bool)> = vec![];
    while pos < bytes.len() {
        if bytes[pos].is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        if bytes[pos] == b';' && (pos == 0 || bytes[pos - 1] == b'\n') {
            pos += 1;
            let start = pos;
            while pos < bytes.len() && !(bytes[pos] == b';' && bytes[pos - 1] == b'\n') {
                pos += 1;
            }
            if pos == bytes.len() {
                return Err(invalid("unterminated CIF text field"));
            }
            tokens.push((text[start..pos].trim_matches('\n').to_string(), true));
            pos += 1;
            continue;
        }
        if bytes[pos] == b'\'' || bytes[pos] == b'"' {
            let quote = bytes[pos];
            pos += 1;
            let start = pos;
            while pos < bytes.len()
                && !(bytes[pos] == quote
                    && (pos + 1 == bytes.len() || bytes[pos + 1].is_ascii_whitespace()))
            {
                pos += 1;
            }
            if pos == bytes.len() {
                return Err(invalid("unterminated CIF quote"));
            }
            tokens.push((text[start..pos].to_string(), true));
            pos += 1;
            continue;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        tokens.push((text[start..pos].to_string(), false));
    }
    let mut out = CifData::default();
    let mut i = 0;
    let control = |t: &(String, bool)| {
        !t.1 && (t.0.starts_with('_')
            || t.0.eq_ignore_ascii_case("loop_")
            || t.0.eq_ignore_ascii_case("stop_")
            || t.0.to_ascii_lowercase().starts_with("data_"))
    };
    while i < tokens.len() {
        if !tokens[i].1 && tokens[i].0.eq_ignore_ascii_case("loop_") {
            i += 1;
            let start = i;
            while i < tokens.len() && !tokens[i].1 && tokens[i].0.starts_with('_') {
                i += 1;
            }
            let headers: Vec<String> = tokens[start..i]
                .iter()
                .map(|t| t.0.to_ascii_lowercase())
                .collect();
            if headers.is_empty() {
                return Err(invalid("CIF loop has no columns"));
            }
            let mut rows = vec![];
            while i < tokens.len() && !control(&tokens[i]) {
                if i + headers.len() > tokens.len()
                    || tokens[i..i + headers.len()].iter().any(&control)
                {
                    return Err(invalid("incomplete CIF loop row"));
                }
                rows.push(
                    headers
                        .iter()
                        .cloned()
                        .zip(tokens[i..i + headers.len()].iter().map(|t| t.0.clone()))
                        .collect(),
                );
                i += headers.len();
            }
            out.tables.push(rows);
        } else if !tokens[i].1 && tokens[i].0.starts_with('_') {
            if i + 1 >= tokens.len() || control(&tokens[i + 1]) {
                return Err(invalid("CIF tag has no value"));
            }
            out.scalars
                .insert(tokens[i].0.to_ascii_lowercase(), tokens[i + 1].0.clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok(out)
}

pub fn value<'a>(row: &'a BTreeMap<String, String>, key: &str) -> &'a str {
    match row.get(key).map(String::as_str) {
        Some("." | "?") | None => "",
        Some(s) => s,
    }
}
fn number(row: &BTreeMap<String, String>, key: &str, default: Option<f64>) -> Result<f64> {
    let s = value(row, key);
    if s.is_empty() {
        return default.ok_or_else(|| invalid(format!("missing CIF field {key}")));
    }
    let s = s.split('(').next().unwrap_or(s);
    let n: f64 = s
        .parse()
        .map_err(|_| invalid(format!("invalid CIF number {key}")))?;
    if !n.is_finite() {
        return Err(invalid("nonfinite CIF number"));
    }
    Ok(n)
}

pub fn read(text: &str) -> Result<Vec<MolecularFrame>> {
    let data = parse(text)?;
    let secondary: Vec<_> = data
        .tables
        .iter()
        .flatten()
        .chain(std::iter::once(&data.scalars))
        .filter(|r| {
            r.contains_key("_struct_conf.conf_type_id")
                || r.contains_key("_struct_sheet_range.sheet_id")
        })
        .cloned()
        .collect();
    let rows = data
        .tables
        .iter()
        .flatten()
        .chain(std::iter::once(&data.scalars));
    let mut models: Vec<(String, MolecularFrame)> = vec![];
    let mut residue_maps: Vec<BTreeMap<String, usize>> = vec![];
    for row in rows.filter(|r| r.contains_key("_atom_site.cartn_x")) {
        let f = |s: &str| value(row, s);
        let model = f("_atom_site.pdbx_pdb_model_num");
        let m = match models.iter().position(|(id, _)| id == model) {
            Some(m) => m,
            None => {
                models.push((
                    model.into(),
                    MolecularFrame {
                        symbols: vec![],
                        positions: vec![],
                        cell: None,
                        topology: Topology::default(),
                    },
                ));
                residue_maps.push(BTreeMap::new());
                models.len() - 1
            }
        };
        let frame = &mut models[m].1;
        let fallback = |a: &str, b: &str| {
            if f(a).is_empty() {
                f(b).to_string()
            } else {
                f(a).to_string()
            }
        };
        let r = Residue {
            name: fallback("_atom_site.auth_comp_id", "_atom_site.label_comp_id"),
            chain: fallback("_atom_site.auth_asym_id", "_atom_site.label_asym_id"),
            sequence: fallback("_atom_site.auth_seq_id", "_atom_site.label_seq_id"),
            insertion: f("_atom_site.pdbx_pdb_ins_code").into(),
            label_chain: f("_atom_site.label_asym_id").into(),
            label_sequence: f("_atom_site.label_seq_id").into(),
            segment: if f("_atom_site.atomli_segment").is_empty() {
                0
            } else {
                f("_atom_site.atomli_segment")
                    .parse()
                    .map_err(|_| invalid("invalid chain segment"))?
            },
            variant: (!f("_atom_site.atomli_variant").is_empty())
                .then(|| f("_atom_site.atomli_variant").into()),
            ..Default::default()
        };
        let key = format!("{}:{}:{}", r.key(), r.name, r.label_chain);
        let ri = *residue_maps[m].entry(key).or_insert_with(|| {
            frame.topology.residues.push(r);
            frame.topology.residues.len() - 1
        });
        let q = f("_atom_site.pdbx_formal_charge");
        frame.topology.atoms.push(AtomRecord {
            id: if f("_atom_site.atomli_id").is_empty() {
                frame.symbols.len() as u64
            } else {
                f("_atom_site.atomli_id")
                    .parse()
                    .map_err(|_| invalid("invalid atom identity"))?
            },
            name: fallback("_atom_site.auth_atom_id", "_atom_site.label_atom_id"),
            label_name: f("_atom_site.label_atom_id").into(),
            residue: Some(ri),
            formal_charge: if q.is_empty() {
                None
            } else {
                Some(
                    q.parse()
                        .map_err(|_| invalid("invalid mmCIF formal charge"))?,
                )
            },
            altloc: f("_atom_site.label_alt_id").into(),
            occupancy: number(row, "_atom_site.occupancy", Some(1.0))?,
            b_factor: number(row, "_atom_site.b_iso_or_equiv", Some(0.0))?,
            hetero: f("_atom_site.group_pdb").eq_ignore_ascii_case("HETATM"),
            source_serial: f("_atom_site.id").into(),
            aromatic: f("_atom_site.atomli_aromatic") == "Y",
            stereo: (!f("_atom_site.atomli_stereo").is_empty())
                .then(|| f("_atom_site.atomli_stereo").into()),
            ..Default::default()
        });
        frame.symbols.push(f("_atom_site.type_symbol").into());
        frame.positions.push([
            number(row, "_atom_site.cartn_x", None)?,
            number(row, "_atom_site.cartn_y", None)?,
            number(row, "_atom_site.cartn_z", None)?,
        ]);
    }
    if models.is_empty() {
        return Err(invalid("mmCIF contains no Cartesian atom sites"));
    }
    let cell = if data.scalars.contains_key("_cell.length_a") {
        Some(pdb::cell_from_parameters([
            number(&data.scalars, "_cell.length_a", None)?,
            number(&data.scalars, "_cell.length_b", None)?,
            number(&data.scalars, "_cell.length_c", None)?,
            number(&data.scalars, "_cell.angle_alpha", Some(90.0))?,
            number(&data.scalars, "_cell.angle_beta", Some(90.0))?,
            number(&data.scalars, "_cell.angle_gamma", Some(90.0))?,
        ])?)
    } else {
        None
    };
    for (model, frame) in &mut models {
        frame.cell = cell;
        let mut bonds: BTreeMap<_, _> = BTreeMap::new();
        let mut authors: BTreeMap<_, Vec<usize>> = BTreeMap::new();
        let mut labels: BTreeMap<_, Vec<usize>> = BTreeMap::new();
        for (i, a) in frame.topology.atoms.iter().enumerate() {
            let r = &frame.topology.residues[a.residue.unwrap()];
            authors
                .entry((
                    r.chain.clone(),
                    r.sequence.clone(),
                    r.insertion.clone(),
                    a.name.clone(),
                ))
                .or_default()
                .push(i);
            labels
                .entry((
                    r.label_chain.clone(),
                    r.label_sequence.clone(),
                    r.insertion.clone(),
                    a.label_name.clone(),
                ))
                .or_default()
                .push(i);
        }
        for row in data
            .tables
            .iter()
            .flatten()
            .filter(|r| r.contains_key("_struct_conn.conn_type_id"))
        {
            let kind = value(row, "_struct_conn.conn_type_id");
            if !["covale", "disulf", "modres", "metalc"]
                .iter()
                .any(|prefix| kind.starts_with(prefix))
            {
                continue;
            }
            for n in [1, 2] {
                let symmetry = value(row, &format!("_struct_conn.ptnr{n}_symmetry"));
                if !symmetry.is_empty() && symmetry != "1_555" {
                    return Err(invalid(
                        "mmCIF symmetry links require an explicit crystal image",
                    ));
                }
            }
            let find = |n: usize| -> Vec<usize> {
                let f = |s: &str| value(row, &format!("_struct_conn.ptnr{n}_{s}")).to_string();
                let symmetry = f("symmetry");
                if !symmetry.is_empty() && symmetry != "1_555" {
                    return vec![];
                }
                let insertion =
                    value(row, &format!("_struct_conn.pdbx_ptnr{n}_pdb_ins_code")).to_string();
                let alt = value(row, &format!("_struct_conn.pdbx_ptnr{n}_label_alt_id"));
                let author = authors.get(&(
                    f("auth_asym_id"),
                    f("auth_seq_id"),
                    insertion.clone(),
                    f("auth_atom_id"),
                ));
                let candidates = author.or_else(|| {
                    labels.get(&(
                        f("label_asym_id"),
                        f("label_seq_id"),
                        insertion,
                        f("label_atom_id"),
                    ))
                });
                candidates
                    .into_iter()
                    .flatten()
                    .copied()
                    .filter(|&i| alt.is_empty() || frame.topology.atoms[i].altloc == alt)
                    .collect()
            };
            for i in find(1) {
                for j in find(2) {
                    if i == j {
                        continue;
                    }
                    let ai = &frame.topology.atoms[i];
                    let aj = &frame.topology.atoms[j];
                    if !ai.altloc.is_empty() && !aj.altloc.is_empty() && ai.altloc != aj.altloc {
                        continue;
                    }
                    let mut b = Bond::new(i, j, 1.0, "file");
                    b.kind = if kind.starts_with("disulf") {
                        BondKind::Disulfide
                    } else if kind.starts_with("metalc") {
                        BondKind::Coordination
                    } else {
                        BondKind::Covalent
                    };
                    bonds.insert((b.i, b.j), b);
                }
            }
        }
        // Native bond tables retain chemical bond orders during a mmCIF round trip.
        for row in data
            .tables
            .iter()
            .flatten()
            .filter(|r| r.contains_key("_atomli_bond.i"))
        {
            let bond_model = value(row, "_atomli_bond.model");
            if !bond_model.is_empty() && bond_model != model {
                continue;
            }
            let index = |key: &str| -> Result<usize> {
                value(row, key)
                    .parse()
                    .map_err(|_| invalid("invalid mmCIF bond index"))
            };
            let mut b = Bond::new(
                index("_atomli_bond.i")?,
                index("_atomli_bond.j")?,
                number(row, "_atomli_bond.order", None)?,
                value(row, "_atomli_bond.source"),
            );
            b.aromatic = value(row, "_atomli_bond.aromatic") == "Y";
            b.stereo = (!value(row, "_atomli_bond.stereo").is_empty())
                .then(|| value(row, "_atomli_bond.stereo").into());
            b.kind = match value(row, "_atomli_bond.kind") {
                "disulfide" => BondKind::Disulfide,
                "coordination" => BondKind::Coordination,
                _ => BondKind::Covalent,
            };
            bonds.insert((b.i, b.j), b);
        }
        frame.topology.bonds = bonds.into_values().collect();
        if !secondary.is_empty() {
            frame.topology.metadata.insert(
                "mmcif_secondary_structure".into(),
                serde_json::to_string(&secondary)?,
            );
        }
        for row in data
            .tables
            .iter()
            .flatten()
            .filter(|r| r.contains_key("_atomli_metadata.key"))
        {
            if value(row, "_atomli_metadata.model") == model {
                frame.topology.metadata.insert(
                    value(row, "_atomli_metadata.key").into(),
                    row.get("_atomli_metadata.value")
                        .cloned()
                        .unwrap_or_default(),
                );
            }
        }
        for row in data
            .tables
            .iter()
            .flatten()
            .filter(|r| r.contains_key("_atomli_state.next_atom_id"))
        {
            if value(row, "_atomli_state.model") == model {
                frame.topology.next_atom_id = value(row, "_atomli_state.next_atom_id")
                    .parse()
                    .map_err(|_| invalid("invalid next atom identity"))?;
            }
        }
        frame.validate()?;
    }
    Ok(models.into_iter().map(|(_, f)| f).collect())
}

fn quote(s: &str) -> Result<String> {
    if s.is_empty() {
        return Ok(".".into());
    }
    if s.contains(['\n', '\r']) {
        return Err(invalid("CIF atom identifiers cannot contain newlines"));
    }
    if s.chars().any(char::is_whitespace)
        || s.starts_with(['#', '_', ';'])
        || s == "."
        || s == "?"
        || s.to_ascii_lowercase().starts_with("data_")
        || s.eq_ignore_ascii_case("loop_")
    {
        if !s.contains('\'') {
            Ok(format!("'{s}'"))
        } else if !s.contains('"') {
            Ok(format!("\"{s}\""))
        } else {
            Err(invalid("CIF identifier contains incompatible quotes"))
        }
    } else {
        Ok(s.to_string())
    }
}

pub fn write(frame: &MolecularFrame) -> Result<String> {
    write_frames(std::slice::from_ref(frame))
}

pub fn write_frames(frames: &[MolecularFrame]) -> Result<String> {
    let frame = frames
        .first()
        .ok_or_else(|| invalid("mmCIF requires at least one frame"))?;
    for f in frames {
        f.validate()?;
        if f.cell != frame.cell {
            return Err(invalid(
                "mmCIF models require one shared crystallographic cell",
            ));
        }
    }
    let mut out = "data_atomli\n#\n".to_string();
    if let Some(cell) = frame.cell {
        for (key, v) in [
            "length_a",
            "length_b",
            "length_c",
            "angle_alpha",
            "angle_beta",
            "angle_gamma",
        ]
        .iter()
        .zip(pdb::cell_parameters(cell))
        {
            out.push_str(&format!("_cell.{key} {v:.12}\n"));
        }
    }
    let mut secondary: Vec<BTreeMap<String, String>> = frame
        .topology
        .metadata
        .get("mmcif_secondary_structure")
        .map(|value| serde_json::from_str(value))
        .transpose()
        .map_err(|e| invalid(format!("invalid secondary structure metadata: {e}")))?
        .unwrap_or_default();
    for record in &frame.topology.records {
        let helix = record.starts_with("HELIX");
        if !helix && !record.starts_with("SHEET") {
            continue;
        }
        let field = |a: usize, b: usize| {
            record
                .get(a..b.min(record.len()))
                .unwrap_or("")
                .trim()
                .to_string()
        };
        let category = if helix {
            "_struct_conf"
        } else {
            "_struct_sheet_range"
        };
        let mut row = BTreeMap::new();
        row.insert(format!("{category}.id"), (secondary.len() + 1).to_string());
        row.insert(
            format!(
                "{category}.{}",
                if helix { "conf_type_id" } else { "sheet_id" }
            ),
            if helix {
                "HELX_P".into()
            } else {
                field(11, 14)
            },
        );
        for (key, value) in [
            (
                "beg_auth_asym_id",
                if helix { field(19, 20) } else { field(21, 22) },
            ),
            (
                "beg_auth_seq_id",
                if helix { field(21, 25) } else { field(22, 26) },
            ),
            (
                "pdbx_beg_pdb_ins_code",
                if helix { field(25, 26) } else { field(26, 27) },
            ),
            (
                "end_auth_asym_id",
                if helix { field(31, 32) } else { field(32, 33) },
            ),
            ("end_auth_seq_id", field(33, 37)),
            ("pdbx_end_pdb_ins_code", field(37, 38)),
        ] {
            row.insert(format!("{category}.{key}"), value);
        }
        secondary.push(row);
    }
    for category in ["_struct_conf", "_struct_sheet_range"] {
        let rows: Vec<_> = secondary
            .iter()
            .filter(|r| r.keys().any(|key| key.starts_with(&format!("{category}."))))
            .collect();
        if rows.is_empty() {
            continue;
        }
        let columns: BTreeSet<_> = rows.iter().flat_map(|r| r.keys()).collect();
        out.push_str("#\nloop_\n");
        for key in &columns {
            out.push_str(key);
            out.push('\n');
        }
        for row in rows {
            out.push_str(
                &columns
                    .iter()
                    .map(|key| quote(row.get(*key).map(String::as_str).unwrap_or("")))
                    .collect::<Result<Vec<_>>>()?
                    .join(" "),
            );
            out.push('\n');
        }
    }
    let columns = [
        "group_PDB",
        "id",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
        "B_iso_or_equiv",
        "pdbx_formal_charge",
        "auth_seq_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
        "pdbx_PDB_model_num",
        "atomli_segment",
        "atomli_variant",
        "atomli_id",
        "atomli_aromatic",
        "atomli_stereo",
    ];
    out.push_str("loop_\n");
    for key in columns {
        out.push_str(&format!("_atom_site.{key}\n"));
    }
    let fallback = Residue {
        name: "MOL".into(),
        sequence: "1".into(),
        ..Default::default()
    };
    for (model, frame) in frames.iter().enumerate() {
        for (i, ((s, p), a)) in frame
            .symbols
            .iter()
            .zip(&frame.positions)
            .zip(&frame.topology.atoms)
            .enumerate()
        {
            let r = a
                .residue
                .map(|r| &frame.topology.residues[r])
                .unwrap_or(&fallback);
            let name = if a.name.is_empty() {
                format!("{s}{}", i + 1)
            } else {
                a.name.clone()
            };
            let values = vec![
                if a.hetero {
                    "HETATM".into()
                } else {
                    "ATOM".into()
                },
                (i + 1).to_string(),
                s.clone(),
                if a.label_name.is_empty() {
                    name.clone()
                } else {
                    a.label_name.clone()
                },
                a.altloc.clone(),
                r.name.clone(),
                if r.label_chain.is_empty() {
                    r.chain.clone()
                } else {
                    r.label_chain.clone()
                },
                r.label_sequence.clone(),
                r.insertion.clone(),
                format!("{:.12}", p[0]),
                format!("{:.12}", p[1]),
                format!("{:.12}", p[2]),
                a.occupancy.to_string(),
                a.b_factor.to_string(),
                a.formal_charge.map(|q| q.to_string()).unwrap_or_default(),
                r.sequence.clone(),
                r.name.clone(),
                r.chain.clone(),
                name,
                (model + 1).to_string(),
                r.segment.to_string(),
                r.variant.clone().unwrap_or_default(),
                a.id.to_string(),
                if a.aromatic { "Y".into() } else { "N".into() },
                a.stereo.clone().unwrap_or_default(),
            ];
            out.push_str(
                &values
                    .iter()
                    .map(|s| quote(s))
                    .collect::<Result<Vec<_>>>()?
                    .join(" "),
            );
            out.push('\n');
        }
    }
    if frames.iter().any(|f| !f.topology.bonds.is_empty()) {
        out.push_str("#\nloop_\n_atomli_bond.i\n_atomli_bond.j\n_atomli_bond.order\n_atomli_bond.aromatic\n_atomli_bond.kind\n_atomli_bond.source\n_atomli_bond.model\n_atomli_bond.stereo\n");
        for (model, frame) in frames.iter().enumerate() {
            for b in &frame.topology.bonds {
                out.push_str(&format!(
                    "{} {} {} {} {} {} {} {}\n",
                    b.i,
                    b.j,
                    b.order,
                    if b.aromatic { "Y" } else { "N" },
                    match b.kind {
                        BondKind::Covalent => "covalent",
                        BondKind::Disulfide => "disulfide",
                        BondKind::Coordination => "coordination",
                    },
                    quote(&b.source)?,
                    model + 1,
                    quote(b.stereo.as_deref().unwrap_or(""))?
                ));
            }
        }
    }
    if frames.iter().any(|f| !f.topology.metadata.is_empty()) {
        out.push_str(
            "#\nloop_\n_atomli_metadata.key\n_atomli_metadata.value\n_atomli_metadata.model\n",
        );
        for (model, frame) in frames.iter().enumerate() {
            for (key, value) in frame
                .topology
                .metadata
                .iter()
                .filter(|(key, _)| key.as_str() != "mmcif_secondary_structure")
            {
                out.push_str(&format!(
                    "{} {} {}\n",
                    quote(key)?,
                    quote(value)?,
                    model + 1
                ));
            }
        }
    }
    out.push_str("#\nloop_\n_atomli_state.next_atom_id\n_atomli_state.model\n");
    for (model, frame) in frames.iter().enumerate() {
        out.push_str(&format!("{} {}\n", frame.topology.next_atom_id, model + 1));
    }
    Ok(out)
}
