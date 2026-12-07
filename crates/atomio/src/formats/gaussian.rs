//! Gaussian input (`.gjf`/`.com`), output (`.log`/`.out`), and Z-matrix geometry.
//!
//! Coordinates are Angstrom and angles are degrees, as Gaussian prints them.
use super::MolecularFrame;
use crate::topology::{Bond, Topology};
use crate::{invalid, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub(super) const ELEMENTS: [&str; 119] = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];
const ANGSTROM_PER_BOHR: f64 = 0.529_177_210_92;

/// Gaussian-specific content of an input file that a [`MolecularFrame`] does not carry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GaussianInputMeta {
    /// Link 0 commands, verbatim including the leading `%`.
    pub link0: Vec<String>,
    /// Route section joined onto one line.
    pub route: String,
    /// Title section; multi-line titles are joined with `\n`.
    pub title: String,
    /// Charge of the real system (the first charge/multiplicity pair).
    pub charge: i32,
    /// Spin multiplicity of the real system.
    pub multiplicity: u32,
    /// Every charge/multiplicity pair on the line (ONIOM lists one per level and model).
    pub charge_multiplicity: Vec<(i32, u32)>,
    /// Raw atom label per atom (`C`, `C1`, `C-CA-0.1`, `C(Fragment=1)`, `6`).
    pub atom_labels: Vec<String>,
    /// Gaussian freeze code `-1` per atom.
    pub frozen: Vec<bool>,
    /// ONIOM layer assignment per atom, when the molecule specification has one.
    pub oniom: Vec<Option<OniomAtom>>,
    /// Number of translation vectors. A partial cell has extra inactive axes.
    #[serde(default)]
    pub periodic_dimensions: usize,
    /// Sections after the geometry, its variables, and its connectivity.
    pub trailing: String,
}

/// ONIOM layer of one atom, as read from and written to the layer column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OniomAtom {
    /// `H`, `M`, or `L`.
    pub layer: String,
    #[serde(default)]
    pub link: Option<OniomLink>,
}

/// Link atom that caps this atom in the model system (`H-H_ 3 0.72`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OniomLink {
    /// Link-atom label, optionally with type and charge (`H`, `H-H_`, `H-HC-0.1`).
    pub symbol: String,
    /// Index of the higher-layer atom. Gaussian can infer an omitted index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bonded_to: Option<usize>,
    /// Optional scale factors that follow the bonded atom.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scale: Vec<f64>,
}

/// Settings for [`write_input`]. There is deliberately no default route.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianInputOptions {
    pub link0: Vec<String>,
    pub route: String,
    pub title: String,
    pub charge: i32,
    pub multiplicity: u32,
    /// Explicit charge/multiplicity pairs. Gaussian supplies missing ONIOM pairs.
    pub charge_multiplicity: Vec<(i32, u32)>,
    /// Raw labels for atom types, partial charges, and atom parameters.
    pub atom_labels: Vec<String>,
    /// Per-atom ONIOM layers. An omitted layer defaults to High.
    pub oniom: Vec<Option<OniomAtom>>,
    /// Write the topology bonds as a `geom=connectivity` block.
    pub connectivity: bool,
    /// Extra input sections after geometry and connectivity.
    pub trailing: String,
}

fn parse_oniom(tail: &[String], index: usize, line: &str) -> Result<Option<OniomAtom>> {
    let Some(layer) = tail.first() else {
        return Ok(None);
    };
    let link = match &tail[1..] {
        [] => None,
        [symbol, fields @ ..] => {
            label_element(symbol)?
                .ok_or_else(|| invalid(format!("ONIOM link atom cannot be a dummy: {line:?}")))?;
            let bonded_to = fields
                .first()
                .map(|bonded| {
                    bonded
                        .parse::<usize>()
                        .ok()
                        .and_then(|n| n.checked_sub(1))
                        .ok_or_else(|| {
                            invalid(format!("invalid ONIOM link bonded atom in {line:?}"))
                        })
                })
                .transpose()?;
            if bonded_to == Some(index) {
                return Err(invalid(format!(
                    "ONIOM link atom bonds to itself: {line:?}"
                )));
            }
            Some(OniomLink {
                symbol: symbol.clone(),
                bonded_to,
                scale: fields
                    .get(1..)
                    .unwrap_or_default()
                    .iter()
                    .map(|v| parse_f64(v, "ONIOM link scale factor"))
                    .collect::<Result<_>>()?,
            })
        }
    };
    Ok(Some(OniomAtom {
        layer: oniom_layer(layer)
            .ok_or_else(|| invalid(format!("invalid ONIOM layer {layer:?}")))?
            .into(),
        link,
    }))
}

/// Validate and format the ONIOM columns.
fn oniom_columns(
    options: &GaussianInputOptions,
    natoms: usize,
    layers: usize,
) -> Result<Vec<String>> {
    if !options.oniom.is_empty() && options.oniom.len() != natoms {
        return Err(invalid("ONIOM layers must cover every atom"));
    }
    let mut columns = vec![String::new(); natoms];
    for (i, atom) in options.oniom.iter().enumerate() {
        let Some(atom) = atom else { continue };
        if layers == 0 {
            return Err(invalid("ONIOM layer columns require an ONIOM route"));
        }
        let layer = oniom_layer(&atom.layer)
            .ok_or_else(|| invalid(format!("invalid ONIOM layer {:?}", atom.layer)))?;
        let mut column = format!(" {layer}");
        if let Some(link) = &atom.link {
            label_element(&link.symbol)?
                .ok_or_else(|| invalid("ONIOM link atom cannot be a dummy"))?;
            column.push_str(&format!(" {}", link.symbol));
            if let Some(target) = link.bonded_to {
                if target >= natoms || target == i {
                    return Err(invalid(format!(
                        "atom {i} has an ONIOM link to invalid atom {target}"
                    )));
                }
                column.push_str(&format!(" {}", target + 1));
            } else if !link.scale.is_empty() {
                return Err(invalid("ONIOM link scale factors require a bonded atom"));
            }
            if link.scale.len() > layers || link.scale.iter().any(|s| !s.is_finite() || *s < 0.0) {
                return Err(invalid("invalid ONIOM link scale factors"));
            }
            for s in &link.scale {
                column.push_str(&format!(" {s:?}"));
            }
        }
        columns[i] = column;
    }
    Ok(columns)
}

/// Geometry frames and SCF energies from a Gaussian log.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianOutput {
    pub frames: Vec<MolecularFrame>,
    pub frame_states: Vec<GaussianFrameState>,
    /// Last `SCF Done` energy (Hartree) printed after each frame's geometry.
    pub energies_hartree: Vec<Option<f64>>,
    pub meta: GaussianOutputMeta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GaussianFrameState {
    pub charge: i32,
    pub multiplicity: u32,
    pub periodic_dimensions: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaussianOutputMeta {
    /// Charge and multiplicity of the last job step with geometry.
    pub charge: i32,
    pub multiplicity: u32,
    /// The last job step ended with `Normal termination of Gaussian`.
    pub normal_termination: bool,
}

/// One Z-matrix row. References are 0-based atom indices into the row list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZMatrixRow {
    pub index: usize,
    /// Element symbol; `X` is a dummy atom.
    pub symbol: String,
    pub bond_to: Option<usize>,
    pub distance_angstrom: Option<f64>,
    pub angle_to: Option<usize>,
    pub angle_deg: Option<f64>,
    pub dihedral_to: Option<usize>,
    pub dihedral_deg: Option<f64>,
}

pub fn symbol_for_number(z: usize) -> Result<&'static str> {
    match ELEMENTS.get(z) {
        Some(s) if z > 0 => Ok(s),
        _ => Err(invalid(format!("invalid atomic number {z}"))),
    }
}

/// Element of a Gaussian atom label; `None` for a dummy atom `X`.
fn label_element(label: &str) -> Result<Option<String>> {
    if label.contains(['!', '\r', '\n']) || tokens(label) != [label] {
        return Err(invalid(format!("invalid Gaussian atom label {label:?}")));
    }
    let base = label.split(['(', '-']).next().unwrap_or_default();
    if !base.is_empty() && base.bytes().all(|b| b.is_ascii_digit()) {
        let z: usize = base
            .parse()
            .map_err(|_| invalid(format!("invalid atomic number in {label:?}")))?;
        return symbol_for_number(z).map(|s| Some(s.to_string()));
    }
    if base.bytes().all(|b| b.is_ascii_alphanumeric()) {
        for width in [2, 1] {
            if let Some(prefix) = base.get(..width) {
                if let Some(symbol) = ELEMENTS[1..]
                    .iter()
                    .find(|s| s.eq_ignore_ascii_case(prefix))
                {
                    return Ok(Some((*symbol).into()));
                }
            }
        }
        if base.starts_with(['x', 'X']) {
            return Ok(None);
        }
    }
    Err(invalid(format!(
        "Gaussian atom label {label:?} names no element"
    )))
}

/// Label without its parenthesized parameters, as Z-matrix references use it.
fn reference_label(label: &str) -> String {
    label
        .split('(')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn strip_comment(line: &str) -> &str {
    line.split('!').next().unwrap_or_default()
}

/// Split on whitespace and commas outside parentheses.
fn tokens(line: &str) -> Vec<String> {
    let mut out = vec![];
    let mut current = String::new();
    let mut depth = 0i32;
    for ch in line.chars() {
        match ch {
            '(' => {
                depth += 1;
                current.push(ch);
            }
            ')' => {
                depth -= 1;
                current.push(ch);
            }
            c if depth == 0 && (c == ',' || c.is_whitespace()) => {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Blank-line separated sections, trailing `\r` removed.
fn sections(text: &str) -> VecDeque<Vec<&str>> {
    let mut out = VecDeque::new();
    let mut current = vec![];
    for line in text.lines().map(|l| l.trim_end_matches('\r')) {
        if line.trim().is_empty() {
            if !current.is_empty() {
                out.push_back(std::mem::take(&mut current));
            }
        } else {
            current.push(line);
        }
    }
    if !current.is_empty() {
        out.push_back(current);
    }
    out
}

fn gaussian_float(token: &str) -> std::result::Result<f64, std::num::ParseFloatError> {
    if token.contains(['d', 'D']) {
        token.replace(['d', 'D'], "E").parse()
    } else {
        token.parse()
    }
}

fn parse_f64(token: &str, what: &str) -> Result<f64> {
    gaussian_float(token)
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("invalid {what} {token:?}")))
}

fn oniom_layer(token: &str) -> Option<&'static str> {
    match token.to_ascii_lowercase().as_str() {
        "h" | "high" => Some("H"),
        "m" | "medium" => Some("M"),
        "l" | "low" => Some("L"),
        _ => None,
    }
}

fn freeze_flag(code: &str) -> Result<bool> {
    match code.parse::<i32>() {
        Ok(0) => Ok(false),
        Ok(-1) => Ok(true),
        _ => Err(invalid(format!(
            "unsupported Gaussian freeze code {code:?}; use 0 or -1"
        ))),
    }
}

fn cartesian_offset(fields: &[String]) -> Option<usize> {
    (0..=1).find(|&start| {
        let flag = fields
            .first()
            .is_some_and(|field| field.parse::<i32>().is_ok_and(|code| code <= 0));
        (start == 0 || flag)
            && fields.get(start..start + 3).is_some_and(|coords| {
                coords.iter().all(|v| gaussian_float(v).is_ok())
                    || (start == 1
                        && fields[0] == "0"
                        && coords.iter().all(|v| parse_term(v).is_ok()))
            })
            && (fields.len() == start + 3
                || fields
                    .get(start + 3)
                    .and_then(|layer| oniom_layer(layer))
                    .is_some())
    })
}

fn route_reads_checkpoint(route: &str) -> bool {
    route_has_option(
        route,
        "geom",
        &["check", "checkpoint", "allcheck", "modify", "ngeom", "step"],
    )
}

fn is_variable_header(line: &str) -> bool {
    let lower = strip_comment(line).trim().to_ascii_lowercase();
    lower.starts_with("variables:") || lower.starts_with("constants:")
}

fn route_requests_connectivity(route: &str) -> bool {
    route_has_option(
        route,
        "geom",
        &["connect", "connectivity", "zmconnectivity"],
    )
}

fn route_has_option(route: &str, keyword: &str, options: &[&str]) -> bool {
    let lower = route.to_ascii_lowercase();
    let words = tokens(lower.trim_start_matches('#'));
    route_value(&words, keyword).is_some_and(|value| {
        value.trim_matches(['(', ')']).split(',').any(|option| {
            let name = option.split('=').next().unwrap_or_default().trim();
            options.contains(&name)
        })
    })
}

fn route_value<'a>(words: &'a [String], keyword: &str) -> Option<&'a str> {
    let word = |i| words.get(i).map_or("", String::as_str);
    words.iter().enumerate().find_map(|(i, token)| {
        let rest = token.strip_prefix(keyword)?;
        match rest {
            "" => match word(i + 1) {
                "=" => Some(word(i + 2)),
                next if next.starts_with('=') => Some(&next[1..]),
                next if next.starts_with('(') => Some(next),
                _ => Some(""),
            },
            "=" => Some(word(i + 1)),
            rest if rest.starts_with('=') => Some(&rest[1..]),
            rest if rest.starts_with('(') => Some(rest),
            _ => None,
        }
    })
}

fn oniom_layer_count(value: &str) -> Result<usize> {
    let body = value
        .strip_prefix('(')
        .ok_or_else(|| invalid("ONIOM route needs model methods"))?;
    let mut depth = 0;
    let mut layers = 1;
    for ch in body.chars() {
        match ch {
            '(' => depth += 1,
            ')' if depth == 0 && (2..=3).contains(&layers) => return Ok(layers),
            ')' if depth == 0 => break,
            ')' => depth -= 1,
            ':' if depth == 0 => layers += 1,
            _ => {}
        }
    }
    Err(invalid("ONIOM route needs two or three model methods"))
}

fn input_length_unit(route: &str) -> f64 {
    if route_has_option(route, "units", &["bohr", "au"]) {
        ANGSTROM_PER_BOHR
    } else {
        1.0
    }
}

fn parse_charge_multiplicity(line: &str) -> Result<Vec<(i32, u32)>> {
    let values = tokens(strip_comment(line))
        .iter()
        .map(|t| t.parse::<i32>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| {
            invalid(format!(
                "invalid Gaussian charge/multiplicity line {line:?}"
            ))
        })?;
    if values.is_empty() || values.len() % 2 != 0 {
        return Err(invalid(format!(
            "Gaussian charge/multiplicity line needs charge-multiplicity pairs: {line:?}"
        )));
    }
    values
        .chunks_exact(2)
        .map(|pair| {
            u32::try_from(pair[1])
                .ok()
                .filter(|m| *m >= 1)
                .map(|m| (pair[0], m))
                .ok_or_else(|| invalid(format!("invalid Gaussian multiplicity {}", pair[1])))
        })
        .collect()
}

#[derive(Debug, Clone)]
enum Term {
    Value(f64),
    Variable { name: String, negate: bool },
}

fn parse_term(token: &str) -> Result<Term> {
    if let Ok(value) = gaussian_float(token) {
        return Ok(Term::Value(value));
    }
    let (negate, name) = match token.strip_prefix('-') {
        Some(name) => (true, name),
        None => (false, token.strip_prefix('+').unwrap_or(token)),
    };
    if !name.starts_with(|c: char| c.is_ascii_alphabetic()) {
        return Err(invalid(format!("invalid Z-matrix value {token:?}")));
    }
    Ok(Term::Variable {
        name: name.to_ascii_lowercase(),
        negate,
    })
}

fn parse_variables(lines: &[&str]) -> Result<BTreeMap<String, f64>> {
    let mut out = BTreeMap::new();
    for line in lines {
        if is_variable_header(line) {
            continue;
        }
        let t = tokens(&strip_comment(line).replace('=', " "));
        if t.is_empty() {
            continue;
        }
        let frozen_marker = t.len() == 3 && t[2].eq_ignore_ascii_case("f");
        if !(t.len() == 2 || frozen_marker) || !t[0].starts_with(|c: char| c.is_ascii_alphabetic())
        {
            return Err(invalid(format!("invalid Z-matrix variable line {line:?}")));
        }
        let name = t[0].to_ascii_lowercase();
        if out
            .insert(name.clone(), parse_f64(&t[1], "Z-matrix variable value")?)
            .is_some()
        {
            return Err(invalid(format!("duplicate Z-matrix variable {name:?}")));
        }
    }
    Ok(out)
}

struct RawRow {
    label: String,
    symbol: String,
    coordinates: RawCoordinates,
    frozen: bool,
    oniom: Option<OniomAtom>,
}

enum RawCoordinates {
    Cartesian([Term; 3]),
    Internal(Vec<(usize, Term)>),
}

impl RawCoordinates {
    fn terms(&self) -> impl Iterator<Item = &Term> {
        let (xyz, refs): (&[Term], &[(usize, Term)]) = match self {
            Self::Cartesian(xyz) => (xyz, &[]),
            Self::Internal(refs) => (&[], refs),
        };
        xyz.iter().chain(refs.iter().map(|(_, term)| term))
    }
}

struct ParsedZMatrix {
    symbols: Vec<String>,
    positions: Vec<[f64; 3]>,
    labels: Vec<String>,
    frozen: Vec<bool>,
    oniom: Vec<Option<OniomAtom>>,
    atom_indices: Vec<Option<usize>>,
}

/// Read Cartesian and internal coordinates in the same molecule specification.
fn parse_zmatrix(
    rows: &[&str],
    inline_variables: &[&str],
    rest: &mut VecDeque<Vec<&str>>,
) -> Result<ParsedZMatrix> {
    let mut labels: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut raw = vec![];
    for line in rows {
        let content = strip_comment(line).trim();
        if content.is_empty() {
            continue;
        }
        let t = tokens(content);
        let [label, fields @ ..] = t.as_slice() else {
            return Err(invalid(format!("invalid Gaussian atom line {line:?}")));
        };
        let i = raw.len();
        let symbol = label_element(label)?.unwrap_or_else(|| "X".into());
        let (coordinates, start, tail) = if let Some(start) = cartesian_offset(fields) {
            let [x, y, z] = [start, start + 1, start + 2];
            (
                RawCoordinates::Cartesian([
                    parse_term(&fields[x])?,
                    parse_term(&fields[y])?,
                    parse_term(&fields[z])?,
                ]),
                start,
                &fields[start + 3..],
            )
        } else {
            parse_internal_row(fields, &labels, i, line)?
        };
        let frozen = start == 1 && freeze_flag(&fields[0])?;
        let oniom = parse_oniom(tail, i, line)?;
        labels
            .entry(reference_label(label))
            .and_modify(|index| *index = None)
            .or_insert(Some(i));
        raw.push(RawRow {
            label: label.clone(),
            symbol,
            coordinates,
            frozen,
            oniom,
        });
    }
    let mut variables = parse_variables(inline_variables)?;
    let mut missing: BTreeSet<_> = raw
        .iter()
        .flat_map(|r| r.coordinates.terms())
        .filter_map(|term| match term {
            Term::Variable { name, .. } if !variables.contains_key(name) => Some(name.as_str()),
            _ => None,
        })
        .collect();
    while let Some(section) = rest.front() {
        if missing.is_empty() && !section.first().is_some_and(|line| is_variable_header(line)) {
            break;
        }
        for (name, value) in parse_variables(section)? {
            missing.remove(name.as_str());
            if variables.insert(name.clone(), value).is_some() {
                return Err(invalid(format!("duplicate Z-matrix variable {name:?}")));
            }
        }
        rest.pop_front();
    }
    let value = |term: &Term| -> Result<f64> {
        match term {
            Term::Value(v) => Ok(*v),
            Term::Variable { name, negate } => variables
                .get(name)
                .map(|v| if *negate { -v } else { *v })
                .ok_or_else(|| invalid(format!("Z-matrix variable {name:?} is not defined"))),
        }
    };
    let mut all = Vec::with_capacity(raw.len());
    for row in &raw {
        let point = match &row.coordinates {
            RawCoordinates::Cartesian([x, y, z]) => [value(x)?, value(y)?, value(z)?],
            RawCoordinates::Internal(refs) => {
                let refs = refs
                    .iter()
                    .map(|(index, term)| Ok((*index, value(term)?)))
                    .collect::<Result<Vec<_>>>()?;
                place_internal_position(&all, &refs)?
            }
        };
        if point.iter().any(|v| !v.is_finite()) {
            return Err(invalid(format!(
                "Gaussian atom {} has a non-finite position",
                all.len() + 1
            )));
        }
        all.push(point);
    }
    let mut out = ParsedZMatrix {
        symbols: vec![],
        positions: vec![],
        labels: vec![],
        frozen: vec![],
        oniom: vec![],
        atom_indices: Vec::with_capacity(raw.len()),
    };
    for (row, p) in raw.into_iter().zip(all) {
        if row.symbol == "X" {
            out.atom_indices.push(None);
        } else {
            out.atom_indices.push(Some(out.symbols.len()));
            out.symbols.push(row.symbol);
            out.positions.push(p);
            out.labels.push(row.label);
            out.frozen.push(row.frozen);
            out.oniom.push(row.oniom);
        }
    }
    if out.symbols.is_empty() {
        return Err(invalid("Gaussian molecule specification has no real atoms"));
    }
    Ok(out)
}

fn parse_internal_row<'a>(
    fields: &'a [String],
    labels: &BTreeMap<String, Option<usize>>,
    i: usize,
    line: &str,
) -> Result<(RawCoordinates, usize, &'a [String])> {
    let start = usize::from(
        fields
            .first()
            .is_some_and(|field| field.parse::<i32>().is_ok_and(|code| code <= 0)),
    );
    let expected = 2 * i.min(3);
    if fields.len() < start + expected {
        return Err(invalid(format!(
            "Z-matrix row {} needs {expected} reference fields: {line:?}",
            i + 1
        )));
    }
    let (coordinates, mut tail) = fields[start..].split_at(expected);
    if let Some(code) = tail.first().filter(|v| v.parse::<i32>().is_ok()) {
        if code != "0" {
            return Err(invalid(format!(
                "unsupported Gaussian Z-matrix format code {code:?}"
            )));
        }
        tail = &tail[1..];
    }
    let mut refs = Vec::with_capacity(expected / 2);
    for pair in coordinates.chunks_exact(2) {
        let token = &pair[0];
        let target = match token.parse::<usize>() {
            Ok(n) if (1..=i).contains(&n) => n - 1,
            Ok(_) => {
                return Err(invalid(format!(
                    "Z-matrix row {} references atom {token} that is not defined before it",
                    i + 1
                )));
            }
            Err(_) => match labels.get(&reference_label(token)) {
                Some(Some(index)) => *index,
                Some(None) => {
                    return Err(invalid(format!(
                        "Z-matrix row {} references ambiguous label {token:?}",
                        i + 1
                    )));
                }
                None => {
                    return Err(invalid(format!(
                        "Z-matrix row {} references unknown label {token:?}",
                        i + 1
                    )));
                }
            },
        };
        refs.push((target, parse_term(&pair[1])?));
    }
    Ok((RawCoordinates::Internal(refs), start, tail))
}

/// Read the first job. Preserve later `--Link1--` jobs in `meta.trailing`.
pub fn read_input(text: &str) -> Result<(MolecularFrame, GaussianInputMeta)> {
    let end = text
        .split_inclusive('\n')
        .take_while(|line| !line.trim().eq_ignore_ascii_case("--Link1--"))
        .map(str::len)
        .sum();
    let (job, later_jobs) = text.split_at(end);
    let (frame, mut meta) = read_input_job(job)?
        .ok_or_else(|| invalid("the first Gaussian job reads its geometry from a checkpoint"))?;
    if !later_jobs.is_empty() {
        if !meta.trailing.is_empty() {
            meta.trailing.push_str("\n\n");
        }
        meta.trailing.push_str(later_jobs.trim_end());
    }
    Ok((frame, meta))
}

/// Read each job with explicit coordinates. Checkpoint jobs have no input frame.
pub fn read_inputs(text: &str) -> Result<Vec<(MolecularFrame, GaussianInputMeta)>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        if line.trim().eq_ignore_ascii_case("--Link1--") {
            out.extend(read_input_job(&text[start..offset])?);
            start = offset + line.len();
        }
        offset += line.len();
    }
    out.extend(read_input_job(&text[start..])?);
    if out.is_empty() {
        return Err(invalid(
            "Gaussian input has no job with explicit coordinates",
        ));
    }
    Ok(out)
}

fn read_input_job(job: &str) -> Result<Option<(MolecularFrame, GaussianInputMeta)>> {
    let mut rest = sections(job);
    let header = rest
        .pop_front()
        .ok_or_else(|| invalid("Gaussian input is empty"))?;
    let mut link0 = vec![];
    let mut route_lines = vec![];
    for line in header {
        let line = line.trim();
        if route_lines.is_empty() && line.starts_with('%') {
            link0.push(line.to_string());
        } else {
            let route_line = strip_comment(line).trim();
            if !route_line.is_empty() {
                route_lines.push(route_line);
            }
        }
    }
    if !route_lines.first().is_some_and(|l| l.starts_with('#')) {
        return Err(invalid("Gaussian route section must start with '#'"));
    }
    let route = route_lines.join(" ").trim().to_string();
    if route_reads_checkpoint(&route) {
        return Ok(None);
    }
    let title = rest
        .pop_front()
        .ok_or_else(|| invalid("Gaussian input is missing its title section"))?
        .iter()
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join("\n");
    let molecule = rest
        .pop_front()
        .ok_or_else(|| invalid("Gaussian input is missing its molecule specification"))?;
    let charge_multiplicity = parse_charge_multiplicity(molecule[0])?;
    let body = &molecule[1..];
    let body: Vec<_> = body
        .iter()
        .copied()
        .filter(|line| !strip_comment(line).trim().is_empty())
        .collect();
    let (atom_lines, inline_variables) = match body.iter().position(|l| is_variable_header(l)) {
        Some(k) => (&body[..k], &body[k..]),
        None => (&body[..], &[][..]),
    };
    let first_tv = atom_lines
        .iter()
        .position(|line| {
            line.trim_start()
                .split(|c: char| c == ',' || c.is_whitespace())
                .next()
                .is_some_and(|label| label.eq_ignore_ascii_case("tv"))
        })
        .unwrap_or(atom_lines.len());
    let (atom_lines, tv_lines) = atom_lines.split_at(first_tv);
    let mut translations: Vec<[f64; 3]> = tv_lines
        .iter()
        .map(|line| {
            let t = tokens(strip_comment(line));
            let [label, x, y, z] = t.as_slice() else {
                return Err(invalid(format!("invalid Gaussian Tv line {line:?}")));
            };
            if !label.eq_ignore_ascii_case("tv") {
                return Err(invalid("Gaussian Tv lines must follow every atom"));
            }
            Ok([
                parse_f64(x, "Tv component")?,
                parse_f64(y, "Tv component")?,
                parse_f64(z, "Tv component")?,
            ])
        })
        .collect::<Result<_>>()?;
    let ParsedZMatrix {
        symbols,
        mut positions,
        labels,
        frozen,
        oniom,
        atom_indices,
    } = parse_zmatrix(atom_lines, inline_variables, &mut rest)?;
    let unit = input_length_unit(&route);
    for v in positions.iter_mut().chain(&mut translations) {
        *v = scale(*v, unit);
    }
    let cell = gaussian_cell(&translations)?;
    if let Some(i) = oniom.iter().position(|a| {
        a.as_ref().and_then(|a| a.link.as_ref()).is_some_and(|l| {
            l.bonded_to.is_some_and(|i| i >= symbols.len())
                || l.scale.len() > 3
                || l.scale.iter().any(|s| *s < 0.0)
        })
    }) {
        return Err(invalid(format!(
            "invalid ONIOM link target or scale factors on atom {}",
            i + 1
        )));
    }
    let mut topology = Topology::empty_atoms(symbols.len());
    if route_requests_connectivity(&route) {
        let zm = route_has_option(&route, "geom", &["zmconnectivity"]);
        let atom_rows = if zm {
            atom_indices.len()
        } else {
            symbols.len()
        };
        let block = rest
            .pop_front()
            .ok_or_else(|| invalid("route requests geom=connectivity but the block is missing"))?;
        let centers = atom_rows + translations.len();
        let mut rows = 0;
        for line in block {
            let t = tokens(strip_comment(line));
            if t.is_empty() {
                continue;
            }
            if t.len() % 2 != 1 {
                return Err(invalid(format!(
                    "invalid Gaussian connectivity line {line:?}"
                )));
            }
            let index = |token: &str| -> Result<usize> {
                token
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n >= 1)
                    .map(|n| n - 1)
                    .ok_or_else(|| invalid(format!("invalid connectivity atom {token:?}")))
            };
            let i = index(&t[0])?;
            if i != rows || i >= centers {
                return Err(invalid(format!(
                    "expected Gaussian connectivity row {}, found {}",
                    rows + 1,
                    i + 1
                )));
            }
            rows += 1;
            for pair in t[1..].chunks_exact(2) {
                let j = index(&pair[0])?;
                let order = parse_f64(&pair[1], "connectivity bond order")?;
                if i >= atom_rows || j >= atom_rows {
                    return Err(invalid(format!(
                        "connectivity bond {}-{} references a non-atom center",
                        i + 1,
                        j + 1
                    )));
                }
                let (i, j) = if zm {
                    let (Some(i), Some(j)) = (atom_indices[i], atom_indices[j]) else {
                        continue;
                    };
                    (i, j)
                } else {
                    (i, j)
                };
                let mut bond = Bond::new(i, j, order, "file");
                bond.aromatic = order == 1.5;
                topology.bonds.push(bond);
            }
        }
        if rows < atom_rows {
            return Err(invalid("Gaussian connectivity needs a row for each center"));
        }
    }
    let trailing = rest
        .iter()
        .map(|s| s.join("\n"))
        .collect::<Vec<_>>()
        .join("\n\n");
    let frame = MolecularFrame {
        symbols,
        positions,
        cell,
        topology,
    };
    frame.validate()?;
    let (charge, multiplicity) = charge_multiplicity[0];
    Ok(Some((
        frame,
        GaussianInputMeta {
            link0,
            route,
            title,
            charge,
            multiplicity,
            charge_multiplicity,
            atom_labels: labels,
            frozen,
            oniom,
            periodic_dimensions: translations.len(),
            trailing,
        },
    )))
}

/// Write a Cartesian Gaussian input. `frozen` holds one freeze flag per atom.
pub fn write_input(
    frame: &MolecularFrame,
    options: &GaussianInputOptions,
    frozen: &[bool],
) -> Result<String> {
    write_input_with_axes(frame, options, frozen, [frame.cell.is_some(); 3])
}

/// Write a Cartesian Gaussian input with one `Tv` line per active cell axis.
pub fn write_input_with_axes(
    frame: &MolecularFrame,
    options: &GaussianInputOptions,
    frozen: &[bool],
    axes: [bool; 3],
) -> Result<String> {
    let translations = if axes.iter().any(|&active| active) {
        let cell = frame
            .cell
            .ok_or_else(|| invalid("Gaussian periodic input needs a cell"))?;
        cell.into_iter()
            .zip(axes)
            .filter_map(|(v, active)| active.then_some(v))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    gaussian_cell(&translations)?;
    if frame.symbols.len() != frame.positions.len()
        || frame.positions.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid("invalid Gaussian molecule geometry"));
    }
    frame.topology.validate(frame.symbols.len())?;
    if frame.symbols.is_empty() {
        return Err(invalid("Gaussian molecule specification has no atoms"));
    }
    if frozen.len() != frame.symbols.len() {
        return Err(invalid("Gaussian freeze flags must cover every atom"));
    }
    let route = options.route.trim();
    if !route.starts_with('#') || route.lines().any(|line| line.trim().is_empty()) {
        return Err(invalid(
            "Gaussian route must start with '#' and have no blank lines",
        ));
    }
    let route = route
        .lines()
        .map(|line| strip_comment(line).trim())
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if route_reads_checkpoint(&route) {
        return Err(invalid(
            "the Gaussian geometry writer requires a route that reads coordinates from input",
        ));
    }
    let title = options.title.trim();
    if title.is_empty() || title.lines().any(|l| l.trim().is_empty()) {
        return Err(invalid(
            "Gaussian title must be non-empty without blank lines",
        ));
    }
    if let Some(line) = options
        .link0
        .iter()
        .find(|l| !l.trim().starts_with('%') || l.contains(['\r', '\n']))
    {
        return Err(invalid(format!(
            "Link 0 command {line:?} must be one line starting with '%'"
        )));
    }
    if options.multiplicity < 1 {
        return Err(invalid("Gaussian multiplicity must be at least 1"));
    }
    let route_connectivity = route_requests_connectivity(&route);
    let lower_route = route.to_ascii_lowercase();
    let words = tokens(lower_route.trim_start_matches('#'));
    if options.connectivity && !route_connectivity && route_value(&words, "geom").is_some() {
        return Err(invalid("add Connectivity to the existing Geom options"));
    }
    let connectivity = options.connectivity || route_connectivity;
    if !options.atom_labels.is_empty() && options.atom_labels.len() != frame.symbols.len() {
        return Err(invalid("Gaussian labels must cover every atom"));
    }
    let layers = route_value(&words, "oniom")
        .map(oniom_layer_count)
        .transpose()?
        .unwrap_or(0);
    let layer_columns = oniom_columns(options, frame.symbols.len(), layers)?;
    let pair_count = match (layers, lower_route.contains("svalue")) {
        (2, false) => 3,
        (2, true) => 4,
        (3, false) => 6,
        (3, true) => 9,
        _ => route_value(&words, "counterpoise")
            .and_then(|value| value.parse::<usize>().ok())
            .and_then(|value| value.checked_add(1))
            .unwrap_or(1),
    };
    let pairs = if options.charge_multiplicity.is_empty() {
        vec![(options.charge, options.multiplicity)]
    } else {
        options.charge_multiplicity.clone()
    };
    if pairs.len() > pair_count {
        return Err(invalid(format!(
            "Gaussian input accepts up to {pair_count} charge/multiplicity pairs, got {}",
            pairs.len()
        )));
    }
    if pairs[0] != (options.charge, options.multiplicity) || pairs.iter().any(|(_, m)| *m < 1) {
        return Err(invalid(
            "the first charge/multiplicity pair must be the real-system charge and multiplicity",
        ));
    }
    let mut out = String::new();
    for line in &options.link0 {
        out.push_str(line.trim());
        out.push('\n');
    }
    out.push_str(&route);
    if options.connectivity && !route_connectivity {
        out.push_str(" geom=connectivity");
    }
    let pair_line: Vec<String> = pairs.iter().map(|(q, m)| format!("{q} {m}")).collect();
    out.push_str(&format!("\n\n{title}\n\n{}\n", pair_line.join(" ")));
    let unit = input_length_unit(&route);
    let freeze_column = layers != 0 || frozen.iter().any(|f| *f);
    for (i, (((symbol, p), f), layer)) in frame
        .symbols
        .iter()
        .zip(&frame.positions)
        .zip(frozen)
        .zip(&layer_columns)
        .enumerate()
    {
        let label = options.atom_labels.get(i).unwrap_or(symbol);
        if label_element(label)?.as_ref() != Some(symbol) {
            return Err(invalid(format!(
                "Gaussian label {label:?} does not identify atom {} ({symbol})",
                i + 1
            )));
        }
        let code = if *f { -1 } else { 0 };
        let freeze = if freeze_column {
            format!(" {code:>2}")
        } else {
            String::new()
        };
        out.push_str(&format!(
            "{label:<2}{freeze} {:16.10} {:16.10} {:16.10}{layer}\n",
            p[0] / unit,
            p[1] / unit,
            p[2] / unit
        ));
    }
    for v in translations {
        out.push_str(&format!(
            "Tv {:16.10} {:16.10} {:16.10}\n",
            v[0] / unit,
            v[1] / unit,
            v[2] / unit
        ));
    }
    out.push('\n');
    if connectivity {
        let mut rows = vec![Vec::new(); frame.symbols.len()];
        for bond in &frame.topology.bonds {
            rows[bond.i].push(bond);
        }
        for (i, bonds) in rows.into_iter().enumerate() {
            out.push_str(&(i + 1).to_string());
            for b in bonds {
                let order = if b.aromatic { 1.5 } else { b.order };
                out.push_str(&format!(" {} {order:?}", b.j + 1));
            }
            out.push('\n');
        }
        out.push('\n');
    }
    let trailing = options.trailing.trim_matches(['\r', '\n']);
    if !trailing.is_empty() {
        out.push_str(trailing);
        out.push_str("\n\n");
    }
    Ok(out)
}

const ORIENTATION_HEADERS: [&str; 3] = [
    "Input orientation:",
    "Z-Matrix orientation:",
    "Standard orientation:",
];

fn is_dash_line(line: &str) -> bool {
    let line = line.trim();
    line.len() > 3 && line.bytes().all(|b| b == b'-')
}

fn parse_orientation_table<'a>(
    lines: &mut impl Iterator<Item = (usize, &'a str)>,
    at: usize,
) -> Result<Option<(MolecularFrame, usize)>> {
    // header, dashes, two column-title lines, dashes, rows, dashes
    for i in 0..4 {
        let Some((_, line)) = lines.next() else {
            return Ok(None);
        };
        if (i == 0 || i == 3) && !is_dash_line(line) {
            return Err(invalid(format!(
                "malformed Gaussian orientation table at line {}",
                at + 1
            )));
        }
    }
    let mut symbols = vec![];
    let mut positions = vec![];
    let mut translations = vec![];
    let mut center = 0;
    loop {
        let Some((_, line)) = lines.next() else {
            return Ok(None);
        };
        if is_dash_line(line) {
            break;
        }
        let t: Vec<_> = line.split_whitespace().collect();
        center += 1;
        if !(t.len() == 5 || t.len() == 6) || t[0].parse::<usize>().ok() != Some(center) {
            return Err(invalid(format!(
                "invalid Gaussian orientation row {line:?}"
            )));
        }
        let z: i32 = t[1]
            .parse()
            .map_err(|_| invalid(format!("invalid atomic number in {line:?}")))?;
        let n = t.len();
        let p = [
            parse_f64(t[n - 3], "coordinate")?,
            parse_f64(t[n - 2], "coordinate")?,
            parse_f64(t[n - 1], "coordinate")?,
        ];
        match z {
            -2 => translations.push(p),
            -1 => {}
            z if z >= 1 => {
                symbols.push(symbol_for_number(z as usize)?.to_string());
                positions.push(p);
            }
            z => {
                return Err(invalid(format!(
                    "unsupported Gaussian center with atomic number {z}"
                )));
            }
        }
    }
    if symbols.is_empty() {
        return Err(invalid("Gaussian orientation table has no real atoms"));
    }
    let cell = gaussian_cell(&translations)?;
    let frame = MolecularFrame {
        topology: Topology::empty_atoms(symbols.len()),
        symbols,
        positions,
        cell,
    };
    frame.validate()?;
    Ok(Some((frame, translations.len())))
}

/// Read every geometry and SCF energy from a Gaussian output.
///
/// For each geometry, prefer Input, then Z-Matrix, then Standard orientation.
pub fn read_output(text: &str) -> Result<GaussianOutput> {
    let mut lines = text.lines().enumerate();
    let mut frames = vec![];
    let mut frame_states = vec![];
    let mut energies: Vec<Option<f64>> = vec![];
    let mut charge_multiplicity = None;
    let mut normal_termination = false;
    let mut job_start = 0;
    let mut orientations: u8 = 0;
    while let Some((line_number, line)) = lines.next() {
        let line = line.trim();
        let charge_line = line.starts_with("Charge =") && line.contains("Multiplicity =");
        if line.starts_with("Entering Gaussian System")
            || line.starts_with("Link1:  Proceeding to internal job step")
            || line.starts_with("Initial command:")
            || line.eq_ignore_ascii_case("--Link1--")
            || (normal_termination && charge_line)
        {
            charge_multiplicity = None;
            normal_termination = false;
            job_start = frames.len();
            orientations = 0;
        }
        if let Some(rank) = ORIENTATION_HEADERS.iter().position(|h| line == *h) {
            normal_termination = false;
            let Some((frame, periodic_dimensions)) =
                parse_orientation_table(&mut lines, line_number)?
            else {
                break;
            };
            let (charge, multiplicity) = charge_multiplicity.ok_or_else(|| {
                invalid("Gaussian orientation table has no job charge/multiplicity")
            })?;
            let state = GaussianFrameState {
                charge,
                multiplicity,
                periodic_dimensions,
            };
            let kind = 1 << rank;
            if orientations == 0
                || orientations & kind != 0
                || frames
                    .last()
                    .is_some_and(|last: &MolecularFrame| last.symbols != frame.symbols)
            {
                frames.push(frame);
                frame_states.push(state);
                energies.push(None);
                orientations = kind;
            } else {
                if rank < orientations.trailing_zeros() as usize {
                    *frames.last_mut().expect("orientation has a frame") = frame;
                    *frame_states.last_mut().expect("orientation has a state") = state;
                }
                orientations |= kind;
            }
        } else if let Some(rest) = line.strip_prefix("SCF Done:") {
            let value = rest
                .split('=')
                .nth(1)
                .and_then(|v| v.split_whitespace().next())
                .ok_or_else(|| invalid(format!("invalid SCF Done line {line:?}")))?;
            let energy = parse_f64(value, "SCF energy")?;
            if energies.len() > job_start {
                *energies.last_mut().expect("job has a frame") = Some(energy);
                orientations = 0;
            }
        } else if charge_multiplicity.is_none() && charge_line {
            let t: Vec<_> = line.split_whitespace().collect();
            let charge = t.get(2).and_then(|v| v.parse::<i32>().ok());
            let multiplicity = t
                .get(5)
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|m| *m > 0);
            charge_multiplicity = Some(
                charge
                    .zip(multiplicity)
                    .ok_or_else(|| invalid(format!("invalid Gaussian charge line {line:?}")))?,
            );
        } else if line.starts_with("Normal termination of Gaussian") {
            normal_termination = true;
            orientations = 0;
        } else if line.starts_with("Error termination") {
            normal_termination = false;
        }
    }
    let GaussianFrameState {
        charge,
        multiplicity,
        ..
    } = *frame_states
        .last()
        .ok_or_else(|| invalid("Gaussian output contains no complete orientation table"))?;
    Ok(GaussianOutput {
        frames,
        frame_states,
        energies_hartree: energies,
        meta: GaussianOutputMeta {
            charge,
            multiplicity,
            normal_termination,
        },
    })
}

/// Read a bare Z-matrix (rows, then optional variables) into Cartesian atoms.
/// Dummy atoms position their neighbors and are dropped.
pub fn read_zmatrix(text: &str) -> Result<MolecularFrame> {
    let mut rest = sections(text);
    let first = rest
        .pop_front()
        .ok_or_else(|| invalid("Z-matrix text is empty"))?;
    let (rows, inline) = match first.iter().position(|l| is_variable_header(l)) {
        Some(k) => (&first[..k], &first[k..]),
        None => (&first[..], &[][..]),
    };
    let z = parse_zmatrix(rows, inline, &mut rest)?;
    if !rest.is_empty() {
        return Err(invalid(
            "Z-matrix text has unrecognized sections after its variables",
        ));
    }
    let frame = MolecularFrame {
        topology: Topology::empty_atoms(z.symbols.len()),
        symbols: z.symbols,
        positions: z.positions,
        cell: None,
    };
    frame.validate()?;
    Ok(frame)
}

type V3 = [f64; 3];
const Z_LINEAR_EPS: f64 = 1e-8;

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// Complete a partial periodic basis with unit vectors along inactive axes.
fn gaussian_cell(translations: &[V3]) -> Result<Option<[V3; 3]>> {
    let unit = |v: V3| {
        let length = norm(v);
        if !length.is_finite() || length <= 0.0 {
            Err(invalid(
                "Gaussian translation vectors must be finite and linearly independent",
            ))
        } else {
            Ok(scale(v, 1.0 / length))
        }
    };
    let cell = match translations {
        [] => return Ok(None),
        &[a] => {
            let axis = (0..3)
                .min_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs()))
                .unwrap();
            let mut coordinate_axis = [0.0; 3];
            coordinate_axis[axis] = 1.0;
            let b = unit(cross(a, coordinate_axis))?;
            [a, b, unit(cross(a, b))?]
        }
        &[a, b] => [a, b, unit(cross(a, b))?],
        &[a, b, c] => {
            let determinant = dot(a, cross(b, c));
            if !determinant.is_finite() || determinant == 0.0 {
                return Err(invalid(
                    "Gaussian translation vectors must be finite and linearly independent",
                ));
            }
            [a, b, c]
        }
        _ => {
            return Err(invalid(
                "Gaussian accepts at most three translation vectors",
            ));
        }
    };
    Ok(Some(cell))
}

/// Angle a-b-c in degrees.
pub fn angle_deg(a: V3, b: V3, c: V3) -> f64 {
    let (u, v) = (sub(a, b), sub(c, b));
    if norm(u) == 0.0 || norm(v) == 0.0 {
        f64::NAN
    } else {
        norm(cross(u, v)).atan2(dot(u, v)).to_degrees()
    }
}

/// IUPAC dihedral a-b-c-d in degrees, in (-180, 180].
pub fn dihedral_deg(a: V3, b: V3, c: V3, d: V3) -> f64 {
    let (b1, b2, b3) = (sub(b, a), sub(c, b), sub(d, c));
    let (n1, n2) = (cross(b1, b2), cross(b2, b3));
    (norm(b2) * dot(b1, n2)).atan2(dot(n1, n2)).to_degrees()
}

/// Place Z-matrix rows in Cartesian space with Gaussian's frame: the first atom
/// at the origin, the second on +z, the third in the xz-plane.
pub fn zmatrix_to_cartesian(rows: &[ZMatrixRow]) -> Result<Vec<V3>> {
    let mut out: Vec<V3> = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let level = i.min(3);
        let pairs = [
            (row.bond_to, row.distance_angstrom),
            (row.angle_to, row.angle_deg),
            (row.dihedral_to, row.dihedral_deg),
        ];
        let shaped = pairs
            .iter()
            .enumerate()
            .all(|(k, (t, v))| t.is_some() == (k < level) && v.is_some() == (k < level));
        if row.index != i || !shaped {
            return Err(invalid(format!(
                "Z-matrix row {} must define exactly {level} references with values",
                i + 1
            )));
        }
        let refs: Vec<(usize, f64)> = pairs.iter().filter_map(|(t, v)| t.zip(*v)).collect();
        let p = place_internal_position(&out, &refs)?;
        if p.iter().any(|v| !v.is_finite()) {
            return Err(invalid(format!(
                "Z-matrix row {} produces a non-finite position",
                i + 1
            )));
        }
        out.push(p);
    }
    Ok(out)
}

fn place_internal_position(out: &[V3], refs: &[(usize, f64)]) -> Result<V3> {
    let row = out.len() + 1;
    if refs.iter().any(|(t, _)| *t >= out.len())
        || (1..refs.len()).any(|k| refs[..k].iter().any(|(t, _)| *t == refs[k].0))
    {
        return Err(invalid(format!(
            "Z-matrix row {row} must reference distinct earlier atoms"
        )));
    }
    if refs.iter().any(|(_, v)| !v.is_finite()) {
        return Err(invalid(format!(
            "Z-matrix row {row} has a non-finite value"
        )));
    }
    let Some(&(c, r)) = refs.first() else {
        return Ok([0.0; 3]);
    };
    if r <= 0.0 {
        return Err(invalid(format!(
            "Z-matrix row {row} has a non-positive distance"
        )));
    }
    let Some(&(b, theta)) = refs.get(1) else {
        return Ok(add(out[c], [0.0, 0.0, r]));
    };
    if !(0.0..=180.0).contains(&theta) {
        return Err(invalid(format!(
            "Z-matrix row {row} has a bond angle outside 0 to 180 degrees"
        )));
    }
    let bc = sub(out[c], out[b]);
    let length = norm(bc);
    if length == 0.0 || !length.is_finite() {
        return Err(invalid(format!(
            "Z-matrix row {row} has coincident or invalid bond and angle reference positions"
        )));
    }
    let bc = scale(bc, 1.0 / length);
    let (sine, cosine) = theta.to_radians().sin_cos();
    let base = add(out[c], scale(bc, -r * cosine));
    let Some(&(a, phi)) = refs.get(2) else {
        // Put the third atom in the xz-plane for a Z-matrix with no Cartesian rows.
        let mut direction = sub([1.0, 0.0, 0.0], scale(bc, bc[0]));
        if norm(direction) <= Z_LINEAR_EPS {
            direction = sub([0.0, 1.0, 0.0], scale(bc, bc[1]));
        }
        return Ok(add(base, scale(direction, r * sine / norm(direction))));
    };
    let ab = sub(out[b], out[a]);
    let normal = cross(ab, bc);
    let normal_length = norm(normal);
    if normal_length <= Z_LINEAR_EPS * norm(ab) {
        if sine.abs() > Z_LINEAR_EPS {
            return Err(invalid(format!(
                "Z-matrix row {row} has collinear dihedral reference atoms"
            )));
        }
        return Ok(base);
    }
    let normal = scale(normal, 1.0 / normal_length);
    let (phi_sin, phi_cos) = phi.to_radians().sin_cos();
    Ok(add(
        base,
        add(
            scale(cross(normal, bc), r * sine * phi_cos),
            scale(normal, r * sine * phi_sin),
        ),
    ))
}

/// Build a Z-matrix in atom order. Each atom references bonded earlier atoms
/// when `adjacency` has them and the nearest earlier atoms otherwise.
pub fn cartesian_to_zmatrix(
    symbols: &[String],
    positions: &[V3],
    adjacency: &[Vec<usize>],
) -> Result<Vec<ZMatrixRow>> {
    let n = symbols.len();
    if positions.len() != n || adjacency.len() != n {
        return Err(invalid("Z-matrix input arrays differ in length"));
    }
    if positions.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("Z-matrix conversion needs finite atom positions"));
    }
    let dist = |i: usize, j: usize| norm(sub(positions[i], positions[j]));
    let collinear = |a: usize, b: usize, c: usize| {
        let u = sub(positions[a], positions[b]);
        let v = sub(positions[c], positions[b]);
        norm(cross(u, v)) <= Z_LINEAR_EPS * norm(u) * norm(v)
    };
    // Earlier atoms ordered: bonded to `anchor` first, then by distance to it.
    let candidates = |i: usize, anchor: usize, exclude: &[usize]| -> Vec<usize> {
        let mut v: Vec<usize> = (0..i).filter(|j| !exclude.contains(j)).collect();
        v.sort_by(|&x, &y| {
            let bx = !adjacency[anchor].contains(&x);
            let by = !adjacency[anchor].contains(&y);
            bx.cmp(&by)
                .then(dist(x, anchor).total_cmp(&dist(y, anchor)))
        });
        v
    };
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        if let Some(j) = (0..i).find(|&j| dist(i, j) < 1e-8) {
            return Err(invalid(format!("atoms {} and {} overlap", i + 1, j + 1)));
        }
        let mut row = ZMatrixRow {
            index: i,
            symbol: symbols[i].clone(),
            bond_to: None,
            distance_angstrom: None,
            angle_to: None,
            angle_deg: None,
            dihedral_to: None,
            dihedral_deg: None,
        };
        if i >= 1 {
            let c = candidates(i, i, &[])[0];
            row.bond_to = Some(c);
            row.distance_angstrom = Some(dist(i, c));
            if i >= 2 {
                let b = candidates(i, c, &[c])[0];
                row.angle_to = Some(b);
                row.angle_deg = Some(angle_deg(positions[i], positions[c], positions[b]));
                if i >= 3 {
                    let mut options = candidates(i, b, &[c, b]);
                    // Neighbors of the angle atom first, then of the bond atom.
                    options
                        .sort_by_key(|&a| (!adjacency[b].contains(&a), !adjacency[c].contains(&a)));
                    let a = match options.iter().copied().find(|&a| !collinear(a, b, c)) {
                        Some(a) => a,
                        None if collinear(i, c, b) => options[0],
                        None => {
                            return Err(invalid(format!(
                                "atom {} needs a dummy atom: every earlier atom is collinear",
                                i + 1
                            )));
                        }
                    };
                    row.dihedral_to = Some(a);
                    row.dihedral_deg = Some(if collinear(a, b, c) {
                        0.0
                    } else {
                        dihedral_deg(positions[a], positions[b], positions[c], positions[i])
                    });
                }
            }
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Gaussian Z-matrix text with inline values and 1-based references.
pub fn zmatrix_text(rows: &[ZMatrixRow]) -> String {
    let mut out = String::new();
    for row in rows {
        out.push_str(&row.symbol);
        for (target, value) in [
            row.bond_to.zip(row.distance_angstrom),
            row.angle_to.zip(row.angle_deg),
            row.dihedral_to.zip(row.dihedral_deg),
        ]
        .into_iter()
        .flatten()
        {
            out.push_str(&format!(" {} {value:.8}", target + 1));
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    fn dihedral_close(a: f64, b: f64) -> bool {
        let d = (a - b).rem_euclid(360.0);
        d.min(360.0 - d) < 1e-6
    }

    const WATER: &str = "%chk=water.chk\n%mem=1GB\n# B3LYP/6-31G(d) Opt\n\nWater\nmolecule\n\n0 1\nO  0.000000  0.000000  0.117300\nH  0.000000  0.757200 -0.469200\nH  0.000000 -0.757200 -0.469200\n\n";

    /// Link 0/route/title/charge parsing, element tokens, CRLF and continued routes,
    /// --Link1-- decks, and checkpoint-geometry jobs.
    #[test]
    fn reads_cartesian_input_decks() -> Result<()> {
        // reads cartesian input
        {
            let (frame, meta) = read_input(WATER)?;
            assert_eq!(frame.symbols, ["O", "H", "H"]);
            assert_eq!(frame.positions[1], [0.0, 0.7572, -0.4692]);
            assert_eq!(meta.link0, ["%chk=water.chk", "%mem=1GB"]);
            assert_eq!(meta.route, "# B3LYP/6-31G(d) Opt");
            assert_eq!(meta.title, "Water\nmolecule");
            assert_eq!((meta.charge, meta.multiplicity), (0, 1));
            assert_eq!(meta.frozen, [false; 3]);
            assert!(meta.trailing.is_empty());
        }
        // reads atomic numbers types and fragments
        {
            let text = "#p HF/STO-3G\n\nt\n\n0 1\n8 0.0 0.0 0.0\nH-HO-0.4 0.0 0.0 0.96\nC(Fragment=2) 3.0 0.0 0.0\nCl1 4.7 0.0 0.0\n\n";
            let (frame, meta) = read_input(text)?;
            assert_eq!(frame.symbols, ["O", "H", "C", "Cl"]);
            assert_eq!(meta.atom_labels[2], "C(Fragment=2)");
        }
        // reads first link1 job with crlf and continued route
        {
            let text = "%mem=1GB\r\n#p HF/STO-3G\r\n units=bohr opt\r\n\r\nTitle\r\nsecond line\r\n\r\n0 1\r\ncl1 0 0 0\r\n! atom comment\r\nh2 2.4D0 0 0\r\n--Link1--\r\n%chk=first.chk\r\n# geom=allcheck freq\r\n\r\n";
            let (frame, meta) = read_input(text)?;
            assert_eq!(frame.symbols, ["Cl", "H"]);
            assert_eq!(frame.positions[1][0], 2.4 * ANGSTROM_PER_BOHR);
            assert_eq!(meta.route, "#p HF/STO-3G units=bohr opt");
            assert_eq!(meta.title, "Title\nsecond line");
            assert!(meta.trailing.starts_with("--Link1--"));
            assert!(meta.trailing.contains("geom=allcheck freq"));
            assert!(read_input(&text.replace("cl1", "qq1")).is_err());
            assert!(read_input(&text.replace("h2 2.4D0 0 0", ",")).is_err());
        }
        // input deck returns each explicit job
        {
            let deck = format!(
                "{WATER}--Link1--\n%chk=w.chk\n# HF/STO-3G geom=allcheck freq\n\n--Link1--\n# HF/STO-3G\n\nHydrogen\n\n0 2\nH 0 0 0\n"
            );
            let jobs = read_inputs(&deck)?;
            assert_eq!(jobs.len(), 2);
            assert_eq!(jobs[0].0.symbols, ["O", "H", "H"]);
            assert_eq!(jobs[1].0.symbols, ["H"]);
            assert_eq!(jobs[1].1.multiplicity, 2);
        }
        // checkpoint routes are skipped on read and rejected on write
        {
            let (frame, meta) = read_input(WATER)?;
            let options = GaussianInputOptions {
                link0: meta.link0,
                route: "# HF/STO-3G Geom=(Modify,Step=2)".into(),
                title: meta.title,
                charge: 0,
                multiplicity: 1,
                charge_multiplicity: vec![],
                atom_labels: vec![],
                oniom: vec![],
                connectivity: false,
                trailing: String::new(),
            };
            assert!(write_input(&frame, &options, &[false; 3]).is_err());
            let deck =
                format!("{WATER}--Link1--\n# HF/STO-3G Geom=Modify\n\nResume\n\n0 1\n\nR=1.10\n");
            assert_eq!(read_inputs(&deck)?.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn input_round_trips_freeze_flags_connectivity_and_cells() -> Result<()> {
        // round trips cartesian input with freeze flags
        {
            let (frame, _) = read_input(WATER)?;
            let options = GaussianInputOptions {
                link0: vec!["%nproc=4".into()],
                route: "#p PBE0/def2SVP opt".into(),
                title: "frozen water".into(),
                charge: -1,
                multiplicity: 2,
                charge_multiplicity: vec![],
                atom_labels: vec![],
                oniom: vec![],
                connectivity: false,
                trailing: String::new(),
            };
            let text = write_input(&frame, &options, &[true, false, false])?;
            assert!(text.ends_with("\n\n"));
            let (back, meta) = read_input(&text)?;
            assert_eq!(back.symbols, frame.symbols);
            for (a, b) in back
                .positions
                .iter()
                .flatten()
                .zip(frame.positions.iter().flatten())
            {
                assert!(close(*a, *b, 1e-9));
            }
            assert_eq!(meta.frozen, [true, false, false]);
            assert_eq!((meta.charge, meta.multiplicity), (-1, 2));
            assert_eq!(meta.link0, ["%nproc=4"]);
            assert_eq!(meta.title, "frozen water");
        }
        // writer requires route and title
        {
            let (frame, _) = read_input(WATER)?;
            let mut options = GaussianInputOptions {
                link0: vec![],
                route: String::new(),
                title: "t".into(),
                charge: 0,
                multiplicity: 1,
                charge_multiplicity: vec![],
                atom_labels: vec![],
                oniom: vec![],
                connectivity: false,
                trailing: String::new(),
            };
            assert!(write_input(&frame, &options, &[false; 3]).is_err());
            options.route = "# HF".into();
            options.title = String::new();
            assert!(write_input(&frame, &options, &[false; 3]).is_err());
        }
        // reads and writes connectivity
        {
            let text = "# HF/3-21G geom=connectivity\n\nethene\n\n0 1\nC 0.0 0.0 0.667\nC 0.0 0.0 -0.667\nH 0.0 0.923 1.238\nH 0.0 -0.923 1.238\nH 0.0 0.923 -1.238\nH 0.0 -0.923 -1.238\n\n1 2 2.0 3 1.0 4 1.0\n2 5 1.0 6 1.0\n3\n4\n5\n6\n\nC H 0\n6-31G(d)\n****\n\n";
            let (frame, meta) = read_input(text)?;
            let bonds: Vec<_> = frame
                .topology
                .bonds
                .iter()
                .map(|b| (b.i, b.j, b.order))
                .collect();
            assert_eq!(
                bonds,
                [
                    (0, 1, 2.0),
                    (0, 2, 1.0),
                    (0, 3, 1.0),
                    (1, 4, 1.0),
                    (1, 5, 1.0)
                ]
            );
            assert_eq!(meta.trailing, "C H 0\n6-31G(d)\n****");
            let options = GaussianInputOptions {
                link0: vec![],
                route: "# HF/3-21G".into(),
                title: "ethene".into(),
                charge: 0,
                multiplicity: 1,
                charge_multiplicity: vec![],
                atom_labels: vec![],
                oniom: vec![],
                connectivity: true,
                trailing: meta.trailing.clone(),
            };
            let written = write_input(&frame, &options, &[false; 6])?;
            let (back, meta) = read_input(&written)?;
            assert!(route_requests_connectivity(&meta.route));
            assert_eq!(back.topology.bonds, frame.topology.bonds);
            assert_eq!(meta.trailing, "C H 0\n6-31G(d)\n****");
        }
        // writes route requested connectivity without bonds
        {
            let (frame, meta) = read_input(WATER)?;
            let options = GaussianInputOptions {
                link0: meta.link0,
                route: "# HF/STO-3G\n geom = (connectivity) units=au ! comment".into(),
                title: meta.title,
                charge: meta.charge,
                multiplicity: meta.multiplicity,
                charge_multiplicity: vec![],
                atom_labels: vec![],
                oniom: vec![],
                connectivity: false,
                trailing: String::new(),
            };
            let written = write_input(&frame, &options, &[false; 3])?;
            assert!(written.contains("\n\n1\n2\n3\n\n"));
            let (back, _) = read_input(&written)?;
            assert!((back.positions[1][1] - frame.positions[1][1]).abs() < 1e-9);
            assert!(read_input(&written.replace("\n2\n", "\n4\n")).is_err());
            assert!(!route_requests_connectivity("# Geom=GenConnectivity"));
            assert!(!route_requests_connectivity(
                "# Geom=Check Opt=ModConnectivity"
            ));
        }
        // reads periodic translation vectors
        {
            let text = "# PBEPBE/6-31G\n\nLiH crystal\n\n0 1\nLi 0.0 0.0 0.0\nH 2.0 2.0 2.0\nTv 4.0 0.0 0.0\nTv 0.0 4.0 0.0\nTv 0.0 0.0 4.0\n\n";
            let (frame, _) = read_input(text)?;
            assert_eq!(frame.symbols.len(), 2);
            assert_eq!(
                frame.cell,
                Some([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
            );
            let options = GaussianInputOptions {
                link0: vec![],
                route: "# PBEPBE/6-31G".into(),
                title: "LiH".into(),
                charge: 0,
                multiplicity: 1,
                charge_multiplicity: vec![],
                atom_labels: vec![],
                oniom: vec![],
                connectivity: false,
                trailing: String::new(),
            };
            let (back, _) = read_input(&write_input(&frame, &options, &[false; 2])?)?;
            assert_eq!(back.cell, frame.cell);
            let partial =
                "# PBEPBE/6-31G\n\nchain\n\n0 1\nH 0.0 0.0 0.0\nH 0.7 0.0 0.0\nTv 2.0 0.0 0.0\n\n";
            let (back, meta) = read_input(partial)?;
            assert_eq!(meta.periodic_dimensions, 1);
            assert_eq!(back.cell.unwrap()[0], [2.0, 0.0, 0.0]);
            let slab = partial.replace("Tv 2.0 0.0 0.0", "Tv 2.0 0.0 0.0\nTv 1.0 3.0 0.0");
            let (back, meta) = read_input(&slab)?;
            assert_eq!(meta.periodic_dimensions, 2);
            let written = write_input_with_axes(&back, &options, &[false; 2], [true, true, false])?;
            assert_eq!(written.lines().filter(|l| l.starts_with("Tv ")).count(), 2);
            assert!(read_input(&slab.replace("1.0 3.0 0.0", "1.0 0.0 0.0")).is_err());
        }
        Ok(())
    }

    #[test]
    fn oniom_layers_links_and_charge_pairs_round_trip() -> Result<()> {
        // reads oniom layers freeze and charge pairs
        {
            let text = "# ONIOM(B3LYP/6-31G(d):UFF) opt\n\nONIOM test\n\n0 1 0 1 0 1\nC-C_3 -1  0.000  0.000  0.000 L\nC-C_3  0  1.540  0.000  0.000 H\nH-H_  0  2.000  1.000  0.000 H\nO-O_3 -1 -0.500  1.300  0.000 L H-H_ 2\n\n";
            let (frame, meta) = read_input(text)?;
            assert_eq!(frame.symbols, ["C", "C", "H", "O"]);
            assert_eq!(meta.charge_multiplicity, [(0, 1), (0, 1), (0, 1)]);
            assert_eq!(meta.frozen, [true, false, false, true]);
            let layers: Vec<_> = meta
                .oniom
                .iter()
                .map(|o| o.as_ref().unwrap().layer.as_str())
                .collect();
            assert_eq!(layers, ["L", "H", "H", "L"]);
            let link = meta.oniom[3].as_ref().unwrap().link.as_ref().unwrap();
            assert_eq!((link.symbol.as_str(), link.bonded_to), ("H-H_", Some(1)));
            assert!(link.scale.is_empty());
        }
        // oniom two and three layer inputs round trip
        {
            let two = "# ONIOM(B3LYP/6-31G(d):UFF)\n\ntwo layers\n\n0 1 0 1 0 1\nC-C_3 0 0.000 0.000 0.000 H\nO-O_3 0 1.430 0.000 0.000 H\nC-C_3 -1 -0.770 1.230 0.000 L H-H_ 1 0.723886\nH-H_ -1 -1.800 1.000 0.000 L\n\n";
            let meta = oniom_round_trip(two)?;
            let link = meta.oniom[2].as_ref().unwrap().link.as_ref().unwrap();
            assert_eq!(
                (link.bonded_to, link.scale.as_slice()),
                (Some(0), &[0.723886][..])
            );
            let three = "# ONIOM(B3LYP/6-31G(d):PM6:UFF)\n\nthree layers\n\n0 1 0 1 0 1 0 1 0 1 1 2\nC 0.0 0.0 0.0 H\nC 1.54 0.0 0.0 M H 1\nC 2.3 1.3 0.0 L H 2\nH 3.3 1.2 0.0 L\n\n";
            let meta = oniom_round_trip(three)?;
            assert_eq!(meta.charge_multiplicity.len(), 6);
            assert_eq!(meta.charge_multiplicity[5], (1, 2));
            // Gaussian supplies omitted pairs for the model systems.
            let (frame, meta) = read_input(three)?;
            let mut options = GaussianInputOptions {
                link0: vec![],
                route: meta.route.clone(),
                title: "t".into(),
                charge: 0,
                multiplicity: 1,
                charge_multiplicity: meta.charge_multiplicity[..3].to_vec(),
                atom_labels: meta.atom_labels.clone(),
                oniom: meta.oniom.clone(),
                connectivity: false,
                trailing: String::new(),
            };
            let (_, back) = read_input(&write_input(&frame, &options, &meta.frozen)?)?;
            assert_eq!(back.charge_multiplicity, options.charge_multiplicity);
            options.charge_multiplicity = vec![];
            options.oniom[0] = None;
            let (_, back) = read_input(&write_input(&frame, &options, &meta.frozen)?)?;
            assert_eq!(back.charge_multiplicity, [(0, 1)]);
            assert_eq!(back.oniom[0], None);
            options.charge_multiplicity = vec![(0, 1); 7];
            assert!(write_input(&frame, &options, &meta.frozen).is_err());
        }
        // oniom accepts full layer name and inferred link target
        {
            let text = "# ONIOM(HF/STO-3G:Amber)\n\nONIOM\n\n0 1\nC-CA--0.25 0 0 0 0\nc-CT 0 1.5 0 0 Low H-HC-0.1\n\n";
            let meta = oniom_round_trip(text)?;
            assert_eq!(meta.oniom[0], None);
            let atom = meta.oniom[1].as_ref().unwrap();
            assert_eq!(atom.layer, "L");
            assert_eq!(atom.link.as_ref().unwrap().bonded_to, None);
        }
        // reads oniom zmatrix flags labels and format zero
        {
            let text = "# ONIOM(HF/STO-3G:UFF)\n\nTitle\n\n0 1\nC1 -1\nC2 C1 R\nH3 C1 R2 C2 A\nH4 C2 R2 C1 A H3 180.0 0 L H 2\n\nVariables:\nR=1.50\n! variables\nR2=1.07\n\nConstants:\nA=110.0\n";
            let (frame, meta) = read_input(text)?;
            assert_eq!(meta.frozen, [true, false, false, false]);
            assert_eq!(
                meta.oniom[3]
                    .as_ref()
                    .unwrap()
                    .link
                    .as_ref()
                    .unwrap()
                    .bonded_to,
                Some(1)
            );
            assert!(close(
                norm(sub(frame.positions[0], frame.positions[1])),
                1.50,
                1e-8
            ));
            assert!(read_zmatrix("C\nC 1 1.4\nH C 1.0 2 110.0\n").is_err());
            assert!(read_zmatrix("C\nC 1 R\n\nR 1.4\nR 1.3\n").is_err());
            assert!(read_zmatrix("C\nC 1 1.4\nH 1 1.0 2 200.0\n").is_err());
            assert!(read_zmatrix("C\nC 1 1.4\nC 1 1.4 2 0\nH 2 1.0 3 110.0 1 45\n").is_err());
        }
        Ok(())
    }

    fn oniom_round_trip(text: &str) -> Result<GaussianInputMeta> {
        let (frame, meta) = read_input(text)?;
        let options = GaussianInputOptions {
            link0: meta.link0.clone(),
            route: meta.route.clone(),
            title: meta.title.clone(),
            charge: meta.charge,
            multiplicity: meta.multiplicity,
            charge_multiplicity: meta.charge_multiplicity.clone(),
            atom_labels: meta.atom_labels.clone(),
            oniom: meta.oniom.clone(),
            connectivity: false,
            trailing: meta.trailing.clone(),
        };
        let (back, again) = read_input(&write_input(&frame, &options, &meta.frozen)?)?;
        assert_eq!(again.oniom, meta.oniom);
        assert_eq!(again.charge_multiplicity, meta.charge_multiplicity);
        assert_eq!(again.frozen, meta.frozen);
        assert_eq!(again.atom_labels, meta.atom_labels);
        for (a, b) in back
            .positions
            .iter()
            .flatten()
            .zip(frame.positions.iter().flatten())
        {
            assert!(close(*a, *b, 1e-9));
        }
        Ok(meta)
    }

    #[test]
    fn zmatrix_inputs_build_cartesian_geometry() -> Result<()> {
        // reads zmatrix with variables labels and signs
        {
            let text = "# HF/STO-3G\n\nhydrogen peroxide\n\n0 1\nO1\nO2 O1 roo\nH3 O1 roh O2 aooh\nH4 2 roh 1 aooh 3 -dih\n\nroo 1.40\nroh=0.97\naooh 100.0\ndih 120.0\n\n";
            let (frame, meta) = read_input(text)?;
            assert_eq!(frame.symbols, ["O", "O", "H", "H"]);
            assert_eq!(meta.atom_labels, ["O1", "O2", "H3", "H4"]);
            let p = &frame.positions;
            assert!(close(norm(sub(p[1], p[0])), 1.40, 1e-9));
            assert!(close(norm(sub(p[3], p[1])), 0.97, 1e-9));
            assert!(close(angle_deg(p[2], p[0], p[1]), 100.0, 1e-9));
            assert!(dihedral_close(dihedral_deg(p[2], p[0], p[1], p[3]), -120.0));
            // Gaussian frame: second atom on +z, third in the xz-plane.
            assert!(close(p[1][0], 0.0, 1e-12) && close(p[1][1], 0.0, 1e-12) && p[1][2] > 0.0);
            assert!(close(p[2][1], 0.0, 1e-12));
        }
        // zmatrix inline variables constants and dummies
        {
            let text = "C\nX 1 1.0\nH 1 rch 2 90.0\nH 1 rch 2 90.0 3 180.0\nVariables:\nrch 1.06\n";
            let frame = read_zmatrix(text)?;
            assert_eq!(frame.symbols, ["C", "H", "H"]);
            let p = &frame.positions;
            assert!(close(angle_deg(p[1], p[0], p[2]), 180.0, 1e-9));
            let split = "O\nH 1 r\nH 1 r 2 a\n\nr 0.96\n\na 104.5\n";
            let frame = read_zmatrix(split)?;
            assert!(close(
                angle_deg(frame.positions[1], frame.positions[0], frame.positions[2]),
                104.5,
                1e-9
            ));
            assert!(read_zmatrix("O\nH 1 r\n").is_err());
        }
        // mixes symbolic cartesian and internal coordinates
        {
            let text = "C1 0 -x 0.0 0.0\nC2 0 x 0.0 0.0\nH3 C1 r C2 110.0\n\nx 0.75\nr 1.08\n";
            let (frame, _) = read_input(&format!("# HF\n\nMixed coordinates\n\n0 1\n{text}"))?;
            let p = &frame.positions;
            assert_eq!(p[..2], [[-0.75, 0.0, 0.0], [0.75, 0.0, 0.0]]);
            assert!(close(norm(sub(p[2], p[0])), 1.08, 1e-12));
            assert!(close(angle_deg(p[2], p[0], p[1]), 110.0, 1e-12));
            assert_eq!(read_zmatrix(text)?.positions, *p);
        }
        // zmconnectivity remaps real centers and drops dummy bonds
        {
            let text = "# HF Geom=ZMConnectivity\n\nWater\n\n0 1\nO\nX 1 1.0\nH 1 0.96 2 52.25\nH 1 0.96 2 52.25 3 180.0\n\n1 2 1.0 3 1.0 4 1.0\n2\n3\n4\n";
            let (frame, _) = read_input(text)?;
            assert_eq!(frame.symbols, ["O", "H", "H"]);
            assert_eq!(
                frame.topology.bonds,
                [Bond::new(0, 1, 1.0, "file"), Bond::new(0, 2, 1.0, "file")]
            );
        }
        Ok(())
    }

    /// Bonded chain, nearly collinear references, disconnected and linear molecules.
    #[test]
    fn cartesian_to_zmatrix_round_trip_preserves_distances() -> Result<()> {
        // zmatrix round trip reproduces internals
        {
            // Ethanol-like heavy-atom chain with hydrogens; bonds by index.
            let symbols: Vec<String> = ["C", "C", "O", "H", "H", "H", "H", "H", "H"]
                .map(String::from)
                .to_vec();
            let positions = vec![
                [0.0, 0.0, 0.0],
                [1.52, 0.0, 0.0],
                [2.03, 1.33, 0.0],
                [-0.37, 1.02, 0.1],
                [-0.36, -0.52, 0.89],
                [-0.38, -0.49, -0.9],
                [1.88, -0.53, 0.88],
                [1.9, -0.5, -0.9],
                [2.99, 1.30, 0.05],
            ];
            let bonds = [
                (0, 1),
                (1, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (1, 6),
                (1, 7),
                (2, 8),
            ];
            let mut adjacency = vec![vec![]; 9];
            for (i, j) in bonds {
                adjacency[i].push(j);
                adjacency[j].push(i);
            }
            let rows = cartesian_to_zmatrix(&symbols, &positions, &adjacency)?;
            for row in &rows[1..] {
                assert!(adjacency[row.index].contains(&row.bond_to.unwrap()));
            }
            let back = zmatrix_to_cartesian(&rows)?;
            for i in 0..9 {
                for j in 0..i {
                    assert!(close(
                        norm(sub(back[i], back[j])),
                        norm(sub(positions[i], positions[j])),
                        1e-6
                    ));
                }
            }
            let frame = read_zmatrix(&zmatrix_text(&rows))?;
            for row in &rows[3..] {
                let p = &frame.positions;
                let (a, b, c) = (
                    row.dihedral_to.unwrap(),
                    row.angle_to.unwrap(),
                    row.bond_to.unwrap(),
                );
                assert!(dihedral_close(
                    dihedral_deg(p[a], p[b], p[c], p[row.index]),
                    row.dihedral_deg.unwrap()
                ));
            }
        }
        // nearly collinear references preserve distances
        {
            let symbols = ["C", "C", "C", "H"].map(String::from);
            let positions = [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 1e-6, 0.0],
                [3.0, 1.0, 0.1],
            ];
            let adjacency = [vec![1], vec![0, 2], vec![1, 3], vec![2]];
            let rows = cartesian_to_zmatrix(&symbols, &positions, &adjacency)?;
            let back = zmatrix_to_cartesian(&rows)?;
            for i in 0..positions.len() {
                for j in 0..i {
                    assert!(close(
                        norm(sub(positions[i], positions[j])),
                        norm(sub(back[i], back[j])),
                        1e-6
                    ));
                }
            }
        }
        // zmatrix of disconnected and linear molecules
        {
            // Water dimer without bonds between molecules, then linear acetylene.
            let symbols: Vec<String> = ["O", "H", "H", "O", "H", "H"].map(String::from).to_vec();
            let positions = vec![
                [0.0, 0.0, 0.0],
                [0.96, 0.0, 0.0],
                [-0.24, 0.93, 0.0],
                [2.9, 0.1, 0.2],
                [3.3, 0.9, 0.5],
                [3.4, -0.6, 0.6],
            ];
            let adjacency = vec![vec![1, 2], vec![0], vec![0], vec![4, 5], vec![3], vec![3]];
            let rows = cartesian_to_zmatrix(&symbols, &positions, &adjacency)?;
            assert_eq!(rows[3].bond_to, Some(1));
            let back = zmatrix_to_cartesian(&rows)?;
            for i in 0..6 {
                for j in 0..i {
                    assert!(close(
                        norm(sub(back[i], back[j])),
                        norm(sub(positions[i], positions[j])),
                        1e-6
                    ));
                }
            }
            let symbols: Vec<String> = ["H", "C", "C", "H"].map(String::from).to_vec();
            let positions = vec![
                [0.0, 0.0, -1.66],
                [0.0, 0.0, -0.6],
                [0.0, 0.0, 0.6],
                [0.0, 0.0, 1.66],
            ];
            let adjacency = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
            let rows = cartesian_to_zmatrix(&symbols, &positions, &adjacency)?;
            let back = zmatrix_to_cartesian(&rows)?;
            assert!(close(norm(sub(back[3], back[0])), 3.32, 1e-6));
        }
        Ok(())
    }

    const OPT_LOG: &str = r#" Entering Gaussian System, Link 0=g16
 #p B3LYP/6-31G(d) opt
 Symbolic Z-matrix:
 Charge =  0 Multiplicity = 1
 O                     0.        0.        0.1173
                          Input orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.117300
      2          1           0        0.000000    0.757200   -0.469200
      3          1           0        0.000000   -0.757200   -0.469200
 ---------------------------------------------------------------------
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.117300
      2          1           0        0.000000    0.757200   -0.469200
      3          1           0        0.000000   -0.757200   -0.469200
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -76.4089533701     A.U. after   10 cycles
                          Input orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.119262
      2          1           0        0.000000    0.763239   -0.477047
      3          1           0        0.000000   -0.763239   -0.477047
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -76.4089700000     A.U. after    7 cycles
 Normal termination of Gaussian 16 at Mon Nov 30 12:00:00 2026.
"#;

    #[test]
    fn reads_output_log_frames_energies_and_states() -> Result<()> {
        // reads optimization log frames and energies
        {
            let out = read_output(OPT_LOG)?;
            assert_eq!(out.frames.len(), 2);
            assert_eq!(
                out.energies_hartree,
                [Some(-76.4089533701), Some(-76.40897)]
            );
            assert_eq!(out.frames[1].symbols, ["O", "H", "H"]);
            assert_eq!(out.frames[1].positions[1], [0.0, 0.763239, -0.477047]);
            assert_eq!((out.meta.charge, out.meta.multiplicity), (0, 1));
            assert!(out.meta.normal_termination);
        }
        // reads standard orientation only logs
        {
            let text = OPT_LOG
                .replace("Input orientation:", "Standard orientation:")
                .replace("Normal termination", "Error termination via Lnk1e");
            let out = read_output(&text)?;
            // Every table is now a standard orientation table.
            assert_eq!(out.frames.len(), 3);
            assert_eq!(
                out.energies_hartree,
                [None, Some(-76.4089533701), Some(-76.40897)]
            );
            assert!(!out.meta.normal_termination);
        }
        // log keeps geometry energy and state of each job
        {
            let start = OPT_LOG.find("Standard orientation:").unwrap();
            let end = OPT_LOG[start..].find("SCF Done:").unwrap() + start;
            let standard = OPT_LOG[start..end].trim_end();
            let text = format!(
                "{OPT_LOG}Link1:  Proceeding to internal job step number  2.\n  Charge = -1 Multiplicity = 2\n{standard}\nSCF Done: E(UHF) = -7.7D1 A.U.\nError termination via Lnk1e\n"
            );
            let out = read_output(&text)?;
            assert_eq!(out.frames.len(), 3);
            assert_eq!(out.energies_hartree[2], Some(-77.0));
            let states: Vec<_> = out
                .frame_states
                .iter()
                .map(|state| (state.charge, state.multiplicity))
                .collect();
            assert_eq!(states, [(0, 1), (0, 1), (-1, 2)]);
            assert_eq!((out.meta.charge, out.meta.multiplicity), (-1, 2));
            assert!(!out.meta.normal_termination);

            let truncated = format!(
                "{OPT_LOG}Initial command:\n Charge = 0 Multiplicity = 1\nStandard orientation:\n------\n"
            );
            let out = read_output(&truncated)?;
            assert_eq!(out.frames.len(), 2);
            assert!(!out.meta.normal_termination);
        }
        Ok(())
    }
}
