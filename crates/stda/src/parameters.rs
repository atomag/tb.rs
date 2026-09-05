use std::sync::OnceLock;

use mctc::env::Real;
use mctc::io::Structure;

use tb::error::{Error, Result};

const PARAM_STDA1: &str = include_str!("param_stda1.xtb");
const PARAM_STDA2: &str = include_str!("param_stda2.xtb");

pub(crate) const EV_PER_HARTREE: Real = 27.211_395_70;
pub(crate) const HARTREE_PER_EV: Real = 1.0 / EV_PER_HARTREE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParameterKind {
    Vtb,
    Xtb,
}

#[derive(Debug, Clone)]
pub(crate) struct StdaParams {
    pub(crate) global: GlobalParams,
    pub(crate) elements: Vec<Option<ElementParams>>,
}

/// Explicit sTDA-xTB VTB/XTB parameter pair.
#[derive(Debug, Clone)]
pub struct StdaParameterSet {
    pub(crate) vtb: StdaParams,
    pub(crate) xtb: StdaParams,
}

impl StdaParameterSet {
    /// Parse a complete VTB/XTB parameter pair from text.
    pub fn from_texts(vtb_text: &str, xtb_text: &str) -> Result<Self> {
        Ok(Self {
            vtb: parse(vtb_text)?,
            xtb: parse(xtb_text)?,
        })
    }

    /// Load and parse a complete VTB/XTB parameter pair from files.
    pub fn from_files(
        vtb_path: impl AsRef<std::path::Path>,
        xtb_path: impl AsRef<std::path::Path>,
    ) -> Result<Self> {
        let vtb_text = std::fs::read_to_string(vtb_path)?;
        let xtb_text = std::fs::read_to_string(xtb_path)?;
        Self::from_texts(&vtb_text, &xtb_text)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GlobalParams {
    pub(crate) ks: Real,
    pub(crate) kp: Real,
    pub(crate) kd: Real,
    pub(crate) kf: Real,
    pub(crate) kdiffa: Real,
    pub(crate) kdiffb: Real,
    pub(crate) wllscal: Real,
    pub(crate) gscal: Real,
    pub(crate) zcnf: Real,
    pub(crate) tscal: Real,
    pub(crate) kcn: Real,
    pub(crate) fpol: Real,
    pub(crate) ken: Real,
    pub(crate) lshift: Real,
    pub(crate) lshifta: Real,
    pub(crate) split: Real,
    pub(crate) zqf: Real,
}

impl Default for GlobalParams {
    fn default() -> Self {
        Self {
            ks: 0.0,
            kp: 0.0,
            kd: 0.0,
            kf: 0.0,
            kdiffa: 0.0,
            kdiffb: 0.0,
            wllscal: 0.0,
            gscal: 0.0,
            zcnf: 0.0,
            tscal: 0.0,
            kcn: 0.0,
            fpol: 1.0,
            ken: 0.0,
            lshift: 0.0,
            lshifta: 0.0,
            split: 0.0,
            zqf: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ElementParams {
    pub(crate) z: usize,
    pub(crate) shells: Vec<ShellParam>,
    pub(crate) en: Option<Real>,
    pub(crate) gamma: Option<Real>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ShellParam {
    pub(crate) n: usize,
    pub(crate) kind: ShellKind,
    pub(crate) level_ev: Real,
    pub(crate) exponent: Real,
    pub(crate) shell_type: ShellType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShellKind {
    S,
    P,
    D,
    F,
    DiffuseSp,
    DiffuseSpd,
    DiffuseS,
}

impl ShellKind {
    pub(crate) fn angular(self) -> usize {
        match self {
            ShellKind::S | ShellKind::DiffuseS => 0,
            ShellKind::P => 1,
            ShellKind::D => 2,
            ShellKind::F => 3,
            ShellKind::DiffuseSp | ShellKind::DiffuseSpd => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShellType {
    Valence,
    Diffuse,
    Polarization,
}

pub(crate) fn load(kind: ParameterKind) -> Result<&'static StdaParams> {
    static VTB: OnceLock<Result<StdaParams>> = OnceLock::new();
    static XTB: OnceLock<Result<StdaParams>> = OnceLock::new();

    let parsed = match kind {
        ParameterKind::Vtb => VTB.get_or_init(|| parse(PARAM_STDA1)),
        ParameterKind::Xtb => XTB.get_or_init(|| parse(PARAM_STDA2)),
    };
    parsed.as_ref().map_err(clone_error)
}

pub(crate) fn element(params: &StdaParams, z: usize) -> Result<&ElementParams> {
    params
        .elements
        .get(z)
        .and_then(|value| value.as_ref())
        .ok_or_else(|| Error::Parameter(format!("sTDA-xTB has no parameters for Z={z}")))
}

pub(crate) fn validate_complete_parameter_coverage(structure: &Structure) -> Result<()> {
    let vtb = load(ParameterKind::Vtb)?;
    let xtb = load(ParameterKind::Xtb)?;

    validate_complete_parameter_coverage_for_pair(structure, vtb, xtb)
}

pub(crate) fn validate_complete_parameter_coverage_with_params(
    structure: &Structure,
    params: &StdaParameterSet,
) -> Result<()> {
    validate_complete_parameter_coverage_for_pair(structure, &params.vtb, &params.xtb)
}

fn validate_complete_parameter_coverage_for_pair(
    structure: &Structure,
    vtb: &StdaParams,
    xtb: &StdaParams,
) -> Result<()> {
    for element in &structure.elements {
        let z = element.atomic_number() as usize;
        let has_vtb = vtb
            .elements
            .get(z)
            .and_then(|value| value.as_ref())
            .is_some();
        let has_xtb = xtb
            .elements
            .get(z)
            .and_then(|value| value.as_ref())
            .is_some();
        if !has_vtb || !has_xtb {
            let missing = match (has_vtb, has_xtb) {
                (false, false) => "VTB and XTB",
                (false, true) => "VTB",
                (true, false) => "XTB",
                (true, true) => unreachable!(),
            };
            return Err(Error::Parameter(format!(
                "sTDA-xTB has no complete upstream VTB/XTB parameter pair for Z={z} (missing {missing})"
            )));
        }
    }

    Ok(())
}

pub(crate) fn valence_electrons(z: usize) -> Result<usize> {
    VALENCE_ELECTRONS
        .get(z)
        .copied()
        .filter(|&value| value > 0)
        .ok_or_else(|| {
            Error::Parameter(format!("sTDA-xTB has no valence electron count for Z={z}"))
        })
}

pub(crate) fn total_valence_electrons(structure: &Structure) -> Result<usize> {
    let neutral = structure
        .elements
        .iter()
        .map(|element| valence_electrons(element.atomic_number() as usize))
        .try_fold(0usize, |sum, value| value.map(|value| sum + value))?;
    let charge = structure.total_charge.round();
    if (charge - structure.total_charge).abs() > 1.0e-8 {
        return Err(Error::InvalidInput(
            "sTDA-xTB requires an integral total charge".to_string(),
        ));
    }
    let electrons = neutral as isize - charge as isize;
    if electrons <= 0 {
        return Err(Error::InvalidInput(format!(
            "sTDA-xTB got non-positive valence electron count ({electrons})"
        )));
    }
    Ok(electrons as usize)
}

pub(crate) fn hardness(z: usize) -> Result<Real> {
    HARDNESS
        .get(z - 1)
        .copied()
        .ok_or_else(|| Error::Parameter(format!("sTDA hardness table has no value for Z={z}")))
}

fn parse(text: &str) -> Result<StdaParams> {
    let mut global = GlobalParams::default();
    let mut elements = vec![None; 119];
    let mut lines = text.lines().peekable();

    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed == "$globpar" {
            parse_global(&mut lines, &mut global)?;
        } else if trimmed.starts_with("$Z=") {
            let element = parse_element(trimmed, &mut lines, global.fpol)?;
            let z = element.z;
            if z >= elements.len() {
                return Err(Error::Parameter(format!(
                    "sTDA parameter file contains unsupported Z={z}"
                )));
            }
            elements[z] = Some(element);
        }
    }

    Ok(StdaParams { global, elements })
}

fn parse_global<'a, I>(lines: &mut std::iter::Peekable<I>, global: &mut GlobalParams) -> Result<()>
where
    I: Iterator<Item = &'a str>,
{
    for line in lines.by_ref() {
        let trimmed = line.trim();
        if trimmed == "$end" {
            return Ok(());
        }
        let mut fields = trimmed.split_whitespace();
        let Some(key) = fields.next() else {
            continue;
        };
        let Some(value) = fields.next() else {
            return Err(Error::Parameter(format!(
                "sTDA global parameter {key} has no value"
            )));
        };
        let value = value.parse::<Real>().map_err(|err| {
            Error::Parameter(format!(
                "could not parse sTDA global parameter {key}: {err}"
            ))
        })?;
        match key {
            "ks" => global.ks = value,
            "kp" => global.kp = value,
            "kd" => global.kd = value,
            "kf" => global.kf = value,
            "kdiffa" => global.kdiffa = value,
            "kdiffb" => global.kdiffb = value,
            "wllscal" => global.wllscal = value,
            "gscal" => global.gscal = value,
            "zcnf" => global.zcnf = value,
            "tscal" => global.tscal = value,
            "kcn" => global.kcn = value,
            "fpol" => global.fpol = value,
            "ken" => global.ken = value,
            "lshift" => global.lshift = value,
            "lshifta" => global.lshifta = value,
            "split" => global.split = value,
            "zqf" => global.zqf = value,
            _ => {}
        }
    }
    Err(Error::Parameter(
        "unterminated $globpar block in sTDA parameter file".to_string(),
    ))
}

fn parse_element<'a, I>(
    header: &str,
    lines: &mut std::iter::Peekable<I>,
    fpol: Real,
) -> Result<ElementParams>
where
    I: Iterator<Item = &'a str>,
{
    let z =
        parse_numbers(header).first().copied().ok_or_else(|| {
            Error::Parameter(format!("could not parse sTDA element header {header}"))
        })? as usize;
    let mut kinds: Option<Vec<(usize, ShellKind)>> = None;
    let mut levels: Option<Vec<Real>> = None;
    let mut exponents: Option<Vec<Real>> = None;
    let mut en = None;
    let mut gamma = None;

    for line in lines.by_ref() {
        let trimmed = line.trim();
        if trimmed == "$end" {
            let kinds = kinds.ok_or_else(|| {
                Error::Parameter(format!("sTDA element Z={z} has no ao= definition"))
            })?;
            let levels = levels.ok_or_else(|| {
                Error::Parameter(format!("sTDA element Z={z} has no lev= definition"))
            })?;
            let exponents = exponents.ok_or_else(|| {
                Error::Parameter(format!("sTDA element Z={z} has no exp= definition"))
            })?;
            if kinds.len() != levels.len() || levels.len() != exponents.len() {
                return Err(Error::Parameter(format!(
                    "sTDA element Z={z} has inconsistent ao/lev/exp lengths"
                )));
            }
            let mut shells = Vec::with_capacity(kinds.len());
            for idx in 0..kinds.len() {
                shells.push(ShellParam {
                    n: kinds[idx].0,
                    kind: kinds[idx].1,
                    level_ev: levels[idx],
                    exponent: exponents[idx],
                    shell_type: ShellType::Valence,
                });
            }
            mark_polarization_shells(&mut shells, fpol)?;
            return Ok(ElementParams {
                z,
                shells,
                en,
                gamma,
            });
        }
        if let Some(value) = trimmed.strip_prefix("ao=") {
            kinds = Some(parse_shells(value.trim())?);
        } else if trimmed.starts_with("lev=") {
            levels = Some(parse_numbers(trimmed));
        } else if trimmed.starts_with("exp=") {
            exponents = Some(parse_numbers(trimmed));
        } else if trimmed.starts_with("EN=") {
            en = parse_numbers(trimmed).first().copied();
        } else if trimmed.starts_with("GAM=") {
            gamma = parse_numbers(trimmed).first().copied();
        }
    }

    Err(Error::Parameter(format!(
        "unterminated sTDA element block for Z={z}"
    )))
}

fn parse_shells(value: &str) -> Result<Vec<(usize, ShellKind)>> {
    let chars = value.chars().collect::<Vec<_>>();
    let mut shells = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        if !chars[i].is_ascii_digit() {
            return Err(Error::Parameter(format!(
                "expected principal quantum number in sTDA ao= string {value}"
            )));
        }
        let mut n = 0usize;
        while i < chars.len() && chars[i].is_ascii_digit() {
            n = n * 10 + (chars[i] as u8 - b'0') as usize;
            i += 1;
        }
        if value[i..].starts_with("spd") {
            shells.push((n, ShellKind::DiffuseSpd));
            i += 3;
        } else if value[i..].starts_with("sp") {
            shells.push((n, ShellKind::DiffuseSp));
            i += 2;
        } else {
            let kind = match chars.get(i).copied() {
                Some('s') => ShellKind::S,
                Some('S') => ShellKind::DiffuseS,
                Some('p') => ShellKind::P,
                Some('d') => ShellKind::D,
                Some('f') => ShellKind::F,
                other => {
                    return Err(Error::Parameter(format!(
                        "unsupported sTDA shell marker {other:?} in ao= string {value}"
                    )));
                }
            };
            shells.push((n, kind));
            i += 1;
        }
    }
    Ok(shells)
}

fn parse_numbers(line: &str) -> Vec<Real> {
    line.split(|ch: char| {
        !(ch.is_ascii_digit() || ch == '-' || ch == '+' || ch == '.' || ch == 'e' || ch == 'E')
    })
    .filter_map(|part| {
        if part.is_empty() || part == "-" || part == "+" {
            None
        } else {
            part.parse::<Real>().ok()
        }
    })
    .collect()
}

fn mark_polarization_shells(shells: &mut [ShellParam], fpol: Real) -> Result<()> {
    for idx in 0..shells.len() {
        if shells[idx].exponent > 0.0 {
            if matches!(
                shells[idx].kind,
                ShellKind::DiffuseS | ShellKind::DiffuseSp | ShellKind::DiffuseSpd
            ) {
                shells[idx].shell_type = ShellType::Diffuse;
            }
            continue;
        }
        let mut chosen = None;
        let mut chosen_l = 0usize;
        for shell in shells.iter() {
            if shell.exponent > 0.0 && shell.exponent < 4.0 {
                let l = shell.kind.angular();
                if chosen.is_none() || l > chosen_l {
                    chosen = Some(shell.exponent);
                    chosen_l = l;
                }
            }
        }
        let Some(exponent) = chosen else {
            return Err(Error::Parameter(
                "sTDA polarization exponent could not be inferred".to_string(),
            ));
        };
        shells[idx].exponent = exponent * fpol;
        shells[idx].shell_type = ShellType::Polarization;
    }
    Ok(())
}

fn clone_error(error: &Error) -> Error {
    match error {
        Error::InvalidInput(msg) => Error::InvalidInput(msg.clone()),
        Error::Convergence(msg) => Error::Convergence(msg.clone()),
        Error::Numerical(msg) => Error::Numerical(msg.clone()),
        Error::Basis(msg) => Error::Basis(msg.clone()),
        Error::Integral(msg) => Error::Integral(msg.clone()),
        Error::ScfSolver(msg) => Error::ScfSolver(msg.clone()),
        Error::Linalg(msg) => Error::Linalg(msg.clone()),
        Error::Shape(err) => Error::Message(err.to_string()),
        Error::Parameter(msg) => Error::Parameter(msg.clone()),
        Error::Io(err) => Error::Io(std::io::Error::new(err.kind(), err.to_string())),
        Error::External(msg) => Error::External(msg.clone()),
        Error::UnsupportedProperty(msg) => Error::UnsupportedProperty(msg.clone()),
        Error::Mctc(err) => Error::Message(err.to_string()),
        Error::D3(err) => Error::Message(err.to_string()),
        Error::Message(msg) => Error::Message(msg.clone()),
    }
}

#[rustfmt::skip]
const VALENCE_ELECTRONS: [usize; 87] = [
    0,
    1, 2, 1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2,
    3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2,
    3, 4, 5, 6, 7, 8,
    1, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 5, 6, 7, 8,
];

#[rustfmt::skip]
const HARDNESS: [Real; 94] = [
    0.47259288,0.92203391,0.17452888,0.25700733,0.33949086,0.42195412,
    0.50438193,0.58691863,0.66931351,0.75191607,0.17964105,0.22157276,
    0.26348578,0.30539645,0.34734014,0.38924725,0.43115670,0.47308269,
    0.17105469,0.20276244,0.21007322,0.21739647,0.22471039,0.23201501,
    0.23933969,0.24665638,0.25398255,0.26128863,0.26859476,0.27592565,
    0.30762999,0.33931580,0.37235985,0.40273549,0.43445776,0.46611708,
    0.15585079,0.18649324,0.19356210,0.20063311,0.20770522,0.21477254,
    0.22184614,0.22891872,0.23598621,0.24305612,0.25013018,0.25719937,
    0.28784780,0.31848673,0.34912431,0.37976593,0.41040808,0.44105777,
    0.05019332,0.06762570,0.08504445,0.10247736,0.11991105,0.13732772,
    0.15476297,0.17218265,0.18961288,0.20704760,0.22446752,0.24189645,
    0.25932503,0.27676094,0.29418231,0.31159587,0.32902274,0.34592298,
    0.36388048,0.38130586,0.39877476,0.41614298,0.43364510,0.45104014,
    0.46848986,0.48584550,0.12526730,0.14268677,0.16011615,0.17755889,
    0.19497557,0.21240778,0.07263525,0.09422158,0.09920295,0.10418621,
    0.14235633,0.16394294,0.18551941,0.22370139,
];

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};

    #[test]
    fn parses_diffuse_sp_shells() {
        let params = load(ParameterKind::Xtb).unwrap();
        let carbon = element(params, 6).unwrap();

        assert_eq!(carbon.shells.len(), 3);
        assert_eq!(carbon.shells[2].kind, ShellKind::DiffuseSp);
        assert_eq!(carbon.shells[2].shell_type, ShellType::Diffuse);
    }

    #[test]
    fn parses_element_gamma_overrides() {
        let params = load(ParameterKind::Xtb).unwrap();
        let chlorine = element(params, 17).unwrap();
        let iron = element(params, 26).unwrap();

        assert!((chlorine.gamma.unwrap() - 0.300).abs() < 1.0e-12);
        assert!(iron.gamma.is_none());
    }

    #[test]
    fn parses_open_shell_global_parameters() {
        let params = load(ParameterKind::Xtb).unwrap();

        assert!((params.global.wllscal - 2.6).abs() < 1.0e-12);
        assert!((params.global.lshifta - 0.2).abs() < 1.0e-12);
    }

    #[test]
    fn marks_negative_exponents_as_polarization() {
        let params = load(ParameterKind::Vtb).unwrap();
        let lead = element(params, 82).unwrap();
        let pol = lead
            .shells
            .iter()
            .find(|shell| shell.kind == ShellKind::D)
            .unwrap();

        assert_eq!(pol.shell_type, ShellType::Polarization);
        assert!(pol.exponent > 0.0);
    }

    #[test]
    fn embedded_files_cover_xtb4stda_upstream_element_ranges() {
        let vtb = load(ParameterKind::Vtb).unwrap();
        let xtb = load(ParameterKind::Xtb).unwrap();

        let vtb_z = present_atomic_numbers(vtb);
        let xtb_z = present_atomic_numbers(xtb);

        assert_eq!(
            vtb_z,
            vec![
                1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25,
                26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                48, 49, 50, 51, 52, 53, 55, 56, 57, 58, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82,
                83, 84, 85,
            ]
        );
        assert_eq!(
            xtb_z,
            vec![
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                48, 49, 50, 51, 52, 53, 57, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85,
            ]
        );
    }

    #[test]
    fn complete_parameter_coverage_accepts_widest_common_upstream_edge() {
        let structure =
            Structure::new(vec![Element::Astatine], vec![[0.0, 0.0, 0.0].into()]).unwrap();

        validate_complete_parameter_coverage(&structure).unwrap();
    }

    #[test]
    fn custom_parameter_pair_can_extend_complete_coverage_for_helium() {
        let mut vtb_text = String::from(PARAM_STDA1);
        vtb_text.push_str(
            "\n$Z= 2 test extension\n ao=1s\n lev=  -24.587000\n exp=    1.646900\n EN=     4.500000\n$end\n",
        );
        let params = StdaParameterSet::from_texts(&vtb_text, PARAM_STDA2).unwrap();
        let structure =
            Structure::new(vec![Element::Helium], vec![[0.0, 0.0, 0.0].into()]).unwrap();

        validate_complete_parameter_coverage_with_params(&structure, &params).unwrap();
    }

    #[test]
    fn custom_parameter_set_loads_from_files() {
        let unique = format!(
            "ctb-stda-param-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        );
        let vtb_path = std::env::temp_dir().join(format!("{unique}.param_stda1.xtb"));
        let xtb_path = std::env::temp_dir().join(format!("{unique}.param_stda2.xtb"));
        std::fs::write(&vtb_path, PARAM_STDA1).unwrap();
        std::fs::write(&xtb_path, PARAM_STDA2).unwrap();

        let params = StdaParameterSet::from_files(&vtb_path, &xtb_path).unwrap();

        std::fs::remove_file(&vtb_path).unwrap();
        std::fs::remove_file(&xtb_path).unwrap();
        assert!(element(&params.vtb, 1).is_ok());
        assert!(element(&params.xtb, 1).is_ok());
    }

    fn present_atomic_numbers(params: &StdaParams) -> Vec<usize> {
        params
            .elements
            .iter()
            .enumerate()
            .filter_map(|(z, element)| element.as_ref().map(|_| z))
            .collect()
    }
}
