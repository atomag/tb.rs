//! Shell-localization U interactions.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use ndarray::{Array1, Array2};

use crate::basis::BasisSet;
use crate::container::{ContainerCache, InteractionResults, InteractionRole, InteractionType};
use crate::context::Context;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;

/// Electron-volt conversion factor used by POSCAR shell-localization U specs.
pub const SHELL_LOCALIZATION_U_EV_PER_HARTREE: Real = 27.211_386_245_988;
pub const SHELL_LOCALIZATION_U_SPEC: &str = "ELEMENT:SHELL:U_HA[:TARGET_Q[:WIDTH_Q]]";
pub const SHELL_LOCALIZATION_U_HAMILTONIAN_KEY: &str = "tb.u.hamiltonian";
pub const SHELL_LOCALIZATION_U_STABILIZER_KEY: &str = "tb.u.stabilizer";

const HAMILTONIAN_KEYS: &[&str] = &[
    SHELL_LOCALIZATION_U_HAMILTONIAN_KEY,
    "tb.u",
    "tb.u.final",
    "xtb.u",
    "xtb.u.hamiltonian",
    "u.localization",
    "u.localization.hamiltonian",
    "u.localisation",
    "u.localisation.hamiltonian",
    "shell.u",
    "shell.u.hamiltonian",
];

const STABILIZER_KEYS: &[&str] = &[
    SHELL_LOCALIZATION_U_STABILIZER_KEY,
    "tb.u.bootstrap",
    "tb.u.boot",
    "xtb.u.stabilizer",
    "xtb.u.bootstrap",
    "xtb.u.boot",
    "u.localization.stabilizer",
    "u.localization.bootstrap",
    "u.localization.boot",
    "u.localisation.stabilizer",
    "u.localisation.bootstrap",
    "u.localisation.boot",
    "shell.u.stabilizer",
    "shell.u.bootstrap",
    "shell.u.boot",
];

/// One element/shell U specification.
#[derive(Debug, Clone, PartialEq)]
pub struct ShellLocalizationUTerm {
    pub atomic_number: usize,
    pub angular: usize,
    pub u: Real,
    pub target_charge: Real,
    pub width: Option<Real>,
}

impl ShellLocalizationUTerm {
    pub fn new(atomic_number: usize, angular: usize, u: Real, target_charge: Real) -> Result<Self> {
        Self {
            atomic_number,
            angular,
            u,
            target_charge,
            width: None,
        }
        .validate()
    }

    pub fn with_width(mut self, width: Real) -> Result<Self> {
        self.width = Some(width);
        self.validate()
    }

    pub fn from_spec(spec: &str) -> Result<Self> {
        let fields = spec
            .split(':')
            .map(str::trim)
            .filter(|field| !field.is_empty())
            .collect::<Vec<_>>();
        if fields.len() < 3 || fields.len() > 5 {
            return Err(Error::InvalidInput(format!(
                "invalid shell-localization U spec '{spec}', expected {SHELL_LOCALIZATION_U_SPEC}"
            )));
        }

        let atomic_number = parse_atomic_number(fields[0])?;
        let angular = angular_from_label(fields[1])?;
        let u = parse_u_value(fields[2])?;
        let target_charge = fields
            .get(3)
            .map(|field| parse_real(field, "target shell charge"))
            .transpose()?
            .unwrap_or(0.0);
        let width = fields
            .get(4)
            .map(|field| parse_real(field, "shell charge width"))
            .transpose()?;

        let term = Self {
            atomic_number,
            angular,
            u,
            target_charge,
            width,
        };
        term.validate()
    }

    fn validate(self) -> Result<Self> {
        if self.atomic_number == 0 || self.atomic_number > u8::MAX as usize {
            return Err(Error::InvalidInput(format!(
                "invalid shell-localization U atomic number {}",
                self.atomic_number
            )));
        }
        if self.angular > 4 {
            return Err(Error::InvalidInput(format!(
                "invalid shell-localization U angular momentum {}, expected s/p/d/f/g or 0..4",
                self.angular
            )));
        }
        if !self.u.is_finite() {
            return Err(Error::InvalidInput(
                "shell-localization U must be finite".to_string(),
            ));
        }
        if !self.target_charge.is_finite() {
            return Err(Error::InvalidInput(
                "shell-localization U target charge must be finite".to_string(),
            ));
        }
        if let Some(width) = self.width {
            if !width.is_finite() || width <= 0.0 {
                return Err(Error::InvalidInput(
                    "shell-localization U width must be positive and finite".to_string(),
                ));
            }
        }
        Ok(self)
    }
}

/// Parsed POSCAR/local comment shell-localization U input.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShellLocalizationUInput {
    pub hamiltonian: Vec<ShellLocalizationUTerm>,
    pub stabilizer: Vec<ShellLocalizationUTerm>,
}

impl ShellLocalizationUInput {
    pub fn is_empty(&self) -> bool {
        self.hamiltonian.is_empty() && self.stabilizer.is_empty()
    }

    pub fn has_hamiltonian_terms(&self) -> bool {
        !self.hamiltonian.is_empty()
    }

    pub fn has_stabilizer_terms(&self) -> bool {
        !self.stabilizer.is_empty()
    }

    pub fn len(&self) -> usize {
        self.hamiltonian.len() + self.stabilizer.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &ShellLocalizationUTerm> {
        self.hamiltonian.iter().chain(self.stabilizer.iter())
    }
}

/// Parse shell-localization U assignments from a POSCAR comment line.
pub fn parse_shell_localization_u_comment(comment: &str) -> Result<ShellLocalizationUInput> {
    let mut input = ShellLocalizationUInput::default();
    for token in comment
        .split(|ch: char| ch.is_whitespace() || ch == ';')
        .filter(|token| !token.trim().is_empty())
    {
        let token = trim_quotes(token.trim());
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        let key = normalize_key(key);
        let role = if HAMILTONIAN_KEYS.iter().any(|candidate| *candidate == key) {
            Some(InteractionRole::Hamiltonian)
        } else if STABILIZER_KEYS.iter().any(|candidate| *candidate == key) {
            Some(InteractionRole::ScfStabilizer)
        } else {
            None
        };
        let Some(role) = role else {
            continue;
        };
        let value = trim_quotes(value.trim());
        let terms = value
            .split(',')
            .map(|spec| trim_quotes(spec.trim()))
            .filter(|spec| !spec.is_empty())
            .map(ShellLocalizationUTerm::from_spec)
            .collect::<Result<Vec<_>>>()?;
        match role {
            InteractionRole::Hamiltonian => input.hamiltonian.extend(terms),
            InteractionRole::ScfStabilizer => input.stabilizer.extend(terms),
        }
    }
    Ok(input)
}

#[derive(Debug, Clone)]
struct ActiveShellU {
    atom: usize,
    shell: usize,
    u: Real,
    target_charge: Real,
    width: Option<Real>,
}

/// Shell-resolved localization penalty/potential.
#[derive(Debug, Clone)]
pub struct ShellLocalizationU {
    terms: Vec<ShellLocalizationUTerm>,
    active: Vec<ActiveShellU>,
    role: InteractionRole,
}

impl ShellLocalizationU {
    pub fn new(
        structure: &Structure,
        basis: &BasisSet,
        terms: Vec<ShellLocalizationUTerm>,
    ) -> Result<Self> {
        Self::with_role(structure, basis, terms, InteractionRole::Hamiltonian)
    }

    pub fn with_role(
        structure: &Structure,
        basis: &BasisSet,
        terms: Vec<ShellLocalizationUTerm>,
        role: InteractionRole,
    ) -> Result<Self> {
        let mut active = Vec::new();
        for term in &terms {
            let active_before = active.len();
            for atom in 0..structure.natoms {
                if structure.elements[atom].atomic_number() as usize != term.atomic_number {
                    continue;
                }
                let nsh_at = basis.nsh_at.get(atom).copied().unwrap_or(0);
                let ish_at = basis.ish_at.get(atom).copied().unwrap_or(0);
                for local_shell in 0..nsh_at {
                    let shell = ish_at + local_shell;
                    if shell >= basis.nsh {
                        continue;
                    }
                    if shell_angular_momentum(basis, atom, local_shell)? == term.angular {
                        active.push(ActiveShellU {
                            atom,
                            shell,
                            u: term.u,
                            target_charge: term.target_charge,
                            width: term.width,
                        });
                    }
                }
            }
            if active.len() == active_before {
                return Err(Error::InvalidInput(format!(
                    "shell-localization U term for atomic number {} shell l={} does not match any active basis shell",
                    term.atomic_number, term.angular
                )));
            }
        }
        Ok(Self {
            terms,
            active,
            role,
        })
    }

    pub fn active_shell_count(&self) -> usize {
        self.active.len()
    }

    pub fn active_shell_indices(&self) -> Vec<usize> {
        self.active.iter().map(|active| active.shell).collect()
    }

    pub fn terms(&self) -> &[ShellLocalizationUTerm] {
        &self.terms
    }

    fn active_energy(active: &ActiveShellU, charge: Real) -> Real {
        let delta = charge - active.target_charge;
        match active.width {
            Some(width) => active.u * width * width * log_cosh(delta / width),
            None => 0.5 * active.u * delta * delta,
        }
    }

    fn active_potential(active: &ActiveShellU, charge: Real) -> Real {
        let delta = charge - active.target_charge;
        match active.width {
            Some(width) => active.u * width * (delta / width).tanh(),
            None => active.u * delta,
        }
    }
}

impl InteractionType for ShellLocalizationU {
    fn label(&self) -> &'static str {
        "shell-localization U"
    }

    fn role(&self) -> InteractionRole {
        self.role
    }

    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::shell_resolved()
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Real> {
        let qsh = wavefunction.qsh.first().ok_or_else(|| {
            Error::InvalidInput("shell-localization U requires shell charges".to_string())
        })?;
        Ok(self
            .active
            .iter()
            .filter_map(|active| {
                qsh.get(active.shell)
                    .copied()
                    .map(|charge| Self::active_energy(active, charge))
            })
            .sum())
    }

    fn get_energy_energies(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Array1<Real>> {
        let qsh = wavefunction.qsh.first().ok_or_else(|| {
            Error::InvalidInput("shell-localization U requires shell charges".to_string())
        })?;
        let mut energies = Array1::zeros(structure.natoms);
        for active in &self.active {
            if active.atom < structure.natoms {
                let Some(&charge) = qsh.get(active.shell) else {
                    continue;
                };
                energies[active.atom] += Self::active_energy(active, charge);
            }
        }
        Ok(energies)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        let qsh = wavefunction.qsh.first().ok_or_else(|| {
            Error::InvalidInput("shell-localization U requires shell charges".to_string())
        })?;
        if potential.vsh.ncols() == 0 {
            return Ok(());
        }
        for active in &self.active {
            if active.shell < potential.vsh.nrows() {
                let Some(&charge) = qsh.get(active.shell) else {
                    continue;
                };
                potential.vsh[[active.shell, 0]] += Self::active_potential(active, charge);
            }
        }
        Ok(())
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &ElectronicState,
        _gradient: &mut Array2<Real>,
        _sigma: &mut Array2<Real>,
    ) -> Result<()> {
        // This kernel has no explicit nuclear-coordinate term. The derivative
        // of E_U enters through V_U = dE_U/dq_sh, which is written to vsh in
        // get_potential() and consumed by the final Hamiltonian derivative
        // path. Adding a direct term here would double-count that contribution.
        Ok(())
    }

    fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<InteractionResults> {
        let results = InteractionResults {
            label: Some(self.label().to_string()),
            energy: Some(self.get_energy(ctx, structure, cache, wavefunction)?),
            ..InteractionResults::default()
        };
        Ok(results)
    }
}

fn parse_atomic_number(value: &str) -> Result<usize> {
    if let Ok(z) = value.parse::<usize>() {
        if z == 0 || z > u8::MAX as usize {
            return Err(Error::InvalidInput(format!(
                "invalid shell-localization U element '{value}'"
            )));
        }
        return Element::from_atomic_number(z as u8)
            .map(|element| element.atomic_number() as usize)
            .map_err(|err| Error::InvalidInput(format!("invalid element '{value}': {err}")));
    }
    Element::from_symbol(value)
        .map(|element| element.atomic_number() as usize)
        .map_err(|err| Error::InvalidInput(format!("invalid element '{value}': {err}")))
}

fn angular_from_label(label: &str) -> Result<usize> {
    let lower = label.trim().to_ascii_lowercase();
    match lower.as_str() {
        "s" => Ok(0),
        "p" => Ok(1),
        "d" => Ok(2),
        "f" => Ok(3),
        "g" => Ok(4),
        _ => lower.parse::<usize>().map_err(|_| {
            Error::InvalidInput(format!(
                "invalid shell-localization U shell '{label}', expected s/p/d/f/g or 0..4"
            ))
        }),
    }
}

fn parse_u_value(value: &str) -> Result<Real> {
    let lower = value.trim().to_ascii_lowercase();
    let (number, scale) = if let Some(number) = lower.strip_suffix("hartree") {
        (number, 1.0)
    } else if let Some(number) = lower.strip_suffix("ha") {
        (number, 1.0)
    } else if let Some(number) = lower.strip_suffix("ev") {
        (number, 1.0 / SHELL_LOCALIZATION_U_EV_PER_HARTREE)
    } else {
        (lower.as_str(), 1.0)
    };
    Ok(parse_real(number.trim(), "shell-localization U")? * scale)
}

fn parse_real(value: &str, label: &str) -> Result<Real> {
    value.parse::<Real>().map_err(|_| {
        Error::InvalidInput(format!(
            "invalid {label} value '{value}' in shell-localization U spec"
        ))
    })
}

fn normalize_key(key: &str) -> String {
    key.trim().to_ascii_lowercase().replace(['-', '_'], ".")
}

fn trim_quotes(value: &str) -> &str {
    value.trim_matches(|ch| ch == '"' || ch == '\'')
}

fn shell_angular_momentum(basis: &BasisSet, atom: usize, local_shell: usize) -> Result<usize> {
    let type_idx = *basis.atom_types.get(atom).ok_or_else(|| {
        Error::InvalidInput(format!(
            "missing basis type for atom {} while preparing shell-localization U",
            atom + 1
        ))
    })?;
    let ntypes = basis.nsh_id.len();
    let idx = local_shell
        .checked_mul(ntypes)
        .and_then(|offset| offset.checked_add(type_idx))
        .ok_or_else(|| {
            Error::InvalidInput("basis shell type index overflow for shell-localization U".into())
        })?;
    let shells = basis.cgtos.get(idx).ok_or_else(|| {
        Error::InvalidInput(format!(
            "missing basis shell {} for atom {} while preparing shell-localization U",
            local_shell + 1,
            atom + 1
        ))
    })?;
    let cgto = shells.first().ok_or_else(|| {
        Error::InvalidInput(format!(
            "empty basis shell {} for atom {} while preparing shell-localization U",
            local_shell + 1,
            atom + 1
        ))
    })?;
    Ok(cgto.angular)
}

fn log_cosh(x: Real) -> Real {
    let ax = x.abs();
    if ax < 20.0 {
        ax.cosh().ln()
    } else {
        ax - std::f64::consts::LN_2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Point3;

    fn water_structure() -> Structure {
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.8, 0.0, 0.0),
                Point3::new(-0.4, 1.7, 0.0),
            ],
        )
        .unwrap()
    }

    #[test]
    fn parse_aliases_and_ev_units() {
        let input = parse_shell_localization_u_comment(
            "title shell_u=Co:d:0.50eV:0.7 tb.u.bootstrap=O:p:0.01",
        )
        .unwrap();

        assert_eq!(input.hamiltonian.len(), 1);
        assert_eq!(input.stabilizer.len(), 1);
        assert_eq!(input.hamiltonian[0].atomic_number, 27);
        assert!((input.hamiltonian[0].u - 0.5 / SHELL_LOCALIZATION_U_EV_PER_HARTREE).abs() < 1e-14);
    }

    #[test]
    fn shell_localization_u_has_no_direct_coordinate_gradient() {
        let structure = water_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let term = ShellLocalizationUTerm::new(8, 1, 0.2, 0.1).unwrap();
        let interaction = ShellLocalizationU::new(&structure, &basis, vec![term]).unwrap();
        let active = interaction.active[0].clone();

        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.qsh[0][active.shell] = 0.25;

        let ctx = Context::default();
        let mut cache = ContainerCache::default();
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        interaction
            .get_gradient(
                &ctx,
                &structure,
                &mut cache,
                &wfn,
                &mut gradient,
                &mut sigma,
            )
            .unwrap();

        assert_eq!(gradient.sum(), 0.0);
        assert_eq!(sigma.sum(), 0.0);
    }
}
