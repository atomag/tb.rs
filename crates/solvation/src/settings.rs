//! Shared configuration and result types for self-consistent continuum solvation.

use crate::{
    bondi_radius_bohr, cosmo_radius_bohr, d3_radius_bohr, lookup_solvent,
    modified_bondi_radius_bohr, CavitySettings, CdsSettings, PcmModel, ShiftSettings, SmoothCavity,
    SolvationError, SolvationResult, Sphere, SurfaceEnergy,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// Specification of unexposed atomic sphere radii in bohr.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CavityRadii {
    /// Explicit positive finite sphere radius in bohr for each atom.
    PerAtomBohr(Vec<f64>),
    /// `scale * modified_Bondi[Z] + probe_bohr` in bohr, resolved by element number `Z`.
    ModifiedBondi { scale: f64, probe_bohr: f64 },
    /// `scale * D3_vdw[Z] + probe_bohr` in bohr (`Z = 1..=94`).
    D3 { scale: f64, probe_bohr: f64 },
    /// `scale * COSMO[Z] + probe_bohr` in bohr (`Z = 1..=96`).
    Cosmo { scale: f64, probe_bohr: f64 },
    /// `scale * Bondi[Z] + probe_bohr` in bohr (tblite table).
    Bondi { scale: f64, probe_bohr: f64 },
}

impl Default for CavityRadii {
    fn default() -> Self {
        Self::pyscf_default()
    }
}

impl CavityRadii {
    /// PySCF default PCM cavity radii (`1.2 * modified_Bondi[Z]` with zero solvent probe).
    pub const fn pyscf_default() -> Self {
        Self::ModifiedBondi {
            scale: 1.2,
            probe_bohr: 0.0,
        }
    }

    pub fn validate(&self) -> SolvationResult<()> {
        match self {
            Self::PerAtomBohr(radii) => {
                if radii.is_empty() || radii.iter().any(|r| !r.is_finite() || *r <= 0.0) {
                    return Err(SolvationError::InvalidInput(
                        "explicit cavity radii must be nonempty, finite, and positive".into(),
                    ));
                }
            }
            Self::ModifiedBondi { scale, probe_bohr }
            | Self::D3 { scale, probe_bohr }
            | Self::Cosmo { scale, probe_bohr }
            | Self::Bondi { scale, probe_bohr } => {
                if !scale.is_finite()
                    || *scale <= 0.0
                    || !probe_bohr.is_finite()
                    || *probe_bohr < 0.0
                {
                    return Err(SolvationError::InvalidInput(
                        "cavity radius scale must be positive and probe radius non-negative".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Resolve positive finite radii in bohr for a sequence of element atomic numbers.
    pub fn resolve(&self, atomic_numbers: &[u8]) -> SolvationResult<Vec<f64>> {
        if atomic_numbers.is_empty() {
            return Err(SolvationError::InvalidInput(
                "cannot resolve cavity radii for an empty atom list".into(),
            ));
        }
        self.validate()?;
        match self {
            Self::PerAtomBohr(radii) => {
                if radii.len() != atomic_numbers.len() {
                    return Err(SolvationError::InvalidInput(format!(
                        "explicit cavity radii count ({}) does not match atom count ({})",
                        radii.len(),
                        atomic_numbers.len()
                    )));
                }
                Ok(radii.clone())
            }
            Self::ModifiedBondi { scale, probe_bohr } => resolve_scaled_table(
                atomic_numbers,
                *scale,
                *probe_bohr,
                modified_bondi_radius_bohr,
            ),
            Self::D3 { scale, probe_bohr } => {
                resolve_scaled_table(atomic_numbers, *scale, *probe_bohr, d3_radius_bohr)
            }
            Self::Cosmo { scale, probe_bohr } => {
                resolve_scaled_table(atomic_numbers, *scale, *probe_bohr, cosmo_radius_bohr)
            }
            Self::Bondi { scale, probe_bohr } => {
                resolve_scaled_table(atomic_numbers, *scale, *probe_bohr, bondi_radius_bohr)
            }
        }
    }

    /// Build atom-centered cavity spheres in bohr.
    pub fn spheres(
        &self,
        positions_bohr: &[[f64; 3]],
        atomic_numbers: &[u8],
    ) -> SolvationResult<Vec<Sphere>> {
        if positions_bohr.len() != atomic_numbers.len() {
            return Err(SolvationError::InvalidInput(
                "cavity positions and atomic numbers must have identical length".into(),
            ));
        }
        let radii = self.resolve(atomic_numbers)?;
        Ok(positions_bohr
            .iter()
            .zip(radii)
            .map(|(&center, radius)| Sphere { center, radius })
            .collect())
    }
}

fn resolve_scaled_table(
    atomic_numbers: &[u8],
    scale: f64,
    probe_bohr: f64,
    lookup: fn(u8) -> SolvationResult<f64>,
) -> SolvationResult<Vec<f64>> {
    let mut out = Vec::with_capacity(atomic_numbers.len());
    for &z in atomic_numbers {
        let radius = scale * lookup(z)? + probe_bohr;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(SolvationError::InvalidInput(
                "resolved cavity radius must be finite and positive".into(),
            ));
        }
        out.push(radius);
    }
    Ok(out)
}

/// Self-consistent molecular PCM configuration in atomic units.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcmSettings {
    pub model: PcmModel,
    /// Static relative permittivity (`>= 1.0`, or `f64::INFINITY` / `"conductor"`).
    #[serde(with = "dielectric_serde")]
    pub dielectric: f64,
    /// Optional optical relative permittivity (`>= 1.0`, finite) for vertical excitations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon_optical: Option<f64>,
    #[serde(default)]
    pub radii: CavityRadii,
    #[serde(default)]
    pub cavity: CavitySettings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<SurfaceEnergy>,
    /// Optional SASA-based CDS non-electrostatic term (cavitation/dispersion + optional H-bond).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cds: Option<CdsSettings>,
    /// Optional solvent / standard-state reference free-energy shift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<ShiftSettings>,
}

impl PcmSettings {
    pub fn new(model: PcmModel, dielectric: f64, radii: CavityRadii) -> SolvationResult<Self> {
        let settings = Self {
            model,
            dielectric,
            epsilon_optical: None,
            radii,
            cavity: CavitySettings::default(),
            surface: None,
            cds: None,
            shift: None,
        };
        settings.validate()?;
        Ok(settings)
    }

    pub fn conductor(model: PcmModel, radii: CavityRadii) -> SolvationResult<Self> {
        Self::new(model, f64::INFINITY, radii)
    }

    /// Resolve a finite named solvent from the shared catalog into static `PcmSettings`.
    pub fn from_solvent(
        model: PcmModel,
        solvent: &str,
        radii: CavityRadii,
    ) -> SolvationResult<Self> {
        let data = lookup_solvent(solvent)?;
        Self::new(model, data.dielectric, radii)
    }

    /// Resolve the common molecular g-xTB PCM grids for all properties and workflows.
    pub fn gxtb_from_solvent(
        model: PcmModel,
        solvent: &str,
        include_cds: bool,
    ) -> SolvationResult<Self> {
        let mut pcm = Self::from_solvent(model, solvent, CavityRadii::pyscf_default())?
            .with_cavity_settings(CavitySettings::lebedev(110)?);
        if include_cds {
            pcm.cds = Some(CdsSettings::gxtb_from_solvent(
                solvent,
                crate::ParameterFlavor::Alpb,
                crate::ParameterSet::Standard,
            )?);
        }
        Ok(pcm)
    }

    /// Resolve a finite named solvent into `PcmSettings` with `epsilon_optical = n^2`.
    pub fn from_solvent_with_optical(
        model: PcmModel,
        solvent: &str,
        radii: CavityRadii,
    ) -> SolvationResult<Self> {
        let data = lookup_solvent(solvent)?;
        Self::new(model, data.dielectric, radii)?.with_optical_dielectric(data.optical_dielectric())
    }

    pub fn with_cavity_settings(mut self, cavity: CavitySettings) -> Self {
        self.cavity = cavity;
        self
    }

    pub fn with_surface_energy(mut self, surface: SurfaceEnergy) -> Self {
        self.surface = Some(surface);
        self
    }

    pub fn with_cds(mut self, cds: CdsSettings) -> SolvationResult<Self> {
        cds.validate()?;
        self.cds = Some(cds);
        Ok(self)
    }

    pub fn with_shift(mut self, shift: ShiftSettings) -> SolvationResult<Self> {
        shift.validate()?;
        self.shift = Some(shift);
        Ok(self)
    }

    pub fn with_optical_dielectric(mut self, epsilon_optical: f64) -> SolvationResult<Self> {
        if !epsilon_optical.is_finite() || epsilon_optical < 1.0 {
            return Err(SolvationError::InvalidInput(
                "optical PCM dielectric must be finite and at least one".into(),
            ));
        }
        self.epsilon_optical = Some(epsilon_optical);
        Ok(self)
    }

    pub fn validate(&self) -> SolvationResult<()> {
        if self.dielectric.is_nan() || self.dielectric < 1.0 {
            return Err(SolvationError::InvalidInput(
                "PCM dielectric must be at least one, or positive infinity".into(),
            ));
        }
        if let Some(eps_opt) = self.epsilon_optical {
            if !eps_opt.is_finite() || eps_opt < 1.0 {
                return Err(SolvationError::InvalidInput(
                    "optical PCM dielectric must be finite and at least one".into(),
                ));
            }
        }
        self.radii.validate()?;
        self.cavity.validate()?;
        if let Some(surface) = &self.surface {
            if surface.tensions().is_empty()
                || !surface.offset().is_finite()
                || surface.tensions().iter().any(|t| !t.is_finite())
            {
                return Err(SolvationError::InvalidInput(
                    "surface energy coefficients must be nonempty and finite".into(),
                ));
            }
        }
        if let Some(cds) = &self.cds {
            cds.validate()?;
        }
        if let Some(shift) = &self.shift {
            shift.validate()?;
        }
        Ok(())
    }

    /// Construct a `SmoothCavity` at `positions_bohr` for `atomic_numbers`.
    pub fn build_cavity(
        &self,
        positions_bohr: &[[f64; 3]],
        atomic_numbers: &[u8],
    ) -> SolvationResult<SmoothCavity> {
        self.validate()?;
        if let Some(surface) = &self.surface {
            if surface.tensions().len() != atomic_numbers.len() {
                return Err(SolvationError::InvalidInput(
                    "surface energy needs one tension per atom".into(),
                ));
            }
        }
        let spheres = self.radii.spheres(positions_bohr, atomic_numbers)?;
        SmoothCavity::new(spheres, self.cavity)
    }
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

/// Summary of converged continuum-solvation energy components in hartree.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolvationSummary {
    pub model: PcmModel,
    /// Electrostatic reaction energy `E_pcm,el = v^T q / 2` included in `electronic_energy`.
    pub electrostatic_energy: f64,
    /// Explicit non-electrostatic surface-area energy `E_area` added to total `energy`.
    pub surface_energy: f64,
    /// Optional SASA-based CDS non-electrostatic energy added to total `energy`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cds_energy: f64,
    /// Optional solvent / standard-state reference free-energy shift added to total `energy`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub shift_energy: f64,
}

impl SolvationSummary {
    pub fn total_energy(&self) -> f64 {
        self.electrostatic_energy + self.surface_energy + self.cds_energy + self.shift_energy
    }

    /// Combined non-electrostatic surface + CDS + shift energy added outside `electronic_energy`.
    pub fn non_electrostatic_energy(&self) -> f64 {
        self.surface_energy + self.cds_energy + self.shift_energy
    }
}

pub(crate) mod dielectric_serde {
    use super::*;

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if value.is_nan() || *value < 1.0 {
            return Err(serde::ser::Error::custom(
                "PCM dielectric must be >= 1.0 or positive infinity",
            ));
        }
        if value.is_infinite() {
            serializer.serialize_str("conductor")
        } else {
            serializer.serialize_f64(*value)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        struct DielectricVisitor;

        impl<'de> serde::de::Visitor<'de> for DielectricVisitor {
            type Value = f64;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a dielectric constant >= 1.0 or \"conductor\"")
            }

            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<f64, E> {
                if v.is_nan() || v < 1.0 {
                    return Err(E::custom("PCM dielectric must be >= 1.0"));
                }
                Ok(v)
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<f64, E> {
                self.visit_f64(v as f64)
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<f64, E> {
                self.visit_f64(v as f64)
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<f64, E> {
                if v.eq_ignore_ascii_case("conductor")
                    || v.eq_ignore_ascii_case("inf")
                    || v.eq_ignore_ascii_case("infinity")
                {
                    Ok(f64::INFINITY)
                } else {
                    Err(E::custom(format!("unrecognized dielectric string '{v}'")))
                }
            }
        }

        deserializer.deserialize_any(DielectricVisitor)
    }
}
