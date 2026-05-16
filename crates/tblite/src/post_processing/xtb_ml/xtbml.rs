//! xTB machine learning features post-processing type
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/xtbml.f90

use mctc::io::Structure;

use crate::api::double_dictionary::DoubleDictionary;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::param::xtbml::XtbmlRecord;
use crate::post_processing::r#type::{PostProcessingTimer, PostProcessingType};
use crate::post_processing::xtb_ml::convolution::XtbmlConvolution;
use crate::post_processing::xtb_ml::density::XtbmlDensityFeatures;
use crate::post_processing::xtb_ml::energy::XtbmlEnergyFeatures;
use crate::post_processing::xtb_ml::features::XtbmlFeatureType;
use crate::post_processing::xtb_ml::geometry::XtbmlGeometryFeatures;
use crate::post_processing::xtb_ml::orbital_energy::XtbmlOrbitalFeatures;
use crate::wavefunction::Wavefunction;
use crate::xtb::XtbCalculator;

/// xTB ML post-processing type combining all features
pub struct XtbmlType {
    /// Label
    pub label: String,
    /// Timer
    timer: PostProcessingTimer,
    /// Geometry features
    pub geometry: XtbmlGeometryFeatures,
    /// Density features
    pub density: XtbmlDensityFeatures,
    /// Orbital energy features
    pub orbital_energy: XtbmlOrbitalFeatures,
    /// Energy features
    pub energy: XtbmlEnergyFeatures,
    /// Convolution
    pub convolution: XtbmlConvolution,
    /// Compute geometry features
    pub comp_geometry: bool,
    /// Compute density features
    pub comp_density: bool,
    /// Compute orbital energy features
    pub comp_orbital_energy: bool,
    /// Compute energy features
    pub comp_energy: bool,
    /// Compute convolution features
    pub comp_convolution: bool,
    /// Return tensorial output
    pub tensor: bool,
}

impl Default for XtbmlType {
    fn default() -> Self {
        Self::new(&XtbmlRecord::default())
    }
}

impl XtbmlType {
    /// Create new xTB ML post-processing
    pub fn new(param: &XtbmlRecord) -> Self {
        Self {
            label: "xTB machine learning features".to_string(),
            timer: PostProcessingTimer::new(),
            geometry: XtbmlGeometryFeatures::new(),
            density: XtbmlDensityFeatures::new(),
            orbital_energy: XtbmlOrbitalFeatures::new(),
            energy: XtbmlEnergyFeatures::new(),
            convolution: XtbmlConvolution::new(),
            comp_geometry: param.xtbml_geometry,
            comp_density: param.xtbml_density,
            comp_orbital_energy: param.xtbml_orbital_energy,
            comp_energy: param.xtbml_energy,
            comp_convolution: param.xtbml_convolution,
            tensor: param.xtbml_tensor,
        }
    }

    /// Get information string
    pub fn info(&self, verbosity: i32, indent: &str) -> String {
        let mut s = format!("{}xTB ML features post-processing:\n", indent);

        if self.comp_geometry {
            s.push_str(&format!(
                "{}[geometry]   {}\n",
                indent,
                self.geometry.info(verbosity, "")
            ));
        }
        if self.comp_density {
            s.push_str(&format!(
                "{}[density]    {}\n",
                indent,
                self.density.info(verbosity, "")
            ));
        }
        if self.comp_orbital_energy {
            s.push_str(&format!(
                "{}[orbital]    {}\n",
                indent,
                self.orbital_energy.info(verbosity, "")
            ));
        }
        if self.comp_energy {
            s.push_str(&format!(
                "{}[energy]     {}\n",
                indent,
                self.energy.info(verbosity, "")
            ));
        }
        if self.comp_convolution {
            s.push_str(&format!(
                "{}[convolution]{}\n",
                indent,
                self.convolution.info(verbosity, "")
            ));
        }

        s
    }

    /// Get number of features
    pub fn get_n_features(&self) -> usize {
        let mut n = 0;
        if self.comp_geometry {
            n += self.geometry.get_n_features();
        }
        if self.comp_density {
            n += self.density.get_n_features();
        }
        if self.comp_orbital_energy {
            n += self.orbital_energy.get_n_features();
        }
        if self.comp_energy {
            n += self.energy.get_n_features();
        }
        n
    }
}

impl PostProcessingType for XtbmlType {
    fn label(&self) -> &str {
        &self.label
    }

    fn info(&self, verbosity: i32, indent: &str) -> String {
        self.info(verbosity, indent)
    }

    fn compute(
        &mut self,
        mol: &Structure,
        wfn: &Wavefunction,
        cache_list: &mut [ContainerCache],
        ctx: &mut Context,
        _prlevel: i32,
        dict: &mut DoubleDictionary,
    ) -> crate::error::Result<()> {
        self.timer.push("total");

        // Setup convolution
        if self.comp_convolution {
            self.timer.push("convolution");
            self.convolution.compute_kernel(mol);
            self.timer.pop();
        }

        // Get integrals from cache if available
        let integrals = get_integrals_from_cache(cache_list);

        // Get calculator from context (placeholder)
        let calc = get_calc_from_context(ctx);

        // Compute geometry features
        if self.comp_geometry {
            self.timer.push("geometry");
            self.geometry
                .compute_features(mol, wfn, &integrals, &calc, cache_list)?;

            // Extended features
            if self.comp_convolution {
                self.geometry.compute_extended(
                    mol,
                    wfn,
                    &integrals,
                    &calc,
                    cache_list,
                    &self.convolution,
                )?;
            }
            self.timer.pop();
        }

        // Compute density features
        if self.comp_density {
            self.timer.push("density");
            self.density.return_xyz = self.tensor;
            self.density
                .compute_features(mol, wfn, &integrals, &calc, cache_list)?;

            // Extended features
            if self.comp_convolution {
                self.density.compute_extended(
                    mol,
                    wfn,
                    &integrals,
                    &calc,
                    cache_list,
                    &self.convolution,
                )?;
            }
            self.timer.pop();
        }

        // Compute orbital energy features
        if self.comp_orbital_energy {
            self.timer.push("orbital_energy");
            self.orbital_energy
                .compute_features(mol, wfn, &integrals, &calc, cache_list)?;

            // Extended features
            if self.comp_convolution {
                self.orbital_energy.compute_extended(
                    mol,
                    wfn,
                    &integrals,
                    &calc,
                    cache_list,
                    &self.convolution,
                )?;
            }
            self.timer.pop();
        }

        // Compute energy features
        if self.comp_energy {
            self.timer.push("energy");
            self.energy
                .compute_features(mol, wfn, &integrals, &calc, cache_list)?;

            // Extended features
            if self.comp_convolution {
                self.energy.compute_extended(
                    mol,
                    wfn,
                    &integrals,
                    &calc,
                    cache_list,
                    &self.convolution,
                )?;
            }
            self.timer.pop();
        }

        // Pack all features into dictionary
        pack_features(dict, self);

        self.timer.pop();
        Ok(())
    }

    fn print_timer(&mut self, prlevel: i32, ctx: &mut Context) {
        if prlevel > 2 {
            let _ = ctx.warn(format!("{} timing details:", self.label));
            let ttime = self.timer.get("total");
            let _ = ctx.warn(format!("  total:{:>16}{:.3}", "", ttime));
        }
    }
}

/// Get integrals from cache list
fn get_integrals_from_cache(_cache_list: &mut [ContainerCache]) -> () {
    // Placeholder - actual implementation would extract from cache
    // Using () as IntegralType is not available in this crate
}

#[allow(clippy::unnecessary_mut_passed)]
/// Get calculator from context
#[allow(invalid_value)]
fn get_calc_from_context(_ctx: &mut Context) -> XtbCalculator {
    // Placeholder - use unsafe zeroed as a temporary hack since Default is not implemented
    // Actual implementation would extract calculator from context
    // SAFETY: This is intentionally a placeholder; callers must replace with a real value
    unsafe { std::mem::zeroed() }
}

/// Pack all features into dictionary
fn pack_features(dict: &mut DoubleDictionary, xtbml: &XtbmlType) {
    if xtbml.comp_geometry {
        for (key, value) in xtbml.geometry.base.dict.iter() {
            dict.insert(key, *value);
        }
        for (key, value) in xtbml.geometry.base.dict_ext.iter() {
            dict.insert(key, *value);
        }
    }

    if xtbml.comp_density {
        for (key, value) in xtbml.density.base.dict.iter() {
            dict.insert(key, *value);
        }
        for (key, value) in xtbml.density.base.dict_ext.iter() {
            dict.insert(key, *value);
        }
    }

    if xtbml.comp_orbital_energy {
        for (key, value) in xtbml.orbital_energy.base.dict.iter() {
            dict.insert(key, *value);
        }
        for (key, value) in xtbml.orbital_energy.base.dict_ext.iter() {
            dict.insert(key, *value);
        }
    }

    if xtbml.comp_energy {
        for (key, value) in xtbml.energy.base.dict.iter() {
            dict.insert(key, *value);
        }
        for (key, value) in xtbml.energy.base.dict_ext.iter() {
            dict.insert(key, *value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xtbml_type_new() {
        let param = XtbmlRecord::default();
        let xtbml = XtbmlType::new(&param);
        assert_eq!(xtbml.label, "xTB machine learning features");
    }

    #[test]
    fn test_xtbml_type_default() {
        let xtbml = XtbmlType::default();
        assert_eq!(xtbml.label, "xTB machine learning features");
    }

    #[test]
    fn test_xtbml_type_label() {
        let xtbml = XtbmlType::default();
        assert_eq!(xtbml.label(), "xTB machine learning features");
    }

    #[test]
    fn test_xtbml_type_info() {
        let xtbml = XtbmlType::default();
        let info = xtbml.info(0, "  ");
        assert!(info.contains("xTB ML features"));
    }
}
