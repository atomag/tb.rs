//! Cache types for storing interaction restart data.

/// Restart data cache for interaction containers
#[derive(Debug, Default)]
pub struct ContainerCache {
    /// Label identifying this contribution
    pub label: Option<String>,
    /// Opaque restart data that moves with the session to its worker.
    pub raw: Option<Box<dyn std::any::Any + Send>>,
}

impl Clone for ContainerCache {
    fn clone(&self) -> Self {
        Self {
            label: self.label.clone(),
            raw: None, // We can't clone dyn Any, so reset to None
        }
    }
}

impl ContainerCache {
    /// Create a new empty container cache
    pub fn new() -> Self {
        Self::default()
    }
}

/// Aggregated result metadata exposed by calculator-owned interactions.
#[derive(Debug, Clone, Default)]
pub struct InteractionResults {
    pub label: Option<String>,
    pub energy: Option<f64>,
    pub solvation_model: Option<String>,
    pub solvation_energy: Option<f64>,
    pub solvation_energy_elec: Option<f64>,
    pub solvation_energy_cds: Option<f64>,
    pub solvation_energy_cm5: Option<f64>,
    pub solvation_energy_shift: Option<f64>,
}

/// Child-cache payload stored inside a top-level interaction cache.
#[derive(Debug, Clone, Default)]
pub struct InteractionCacheList {
    pub list: Vec<ContainerCache>,
}
