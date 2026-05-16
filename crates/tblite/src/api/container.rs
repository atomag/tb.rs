//! Container-level wrappers for API interop.

use mctc::env::Real;
use std::fmt;

use crate::api::calculator::VpCalculator;
use crate::container::InteractionList;
use crate::context::Context;
use crate::external::field::ElectricField;
use crate::solvation::SolvationModelType;

/// Opaque API container handle.
pub struct VpContainer {
    /// Stored electric fields used by external callbacks.
    pub electric_fields: Vec<ElectricField>,
    /// Stored calculator interactions.
    pub interactions: InteractionList,
    /// Active solvation model type for reporting.
    pub solvation_model_type: Option<SolvationModelType>,
    /// Active solvation model label for reporting.
    pub solvation_model_label: Option<String>,
    /// Internal counter for optional metadata.
    pub version: usize,
    core: Context,
}

impl VpContainer {
    fn with_field(field: ElectricField) -> Self {
        let mut container = Self {
            electric_fields: vec![field],
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            version: 1,
            core: Context::new(),
        };
        let _ = container.core.warn("external field container initialized");
        container
    }

    pub(crate) fn with_interactions(
        interactions: Vec<Box<dyn crate::container::InteractionType>>,
        model_type: SolvationModelType,
        model_label: String,
    ) -> Self {
        let mut container = Self {
            electric_fields: Vec::new(),
            interactions: InteractionList::new(),
            solvation_model_type: Some(model_type),
            solvation_model_label: Some(model_label),
            version: 1,
            core: Context::new(),
        };
        for interaction in interactions {
            container.interactions.push(interaction);
        }
        container
    }

    /// Add an electric field to this container.
    pub fn push_field(&mut self, field: ElectricField) {
        self.electric_fields.push(field);
        self.version += 1;
        let _ = self
            .core
            .warn(format!("added electric field #{}", self.version));
    }

    /// Remove all fields from the container.
    pub fn clear(&mut self) {
        self.electric_fields.clear();
        self.interactions.clear();
        self.solvation_model_type = None;
        self.solvation_model_label = None;
        self.version = 0;
    }

    /// Number of calculator interactions stored in this container.
    pub fn interaction_count(&self) -> usize {
        self.interactions.len()
    }
}

impl Default for VpContainer {
    fn default() -> Self {
        Self {
            electric_fields: Vec::new(),
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            version: 0,
            core: Context::new(),
        }
    }
}

impl fmt::Debug for VpContainer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VpContainer")
            .field("electric_fields", &self.electric_fields)
            .field("interaction_count", &self.interaction_count())
            .field("solvation_model_type", &self.solvation_model_type)
            .field("solvation_model_label", &self.solvation_model_label)
            .field("version", &self.version)
            .finish()
    }
}

/// Delete a container handle.
pub fn delete_container_api(_container: VpContainer) {}

/// Construct an API container pre-populated with a constant electric field.
pub fn new_electric_field_api(direction: [Real; 3], strength: Real) -> VpContainer {
    VpContainer::with_field(ElectricField::new(direction, strength))
}

/// Push a translated container into an API calculator.
pub fn push_back_api(calculator: &mut VpCalculator, container: VpContainer) {
    calculator.push_container(container);
}
