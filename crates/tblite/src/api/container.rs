//! Container-level wrappers for API interop.

use mctc::env::Real;

use crate::context::Context;
use crate::external::field::ElectricField;

/// Opaque API container handle.
#[derive(Debug, Default, Clone)]
pub struct VpContainer {
    /// Stored electric fields used by external callbacks.
    pub electric_fields: Vec<ElectricField>,
    /// Internal counter for optional metadata.
    pub version: usize,
    core: Context,
}

impl VpContainer {
    fn with_field(field: ElectricField) -> Self {
        let mut container = Self {
            electric_fields: vec![field],
            version: 1,
            core: Context::new(),
        };
        let _ = container.core.warn("external field container initialized");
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
        self.version = 0;
    }
}

/// Delete a container handle.
pub fn delete_container_api(_container: VpContainer) {}

/// Construct an API container pre-populated with a constant electric field.
pub fn new_electric_field_api(direction: [Real; 3], strength: Real) -> VpContainer {
    VpContainer::with_field(ElectricField::new(direction, strength))
}
