//! Descriptive dataset metadata. Enable the `provenance` feature to write these attributes.

#[cfg(not(feature = "std"))]
use alloc::{string::String, vec::Vec};

use crate::attribute::AttributeMessage;
use crate::type_builders::{AttrValue, build_attr_message};

// ---- Attribute name constants ----

/// Creator identifier (tool/user).
pub const ATTR_CREATOR: &str = "_provenance_creator";
/// ISO-8601 timestamp when the dataset was written.
pub const ATTR_TIMESTAMP: &str = "_provenance_timestamp";
/// Optional free-form description of the data source.
pub const ATTR_SOURCE: &str = "_provenance_source";

// ---- Provenance metadata builder ----

/// Collects provenance information to be stored as HDF5 attributes.
pub struct Provenance {
    pub creator: String,
    pub timestamp: String,
    pub source: Option<String>,
}

impl Provenance {
    /// Build descriptive dataset attributes.
    pub fn build_attrs(&self) -> Vec<AttributeMessage> {
        let mut attrs = Vec::with_capacity(3);
        let creator_val = AttrValue::String(self.creator.clone());
        attrs.push(build_attr_message(ATTR_CREATOR, &creator_val));
        let ts_val = AttrValue::String(self.timestamp.clone());
        attrs.push(build_attr_message(ATTR_TIMESTAMP, &ts_val));
        if let Some(ref src) = self.source {
            let src_val = AttrValue::String(src.clone());
            attrs.push(build_attr_message(ATTR_SOURCE, &src_val));
        }
        attrs
    }
}
