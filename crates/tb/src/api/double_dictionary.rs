//! Simple string→f64 dictionary used by compatibility layers.

use std::collections::BTreeMap;

/// Small dictionary helper for post-processing values.
#[derive(Debug, Clone, Default)]
pub struct DoubleDictionary {
    values: BTreeMap<String, f64>,
}

impl DoubleDictionary {
    /// Create a new empty dictionary.
    pub fn new() -> Self {
        Self {
            values: BTreeMap::new(),
        }
    }

    /// Insert a key/value pair.
    pub fn insert<S: Into<String>>(&mut self, key: S, value: f64) {
        self.values.insert(key.into(), value);
    }

    /// Remove and return a stored value.
    pub fn remove(&mut self, key: &str) -> Option<f64> {
        self.values.remove(key)
    }

    /// Borrow a value by key.
    pub fn get(&self, key: &str) -> Option<f64> {
        self.values.get(key).copied()
    }

    /// Borrow all values.
    pub fn as_slice(&self) -> &BTreeMap<String, f64> {
        &self.values
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether this dictionary is empty.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Iterate over key/value pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &f64)> {
        self.values.iter().map(|(k, v)| (k.as_str(), v))
    }
}
