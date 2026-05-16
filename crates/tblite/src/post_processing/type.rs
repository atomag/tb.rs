//! Post-processing container abstract base class
//!
//! Reference: tblite/src/tblite/post_processing/type.f90

use mctc::env::Real;

use crate::api::double_dictionary::DoubleDictionary;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::wavefunction::Wavefunction;
use mctc::io::Structure;

/// Abstract base trait for post-processing types
pub trait PostProcessingType {
    /// Get label/name of the post-processing type
    fn label(&self) -> &str;

    /// Get information about the post-processing type
    fn info(&self, _verbosity: i32, indent: &str) -> String {
        format!("{}{}", indent, self.label())
    }

    /// Compute post-processing results
    fn compute(
        &mut self,
        _mol: &Structure,
        _wfn: &Wavefunction,
        _cache_list: &mut [ContainerCache],
        _ctx: &mut Context,
        _prlevel: i32,
        _dict: &mut DoubleDictionary,
    ) -> crate::error::Result<()> {
        Ok(())
    }

    /// Print timing information
    fn print_timer(&mut self, _prlevel: i32, _ctx: &mut Context) {}
}

/// Timer for post-processing operations
#[derive(Debug, Default, Clone)]
pub struct PostProcessingTimer {
    entries: std::collections::HashMap<String, Real>,
}

impl PostProcessingTimer {
    /// Create a new timer
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a named timer (start timing) - no-op in this simplified implementation
    #[allow(dead_code)]
    pub fn push(&mut self, _name: &str) {
        // Timing not yet implemented
    }

    /// Pop the current timer (stop timing) - no-op in this simplified implementation
    #[allow(dead_code)]
    pub fn pop(&mut self) {
        // Timing not yet implemented
    }

    /// Get elapsed time for a named timer
    pub fn get(&self, name: &str) -> Real {
        self.entries.get(name).copied().unwrap_or(0.0)
    }

    /// Set time for a named timer
    #[allow(dead_code)]
    pub fn set(&mut self, name: &str, value: Real) {
        self.entries.insert(name.to_string(), value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct DummyPostProcessing {
        label: String,
    }

    impl PostProcessingType for DummyPostProcessing {
        fn label(&self) -> &str {
            &self.label
        }
    }

    #[test]
    fn test_post_processing_timer() {
        let timer = PostProcessingTimer::new();
        assert_eq!(timer.get("total"), 0.0);
    }

    #[test]
    fn test_dummy_post_processing() {
        let dummy = DummyPostProcessing {
            label: "test".to_string(),
        };
        assert_eq!(dummy.label(), "test");
        assert_eq!(dummy.info(0, "  "), "  test");
    }
}
