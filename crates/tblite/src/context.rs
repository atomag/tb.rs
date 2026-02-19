//! Calculation context and error handling
//!
//! Reference: tblite/src/tblite/context.f90

use crate::error::{Error, Warning};

/// Calculation context for managing errors and warnings
#[derive(Debug, Clone)]
pub struct Context {
    /// Accumulated warnings
    warnings: Vec<Warning>,
    /// Maximum number of warnings before fatal
    max_warnings: usize,
    /// Whether to stop on first error
    stop_on_error: bool,
    /// Debug level
    debug_level: usize,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            warnings: Vec::new(),
            max_warnings: 100,
            stop_on_error: true,
            debug_level: 0,
        }
    }
}

impl Context {
    /// Create a new context
    pub fn new() -> Self {
        Self::default()
    }

    /// Set maximum number of warnings
    pub fn with_max_warnings(mut self, max: usize) -> Self {
        self.max_warnings = max;
        self
    }

    /// Set stop on error behavior
    pub fn with_stop_on_error(mut self, stop: bool) -> Self {
        self.stop_on_error = stop;
        self
    }

    /// Set debug level
    pub fn with_debug_level(mut self, level: usize) -> Self {
        self.debug_level = level;
        self
    }

    /// Add a warning
    pub fn warn(&mut self, message: impl Into<String>) {
        self.warnings.push(Warning::new(message));
    }

    /// Get all warnings
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// Check if there are any warnings
    pub fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }

    /// Clear all warnings
    pub fn clear_warnings(&mut self) {
        self.warnings.clear();
    }

    /// Check if warning limit is reached
    pub fn warning_limit_reached(&self) -> bool {
        self.warnings.len() >= self.max_warnings
    }

    /// Handle an error based on context settings
    pub fn handle_error<T>(&self, error: Error) -> crate::error::Result<T> {
        if self.stop_on_error {
            Err(error)
        } else {
            // Log error and continue
            eprintln!("Error (continuing): {}", error);
            Err(error)
        }
    }
}

/// Thread-local context storage
pub mod thread_local {
    use super::Context;
    use std::cell::RefCell;

    thread_local! {
        static CONTEXT: RefCell<Context> = RefCell::new(Context::new());
    }

    /// Get the thread-local context
    pub fn with_context<F, R>(f: F) -> R
    where
        F: FnOnce(&mut Context) -> R,
    {
        CONTEXT.with(|ctx| f(&mut *ctx.borrow_mut()))
    }
}
