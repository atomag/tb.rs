//! Calculation context and error handling
//!
//! Reference: tblite/src/tblite/context/

// Context module - main context type with error handling and message passing
pub mod context;

// Re-export submodules
pub mod logger;
pub mod solver;
pub mod terminal;

// Public exports from submodules
pub use logger::{DefaultLogger, Logger, LoggerConfig};
pub use solver::{ElectronicSolver, SolverConfig, SolverFactory};
pub use terminal::{colorize, escape, Color, Terminal, TerminalConfig};

/// Calculation context for managing errors and warnings
pub use context::Context;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_context_creation() {
        let ctx = Context::new();
        assert!(!ctx.failed());
    }

    #[test]
    fn test_error_handling() {
        let mut ctx = Context::new();
        ctx.set_error("test");
        assert!(ctx.failed());
        assert_eq!(ctx.error_count(), 1);
    }
}
