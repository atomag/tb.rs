//! Calculation context for error handling and message output
//!
//! Reference: tblite/src/tblite/context/type.F90

use std::fmt::{Debug, Formatter};

use ndarray::Array2;

use crate::error::Result;

use super::logger::Logger;
use super::solver::{ElectronicSolver, SolverFactory};
use super::terminal::Terminal;

/// Calculation context for storing and communicating with the environment
pub struct Context {
    /// Default output unit for this context
    unit: u32,
    /// Default verbosity for procedures using this context
    verbosity: usize,
    /// Stack containing the error messages of this context
    error_log: Vec<String>,
    /// Optional logger to be used for writing messages
    io: Option<Box<dyn Logger>>,
    /// Optional factory for creating electronic solvers
    solver: Option<Box<dyn SolverFactory>>,
    /// Color support for output
    terminal: Terminal,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            unit: 6, // stdout
            verbosity: 1,
            error_log: Vec::new(),
            io: None,
            solver: None,
            terminal: Terminal::new(false),
        }
    }
}

impl Context {
    /// Create a new calculation context
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new context with a custom output unit
    pub fn with_unit(mut self, unit: u32) -> Self {
        self.unit = unit;
        self
    }

    /// Create a new context with custom verbosity
    pub fn with_verbosity(mut self, verbosity: usize) -> Self {
        self.verbosity = verbosity;
        self
    }

    /// Get the output unit
    pub fn unit(&self) -> u32 {
        self.unit
    }

    /// Get the verbosity level
    pub fn verbosity(&self) -> usize {
        self.verbosity
    }

    /// Set the logger for message output
    pub fn set_logger(&mut self, logger: Box<dyn Logger>) {
        self.io = Some(logger);
    }

    /// Check if a logger is set
    pub fn has_logger(&self) -> bool {
        self.io.is_some()
    }

    /// Set the solver factory
    pub fn set_solver(&mut self, solver: Box<dyn SolverFactory>) {
        self.solver = Some(solver);
    }

    /// Check if a solver is set
    pub fn has_solver(&self) -> bool {
        self.solver.is_some()
    }

    /// Get reference to terminal
    pub fn terminal(&self) -> &Terminal {
        &self.terminal
    }

    /// Get mutable reference to terminal
    pub fn terminal_mut(&mut self) -> &mut Terminal {
        &mut self.terminal
    }

    /// Write a message to the output
    pub fn message(&mut self, msg: &str) -> Result<()> {
        if let Some(ref mut io) = self.io {
            io.message(msg)?;
        } else {
            // Default: write to stdout
            println!("{}", msg);
        }
        Ok(())
    }

    /// Write a message with terminal color support
    pub fn colored_message(&mut self, msg: &str, color: super::terminal::Color) -> Result<()> {
        let colored = super::terminal::colorize(msg, color);
        self.message(&colored)
    }

    /// Push an error message to the context
    pub fn set_error(&mut self, error: impl Into<String>) {
        self.error_log.push(error.into());
    }

    /// Push an error message from a format string
    pub fn set_error_fmt(&mut self, error: String) {
        self.error_log.push(error);
    }

    /// Pop an error message from the context
    pub fn get_error(&mut self) -> Option<String> {
        self.error_log.pop()
    }

    /// Peek at the most recent error without removing it
    pub fn peek_error(&self) -> Option<&String> {
        self.error_log.last()
    }

    /// Query the context for errors
    pub fn failed(&self) -> bool {
        !self.error_log.is_empty()
    }

    /// Get the number of errors in the log
    pub fn error_count(&self) -> usize {
        self.error_log.len()
    }

    /// Clear all errors from the context
    pub fn clear_errors(&mut self) {
        self.error_log.clear();
    }

    /// Get all errors as a slice
    pub fn errors(&self) -> &[String] {
        &self.error_log
    }

    /// Create electronic solver instance
    pub fn new_solver(
        &mut self,
        overlap: &Array2<f64>,
        nel: &[f64],
        kt: f64,
    ) -> Result<Box<dyn ElectronicSolver>> {
        if let Some(ref mut solver_factory) = self.solver {
            solver_factory.new_solver(overlap, nel, kt)
        } else {
            // Return an error if no solver factory is configured
            Err(crate::error::Error::External(
                "No solver factory configured".into(),
            ))
        }
    }

    /// Delete an electronic solver instance
    pub fn delete_solver(&mut self, solver: Box<dyn ElectronicSolver>) {
        if let Some(ref mut solver_factory) = self.solver {
            solver_factory.delete_solver(solver);
        }
    }

    /// Check if the context is in debug mode
    pub fn is_debug(&self) -> bool {
        self.verbosity > 1
    }

    /// Conditionally print debug message
    pub fn debug(&mut self, msg: &str) -> Result<()> {
        if self.is_debug() {
            self.message(msg)?;
        }
        Ok(())
    }

    /// Write a warning message to the output
    pub fn warn(&mut self, msg: impl AsRef<str>) -> Result<()> {
        self.message(msg.as_ref())
    }

    /// Create a new context with a custom debug level
    pub fn with_debug_level(mut self, level: usize) -> Self {
        self.verbosity = level;
        self
    }

    /// Check if the warning limit has been reached
    pub fn warning_limit_reached(&self) -> bool {
        false
    }
}

impl Debug for Context {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("unit", &self.unit)
            .field("verbosity", &self.verbosity)
            .field("error_count", &self.error_log.len())
            .field("has_logger", &self.io.is_some())
            .field("has_solver", &self.solver.is_some())
            .finish()
    }
}

impl Clone for Context {
    fn clone(&self) -> Self {
        Self {
            unit: self.unit,
            verbosity: self.verbosity,
            error_log: self.error_log.clone(),
            io: None,     // Cannot clone trait objects
            solver: None, // Cannot clone trait objects
            terminal: self.terminal.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::logger::DefaultLogger;

    #[test]
    fn test_context_default() {
        let ctx = Context::new();
        assert!(!ctx.failed());
        assert_eq!(ctx.error_count(), 0);
    }

    #[test]
    fn test_set_and_get_error() {
        let mut ctx = Context::new();
        ctx.set_error("test error");
        assert!(ctx.failed());
        assert_eq!(ctx.error_count(), 1);

        let err = ctx.get_error();
        assert!(err.is_some());
        assert!(!ctx.failed());
    }

    #[test]
    fn test_message() {
        let mut ctx = Context::new();
        ctx.set_logger(Box::new(DefaultLogger::new()));
        ctx.message("test message").unwrap();
    }

    #[test]
    fn test_context_with_options() {
        let ctx = Context::new().with_unit(6).with_verbosity(2);
        assert_eq!(ctx.unit(), 6);
        assert_eq!(ctx.verbosity(), 2);
    }

    #[test]
    fn test_failed() {
        let mut ctx = Context::new();
        assert!(!ctx.failed());

        ctx.set_error("error");
        assert!(ctx.failed());

        ctx.clear_errors();
        assert!(!ctx.failed());
    }

    #[test]
    fn test_context_debug() {
        let ctx = Context::new();
        let debug = format!("{:?}", ctx);
        assert!(debug.contains("Context"));
    }
}
