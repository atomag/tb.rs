//! Logger for displaying strings
//!
//! Reference: tblite/src/tblite/context/logger.f90

use crate::error::Result;

/// Logger trait for displaying strings
pub trait Logger {
    /// Entry point for displaying a string in the logger
    fn message(&mut self, msg: &str) -> Result<()>;
}

/// Default logger implementation that writes to stdout
#[derive(Debug, Clone, Default)]
pub struct DefaultLogger {
    /// Verbosity level (higher = more verbose)
    pub verbosity: usize,
    /// Output unit (file handle equivalent)
    pub unit: u32,
    /// Prefix for each line
    pub prefix: String,
}

impl DefaultLogger {
    /// Create a new default logger
    pub fn new() -> Self {
        Self {
            verbosity: 1,
            unit: 6, // stdout in Fortran
            prefix: String::new(),
        }
    }

    /// Create a logger with a custom prefix
    pub fn with_prefix(prefix: impl Into<String>) -> Self {
        Self {
            verbosity: 1,
            unit: 6,
            prefix: prefix.into(),
        }
    }

    /// Set the verbosity level
    pub fn with_verbosity(mut self, verbosity: usize) -> Self {
        self.verbosity = verbosity;
        self
    }

    /// Write a header to the logger
    pub fn write_header(&self, title: &str) -> Result<()> {
        if self.verbosity > 0 {
            let separator = "=".repeat(60);
            println!("{}", separator);
            println!("{} {}", self.prefix, title);
            println!("{}", separator);
        }
        Ok(())
    }

    /// Write a timestamp to the logger
    pub fn write_timestamp(&self, label: &str) -> Result<()> {
        if self.verbosity > 0 {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs();
            println!("{} [{}] {}", self.prefix, label, now);
        }
        Ok(())
    }
}

impl Logger for DefaultLogger {
    fn message(&mut self, msg: &str) -> Result<()> {
        if self.verbosity > 0 {
            println!("{}{}", self.prefix, msg);
        }
        Ok(())
    }
}

impl Logger for Box<dyn Logger + Send> {
    fn message(&mut self, msg: &str) -> Result<()> {
        (**self).message(msg)
    }
}

/// Logger configuration for creating loggers
#[derive(Debug, Clone)]
pub struct LoggerConfig {
    pub verbosity: usize,
    pub output_unit: u32,
    pub prefix: String,
}

impl Default for LoggerConfig {
    fn default() -> Self {
        Self {
            verbosity: 1,
            output_unit: 6,
            prefix: String::new(),
        }
    }
}

impl LoggerConfig {
    /// Create a new logger configuration
    pub fn new() -> Self {
        Self::default()
    }

    /// Set verbosity level
    pub fn with_verbosity(mut self, verbosity: usize) -> Self {
        self.verbosity = verbosity;
        self
    }

    /// Set output unit
    pub fn with_output_unit(mut self, unit: u32) -> Self {
        self.output_unit = unit;
        self
    }

    /// Set prefix
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Build a logger from this configuration
    pub fn build(&self) -> DefaultLogger {
        DefaultLogger {
            verbosity: self.verbosity,
            unit: self.output_unit,
            prefix: self.prefix.clone(),
        }
    }
}

/// Dump log messages (equivalent to Fortran logger_dump)
pub fn logger_dump(logger: &mut dyn Logger, messages: &[&str]) -> Result<()> {
    for msg in messages {
        logger.message(msg)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_logger() {
        let logger = DefaultLogger::new();
        assert_eq!(logger.verbosity, 1);
        assert_eq!(logger.prefix, "");
    }

    #[test]
    fn test_logger_with_prefix() {
        let logger = DefaultLogger::with_prefix("[TEST]");
        assert_eq!(logger.prefix, "[TEST]");
    }

    #[test]
    fn test_logger_message() {
        let mut logger = DefaultLogger::new().with_verbosity(1);
        logger.message("Hello, world!").unwrap();
    }

    #[test]
    fn test_logger_silent() {
        let mut logger = DefaultLogger::new().with_verbosity(0);
        // Should not panic even though nothing is printed
        logger.message("This should not appear").unwrap();
    }

    #[test]
    fn test_logger_config() {
        let config = LoggerConfig::new()
            .with_verbosity(2)
            .with_prefix("[CONFIG]");
        let logger = config.build();
        assert_eq!(logger.verbosity, 2);
        assert_eq!(logger.prefix, "[CONFIG]");
    }

    #[test]
    fn test_logger_dump() {
        let mut logger = DefaultLogger::new().with_verbosity(1);
        let messages = vec!["Line 1", "Line 2", "Line 3"];
        logger_dump(&mut logger, &messages).unwrap();
    }
}
