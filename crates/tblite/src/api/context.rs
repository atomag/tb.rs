//! Context wrappers for API compatibility.
//!
//! The Fortran-side API exposes a mutable context object and stores transient
//! errors/warnings.  This module provides a small, safe Rust facade so other
//! wrapper modules can share the same shape without requiring raw pointers.

use crate::context::Context as CoreContext;
use crate::error::Error;

/// API-visible context handle.
#[derive(Debug, Clone)]
pub struct VpContext {
    pub(crate) core: CoreContext,
    logger: Option<String>,
    color_enabled: bool,
    last_error: Option<String>,
}

impl Default for VpContext {
    fn default() -> Self {
        Self {
            core: CoreContext::new(),
            logger: None,
            color_enabled: false,
            last_error: None,
        }
    }
}

impl VpContext {
    fn set_error(&mut self, message: impl Into<String>) {
        self.last_error = Some(message.into());
        self.core
            .warn(self.last_error.clone().unwrap_or_default())
            .ok();
    }
}

/// Create a new API context.
pub fn new_context_api() -> VpContext {
    VpContext::default()
}

/// Enable/disable ANSI color output for diagnostics.
pub fn set_context_color_api(context: &mut VpContext, enable: bool) {
    context.color_enabled = enable;
}

/// Configure an optional logger name for the context.
pub fn set_context_logger_api(context: &mut VpContext, logger: impl Into<String>) {
    context.logger = Some(logger.into());
}

/// Set the verbosity level of messages produced for this context.
pub fn set_context_verbosity_api(context: &mut VpContext, level: usize) {
    context.core = context.core.clone().with_debug_level(level);
}

/// Read and clear the latest error message, if present.
pub fn get_context_error_api(context: &mut VpContext) -> Option<String> {
    context.last_error.take()
}

/// Check if the context is still in a healthy state.
pub fn check_context_api(context: &VpContext) -> bool {
    if context.last_error.is_some() {
        return false;
    }
    !context.core.warning_limit_reached()
}

/// Return the configured logger name, if any.
pub fn get_context_logger_api(context: &VpContext) -> Option<&str> {
    context.logger.as_deref()
}

/// Return whether colorized output is enabled.
pub fn get_context_color_api(context: &VpContext) -> bool {
    context.color_enabled
}

/// Delete a context handle and consume it.
pub fn delete_context_api(_context: VpContext) {}

pub(crate) fn attach_error(context: &mut VpContext, error: Error) {
    context.set_error(error.to_string());
}
