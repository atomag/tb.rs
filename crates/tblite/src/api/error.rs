//! Error wrappers for API compatibility.
//!
//! The public crate error type is already mapped to `crate::error::Error`.  This
//! module only mirrors the handle-oriented API shape used by the translated C
//! interface.

use crate::error::Error;
use crate::error::Result;

/// API-facing error handle.
#[derive(Debug, Clone)]
pub struct VpError {
    pub(crate) message: Option<String>,
}

impl Default for VpError {
    fn default() -> Self {
        Self::new()
    }
}

impl VpError {
    /// Create an empty error handle.
    pub fn new() -> Self {
        Self { message: None }
    }

    /// Consume this handle and recover the inner message.
    pub fn into_inner(self) -> Option<String> {
        self.message
    }
}

/// Create a fresh error handle.
pub fn new_error_api() -> VpError {
    VpError::new()
}

/// Overwrite the stored message for this handle.
pub fn set_error_api(handle: &mut VpError, message: impl Into<String>) {
    handle.message = Some(message.into());
}

/// Clear the stored message for this handle.
pub fn clear_error_api(handle: &mut VpError) {
    handle.message = None;
}

/// Read the current message without consuming the handle.
pub fn get_error_api(handle: &VpError) -> Option<&str> {
    handle.message.as_deref()
}

/// Convert a core error into an API error handle.
pub fn set_core_error(handle: &mut VpError, error: Error) {
    handle.message = Some(error.to_string());
}

/// Whether the handle is free of errors.
pub fn check_error_api(handle: &VpError) -> bool {
    handle.message.is_none()
}

/// Delete an API error handle and consume it.
pub fn delete_error_api(_handle: VpError) {}

/// Extract a message from `Result`, copying it into an existing handle.
pub fn try_update_handle<T>(handle: &mut VpError, result: &Result<T>) {
    if let Err(err) = result {
        handle.message = Some(err.to_string());
    } else {
        handle.message = None;
    }
}
