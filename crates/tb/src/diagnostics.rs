//! Per-calculation runtime diagnostic routing.
//!
//! [`TraceSink`] is the public selection contract. Formatting and environment
//! lookup helpers remain crate-private implementation details.

#![deny(missing_docs)]

use std::fmt;

/// Destination for runtime diagnostic traces produced by one calculation.
///
/// The `runtime-diagnostics` feature controls whether trace formatting exists in
/// the compiled library. With that feature disabled, all trace-emission macros
/// are erased before type checking their arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TraceSink {
    /// Preserve the historical diagnostic destination.
    #[default]
    Stderr,
    /// Suppress diagnostic output for this calculation even when diagnostic
    /// environment flags are present.
    Disabled,
}

#[cfg(feature = "runtime-diagnostics")]
thread_local! {
    static ACTIVE_TRACE_SINK: std::cell::Cell<TraceSink> =
        const { std::cell::Cell::new(TraceSink::Stderr) };
}

/// Execute one calculation with an explicit diagnostic sink.
#[inline]
pub(crate) fn with_trace_sink<T>(sink: TraceSink, f: impl FnOnce() -> T) -> T {
    #[cfg(feature = "runtime-diagnostics")]
    {
        ACTIVE_TRACE_SINK.with(|slot| {
            struct Reset<'a> {
                slot: &'a std::cell::Cell<TraceSink>,
                previous: TraceSink,
            }
            impl Drop for Reset<'_> {
                fn drop(&mut self) {
                    self.slot.set(self.previous);
                }
            }

            let previous = slot.replace(sink);
            let _reset = Reset { slot, previous };
            f()
        })
    }
    #[cfg(not(feature = "runtime-diagnostics"))]
    {
        let _ = sink;
        f()
    }
}

/// Emit a diagnostic line through the active per-calculation sink.
#[cfg(feature = "runtime-diagnostics")]
#[inline]
pub(crate) fn emit(args: fmt::Arguments<'_>) {
    ACTIVE_TRACE_SINK.with(|slot| {
        if matches!(slot.get(), TraceSink::Stderr) {
            std::eprintln!("{args}");
        }
    });
}

/// Centralized environment lookup for legacy diagnostic flags.
#[inline]
pub(crate) fn var(name: &str) -> Result<String, std::env::VarError> {
    #[cfg(feature = "runtime-diagnostics")]
    {
        std::env::var(name)
    }
    #[cfg(not(feature = "runtime-diagnostics"))]
    {
        let _ = name;
        Err(std::env::VarError::NotPresent)
    }
}

/// Centralized OS-string environment lookup for legacy diagnostic flags.
#[inline]
pub(crate) fn var_os(name: &str) -> Option<std::ffi::OsString> {
    #[cfg(feature = "runtime-diagnostics")]
    {
        std::env::var_os(name)
    }
    #[cfg(not(feature = "runtime-diagnostics"))]
    {
        let _ = name;
        None
    }
}

/// Parse the conventional truthy/falsy legacy diagnostic flag values.
#[inline]
pub(crate) fn flag(name: &str) -> bool {
    var(name)
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            !(value.is_empty()
                || value == "0"
                || value == "false"
                || value == "off"
                || value == "no")
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_trace_sink_scope_restores_previous_sink() {
        #[cfg(feature = "runtime-diagnostics")]
        ACTIVE_TRACE_SINK.with(|slot| {
            assert_eq!(slot.get(), TraceSink::Stderr);
            with_trace_sink(TraceSink::Disabled, || {
                assert_eq!(slot.get(), TraceSink::Disabled);
                with_trace_sink(TraceSink::Stderr, || {
                    assert_eq!(slot.get(), TraceSink::Stderr);
                });
                assert_eq!(slot.get(), TraceSink::Disabled);
            });
            assert_eq!(slot.get(), TraceSink::Stderr);
        });
    }
}

/// Cumulative native-WebGPU command, transfer, and synchronization counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WebGpuTelemetrySnapshot {
    /// Queue submissions issued by the context.
    pub submissions: u64,
    /// Compute dispatches encoded by the context.
    pub dispatches: u64,
    /// Blocking host waits for mapped GPU results.
    pub hard_waits: u64,
    /// Host-to-device queue writes.
    pub upload_calls: u64,
    /// Host-to-device payload bytes.
    pub upload_bytes: u64,
    /// Device-to-host readback operations.
    pub readback_calls: u64,
    /// Device-to-host payload bytes before alignment padding.
    pub readback_bytes: u64,
    /// Temporary or ring staging slots acquired for readback.
    pub staging_allocations: u64,
    /// Mapped staging bytes including alignment padding.
    pub staging_bytes: u64,
    /// Readbacks whose payload equals one or more complete AO matrices.
    pub matrix_readbacks: u64,
}

impl WebGpuTelemetrySnapshot {
    /// Return the saturating counter delta from an earlier snapshot.
    pub fn delta_since(self, earlier: Self) -> Self {
        Self {
            submissions: self.submissions.saturating_sub(earlier.submissions),
            dispatches: self.dispatches.saturating_sub(earlier.dispatches),
            hard_waits: self.hard_waits.saturating_sub(earlier.hard_waits),
            upload_calls: self.upload_calls.saturating_sub(earlier.upload_calls),
            upload_bytes: self.upload_bytes.saturating_sub(earlier.upload_bytes),
            readback_calls: self.readback_calls.saturating_sub(earlier.readback_calls),
            readback_bytes: self.readback_bytes.saturating_sub(earlier.readback_bytes),
            staging_allocations: self
                .staging_allocations
                .saturating_sub(earlier.staging_allocations),
            staging_bytes: self.staging_bytes.saturating_sub(earlier.staging_bytes),
            matrix_readbacks: self
                .matrix_readbacks
                .saturating_sub(earlier.matrix_readbacks),
        }
    }
}

fn last_webgpu_scf_telemetry() -> &'static std::sync::Mutex<Option<WebGpuTelemetrySnapshot>> {
    static LAST: std::sync::OnceLock<std::sync::Mutex<Option<WebGpuTelemetrySnapshot>>> =
        std::sync::OnceLock::new();
    LAST.get_or_init(|| std::sync::Mutex::new(None))
}

pub(crate) fn record_last_webgpu_scf_telemetry(snapshot: WebGpuTelemetrySnapshot) {
    *last_webgpu_scf_telemetry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(snapshot);
}

/// Take the most recently completed g-xTB SCF WebGPU telemetry record.
///
/// The value is consumed by this call. `None` means no instrumented WebGPU SCF
/// has completed on this process since the previous call.
#[doc(hidden)]
pub fn take_last_webgpu_scf_telemetry() -> Option<WebGpuTelemetrySnapshot> {
    last_webgpu_scf_telemetry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take()
}
