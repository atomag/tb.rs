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

// Keep the public snapshot and native atomic counters on the same field inventory.
macro_rules! webgpu_counter_fields {
    ($apply:ident) => {
        $apply! {
            device_initialization_ns => "Wall nanoseconds spent requesting the shared adapter/device and creating its first context.",
            pipeline_compilations => "Compute pipelines compiled by this context; cached pipelines are excluded.",
            buffer_allocations => "Explicit application GPU buffer creations, including readback buffers.",
            buffer_bytes => "Sum of Buffer::size() for explicit application GPU buffer creations, in bytes.",
            initialization_calls => "Mapped-at-creation buffer initialization writes.",
            initialization_bytes => "Host payload bytes written during buffer initialization, excluding padding.",
            submissions => "Queue submissions issued by this context.",
            dispatches => "Compute dispatches encoded by this context.",
            hard_waits => "Blocking host waits for GPU readback results.",
            upload_calls => "Subsequent host-to-device queue or staging-belt writes.",
            upload_bytes => "Subsequent host-to-device payload bytes, excluding initialization.",
            readback_calls => "Device-to-host readback operations.",
            readback_bytes => "Device-to-host payload bytes, excluding alignment padding.",
            staging_allocations => "New application readback staging buffers.",
            staging_reuses => "Readback requests served by an existing application staging buffer.",
            staging_bytes => "Cumulative bytes mapped for readbacks, including padding; this is traffic, not live capacity.",
            encode_ns => "Accumulated host command-encoding nanoseconds.",
            wait_ns => "Accumulated blocking readback-wait nanoseconds.",
            decode_ns => "Accumulated host readback-decoding nanoseconds."
        }
    };
}
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub(crate) use webgpu_counter_fields;

macro_rules! define_webgpu_snapshot {
    ($($field:ident => $doc:literal),+ $(,)?) => {
        /// WebGPU counters attributable to one calculation context.
        ///
        /// Values count API payloads and explicit application buffer creations.
        /// Driver-internal allocations, private `wgpu` upload-belt/queue staging
        /// allocations, and physical memory-bus traffic are outside this boundary.
        /// On unified-memory devices payload bytes still measure requested data
        /// movement. They do not imply an equal number of physical bus bytes.
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
        pub struct WebGpuTelemetrySnapshot {
            /// Shared native device requests initiated by this context.
            pub device_requests: u64,
            $(#[doc = $doc] pub $field: u64,)+
        }

        impl WebGpuTelemetrySnapshot {
            /// Compute a saturating delta between snapshots of the same context.
            ///
            /// Read snapshots at completed operation boundaries. Concurrent work
            /// can make counters represent slightly different instants.
            pub fn delta_since(self, earlier: Self) -> Self {
                Self {
                    device_requests: self.device_requests.saturating_sub(earlier.device_requests),
                    $($field: self.$field.saturating_sub(earlier.$field),)+
                }
            }

            #[cfg(feature = "webgpu")]
            pub(crate) fn added(self, other: Self) -> Self {
                Self {
                    device_requests: self.device_requests.saturating_add(other.device_requests),
                    $($field: self.$field.saturating_add(other.$field),)+
                }
            }
        }
    };
}
webgpu_counter_fields!(define_webgpu_snapshot);
