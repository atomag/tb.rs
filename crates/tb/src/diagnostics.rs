//! Shared per-calculation diagnostic routing and WebGPU telemetry contracts.
#![deny(missing_docs)]
pub use tb_core::diagnostics::TraceSink;
pub(crate) use tb_core::diagnostics::{flag, var, var_os, with_trace_sink};
#[cfg(feature = "runtime-diagnostics")]
pub(crate) use tb_core::diagnostics::emit;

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
#[cfg(feature = "webgpu")]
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
