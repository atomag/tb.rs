use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

pub(crate) use crate::diagnostics::WebGpuTelemetrySnapshot;

macro_rules! define_telemetry_counters {
    ($($field:ident => $doc:literal),+ $(,)?) => {
        pub(super) struct WebGpuTelemetry {
            enabled: bool,
            initial_device_requests: u64,
            device_requests: AtomicU64,
            completed: Mutex<WebGpuTelemetrySnapshot>,
            $($field: AtomicU64,)+
        }

        impl WebGpuTelemetry {
            pub(super) fn new(enabled: bool, device_requests: u64) -> Self {
                Self {
                    enabled,
                    initial_device_requests: device_requests,
                    device_requests: AtomicU64::new(device_requests),
                    completed: Mutex::new(WebGpuTelemetrySnapshot::default()),
                    $($field: AtomicU64::new(0),)+
                }
            }

            // Preserve counts across SCF epochs. Atomic swaps avoid losing a
            // completed readback increment while an epoch is being archived.
            #[cfg(test)]
            pub(super) fn reset(&self) {
                if !self.enabled { return; }
                let mut completed = self.completed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let epoch = WebGpuTelemetrySnapshot {
                    device_requests: 0,
                    $($field: self.$field.swap(0, Ordering::Relaxed),)+
                };
                *completed = completed.added(epoch);
            }

            pub(super) fn snapshot(&self) -> WebGpuTelemetrySnapshot {
                if !self.enabled { return WebGpuTelemetrySnapshot::default(); }
                WebGpuTelemetrySnapshot {
                    device_requests: self.device_requests.load(Ordering::Relaxed),
                    $($field: self.$field.load(Ordering::Relaxed),)+
                }
            }

            pub(super) fn lifetime_snapshot(&self) -> Option<WebGpuTelemetrySnapshot> {
                if !self.enabled { return None; }
                let completed = self.completed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut result = completed.added(self.snapshot());
                result.device_requests = self.initial_device_requests;
                Some(result)
            }
        }
    };
}
crate::diagnostics::webgpu_counter_fields!(define_telemetry_counters);

impl WebGpuTelemetry {
    #[inline]
    pub(super) fn record_device_initialization(&self, duration: Duration) {
        self.increment(&self.device_initialization_ns, duration_to_ns(duration));
    }

    #[inline]
    pub(super) fn record_buffer_allocation(&self, bytes: u64) {
        self.increment(&self.buffer_allocations, 1);
        self.increment(&self.buffer_bytes, bytes);
    }

    #[inline]
    pub(super) fn record_initialization(&self, bytes: usize) {
        self.increment(&self.initialization_calls, 1);
        self.increment(&self.initialization_bytes, bytes as u64);
    }

    #[inline]
    pub(super) fn record_pipeline_compilation(&self) {
        self.increment(&self.pipeline_compilations, 1);
    }
    #[inline]
    pub(super) fn record_submission(&self) {
        self.increment(&self.submissions, 1);
    }
    #[inline]
    pub(super) fn record_dispatch(&self) {
        self.increment(&self.dispatches, 1);
    }
    #[inline]
    pub(super) fn record_hard_wait(&self) {
        self.increment(&self.hard_waits, 1);
    }
    #[inline]
    pub(super) fn record_upload(&self, bytes: usize) {
        self.increment(&self.upload_calls, 1);
        self.increment(&self.upload_bytes, bytes as u64);
    }
    #[inline]
    pub(super) fn record_readback(&self, payload_bytes: usize, staging_bytes: usize) {
        self.increment(&self.readback_calls, 1);
        self.increment(&self.readback_bytes, payload_bytes as u64);
        self.increment(&self.staging_bytes, staging_bytes as u64);
    }
    #[inline]
    pub(super) fn record_staging_allocation(&self) {
        self.increment(&self.staging_allocations, 1);
    }
    #[inline]
    pub(super) fn record_staging_reuse(&self) {
        self.increment(&self.staging_reuses, 1);
    }
    #[inline]
    pub(super) fn record_encode_time(&self, duration: Duration) {
        self.increment(&self.encode_ns, duration_to_ns(duration));
    }
    #[inline]
    pub(super) fn record_wait_time(&self, duration: Duration) {
        self.increment(&self.wait_ns, duration_to_ns(duration));
    }
    #[inline]
    pub(super) fn record_decode_time(&self, duration: Duration) {
        self.increment(&self.decode_ns, duration_to_ns(duration));
    }

    #[inline]
    fn increment(&self, counter: &AtomicU64, value: u64) {
        if self.enabled {
            counter.fetch_add(value, Ordering::Relaxed);
        }
    }
}

#[inline]
fn duration_to_ns(duration: Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

