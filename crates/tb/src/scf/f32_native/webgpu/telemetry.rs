use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WebGpuTelemetrySnapshot {
    pub device_requests: u64,
    pub pipeline_compilations: u64,
    pub submissions: u64,
    pub dispatches: u64,
    pub hard_waits: u64,
    pub upload_calls: u64,
    pub upload_bytes: u64,
    pub readback_calls: u64,
    pub readback_bytes: u64,
    pub staging_bytes: u64,
    pub staging_allocations: u64,
    pub staging_reuses: u64,
    pub encode_ns: u64,
    pub wait_ns: u64,
    pub decode_ns: u64,
}

pub(super) struct WebGpuTelemetry {
    enabled: bool,
    device_requests: AtomicU64,
    pipeline_compilations: AtomicU64,
    submissions: AtomicU64,
    dispatches: AtomicU64,
    hard_waits: AtomicU64,
    upload_calls: AtomicU64,
    upload_bytes: AtomicU64,
    readback_calls: AtomicU64,
    readback_bytes: AtomicU64,
    staging_bytes: AtomicU64,
    staging_allocations: AtomicU64,
    staging_reuses: AtomicU64,
    encode_ns: AtomicU64,
    wait_ns: AtomicU64,
    decode_ns: AtomicU64,
}

impl WebGpuTelemetry {
    pub(super) fn new(enabled: bool, device_requests: u64) -> Self {
        Self {
            enabled,
            device_requests: AtomicU64::new(device_requests),
            pipeline_compilations: AtomicU64::new(0),
            submissions: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            hard_waits: AtomicU64::new(0),
            upload_calls: AtomicU64::new(0),
            upload_bytes: AtomicU64::new(0),
            readback_calls: AtomicU64::new(0),
            readback_bytes: AtomicU64::new(0),
            staging_bytes: AtomicU64::new(0),
            staging_allocations: AtomicU64::new(0),
            staging_reuses: AtomicU64::new(0),
            encode_ns: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            decode_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(super) fn enabled(&self) -> bool {
        self.enabled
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

    pub(super) fn clear_device_requests(&self) {
        if self.enabled {
            self.device_requests.store(0, Ordering::Relaxed);
        }
    }

    pub(super) fn reset(&self) {
        if !self.enabled {
            return;
        }
        for counter in [
            &self.pipeline_compilations,
            &self.submissions,
            &self.dispatches,
            &self.hard_waits,
            &self.upload_calls,
            &self.upload_bytes,
            &self.readback_calls,
            &self.readback_bytes,
            &self.staging_bytes,
            &self.staging_allocations,
            &self.staging_reuses,
            &self.encode_ns,
            &self.wait_ns,
            &self.decode_ns,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }

    pub(super) fn snapshot(&self) -> WebGpuTelemetrySnapshot {
        if !self.enabled {
            return WebGpuTelemetrySnapshot::default();
        }
        WebGpuTelemetrySnapshot {
            device_requests: self.device_requests.load(Ordering::Relaxed),
            pipeline_compilations: self.pipeline_compilations.load(Ordering::Relaxed),
            submissions: self.submissions.load(Ordering::Relaxed),
            dispatches: self.dispatches.load(Ordering::Relaxed),
            hard_waits: self.hard_waits.load(Ordering::Relaxed),
            upload_calls: self.upload_calls.load(Ordering::Relaxed),
            upload_bytes: self.upload_bytes.load(Ordering::Relaxed),
            readback_calls: self.readback_calls.load(Ordering::Relaxed),
            readback_bytes: self.readback_bytes.load(Ordering::Relaxed),
            staging_bytes: self.staging_bytes.load(Ordering::Relaxed),
            staging_allocations: self.staging_allocations.load(Ordering::Relaxed),
            staging_reuses: self.staging_reuses.load(Ordering::Relaxed),
            encode_ns: self.encode_ns.load(Ordering::Relaxed),
            wait_ns: self.wait_ns.load(Ordering::Relaxed),
            decode_ns: self.decode_ns.load(Ordering::Relaxed),
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_telemetry_remains_zero() {
        let telemetry = WebGpuTelemetry::new(false, 1);
        telemetry.record_submission();
        telemetry.record_dispatch();
        telemetry.record_upload(64);
        telemetry.record_readback(128, 136);
        telemetry.record_hard_wait();
        assert_eq!(telemetry.snapshot(), WebGpuTelemetrySnapshot::default());
    }

    #[test]
    fn enabled_telemetry_records_and_resets_operation_counters() {
        let telemetry = WebGpuTelemetry::new(true, 1);
        telemetry.record_pipeline_compilation();
        telemetry.record_submission();
        telemetry.record_dispatch();
        telemetry.record_upload(64);
        telemetry.record_readback(128, 136);
        telemetry.record_staging_allocation();
        telemetry.record_staging_reuse();
        telemetry.record_hard_wait();
        let snapshot = telemetry.snapshot();
        assert_eq!(snapshot.device_requests, 1);
        assert_eq!(snapshot.pipeline_compilations, 1);
        assert_eq!(snapshot.submissions, 1);
        assert_eq!(snapshot.dispatches, 1);
        assert_eq!(snapshot.upload_calls, 1);
        assert_eq!(snapshot.upload_bytes, 64);
        assert_eq!(snapshot.readback_calls, 1);
        assert_eq!(snapshot.readback_bytes, 128);
        assert_eq!(snapshot.staging_bytes, 136);
        assert_eq!(snapshot.staging_allocations, 1);
        assert_eq!(snapshot.staging_reuses, 1);
        assert_eq!(snapshot.hard_waits, 1);

        telemetry.reset();
        let reset = telemetry.snapshot();
        assert_eq!(reset.device_requests, 1);
        assert_eq!(reset.pipeline_compilations, 0);
        assert_eq!(reset.submissions, 0);
        assert_eq!(reset.dispatches, 0);
        assert_eq!(reset.upload_calls, 0);
        assert_eq!(reset.readback_calls, 0);
        assert_eq!(reset.hard_waits, 0);

        telemetry.clear_device_requests();
        assert_eq!(telemetry.snapshot().device_requests, 0);
    }
}
