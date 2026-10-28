use super::*;

/// Wait for queue completion without reading numerical state. Browser callers
/// suspend through JSPI so the completion callback can run on the worker.
impl WebGpuContext {
    pub(super) fn wait_submission(&self, submission: wgpu::SubmissionIndex) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(Duration::from_secs(30)),
                })
                .map_err(|error| Error::External(format!("wait for WebGPU submission: {error}")))?;
        }
        #[cfg(target_arch = "wasm32")]
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            let _ = submission;
            let ready = Arc::new(AtomicBool::new(false));
            let callback = Arc::clone(&ready);
            self.queue
                .on_submitted_work_done(move || callback.store(true, Ordering::Release));
            while !ready.load(Ordering::Acquire) {
                if let Some(reason) = self
                    .lost_reason
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone()
                {
                    return Err(Error::External(format!("WebGPU device lost: {reason}")));
                }
                crate::browser::yield_pending();
            }
        }
        Ok(())
    }
}
