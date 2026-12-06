//! Non-blocking producer admission and bounded ownership for background writes.

use crate::{invalid, Result};
use serde::{Deserialize, Serialize};
use std::{
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, SyncSender, TrySendError},
        Arc, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Overflow {
    #[default]
    Error,
    Skip,
    Latest,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub every_steps: u64,
    pub every_seconds: Option<f64>,
    pub batch_frames: usize,
    pub flush_every_seconds: f64,
    pub queue_frames: usize,
    pub queue_bytes: usize,
    pub overflow: Overflow,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            every_steps: 1,
            every_seconds: None,
            batch_frames: 32,
            flush_every_seconds: 1.,
            queue_frames: 128,
            queue_bytes: 64 * 1024 * 1024,
            overflow: Overflow::Error,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<()> {
        if self.every_steps == 0
            || self.batch_frames == 0
            || self.queue_frames == 0
            || self.queue_bytes == 0
            || self.batch_frames > self.queue_frames
            || !self.flush_every_seconds.is_finite()
            || self.flush_every_seconds <= 0.
            || Duration::try_from_secs_f64(self.flush_every_seconds).is_err()
            || self
                .every_seconds
                .is_some_and(|v| !v.is_finite() || v <= 0.)
        {
            return Err(invalid(
                "invalid output intervals, batch size, or queue bounds",
            ));
        }
        Ok(())
    }
}

pub struct Schedule {
    settings: Settings,
    last: Instant,
}
impl Schedule {
    pub fn new(settings: Settings) -> Result<Self> {
        settings.validate()?;
        Ok(Self {
            settings,
            last: Instant::now(),
        })
    }
    pub fn due(&mut self, step: u64) -> bool {
        let due = step % self.settings.every_steps == 0
            || self
                .settings
                .every_seconds
                .is_some_and(|v| self.last.elapsed().as_secs_f64() >= v);
        if due {
            self.last = Instant::now();
        }
        due
    }
}

pub trait Sink<T>: Send + 'static {
    fn write_batch(&mut self, items: &[T]) -> Result<()>;
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
    fn close(&mut self) -> Result<()> {
        self.flush()
    }
}

#[derive(Default)]
struct Counters {
    submitted: AtomicU64,
    written: AtomicU64,
    skipped: AtomicU64,
    coalesced: AtomicU64,
    pending: AtomicUsize,
    peak: AtomicUsize,
    frames: AtomicUsize,
}

#[derive(Debug, Serialize)]
pub struct Statistics {
    pub submitted: u64,
    pub written: u64,
    pub skipped: u64,
    pub coalesced: u64,
    pub pending_bytes: usize,
    pub peak_pending_bytes: usize,
    pub pending_frames: usize,
    pub failed: bool,
}

struct Permit {
    bytes: usize,
    counters: Arc<Counters>,
}
impl Drop for Permit {
    fn drop(&mut self) {
        self.counters
            .pending
            .fetch_sub(self.bytes, Ordering::AcqRel);
        self.counters.frames.fetch_sub(1, Ordering::AcqRel);
    }
}
struct Item<T> {
    value: T,
    permit: Permit,
}
enum Command<T> {
    Item(Item<T>),
    Wake,
    Flush(mpsc::Sender<std::result::Result<(), String>>),
}

pub struct Background<T: Send + 'static> {
    sender: Option<SyncSender<Command<T>>>,
    latest: Arc<Mutex<Option<Item<T>>>>,
    counters: Arc<Counters>,
    error: Arc<Mutex<Option<String>>>,
    thread: Option<JoinHandle<()>>,
    settings: Settings,
}

// Keep bounded atomic updates available on the package's supported Rust versions.
fn update_count(
    counter: &AtomicUsize,
    mut update: impl FnMut(usize) -> Option<usize>,
) -> Option<usize> {
    let mut old = counter.load(Ordering::Relaxed);
    loop {
        let new = update(old)?;
        match counter.compare_exchange_weak(old, new, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return Some(old),
            Err(current) => old = current,
        }
    }
}

fn reserve(counters: &Counters, bytes: usize, credit: usize, limit: usize) -> bool {
    let result = update_count(&counters.pending, |old| {
        old.checked_sub(credit)
            .and_then(|n| n.checked_add(bytes))
            .filter(|&n| n <= limit)
    });
    if let Some(old) = result {
        counters
            .peak
            .fetch_max(old - credit + bytes, Ordering::Relaxed);
        true
    } else {
        false
    }
}

impl<T: Send + 'static> Background<T> {
    pub fn new<S: Sink<T>>(mut sink: S, settings: Settings) -> Result<Self> {
        settings.validate()?;
        if cfg!(target_arch = "wasm32") {
            return Err(invalid("background file writing requires a native thread; browser storage needs its worker adapter"));
        }
        let (sender, receiver) = mpsc::sync_channel(settings.queue_frames);
        let latest = Arc::new(Mutex::new(None::<Item<T>>));
        let counters = Arc::new(Counters::default());
        let error = Arc::new(Mutex::new(None));
        let (worker_latest, worker_counters, worker_error, worker_settings) = (
            latest.clone(),
            counters.clone(),
            error.clone(),
            settings.clone(),
        );
        let thread = std::thread::Builder::new()
            .name("atomio-writer".into())
            .spawn(move || {
                let mut batch: Vec<Item<T>> = Vec::new();
                let mut last_flush = Instant::now();
                let write = |batch: &mut Vec<Item<T>>, sink: &mut S| -> Result<()> {
                    if batch.is_empty() {
                        return Ok(());
                    }
                    let owned = std::mem::take(batch);
                    let (values, permits): (Vec<T>, Vec<Permit>) = owned
                        .into_iter()
                        .map(|item| (item.value, item.permit))
                        .unzip();
                    let result = sink.write_batch(&values).and_then(|_| sink.flush());
                    if result.is_ok() {
                        worker_counters
                            .written
                            .fetch_add(values.len() as u64, Ordering::Relaxed);
                    }
                    drop(values);
                    drop(permits);
                    result
                };
                let result = (|| -> Result<()> {
                    loop {
                        let wait = Duration::from_secs_f64(worker_settings.flush_every_seconds)
                            .saturating_sub(last_flush.elapsed());
                        match receiver.recv_timeout(wait) {
                            Ok(Command::Item(item)) => batch.push(item),
                            Ok(Command::Wake) => {
                                if let Some(item) = worker_latest.lock().unwrap().take() {
                                    batch.push(item);
                                }
                            }
                            Ok(Command::Flush(reply)) => {
                                if let Some(item) = worker_latest.lock().unwrap().take() {
                                    batch.push(item);
                                }
                                let result = if batch.is_empty() {
                                    sink.flush()
                                } else {
                                    write(&mut batch, &mut sink)
                                };
                                let _ = reply
                                    .send(result.as_ref().map(|_| ()).map_err(ToString::to_string));
                                result?;
                                last_flush = Instant::now();
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if let Some(item) = worker_latest.lock().unwrap().take() {
                                    batch.push(item);
                                }
                                write(&mut batch, &mut sink)?;
                                last_flush = Instant::now();
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => {
                                if let Some(item) = worker_latest.lock().unwrap().take() {
                                    batch.push(item);
                                }
                                write(&mut batch, &mut sink)?;
                                return sink.close();
                            }
                        }
                        let bytes: usize = batch.iter().map(|item| item.permit.bytes).sum();
                        if batch.len() >= worker_settings.batch_frames
                            || bytes >= worker_settings.queue_bytes / 2
                        {
                            write(&mut batch, &mut sink)?;
                            last_flush = Instant::now();
                        }
                    }
                })();
                if let Err(failure) = result {
                    *worker_error.lock().unwrap() = Some(failure.to_string());
                }
                drop(receiver);
                drop(batch);
                worker_latest.lock().unwrap().take();
            })?;
        Ok(Self {
            sender: Some(sender),
            latest,
            counters,
            error,
            thread: Some(thread),
            settings,
        })
    }

    pub fn check(&self) -> Result<()> {
        if let Some(error) = self
            .error
            .lock()
            .map_err(|_| invalid("writer error lock poisoned"))?
            .as_ref()
        {
            return Err(invalid(format!("background output failed: {error}")));
        }
        if self.sender.is_none() {
            return Err(invalid("output writer is closed"));
        }
        Ok(())
    }

    /// Admission never waits for queue capacity or file operations.
    pub fn try_submit(&self, value: T, bytes: usize) -> Result<bool> {
        self.submit(value, bytes, self.settings.overflow)
    }

    /// Required boundary records report saturation instead of applying a skip policy.
    pub fn try_submit_required(&self, value: T, bytes: usize) -> Result<bool> {
        self.submit(value, bytes, Overflow::Error)
    }

    fn submit(&self, value: T, bytes: usize, overflow: Overflow) -> Result<bool> {
        self.check()?;
        if bytes > self.settings.queue_bytes {
            return Err(invalid("one output snapshot exceeds queue_bytes"));
        }
        if overflow == Overflow::Latest {
            let mut slot = match self.latest.try_lock() {
                Ok(slot) => slot,
                Err(_) => {
                    self.counters.skipped.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
            };
            if let Some(item) = slot.as_mut() {
                if !reserve(
                    &self.counters,
                    bytes,
                    item.permit.bytes,
                    self.settings.queue_bytes,
                ) {
                    return self.full(overflow);
                }
                item.value = value;
                item.permit.bytes = bytes;
                self.counters.coalesced.fetch_add(1, Ordering::Relaxed);
            } else {
                let Some(permit) = self.permit(bytes) else {
                    return self.full(overflow);
                };
                *slot = Some(Item { value, permit });
            }
            self.counters.submitted.fetch_add(1, Ordering::Relaxed);
            if matches!(
                self.sender.as_ref().unwrap().try_send(Command::Wake),
                Err(TrySendError::Disconnected(_))
            ) {
                slot.take();
                drop(slot);
                self.check()?;
                return Err(invalid("background writer stopped"));
            }
            return Ok(true);
        }
        let Some(permit) = self.permit(bytes) else {
            return self.full(overflow);
        };
        match self
            .sender
            .as_ref()
            .unwrap()
            .try_send(Command::Item(Item { value, permit }))
        {
            Ok(()) => {
                self.counters.submitted.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            }
            Err(failure) => match failure {
                TrySendError::Full(_) => self.full(overflow),
                TrySendError::Disconnected(_) => {
                    self.check()?;
                    Err(invalid("background writer stopped"))
                }
            },
        }
    }

    fn permit(&self, bytes: usize) -> Option<Permit> {
        update_count(&self.counters.frames, |old| {
            (old < self.settings.queue_frames).then(|| old + 1)
        })?;
        if !reserve(&self.counters, bytes, 0, self.settings.queue_bytes) {
            self.counters.frames.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Permit {
            bytes,
            counters: self.counters.clone(),
        })
    }

    fn full(&self, overflow: Overflow) -> Result<bool> {
        self.counters.skipped.fetch_add(1, Ordering::Relaxed);
        if overflow != Overflow::Error {
            Ok(false)
        } else {
            Err(invalid("output queue is full; increase the output interval or queue bounds, or select an explicit skip policy"))
        }
    }

    pub fn statistics(&self) -> Statistics {
        Statistics {
            submitted: self.counters.submitted.load(Ordering::Relaxed),
            written: self.counters.written.load(Ordering::Relaxed),
            skipped: self.counters.skipped.load(Ordering::Relaxed),
            coalesced: self.counters.coalesced.load(Ordering::Relaxed),
            pending_bytes: self.counters.pending.load(Ordering::Relaxed),
            peak_pending_bytes: self.counters.peak.load(Ordering::Relaxed),
            pending_frames: self.counters.frames.load(Ordering::Relaxed),
            failed: self.error.lock().unwrap().is_some(),
        }
    }

    /// Explicit flush and close are synchronization boundaries, outside the step hot path.
    pub fn flush(&self) -> Result<()> {
        self.check()?;
        let (send, receive) = mpsc::channel();
        if self
            .sender
            .as_ref()
            .unwrap()
            .send(Command::Flush(send))
            .is_err()
        {
            self.check()?;
            return Err(invalid("writer stopped before flush"));
        }
        match receive.recv() {
            Ok(result) => result.map_err(invalid),
            Err(_) => {
                self.check()?;
                Err(invalid("writer stopped during flush"))
            }
        }
    }
    pub fn close(&mut self) -> Result<()> {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            if thread.join().is_err() {
                *self.error.lock().unwrap() = Some("background writer panicked".into());
            }
        }
        self.latest
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        if let Some(error) = self.error.lock().unwrap().as_ref() {
            return Err(invalid(format!("background output failed: {error}")));
        }
        Ok(())
    }
}

impl<T: Send + 'static> Drop for Background<T> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
