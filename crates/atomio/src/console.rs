//! Native progress and file logs share text formatting.

use crate::{
    output::{Background, Settings, Sink, Statistics},
    Result,
};
use std::{
    fmt,
    io::{BufWriter, IsTerminal, Write},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
};

mod renderer;
pub use renderer::{RenderMode, TextRenderer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    Tb,
    Qc,
    Md,
    Optimizer,
}
impl Engine {
    pub fn interval(self) -> u64 {
        if self == Self::Tb {
            5
        } else {
            1
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Tb => "TB",
            Self::Qc => "QC",
            Self::Md => "MD",
            Self::Optimizer => "OPT",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Start,
    Cycle,
    Finish,
    Error,
}

/// Scalars come from existing host observables. Energies use eV.
#[derive(Clone, Copy, Debug)]
pub struct Record {
    pub engine: Engine,
    pub stage: Stage,
    pub step: u64,
    pub energy: Option<f64>,
    pub delta_energy: Option<f64>,
    pub residual: Option<f64>,
    pub fmax: Option<f64>,
    pub time_fs: Option<f64>,
    pub temperature_k: Option<f64>,
    pub converged: Option<bool>,
    pub electronic_energy: bool,
}
impl Record {
    pub fn new(engine: Engine, stage: Stage, step: u64) -> Self {
        Self {
            engine,
            stage,
            step,
            energy: None,
            delta_energy: None,
            residual: None,
            fmax: None,
            time_fs: None,
            temperature_k: None,
            converged: None,
            electronic_energy: false,
        }
    }
    pub fn selected(self, interval: u64) -> bool {
        self.stage != Stage::Cycle || self.step <= 1 || self.step % interval == 0
    }
}

pub enum Message {
    Record(Record),
    Text(String),
    Structured {
        stage: String,
        record: Record,
        status: Option<String>,
    },
    MdLog {
        step: usize,
        time_fs: f64,
        potential: f64,
        kinetic: f64,
        total: f64,
        temperature: f64,
        cell: Option<[[f64; 3]; 3]>,
    },
    MdSummary {
        time_fs: f64,
        potential_ev: f64,
        kinetic_ev: f64,
        total_ev: f64,
        temperature: f64,
    },
    OptimizerLog {
        step: usize,
        energy: f64,
        fmax: f64,
        max_step: f64,
    },
}
impl Message {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + match self {
                Self::Text(v) => v.capacity(),
                Self::Structured { stage, status, .. } => {
                    stage.capacity() + status.as_ref().map_or(0, String::capacity)
                }
                _ => 0,
            }
    }
}

#[derive(Debug, Clone)]
pub enum Destination {
    Stderr,
    Stdout,
    File { path: PathBuf, append: bool },
}

pub struct TextSink {
    destination: Destination,
    writer: Option<Box<dyn Write + Send>>,
    buffer: Vec<u8>,
    renderer: TextRenderer,
}
impl TextSink {
    pub fn new(destination: Destination) -> Self {
        Self {
            destination,
            writer: None,
            buffer: Vec::new(),
            renderer: TextRenderer::new(RenderMode::Lines),
        }
    }

    fn terminal(&self) -> bool {
        if std::env::var_os("TERM").is_some_and(|value| value == "dumb") {
            return false;
        }
        match self.destination {
            Destination::Stdout => std::io::stdout().is_terminal(),
            Destination::Stderr => std::io::stderr().is_terminal(),
            Destination::File { .. } => false,
        }
    }
}

fn fields(writer: &mut impl Write, record: &Record, status: Option<&str>) -> std::io::Result<()> {
    write!(writer, " step={}", record.step)?;
    if let Some(v) = record.time_fs {
        write!(writer, " time={v:.4} fs")?;
    }
    if let Some(v) = record.energy {
        write!(
            writer,
            " {}={v:.10} eV",
            if record.electronic_energy {
                "electronic_energy"
            } else {
                "energy"
            }
        )?;
    }
    if let Some(v) = record.fmax {
        write!(writer, " fmax={v:.6} eV/angstrom")?;
    }
    if let Some(v) = record.delta_energy {
        write!(writer, " delta_energy={v:.3e} eV")?;
    }
    if let Some(v) = record.residual {
        write!(writer, " residual={v:.3e}")?;
    }
    if let Some(v) = record.temperature_k {
        write!(writer, " temperature={v:.2} K")?;
    }
    if let Some(status) = status {
        write!(writer, " status={status}")?;
    } else if let Some(converged) = record.converged {
        write!(
            writer,
            " status={}",
            if converged {
                "converged"
            } else {
                "not_converged"
            }
        )?;
    }
    writeln!(writer)
}

fn format_message(buffer: &mut Vec<u8>, item: &Message) -> std::io::Result<()> {
    match item {
        Message::MdSummary {
            time_fs,
            potential_ev,
            kinetic_ev,
            total_ev,
            temperature,
        } => writeln!(
            buffer,
            "{:10.4} {total_ev:14.6} {potential_ev:14.6} {kinetic_ev:14.6} {temperature:8.2}",
            time_fs / 1000.
        )?,
        Message::MdLog {
            step,
            time_fs,
            potential,
            kinetic,
            total,
            temperature,
            cell,
        } => {
            write!(buffer,"{step} {time_fs:.8e} {potential:.16e} {kinetic:.16e} {total:.16e} {temperature:.8e} ")?;
            if let Some(cell) = cell {
                for (i, value) in cell.iter().flatten().enumerate() {
                    if i > 0 {
                        write!(buffer, ";")?;
                    }
                    write!(buffer, "{value:.8e}")?;
                }
            } else {
                write!(buffer, "none")?;
            }
            writeln!(buffer)?;
        }
        Message::OptimizerLog {
            step,
            energy,
            fmax,
            max_step,
        } => writeln!(buffer, "{step} {energy:.16e} {fmax:.16e} {max_step:.16e}")?,
        Message::Text(text) => buffer.extend_from_slice(text.as_bytes()),
        Message::Record(record) => {
            let stage = match record.stage {
                Stage::Start => "start",
                Stage::Cycle => "cycle",
                Stage::Finish => "finish",
                Stage::Error => "error",
            };
            write!(buffer, "{} {stage}", record.engine.label())?;
            fields(buffer, record, None)?;
        }
        Message::Structured {
            stage,
            record,
            status,
        } => {
            write!(buffer, "{stage}")?;
            fields(buffer, record, status.as_deref())?;
        }
    }
    Ok(())
}

impl Sink<Message> for TextSink {
    fn write_batch(&mut self, items: &[Message]) -> Result<()> {
        self.buffer.clear();
        let mode = if self.terminal() {
            RenderMode::Terminal
        } else {
            RenderMode::Lines
        };
        self.renderer.set_mode(mode, &mut self.buffer);
        for item in items {
            self.renderer.message(&mut self.buffer, item)?;
        }
        match &self.destination {
            Destination::Stdout => std::io::stdout().lock().write_all(&self.buffer)?,
            Destination::Stderr => std::io::stderr().lock().write_all(&self.buffer)?,
            Destination::File { path, append } => {
                if self.writer.is_none() {
                    self.writer = Some(Box::new(BufWriter::new(
                        std::fs::OpenOptions::new()
                            .write(true)
                            .create(true)
                            .append(*append)
                            .truncate(!append)
                            .open(path)?,
                    )));
                }
                self.writer.as_mut().unwrap().write_all(&self.buffer)?;
            }
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        match &self.destination {
            Destination::Stdout => std::io::stdout().lock().flush()?,
            Destination::Stderr => std::io::stderr().lock().flush()?,
            Destination::File { .. } => {
                if let Some(writer) = &mut self.writer {
                    writer.flush()?;
                }
            }
        }
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        self.buffer.clear();
        self.renderer.finish(&mut self.buffer);
        match self.destination {
            Destination::Stdout => std::io::stdout().lock().write_all(&self.buffer)?,
            Destination::Stderr => std::io::stderr().lock().write_all(&self.buffer)?,
            Destination::File { .. } => {}
        }
        self.flush()
    }
}

#[derive(Clone)]
pub struct Console {
    writer: Writer,
}
#[derive(Clone)]
enum Writer {
    Background(Arc<Background<Message>>),
    Host(Arc<HostWriter>),
}
pub trait HostSink: Send + Sync + 'static {
    fn write_batch(&self, messages: &[Message]) -> Result<()>;
    fn flush(&self) -> Result<()> {
        Ok(())
    }
    fn close(&self) -> Result<()> {
        self.flush()
    }
}
struct HostWriter {
    sink: Box<dyn HostSink>,
    submitted: AtomicU64,
    written: AtomicU64,
    peak_bytes: AtomicUsize,
    error: Mutex<Option<String>>,
}
impl fmt::Debug for Console {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Console").finish_non_exhaustive()
    }
}
impl Console {
    pub fn new(destination: Destination, settings: Settings) -> Result<Self> {
        Self::with_sink(TextSink::new(destination), settings)
    }

    pub fn with_sink(sink: impl Sink<Message>, settings: Settings) -> Result<Self> {
        Ok(Self {
            writer: Writer::Background(Arc::new(Background::new(sink, settings)?)),
        })
    }

    /// Host streams can require the calling thread, including Python's current interpreter.
    pub fn with_host_sink(sink: impl HostSink) -> Self {
        Self {
            writer: Writer::Host(Arc::new(HostWriter {
                sink: Box::new(sink),
                submitted: AtomicU64::new(0),
                written: AtomicU64::new(0),
                peak_bytes: AtomicUsize::new(0),
                error: Mutex::new(None),
            })),
        }
    }

    pub fn send(&self, message: Message) -> Result<bool> {
        self.submit(message, false)
    }
    pub fn send_required(&self, message: Message) -> Result<bool> {
        self.submit(message, true)
    }
    fn submit(&self, message: Message, required: bool) -> Result<bool> {
        let bytes = message.bytes();
        match &self.writer {
            Writer::Background(worker) if required => worker.try_submit_required(message, bytes),
            Writer::Background(worker) => worker.try_submit(message, bytes),
            Writer::Host(writer) => {
                writer.submitted.fetch_add(1, Ordering::Relaxed);
                writer.peak_bytes.fetch_max(bytes, Ordering::Relaxed);
                if let Err(error) = writer.sink.write_batch(&[message]) {
                    *writer.error.lock().unwrap() = Some(error.to_string());
                    return Err(error);
                }
                *writer.error.lock().unwrap() = None;
                writer.written.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            }
        }
    }
    pub fn record(&self, record: Record) -> Result<bool> {
        let message = Message::Record(record);
        if record.stage != Stage::Cycle || record.step <= 1 {
            self.send_required(message)
        } else {
            self.send(message)
        }
    }
    pub fn flush(&self) -> Result<()> {
        match &self.writer {
            Writer::Background(worker) => worker.flush(),
            Writer::Host(writer) => {
                self.check()?;
                writer.sink.flush()
            }
        }
    }
    pub fn statistics(&self) -> Statistics {
        match &self.writer {
            Writer::Background(worker) => worker.statistics(),
            Writer::Host(writer) => Statistics {
                submitted: writer.submitted.load(Ordering::Relaxed),
                written: writer.written.load(Ordering::Relaxed),
                skipped: 0,
                coalesced: 0,
                pending_bytes: 0,
                peak_pending_bytes: writer.peak_bytes.load(Ordering::Relaxed),
                pending_frames: 0,
                failed: writer.error.lock().unwrap().is_some(),
            },
        }
    }
    pub fn check(&self) -> Result<()> {
        match &self.writer {
            Writer::Background(worker) => worker.check(),
            Writer::Host(writer) => match &*writer
                .error
                .lock()
                .map_err(|_| crate::invalid("console lock poisoned"))?
            {
                Some(error) => Err(crate::invalid(error.clone())),
                None => Ok(()),
            },
        }
    }
    pub fn close(&mut self) -> Result<()> {
        match &mut self.writer {
            Writer::Background(worker) => match Arc::get_mut(worker) {
                Some(worker) => worker.close(),
                None => worker.flush(),
            },
            Writer::Host(writer) => writer.sink.close(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub enum Output {
    #[default]
    Stderr,
    Silent,
    Writer(Console),
}
impl Output {
    pub fn resolve(&self) -> Result<Option<Console>> {
        match self {
            Self::Silent => Ok(None),
            Self::Writer(console) => Ok(Some(console.clone())),
            Self::Stderr if cfg!(target_arch = "wasm32") => Ok(None),
            Self::Stderr => default_console().map(Some),
        }
    }
}

static DEFAULT: OnceLock<std::result::Result<Console, String>> = OnceLock::new();
/// Install a host stream before the first native calculation resolves its console.
pub fn install_default(console: Console) -> bool {
    DEFAULT.set(Ok(console)).is_ok()
}

pub fn default_console() -> Result<Console> {
    DEFAULT
        .get_or_init(|| {
            Console::new(
                Destination::Stderr,
                Settings {
                    queue_frames: 4096,
                    queue_bytes: 1024 * 1024,
                    flush_every_seconds: 0.1,
                    ..Settings::default()
                },
            )
            .map_err(|e| e.to_string())
        })
        .as_ref()
        .cloned()
        .map_err(|e| crate::invalid(e.clone()))
}
pub fn flush_default() -> Result<()> {
    if let Some(console) = DEFAULT.get() {
        console
            .as_ref()
            .map_err(|e| crate::invalid(e.clone()))?
            .flush()?;
    }
    Ok(())
}
