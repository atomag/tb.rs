//! Per-calculation trace routing shared across numerical crates.
#![deny(missing_docs)]

/// Destination for diagnostic traces from a calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TraceSink {
    /// Preserve the historical diagnostic destination.
    #[default]
    Stderr,
    /// Suppress diagnostics for this calculation.
    Disabled,
}

#[cfg(feature = "runtime-diagnostics")]
thread_local! {
    static ACTIVE_TRACE_SINK: std::cell::Cell<TraceSink> =
        const { std::cell::Cell::new(TraceSink::Stderr) };
}

/// Execute a calculation with an explicit diagnostic sink.
#[inline]
pub fn with_trace_sink<T>(sink: TraceSink, f: impl FnOnce() -> T) -> T {
    #[cfg(feature = "runtime-diagnostics")]
    {
        ACTIVE_TRACE_SINK.with(|slot| {
            struct Reset<'a> {
                slot: &'a std::cell::Cell<TraceSink>,
                previous: TraceSink,
            }
            impl Drop for Reset<'_> {
                fn drop(&mut self) { self.slot.set(self.previous); }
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
pub fn emit(args: std::fmt::Arguments<'_>) {
    ACTIVE_TRACE_SINK.with(|slot| {
        if matches!(slot.get(), TraceSink::Stderr) { std::eprintln!("{args}"); }
    });
}

/// Centralized lookup for legacy diagnostic flags.
#[inline]
pub fn var(name: &str) -> Result<String, std::env::VarError> {
    #[cfg(feature = "runtime-diagnostics")]
    { std::env::var(name) }
    #[cfg(not(feature = "runtime-diagnostics"))]
    { let _ = name; Err(std::env::VarError::NotPresent) }
}

/// Centralized OS-string lookup for legacy diagnostic flags.
#[inline]
pub fn var_os(name: &str) -> Option<std::ffi::OsString> {
    #[cfg(feature = "runtime-diagnostics")]
    { std::env::var_os(name) }
    #[cfg(not(feature = "runtime-diagnostics"))]
    { let _ = name; None }
}

/// Parse conventional truthy/falsy diagnostic flag values.
#[inline]
pub fn flag(name: &str) -> bool {
    var(name).map(|value| {
        let value = value.trim().to_ascii_lowercase();
        !(value.is_empty() || value == "0" || value == "false" || value == "off" || value == "no")
    }).unwrap_or(false)
}

#[cfg(all(test, feature = "runtime-diagnostics"))]
mod tests {
    use super::*;
    #[test]
    fn nested_trace_sink_scope_restores_previous_sink() {
        ACTIVE_TRACE_SINK.with(|slot| {
            assert_eq!(slot.get(), TraceSink::Stderr);
            with_trace_sink(TraceSink::Disabled, || {
                assert_eq!(slot.get(), TraceSink::Disabled);
                with_trace_sink(TraceSink::Stderr, || assert_eq!(slot.get(), TraceSink::Stderr));
                assert_eq!(slot.get(), TraceSink::Disabled);
            });
            assert_eq!(slot.get(), TraceSink::Stderr);
        });
    }
}
