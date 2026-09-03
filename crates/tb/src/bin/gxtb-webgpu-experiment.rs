use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[path = "../experiment.rs"]
mod experiment;

use experiment::{ExpectedRange, ExperimentExpectation, ExperimentObservation, ExperimentPlan};

fn main() {
    if let Err(error) = run() {
        eprintln!("gxtb-webgpu-experiment: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let arguments = std::env::args_os().skip(1).collect::<Vec<_>>();
    let separator = arguments
        .iter()
        .position(|argument| argument == "--")
        .ok_or("usage: gxtb-webgpu-experiment EXPECTATION -- COMMAND [ARG ...]")?;
    if separator != 1 || separator + 1 >= arguments.len() {
        return Err("usage: gxtb-webgpu-experiment EXPECTATION -- COMMAND [ARG ...]".into());
    }
    let expectation_path = PathBuf::from(&arguments[0]);
    let values = parse_expectation(&expectation_path)?;
    let expectation = expectation_from_map(&values)?;
    let plan = ExperimentPlan::new(expectation)?;

    // The anticipation is emitted and flushed before spawning the measured child.
    let running = plan.start(io::stderr())?;
    let command = &arguments[separator + 1];
    let command_arguments = &arguments[separator + 2..];
    let wall_started = Instant::now();
    let output = Command::new(command)
        .args(command_arguments)
        .env("TB_DEBUG_WEBGPU_TELEMETRY", "1")
        .env("TB_DEBUG_SCF_TIMING", "1")
        .env("RAYON_NUM_THREADS", "8")
        .env("OMP_NUM_THREADS", "8")
        .env("VECLIB_MAXIMUM_THREADS", "8")
        .output()?;
    let wall_ms = 1.0e3 * wall_started.elapsed().as_secs_f64();

    io::stdout().write_all(&output.stdout)?;
    io::stderr().write_all(&output.stderr)?;
    if !output.status.success() {
        return Err(format!("measured command exited with {}", output.status).into());
    }

    let stderr = String::from_utf8(output.stderr)?;
    let telemetry = parse_telemetry(&stderr)?;
    let (cycles, scf_loop_ms) = parse_scf_timing(&stderr)?;
    let stdout = String::from_utf8(output.stdout.clone())?;
    let final_energy = parse_final_energy(&stdout)?;
    let observation = ExperimentObservation {
        cycles,
        hard_waits: telemetry.hard_waits,
        submissions: telemetry.submissions,
        dispatches: telemetry.dispatches,
        readbacks: telemetry.readback_calls,
        matrix_readbacks: telemetry.matrix_readbacks,
        elapsed_ms: scf_loop_ms,
        final_energy,
    };
    let assessment = running.finish(observation);
    eprintln!(
        "OBSERVATION id={:?} cycles={} final_energy={:.16e} scf_loop_ms={:.6} wall_ms={:.6} hard_waits={} submissions={} dispatches={} readbacks={} matrix_readbacks={} upload_calls={} upload_bytes={} readback_bytes={} staging_bytes={}",
        assessment.id,
        cycles,
        final_energy,
        scf_loop_ms,
        wall_ms,
        telemetry.hard_waits,
        telemetry.submissions,
        telemetry.dispatches,
        telemetry.readback_calls,
        telemetry.matrix_readbacks,
        telemetry.upload_calls,
        telemetry.upload_bytes,
        telemetry.readback_bytes,
        telemetry.staging_bytes,
    );
    if assessment.matched {
        eprintln!("ASSESSMENT id={:?} verdict=matched", assessment.id);
        Ok(())
    } else {
        for discrepancy in &assessment.discrepancies {
            eprintln!(
                "ASSESSMENT_DETAIL id={:?} discrepancy={:?}",
                assessment.id, discrepancy
            );
        }
        Err(format!(
            "expectation {:?} missed in {} ways",
            assessment.id,
            assessment.discrepancies.len()
        )
        .into())
    }
}

fn parse_expectation(path: &Path) -> Result<BTreeMap<String, String>, Box<dyn Error>> {
    let mut values = BTreeMap::new();
    for (line_number, raw) in fs::read_to_string(path)?.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("{}:{}: expected key=value", path.display(), line_number + 1))?;
        let key = key.trim().to_string();
        let value = value.trim().to_string();
        if values.insert(key.clone(), value).is_some() {
            return Err(format!("{}: duplicate key {key:?}", path.display()).into());
        }
    }
    Ok(values)
}

fn required<'a>(
    values: &'a BTreeMap<String, String>,
    key: &str,
) -> Result<&'a str, Box<dyn Error>> {
    values
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| format!("missing expectation key {key:?}").into())
}

fn optional_range(
    values: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<ExpectedRange>, Box<dyn Error>> {
    let Some(value) = values.get(key) else {
        return Ok(None);
    };
    if value == "-" {
        return Ok(None);
    }
    let (min, max) = value
        .split_once(',')
        .ok_or_else(|| format!("expectation {key:?} must be min,max or -"))?;
    Ok(Some(ExpectedRange::new(
        min.trim().parse()?,
        max.trim().parse()?,
    )?))
}

fn expected_scf_loop_range(
    values: &BTreeMap<String, String>,
) -> Result<Option<ExpectedRange>, Box<dyn Error>> {
    let absolute = optional_range(values, "scf_loop_ms")?;
    let baseline = values.get("baseline_log");
    let ratio = optional_range(values, "scf_loop_ratio")?;
    match (absolute, baseline, ratio) {
        (Some(range), None, None) => Ok(Some(range)),
        (None, None, None) => Ok(None),
        (None, Some(path), Some(ratio)) => {
            let text = fs::read_to_string(path)?;
            let baseline_ms = parse_observation_float(&text, "scf_loop_ms")?;
            ExpectedRange::new(baseline_ms * ratio.min, baseline_ms * ratio.max)
                .map(Some)
                .map_err(Into::into)
        }
        _ => Err("declare either scf_loop_ms or baseline_log plus scf_loop_ratio".into()),
    }
}

fn parse_observation_float(text: &str, key: &str) -> Result<f64, Box<dyn Error>> {
    let mut value = None;
    for line in text.lines() {
        if line.starts_with("OBSERVATION ") {
            let fields = parse_fields(line);
            value = Some(required_field(&fields, key)?.parse::<f64>()?);
        }
    }
    value.ok_or_else(|| format!("baseline log has no OBSERVATION field {key:?}").into())
}

fn expectation_from_map(
    values: &BTreeMap<String, String>,
) -> Result<ExperimentExpectation, Box<dyn Error>> {
    Ok(ExperimentExpectation {
        id: required(values, "id")?.to_string(),
        hypothesis: required(values, "hypothesis")?.to_string(),
        hard_waits_per_cycle: optional_range(values, "hard_waits_per_cycle")?,
        submissions_per_cycle: optional_range(values, "submissions_per_cycle")?,
        dispatches_per_cycle: optional_range(values, "dispatches_per_cycle")?,
        readbacks_per_cycle: optional_range(values, "readbacks_per_cycle")?,
        matrix_readbacks_per_cycle: optional_range(values, "matrix_readbacks_per_cycle")?,
        elapsed_ms: expected_scf_loop_range(values)?,
        cycles: optional_range(values, "cycles")?,
        final_energy: optional_range(values, "final_energy")?,
        minimum_cycles: required(values, "minimum_cycles")?.parse()?,
    })
}

#[derive(Debug, Default, Clone, Copy)]
struct Telemetry {
    submissions: u64,
    dispatches: u64,
    hard_waits: u64,
    upload_calls: u64,
    upload_bytes: u64,
    readback_calls: u64,
    readback_bytes: u64,
    staging_bytes: u64,
    matrix_readbacks: u64,
}

fn parse_telemetry(text: &str) -> Result<Telemetry, Box<dyn Error>> {
    let mut total = Telemetry::default();
    let mut records = 0_u64;
    for line in text.lines() {
        if !line.starts_with("DBG_WEBGPU_TELEMETRY ") {
            continue;
        }
        records += 1;
        let fields = parse_numeric_fields(line)?;
        total.submissions += field(&fields, "submissions")?;
        total.dispatches += field(&fields, "dispatches")?;
        total.hard_waits += field(&fields, "hard_waits")?;
        total.upload_calls += field(&fields, "upload_calls")?;
        total.upload_bytes += field(&fields, "upload_bytes")?;
        total.readback_calls += field(&fields, "readback_calls")?;
        total.readback_bytes += field(&fields, "readback_bytes")?;
        total.staging_bytes += field(&fields, "staging_bytes")?;
        total.matrix_readbacks += field(&fields, "matrix_readbacks")?;
    }
    if records == 0 {
        return Err("measured command emitted no DBG_WEBGPU_TELEMETRY record".into());
    }
    Ok(total)
}

fn parse_final_energy(text: &str) -> Result<f64, Box<dyn Error>> {
    let mut energy = None;
    for line in text.lines() {
        if !line.starts_with("RECORD ") {
            continue;
        }
        let fields = parse_fields(line);
        energy = Some(required_field(&fields, "energy")?.parse::<f64>()?);
    }
    energy.ok_or_else(|| "measured command emitted no RECORD energy".into())
}

fn parse_scf_timing(text: &str) -> Result<(u64, f64), Box<dyn Error>> {
    let mut cycles = 0_u64;
    let mut loop_ms = 0.0_f64;
    let mut records = 0_u64;
    for line in text.lines() {
        if !line.starts_with("DBG_SCF_TIMING iterations=") {
            continue;
        }
        records += 1;
        let fields = parse_fields(line);
        cycles += required_field(&fields, "iterations")?.parse::<u64>()?;
        loop_ms += required_field(&fields, "total_loop_ms")?.parse::<f64>()?;
    }
    if records == 0 {
        return Err("measured command emitted no DBG_SCF_TIMING summary".into());
    }
    Ok((cycles, loop_ms))
}

fn parse_numeric_fields(line: &str) -> Result<BTreeMap<&str, u64>, Box<dyn Error>> {
    let mut fields = BTreeMap::new();
    for token in line.split_whitespace().skip(1) {
        if let Some((key, value)) = token.split_once('=') {
            fields.insert(key, value.parse()?);
        }
    }
    Ok(fields)
}

fn parse_fields(line: &str) -> BTreeMap<&str, &str> {
    line.split_whitespace()
        .filter_map(|token| token.split_once('='))
        .collect()
}

fn field(fields: &BTreeMap<&str, u64>, key: &str) -> Result<u64, Box<dyn Error>> {
    fields
        .get(key)
        .copied()
        .ok_or_else(|| format!("telemetry record is missing {key:?}").into())
}

fn required_field<'a>(
    fields: &'a BTreeMap<&str, &'a str>,
    key: &str,
) -> Result<&'a str, Box<dyn Error>> {
    fields
        .get(key)
        .copied()
        .ok_or_else(|| format!("SCF timing record is missing {key:?}").into())
}
