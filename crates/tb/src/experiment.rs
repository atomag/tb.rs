//! Falsifiable experiment planning and acceptance checks.
//!
//! Performance experiments should declare their anticipated structural and timing
//! effects before execution.  The type-state API in this module enforces the order
//! `ExperimentPlan -> RunningExperiment -> ExperimentAssessment`.

use std::fmt;
use std::io::{self, Write};
use std::time::{SystemTime, UNIX_EPOCH};

/// Inclusive finite numeric interval used by an experiment expectation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpectedRange {
    /// Smallest accepted value.
    pub min: f64,
    /// Largest accepted value.
    pub max: f64,
}

impl ExpectedRange {
    /// Construct a checked inclusive interval.
    pub fn new(min: f64, max: f64) -> Result<Self, ExperimentPlanError> {
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(ExperimentPlanError::InvalidRange { min, max });
        }
        Ok(Self { min, max })
    }

    /// Return whether `value` belongs to this interval.
    pub fn contains(self, value: f64) -> bool {
        value.is_finite() && value >= self.min && value <= self.max
    }
}

/// Structural and timing values anticipated before an experiment starts.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentExpectation {
    /// Stable experiment identifier.
    pub id: String,
    /// Falsifiable explanation of the expected result.
    pub hypothesis: String,
    /// Accepted hard synchronization waits per measured cycle.
    pub hard_waits_per_cycle: Option<ExpectedRange>,
    /// Accepted queue submissions per measured cycle.
    pub submissions_per_cycle: Option<ExpectedRange>,
    /// Accepted compute dispatches per measured cycle.
    pub dispatches_per_cycle: Option<ExpectedRange>,
    /// Accepted blocking readback calls per measured cycle.
    pub readbacks_per_cycle: Option<ExpectedRange>,
    /// Accepted full-matrix readback calls per measured cycle.
    pub matrix_readbacks_per_cycle: Option<ExpectedRange>,
    /// Accepted elapsed time in milliseconds.
    pub elapsed_ms: Option<ExpectedRange>,
    /// Accepted number of measured SCF cycles.
    pub cycles: Option<ExpectedRange>,
    /// Accepted final electronic energy in Hartree.
    pub final_energy: Option<ExpectedRange>,
    /// Minimum number of measured cycles required for a conclusive result.
    pub minimum_cycles: u64,
}

/// Measurements collected after an experiment finishes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExperimentObservation {
    /// Number of completed algorithmic cycles represented by the counters.
    pub cycles: u64,
    /// Number of blocking host waits.
    pub hard_waits: u64,
    /// Number of queue submissions.
    pub submissions: u64,
    /// Number of compute dispatches.
    pub dispatches: u64,
    /// Number of blocking device-to-host readback calls.
    pub readbacks: u64,
    /// Number of full-matrix host readback calls.
    pub matrix_readbacks: u64,
    /// End-to-end elapsed time in milliseconds.
    pub elapsed_ms: f64,
    /// Final electronic energy in Hartree.
    pub final_energy: f64,
}

/// Invalid pre-run expectation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExperimentPlanError {
    /// A numeric interval was non-finite or reversed.
    InvalidRange {
        /// Requested lower limit.
        min: f64,
        /// Requested upper limit.
        max: f64,
    },
    /// The experiment identifier was empty.
    EmptyId,
    /// The hypothesis was empty.
    EmptyHypothesis,
    /// The experiment requested zero measured cycles.
    ZeroMinimumCycles,
}

impl fmt::Display for ExperimentPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidRange { min, max } => {
                write!(formatter, "invalid expected range [{min}, {max}]")
            }
            Self::EmptyId => formatter.write_str("experiment id cannot be empty"),
            Self::EmptyHypothesis => formatter.write_str("experiment hypothesis cannot be empty"),
            Self::ZeroMinimumCycles => {
                formatter.write_str("experiment minimum cycle count cannot be zero")
            }
        }
    }
}

impl std::error::Error for ExperimentPlanError {}

/// Pre-run experiment plan.
#[derive(Debug, Clone)]
pub struct ExperimentPlan {
    expectation: ExperimentExpectation,
    planned_unix_ns: u128,
}

/// Running experiment created only after its expectation has been emitted.
#[derive(Debug)]
pub struct RunningExperiment {
    expectation: ExperimentExpectation,
    planned_unix_ns: u128,
    started_unix_ns: u128,
}

/// Acceptance result for a completed experiment.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentAssessment {
    /// Stable experiment identifier.
    pub id: String,
    /// Whether every declared expectation matched.
    pub matched: bool,
    /// Human-readable discrepancies. Empty when `matched` is true.
    pub discrepancies: Vec<String>,
    /// Timestamp at which the expectation was fixed.
    pub planned_unix_ns: u128,
    /// Timestamp immediately before the measured operation started.
    pub started_unix_ns: u128,
    /// Timestamp after the measurement completed.
    pub finished_unix_ns: u128,
    /// Recorded observation.
    pub observation: ExperimentObservation,
}

fn unix_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

impl ExperimentPlan {
    /// Validate and freeze an expectation before any measured operation executes.
    pub fn new(expectation: ExperimentExpectation) -> Result<Self, ExperimentPlanError> {
        if expectation.id.trim().is_empty() {
            return Err(ExperimentPlanError::EmptyId);
        }
        if expectation.hypothesis.trim().is_empty() {
            return Err(ExperimentPlanError::EmptyHypothesis);
        }
        if expectation.minimum_cycles == 0 {
            return Err(ExperimentPlanError::ZeroMinimumCycles);
        }
        Ok(Self {
            expectation,
            planned_unix_ns: unix_ns(),
        })
    }

    /// Emit the frozen anticipation record and transition to the running state.
    pub fn start(self, mut output: impl Write) -> io::Result<RunningExperiment> {
        let started_unix_ns = unix_ns();
        writeln!(
            output,
            "ANTICIPATION id={:?} planned_unix_ns={} started_unix_ns={} minimum_cycles={} hypothesis={:?} hard_waits_per_cycle={:?} submissions_per_cycle={:?} dispatches_per_cycle={:?} readbacks_per_cycle={:?} matrix_readbacks_per_cycle={:?} elapsed_ms={:?} cycles={:?} final_energy={:?}",
            self.expectation.id,
            self.planned_unix_ns,
            started_unix_ns,
            self.expectation.minimum_cycles,
            self.expectation.hypothesis,
            self.expectation.hard_waits_per_cycle,
            self.expectation.submissions_per_cycle,
            self.expectation.dispatches_per_cycle,
            self.expectation.readbacks_per_cycle,
            self.expectation.matrix_readbacks_per_cycle,
            self.expectation.elapsed_ms,
            self.expectation.cycles,
            self.expectation.final_energy,
        )?;
        output.flush()?;
        Ok(RunningExperiment {
            expectation: self.expectation,
            planned_unix_ns: self.planned_unix_ns,
            started_unix_ns,
        })
    }
}

impl RunningExperiment {
    /// Compare an observation against every predeclared expectation.
    pub fn finish(self, observation: ExperimentObservation) -> ExperimentAssessment {
        let finished_unix_ns = unix_ns();
        let mut discrepancies = Vec::new();
        if observation.cycles < self.expectation.minimum_cycles {
            discrepancies.push(format!(
                "measured {} cycles, expected at least {}",
                observation.cycles, self.expectation.minimum_cycles
            ));
        }
        compare_range(
            "SCF cycles",
            observation.cycles as f64,
            self.expectation.cycles,
            &mut discrepancies,
        );
        compare_range(
            "final energy",
            observation.final_energy,
            self.expectation.final_energy,
            &mut discrepancies,
        );
        if observation.cycles > 0 {
            let cycles = observation.cycles as f64;
            compare_range(
                "hard waits per cycle",
                observation.hard_waits as f64 / cycles,
                self.expectation.hard_waits_per_cycle,
                &mut discrepancies,
            );
            compare_range(
                "submissions per cycle",
                observation.submissions as f64 / cycles,
                self.expectation.submissions_per_cycle,
                &mut discrepancies,
            );
            compare_range(
                "dispatches per cycle",
                observation.dispatches as f64 / cycles,
                self.expectation.dispatches_per_cycle,
                &mut discrepancies,
            );
            compare_range(
                "readbacks per cycle",
                observation.readbacks as f64 / cycles,
                self.expectation.readbacks_per_cycle,
                &mut discrepancies,
            );
            compare_range(
                "matrix readbacks per cycle",
                observation.matrix_readbacks as f64 / cycles,
                self.expectation.matrix_readbacks_per_cycle,
                &mut discrepancies,
            );
        }
        compare_range(
            "elapsed milliseconds",
            observation.elapsed_ms,
            self.expectation.elapsed_ms,
            &mut discrepancies,
        );
        ExperimentAssessment {
            id: self.expectation.id,
            matched: discrepancies.is_empty(),
            discrepancies,
            planned_unix_ns: self.planned_unix_ns,
            started_unix_ns: self.started_unix_ns,
            finished_unix_ns,
            observation,
        }
    }
}

fn compare_range(
    name: &str,
    value: f64,
    expected: Option<ExpectedRange>,
    discrepancies: &mut Vec<String>,
) {
    if let Some(expected) = expected {
        if !expected.contains(value) {
            discrepancies.push(format!(
                "{name} was {value:.9}, expected [{:.9}, {:.9}]",
                expected.min, expected.max
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expectation() -> ExperimentExpectation {
        ExperimentExpectation {
            id: "baseline-bridge".to_string(),
            hypothesis: "the bridge has three waits per cycle".to_string(),
            hard_waits_per_cycle: Some(ExpectedRange::new(2.9, 3.1).unwrap()),
            submissions_per_cycle: Some(ExpectedRange::new(5.8, 6.2).unwrap()),
            dispatches_per_cycle: Some(ExpectedRange::new(6.8, 7.2).unwrap()),
            readbacks_per_cycle: Some(ExpectedRange::new(2.9, 3.1).unwrap()),
            matrix_readbacks_per_cycle: Some(ExpectedRange::new(1.9, 2.1).unwrap()),
            elapsed_ms: Some(ExpectedRange::new(9.0, 11.0).unwrap()),
            cycles: Some(ExpectedRange::new(2.0, 2.0).unwrap()),
            final_energy: Some(ExpectedRange::new(-1.1, -0.9).unwrap()),
            minimum_cycles: 2,
        }
    }

    #[test]
    fn matching_observation_passes() {
        let mut anticipation = Vec::new();
        let running = ExperimentPlan::new(expectation())
            .unwrap()
            .start(&mut anticipation)
            .unwrap();
        assert!(String::from_utf8(anticipation)
            .unwrap()
            .starts_with("ANTICIPATION"));
        let assessment = running.finish(ExperimentObservation {
            cycles: 2,
            hard_waits: 6,
            submissions: 12,
            dispatches: 14,
            readbacks: 6,
            matrix_readbacks: 4,
            elapsed_ms: 10.0,
            final_energy: -1.0,
        });
        assert!(assessment.matched, "{:?}", assessment.discrepancies);
    }

    #[test]
    fn mismatching_observation_reports_each_failed_prediction() {
        let running = ExperimentPlan::new(expectation())
            .unwrap()
            .start(io::sink())
            .unwrap();
        let assessment = running.finish(ExperimentObservation {
            cycles: 1,
            hard_waits: 1,
            submissions: 2,
            dispatches: 2,
            readbacks: 1,
            matrix_readbacks: 1,
            elapsed_ms: 20.0,
            final_energy: 2.0,
        });
        assert!(!assessment.matched);
        assert_eq!(assessment.discrepancies.len(), 9);
    }

    #[test]
    fn invalid_plan_is_rejected_before_start() {
        let mut invalid = expectation();
        invalid.hypothesis.clear();
        assert!(matches!(
            ExperimentPlan::new(invalid),
            Err(ExperimentPlanError::EmptyHypothesis)
        ));
    }
}
