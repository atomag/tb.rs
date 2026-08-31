//! Expectation-first performance experiment contracts.
//!
//! The types in this module separate a prediction from an observation.  GPU
//! experiments should construct the prediction before executing the measured
//! workload and then compare a telemetry delta against that immutable record.

use std::fmt;

/// Structural counters at an SCF execution boundary.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ScfStructuralCounters {
    /// Queue submissions issued by the measured operation.
    pub submissions: u64,
    /// Compute dispatches encoded by the measured operation.
    pub dispatches: u64,
    /// Host-blocking device completion waits.
    pub hard_waits: u64,
    /// Full AO-matrix readbacks.
    pub matrix_readbacks: u64,
    /// Host-to-device upload calls.
    pub upload_calls: u64,
    /// Host-to-device payload bytes.
    pub upload_bytes: u64,
    /// Device-to-host readback calls.
    pub readback_calls: u64,
    /// Device-to-host payload bytes.
    pub readback_bytes: u64,
    /// New staging-buffer allocations.
    pub staging_allocations: u64,
}

impl ScfStructuralCounters {
    /// Return the saturating componentwise difference between two snapshots.
    pub fn saturating_delta(self, earlier: Self) -> Self {
        Self {
            submissions: self.submissions.saturating_sub(earlier.submissions),
            dispatches: self.dispatches.saturating_sub(earlier.dispatches),
            hard_waits: self.hard_waits.saturating_sub(earlier.hard_waits),
            matrix_readbacks: self
                .matrix_readbacks
                .saturating_sub(earlier.matrix_readbacks),
            upload_calls: self.upload_calls.saturating_sub(earlier.upload_calls),
            upload_bytes: self.upload_bytes.saturating_sub(earlier.upload_bytes),
            readback_calls: self.readback_calls.saturating_sub(earlier.readback_calls),
            readback_bytes: self.readback_bytes.saturating_sub(earlier.readback_bytes),
            staging_allocations: self
                .staging_allocations
                .saturating_sub(earlier.staging_allocations),
        }
    }
}

/// Expected synchronization topology for one logical SCF cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfPipelinePhase {
    /// Existing potential/Fock/density bridge.
    Bridge,
    /// Potential and base Fock are fused; CPU owns density and one Fock map remains.
    FusedHybrid,
    /// Complete SCF cycle is device-resident; the host receives compact status.
    Resident,
    /// Several resident cycles are encoded in each queue submission.
    ResidentChunked {
        /// Number of logical cycles encoded per submission.
        cycles_per_submission: u32,
    },
}

impl ScfPipelinePhase {
    /// Exact structural contract for a measurement containing `cycles` cycles.
    pub fn expected_counters(self, cycles: u64) -> ScfStructuralCounters {
        match self {
            Self::Bridge => ScfStructuralCounters {
                submissions: 6 * cycles,
                hard_waits: 3 * cycles,
                matrix_readbacks: 3 * cycles,
                ..ScfStructuralCounters::default()
            },
            Self::FusedHybrid => ScfStructuralCounters {
                submissions: cycles,
                hard_waits: cycles,
                matrix_readbacks: cycles,
                ..ScfStructuralCounters::default()
            },
            Self::Resident => ScfStructuralCounters {
                submissions: cycles,
                ..ScfStructuralCounters::default()
            },
            Self::ResidentChunked {
                cycles_per_submission,
            } => {
                let chunk = u64::from(cycles_per_submission.max(1));
                ScfStructuralCounters {
                    submissions: cycles.div_ceil(chunk),
                    ..ScfStructuralCounters::default()
                }
            }
        }
    }
}

/// Closed numeric interval fixed before an experiment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpectedInterval {
    /// Inclusive lower endpoint.
    pub lower: f64,
    /// Inclusive upper endpoint.
    pub upper: f64,
}

impl ExpectedInterval {
    /// Construct a finite ordered interval.
    pub fn new(lower: f64, upper: f64) -> Result<Self, ExpectationError> {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(ExpectationError::InvalidInterval { lower, upper });
        }
        Ok(Self { lower, upper })
    }

    /// Test whether a value lies in this interval.
    pub fn contains(self, value: f64) -> bool {
        value.is_finite() && value >= self.lower && value <= self.upper
    }
}

/// Immutable prediction recorded before executing a performance experiment.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfExperimentExpectation {
    /// Stable experiment name.
    pub name: String,
    /// Pipeline topology under test.
    pub phase: ScfPipelinePhase,
    /// Number of logical cycles represented by the observation.
    pub cycles: u64,
    /// Expected elapsed-time interval in milliseconds.
    pub elapsed_ms: ExpectedInterval,
    /// Maximum absolute final-energy deviation in Hartree.
    pub max_abs_energy_delta: f64,
    /// Maximum accepted SCF iteration-count difference.
    pub max_iteration_delta: u64,
}

impl ScfExperimentExpectation {
    /// Validate a complete expectation before the workload is executed.
    pub fn validate(&self) -> Result<(), ExpectationError> {
        if self.name.trim().is_empty() {
            return Err(ExpectationError::EmptyName);
        }
        if self.cycles == 0 {
            return Err(ExpectationError::ZeroCycles);
        }
        if !self.max_abs_energy_delta.is_finite() || self.max_abs_energy_delta < 0.0 {
            return Err(ExpectationError::InvalidEnergyTolerance(
                self.max_abs_energy_delta,
            ));
        }
        Ok(())
    }

    /// Structural counters predicted by this experiment.
    pub fn expected_counters(&self) -> ScfStructuralCounters {
        self.phase.expected_counters(self.cycles)
    }
}

/// Measurement collected after an expectation has been fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfExperimentObservation {
    /// Measured elapsed time in milliseconds.
    pub elapsed_ms: f64,
    /// Absolute final-energy difference against the reference in Hartree.
    pub abs_energy_delta: f64,
    /// Absolute SCF iteration-count difference against the reference.
    pub iteration_delta: u64,
    /// Structural telemetry delta.
    pub counters: ScfStructuralCounters,
}

/// Classification of an observed timing relative to its prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimingAssessment {
    /// Observation lies in the predicted interval.
    Matched,
    /// Lower latency than the prediction.
    BetterThanExpected,
    /// Higher latency than the prediction.
    WorseThanExpected,
    /// Timing value is non-finite.
    Invalid,
}

/// Complete acceptance result.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfExperimentAssessment {
    /// Timing classification.
    pub timing: TimingAssessment,
    /// Structural counter contract passed exactly.
    pub structural_gate_passed: bool,
    /// Final-energy parity passed.
    pub energy_gate_passed: bool,
    /// Iteration-count parity passed.
    pub iteration_gate_passed: bool,
}

impl ScfExperimentAssessment {
    /// True only when all scientific and structural gates pass and timing is finite.
    pub fn accepted(&self) -> bool {
        self.timing != TimingAssessment::Invalid
            && self.structural_gate_passed
            && self.energy_gate_passed
            && self.iteration_gate_passed
    }
}

/// Compare a post-run observation against a pre-run expectation.
pub fn assess_experiment(
    expectation: &ScfExperimentExpectation,
    observation: ScfExperimentObservation,
) -> Result<ScfExperimentAssessment, ExpectationError> {
    expectation.validate()?;
    let timing = if !observation.elapsed_ms.is_finite() {
        TimingAssessment::Invalid
    } else if observation.elapsed_ms < expectation.elapsed_ms.lower {
        TimingAssessment::BetterThanExpected
    } else if observation.elapsed_ms > expectation.elapsed_ms.upper {
        TimingAssessment::WorseThanExpected
    } else {
        TimingAssessment::Matched
    };
    Ok(ScfExperimentAssessment {
        timing,
        structural_gate_passed: observation.counters == expectation.expected_counters(),
        energy_gate_passed: observation.abs_energy_delta.is_finite()
            && observation.abs_energy_delta <= expectation.max_abs_energy_delta,
        iteration_gate_passed: observation.iteration_delta <= expectation.max_iteration_delta,
    })
}

/// Invalid prediction supplied before an experiment.
#[derive(Debug, Clone, PartialEq)]
pub enum ExpectationError {
    /// Experiment name is empty.
    EmptyName,
    /// Experiment describes no cycles.
    ZeroCycles,
    /// Interval endpoints are invalid.
    InvalidInterval { lower: f64, upper: f64 },
    /// Energy tolerance is negative or non-finite.
    InvalidEnergyTolerance(f64),
}

impl fmt::Display for ExpectationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => formatter.write_str("experiment expectation name is empty"),
            Self::ZeroCycles => formatter.write_str("experiment expectation has zero cycles"),
            Self::InvalidInterval { lower, upper } => write!(
                formatter,
                "experiment interval [{lower}, {upper}] is invalid"
            ),
            Self::InvalidEnergyTolerance(value) => {
                write!(formatter, "energy tolerance {value} is invalid")
            }
        }
    }
}

impl std::error::Error for ExpectationError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_contracts_match_reviewed_pipeline_targets() {
        assert_eq!(
            ScfPipelinePhase::Bridge.expected_counters(4),
            ScfStructuralCounters {
                submissions: 24,
                hard_waits: 12,
                matrix_readbacks: 12,
                ..ScfStructuralCounters::default()
            }
        );
        assert_eq!(
            ScfPipelinePhase::FusedHybrid.expected_counters(4),
            ScfStructuralCounters {
                submissions: 4,
                hard_waits: 4,
                matrix_readbacks: 4,
                ..ScfStructuralCounters::default()
            }
        );
        assert_eq!(
            ScfPipelinePhase::ResidentChunked {
                cycles_per_submission: 4,
            }
            .expected_counters(9)
            .submissions,
            3
        );
    }

    #[test]
    fn assessment_rejects_structural_regression_even_when_timing_improves() {
        let expectation = ScfExperimentExpectation {
            name: "fused-hybrid".to_string(),
            phase: ScfPipelinePhase::FusedHybrid,
            cycles: 10,
            elapsed_ms: ExpectedInterval::new(8.0, 12.0).unwrap(),
            max_abs_energy_delta: 1.0e-6,
            max_iteration_delta: 0,
        };
        let observation = ScfExperimentObservation {
            elapsed_ms: 7.0,
            abs_energy_delta: 0.0,
            iteration_delta: 0,
            counters: ScfPipelinePhase::Bridge.expected_counters(10),
        };
        let assessment = assess_experiment(&expectation, observation).unwrap();
        assert_eq!(assessment.timing, TimingAssessment::BetterThanExpected);
        assert!(!assessment.structural_gate_passed);
        assert!(!assessment.accepted());
    }
}
