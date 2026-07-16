use crate::scf::types::ScfAutoTrahSettings;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AutoTrahRecommendation {
    pub iteration: usize,
    pub slope_per_iteration: f64,
    pub decades_decrease: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct AutoTrahMonitor {
    settings: ScfAutoTrahSettings,
    samples: Vec<(usize, f64)>,
    recommendation: Option<AutoTrahRecommendation>,
}

impl AutoTrahMonitor {
    pub(crate) fn new(settings: ScfAutoTrahSettings) -> Self {
        let interpolation_points = settings.interpolation_points.max(2);
        Self {
            settings: ScfAutoTrahSettings {
                interpolation_points,
                min_iterations: settings.min_iterations.max(interpolation_points),
                trigger_decades: settings.trigger_decades.max(0.0),
                ..settings
            },
            samples: Vec::with_capacity(interpolation_points),
            recommendation: None,
        }
    }

    pub(crate) fn record_gradient(
        &mut self,
        iteration: usize,
        gradient_norm: f64,
    ) -> Option<AutoTrahRecommendation> {
        if !self.settings.enabled {
            return None;
        }
        if let Some(recommendation) = self.recommendation {
            return Some(recommendation);
        }
        if !gradient_norm.is_finite() || gradient_norm <= 0.0 {
            return None;
        }

        self.samples.push((iteration, gradient_norm.log10()));
        if self.samples.len() > self.settings.interpolation_points {
            self.samples.remove(0);
        }
        if iteration < self.settings.min_iterations
            || self.samples.len() < self.settings.interpolation_points
        {
            return None;
        }

        let window = &self.samples[self.samples.len() - self.settings.interpolation_points..];
        let slope = linear_slope(window);
        let first_iteration = window
            .first()
            .map(|(iteration, _)| *iteration)
            .unwrap_or(iteration);
        let span = iteration.saturating_sub(first_iteration).max(1) as f64;
        let decades_decrease = -slope * span;
        if decades_decrease < self.settings.trigger_decades {
            let recommendation = AutoTrahRecommendation {
                iteration,
                slope_per_iteration: slope,
                decades_decrease,
            };
            self.recommendation = Some(recommendation);
            Some(recommendation)
        } else {
            None
        }
    }
}

fn linear_slope(samples: &[(usize, f64)]) -> f64 {
    let n = samples.len() as f64;
    if samples.len() < 2 {
        return 0.0;
    }
    let mean_x = samples
        .iter()
        .map(|(iteration, _)| *iteration as f64)
        .sum::<f64>()
        / n;
    let mean_y = samples.iter().map(|(_, value)| *value).sum::<f64>() / n;
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for (iteration, value) in samples.iter().copied() {
        let dx = iteration as f64 - mean_x;
        numerator += dx * (value - mean_y);
        denominator += dx * dx;
    }
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_settings() -> ScfAutoTrahSettings {
        ScfAutoTrahSettings {
            enabled: true,
            min_iterations: 4,
            interpolation_points: 4,
            trigger_decades: 1.0,
        }
    }

    #[test]
    fn autotrah_waits_for_minimum_iteration_count() {
        let mut monitor = AutoTrahMonitor::new(test_settings());

        assert!(monitor.record_gradient(1, 1.0).is_none());
        assert!(monitor.record_gradient(2, 0.95).is_none());
        assert!(monitor.record_gradient(3, 0.90).is_none());
    }

    #[test]
    fn autotrah_recommends_switch_for_slow_log_gradient_decrease() {
        let mut monitor = AutoTrahMonitor::new(test_settings());

        monitor.record_gradient(1, 1.0);
        monitor.record_gradient(2, 0.95);
        monitor.record_gradient(3, 0.90);
        let recommendation = monitor.record_gradient(4, 0.85).unwrap();

        assert_eq!(recommendation.iteration, 4);
        assert!(recommendation.decades_decrease < 1.0);
        assert!(recommendation.slope_per_iteration < 0.0);
    }

    #[test]
    fn autotrah_does_not_recommend_switch_for_fast_log_gradient_decrease() {
        let mut monitor = AutoTrahMonitor::new(test_settings());

        monitor.record_gradient(1, 1.0);
        monitor.record_gradient(2, 0.1);
        monitor.record_gradient(3, 0.01);
        let recommendation = monitor.record_gradient(4, 0.001);

        assert!(recommendation.is_none());
    }

    #[test]
    fn autotrah_ignores_nonpositive_or_nonfinite_gradients() {
        let mut monitor = AutoTrahMonitor::new(test_settings());

        monitor.record_gradient(1, 1.0);
        monitor.record_gradient(2, 0.0);
        monitor.record_gradient(3, f64::NAN);
        let recommendation = monitor.record_gradient(4, 0.9);

        assert!(recommendation.is_none());
    }
}
