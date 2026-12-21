use mctc::env::Real;

use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct LbfgsSettings {
    pub max_iterations: usize,
    pub history_size: usize,
    pub line_search: LineSearchMode,
    pub armijo: Real,
    pub wolfe_c1: Real,
    pub wolfe_c2: Real,
    pub wolfe_step_max: Real,
    pub step_decrease: Real,
    pub max_line_search_steps: usize,
    pub min_step: Real,
    pub curvature_epsilon: Real,
    pub initial_inverse_hessian: Real,
    pub adaptive_initial_inverse_hessian: bool,
    pub damping: Real,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineSearchMode {
    Armijo,
    MoreThuente,
}

impl Default for LbfgsSettings {
    fn default() -> Self {
        Self {
            max_iterations: 250,
            history_size: 10,
            line_search: LineSearchMode::Armijo,
            armijo: 1.0e-4,
            wolfe_c1: 0.23,
            wolfe_c2: 0.46,
            wolfe_step_max: 50.0,
            step_decrease: 0.5,
            max_line_search_steps: 20,
            min_step: 1.0e-8,
            curvature_epsilon: 1.0e-12,
            initial_inverse_hessian: 1.0,
            adaptive_initial_inverse_hessian: true,
            damping: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LbfgsEvaluation<T> {
    pub value: Real,
    pub gradient: Vec<Real>,
    pub aux: T,
}

#[derive(Debug, Clone)]
pub struct LbfgsResult<T> {
    pub x: Vec<Real>,
    pub value: Real,
    pub gradient: Vec<Real>,
    pub iterations: usize,
    pub evaluations: usize,
    pub converged: bool,
    pub trace: Vec<LbfgsTraceEntry>,
    pub aux: T,
}

#[derive(Debug, Clone)]
pub struct LbfgsTraceEntry {
    pub step: usize,
    pub evaluations: usize,
    pub value: Real,
    pub gradient_norm: Real,
    pub alpha: Real,
    pub max_displacement: Real,
    pub history_len: usize,
    pub curvature: Real,
}

pub trait StepController {
    /// Estimate work from endpoint slopes when energy differences lose precision.
    fn integrate_slopes(&self) -> bool { false }

    fn max_step_alpha(&self, x: &[Real], direction: &[Real]) -> Result<Real>;

    fn scale_direction(&self, x: &[Real], direction: &mut [Real]) -> Result<()>;

    fn clip_alpha_step(
        &self,
        x: &[Real],
        direction: &[Real],
        old_alpha: Real,
        proposed_alpha: Real,
    ) -> Result<Real> {
        let delta = proposed_alpha - old_alpha;
        if delta == 0.0 {
            return Ok(proposed_alpha);
        }
        let step = direction
            .iter()
            .map(|value| value * delta)
            .collect::<Vec<_>>();
        let scale = self.max_step_alpha(x, &step)?;
        if scale.is_finite() && scale < 1.0 {
            Ok(old_alpha + delta * scale)
        } else {
            Ok(proposed_alpha)
        }
    }

    fn step_norm(&self, _x: &[Real], step: &[Real]) -> Result<Real> {
        Ok(norm(step))
    }

    fn gradient_norm(&self, gradient: &[Real]) -> Result<Real> {
        Ok(norm(gradient))
    }
}

#[derive(Debug, Clone)]
struct HistoryEntry {
    s: Vec<Real>,
    y: Vec<Real>,
    rho: Real,
}

#[derive(Debug, Clone)]
struct LineSearchOutcome<T> {
    x: Vec<Real>,
    evaluation: LbfgsEvaluation<T>,
    alpha: Real,
}

fn dot(lhs: &[Real], rhs: &[Real]) -> Real {
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum()
}

fn norm(values: &[Real]) -> Real {
    dot(values, values).sqrt()
}

fn axpy(dst: &mut [Real], alpha: Real, src: &[Real]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

fn scale(values: &mut [Real], alpha: Real) {
    for value in values {
        *value *= alpha;
    }
}

fn difference(lhs: &[Real], rhs: &[Real]) -> Vec<Real> {
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a - b).collect()
}

fn initial_inverse_hessian_scale(settings: &LbfgsSettings, history: &[HistoryEntry]) -> Real {
    if settings.adaptive_initial_inverse_hessian {
        if let Some(entry) = history.last() {
            let sy = dot(&entry.s, &entry.y);
            let yy = dot(&entry.y, &entry.y);
            if yy.abs() > 1.0e-20 {
                return sy / yy;
            }
        }
    }
    settings.initial_inverse_hessian
}

fn compute_direction(
    gradient: &[Real],
    history: &[HistoryEntry],
    settings: &LbfgsSettings,
) -> Vec<Real> {
    let h0 = initial_inverse_hessian_scale(settings, history);
    if history.is_empty() {
        return gradient.iter().map(|value| -h0 * value).collect();
    }

    let mut q = gradient.to_vec();
    let mut alpha_values = Vec::with_capacity(history.len());
    for entry in history.iter().rev() {
        let alpha = entry.rho * dot(&entry.s, &q);
        alpha_values.push(alpha);
        axpy(&mut q, -alpha, &entry.y);
    }

    scale(&mut q, h0);

    for (entry, alpha) in history.iter().zip(alpha_values.iter().rev()) {
        let beta = entry.rho * dot(&entry.y, &q);
        axpy(&mut q, alpha - beta, &entry.s);
    }

    scale(&mut q, -1.0);
    q
}

fn armijo_line_search<T, F>(
    x: &[Real],
    value: Real,
    gradient: &[Real],
    direction: &[Real],
    settings: &LbfgsSettings,
    max_alpha: Real,
    objective: &mut F,
    integrate_slopes: bool,
    evaluations: &mut usize,
) -> Result<Option<LineSearchOutcome<T>>>
where
    T: Clone,
    F: FnMut(&[Real]) -> Result<LbfgsEvaluation<T>>,
{
    let directional_derivative = dot(gradient, direction);
    if !directional_derivative.is_finite() {
        return Err(Error::Numerical(
            "invalid line-search directional derivative".to_string(),
        ));
    }
    if directional_derivative >= 0.0 {
        return Ok(None);
    }

    let mut alpha = if max_alpha.is_finite() {
        max_alpha.min(1.0)
    } else {
        1.0
    };
    let mut last_error = None;
    for _ in 0..settings.max_line_search_steps {
        if alpha < settings.min_step {
            break;
        }

        let mut trial_x = x.to_vec();
        axpy(&mut trial_x, alpha, direction);
        match objective(&trial_x) {
            Ok(trial) => {
                *evaluations += 1;
                let sufficient_decrease = if integrate_slopes {
                    // Trapezoidal work is exact for a quadratic. Avoid subtracting
                    // extensive f32 energies at the force convergence threshold.
                    let slope = dot(&trial.gradient, direction);
                    trial.value.is_finite() && slope.is_finite()
                        && 0.5 * (directional_derivative + slope) <= settings.armijo * directional_derivative
                } else {
                    trial.value <= value + settings.armijo * alpha * directional_derivative
                };
                if sufficient_decrease {
                    return Ok(Some(LineSearchOutcome {
                        x: trial_x,
                        evaluation: trial,
                        alpha,
                    }));
                }
            }
            Err(err) => {
                last_error = Some(err);
            }
        }
        alpha *= settings.step_decrease;
    }

    if let Some(err) = last_error {
        match err {
            Error::Convergence(_) | Error::ScfSolver(_) | Error::Numerical(_) => Ok(None),
            other => Err(other),
        }
    } else {
        Ok(None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoreThuenteTask {
    Start,
    FunctionGradient,
    Convergence,
    Warning,
    Error,
}

#[derive(Debug, Clone)]
struct MoreThuenteState {
    xtol: Real,
    stpmin: Real,
    stpmax: Real,
    xtrapl: Real,
    xtrapu: Real,
    old_stp: Real,
    task: MoreThuenteTask,
    no_update: bool,
    bracket: bool,
    stage: i32,
    ginit: Real,
    gtest: Real,
    gx: Real,
    gy: Real,
    finit: Real,
    fx: Real,
    fy: Real,
    stx: Real,
    sty: Real,
    stmin: Real,
    stmax: Real,
    width: Real,
    width1: Real,
}

impl MoreThuenteState {
    fn new(settings: &LbfgsSettings) -> Self {
        Self {
            xtol: 1.0e-14,
            stpmin: settings.min_step,
            stpmax: settings.wolfe_step_max,
            xtrapl: 1.1,
            xtrapu: 4.0,
            old_stp: 0.0,
            task: MoreThuenteTask::Start,
            no_update: false,
            bracket: false,
            stage: 1,
            ginit: 0.0,
            gtest: 0.0,
            gx: 0.0,
            gy: 0.0,
            finit: 0.0,
            fx: 0.0,
            fy: 0.0,
            stx: 0.0,
            sty: 0.0,
            stmin: 0.0,
            stmax: 0.0,
            width: 0.0,
            width1: 0.0,
        }
    }

    fn step<C>(
        &mut self,
        mut stp: Real,
        f: Real,
        g: Real,
        c1: Real,
        c2: Real,
        x: &[Real],
        direction: &[Real],
        controller: &C,
    ) -> Result<Real>
    where
        C: StepController,
    {
        if self.task == MoreThuenteTask::Start {
            if stp < self.stpmin
                || stp > self.stpmax
                || g >= 0.0
                || c1 < 0.0
                || c2 < 0.0
                || self.xtol < 0.0
                || self.stpmin < 0.0
                || self.stpmax < self.stpmin
            {
                self.task = MoreThuenteTask::Error;
                return Ok(stp);
            }

            self.bracket = false;
            self.stage = 1;
            self.finit = f;
            self.ginit = g;
            self.gtest = c1 * self.ginit;
            self.width = self.stpmax - self.stpmin;
            self.width1 = self.width / 0.5;
            self.stx = 0.0;
            self.fx = self.finit;
            self.gx = self.ginit;
            self.sty = 0.0;
            self.fy = self.finit;
            self.gy = self.ginit;
            self.stmin = 0.0;
            self.stmax = stp + self.xtrapu * stp;
            self.task = MoreThuenteTask::FunctionGradient;
            return self.determine_step(stp, x, direction, controller);
        }

        let ftest = self.finit + stp * self.gtest;
        if self.stage == 1 && f < ftest && g >= 0.0 {
            self.stage = 2;
        }

        if self.bracket && (stp <= self.stmin || stp >= self.stmax) {
            self.task = MoreThuenteTask::Warning;
        }
        if self.bracket && self.stmax - self.stmin <= self.xtol * self.stmax {
            self.task = MoreThuenteTask::Warning;
        }
        if stp == self.stpmax && f <= ftest && g <= self.gtest {
            self.task = MoreThuenteTask::Warning;
        }
        if stp == self.stpmin && (f > ftest || g >= self.gtest) {
            self.task = MoreThuenteTask::Warning;
        }
        if f <= ftest && g.abs() <= c2 * (-self.ginit) {
            self.task = MoreThuenteTask::Convergence;
        }

        if self.task == MoreThuenteTask::Warning || self.task == MoreThuenteTask::Convergence {
            return Ok(stp);
        }

        stp = self.update(stp, f, g, x, direction, controller)?;

        if self.bracket {
            if (self.sty - self.stx).abs() >= 0.66 * self.width1 {
                stp = self.stx + 0.5 * (self.sty - self.stx);
            }
            self.width1 = self.width;
            self.width = (self.sty - self.stx).abs();
        }

        if self.bracket {
            self.stmin = self.stx.min(self.sty);
            self.stmax = self.stx.max(self.sty);
        } else {
            self.stmin = stp + self.xtrapl * (stp - self.stx);
            self.stmax = stp + self.xtrapu * (stp - self.stx);
        }

        stp = stp.max(self.stpmin).min(self.stpmax);

        if self.stx == stp && stp == self.stpmax && self.stmin > self.stpmax {
            self.no_update = true;
        }

        if (self.bracket && (stp < self.stmin || stp >= self.stmax))
            || (self.bracket && self.stmax - self.stmin < self.xtol * self.stmax)
        {
            stp = self.stx;
        }

        self.task = MoreThuenteTask::FunctionGradient;
        Ok(stp)
    }

    fn update<C>(
        &mut self,
        stp: Real,
        fp: Real,
        gp: Real,
        x: &[Real],
        direction: &[Real],
        controller: &C,
    ) -> Result<Real>
    where
        C: StepController,
    {
        let sign = gp * (self.gx / self.gx.abs());
        let mut stpf;

        if fp > self.fx {
            let theta = 3.0 * (self.fx - fp) / (stp - self.stx) + self.gx + gp;
            let s = theta.abs().max(self.gx.abs()).max(gp.abs());
            let gamma = {
                let mut value = s * ((theta / s).powi(2) - (self.gx / s) * (gp / s)).sqrt();
                if stp < self.stx {
                    value = -value;
                }
                value
            };
            let p = (gamma - self.gx) + theta;
            let q = ((gamma - self.gx) + gamma) + gp;
            let r = p / q;
            let stpc = self.stx + r * (stp - self.stx);
            let stpq = self.stx
                + ((self.gx / ((self.fx - fp) / (stp - self.stx) + self.gx)) / 2.0)
                    * (stp - self.stx);
            stpf = if (stpc - self.stx).abs() < (stpq - self.stx).abs() {
                stpc
            } else {
                stpc + (stpq - stpc) / 2.0
            };
            self.bracket = true;
        } else if sign < 0.0 {
            let theta = 3.0 * (self.fx - fp) / (stp - self.stx) + self.gx + gp;
            let s = theta.abs().max(self.gx.abs()).max(gp.abs());
            let gamma = {
                let mut value = s * ((theta / s).powi(2) - (self.gx / s) * (gp / s)).sqrt();
                if stp > self.stx {
                    value = -value;
                }
                value
            };
            let p = (gamma - gp) + theta;
            let q = ((gamma - gp) + gamma) + self.gx;
            let r = p / q;
            let stpc = stp + r * (self.stx - stp);
            let stpq = stp + (gp / (gp - self.gx)) * (self.stx - stp);
            stpf = if (stpc - stp).abs() > (stpq - stp).abs() {
                stpc
            } else {
                stpq
            };
            self.bracket = true;
        } else if gp.abs() < self.gx.abs() {
            let theta = 3.0 * (self.fx - fp) / (stp - self.stx) + self.gx + gp;
            let s = theta.abs().max(self.gx.abs()).max(gp.abs());
            let gamma = {
                let mut value =
                    s * Real::max(0.0, (theta / s).powi(2) - (self.gx / s) * (gp / s)).sqrt();
                if stp > self.stx {
                    value = -value;
                }
                value
            };
            let p = (gamma - gp) + theta;
            let q = (gamma + (self.gx - gp)) + gamma;
            let r = p / q;
            let stpc = if r < 0.0 && gamma != 0.0 {
                stp + r * (self.stx - stp)
            } else if stp > self.stx {
                self.stpmax
            } else {
                self.stpmin
            };
            let stpq = stp + (gp / (gp - self.gx)) * (self.stx - stp);
            if self.bracket {
                stpf = if (stpc - stp).abs() < (stpq - stp).abs() {
                    stpc
                } else {
                    stpq
                };
                if stp > self.stx {
                    stpf = Real::min(stp + 0.66 * (self.sty - stp), stpf);
                } else {
                    stpf = Real::max(stp + 0.66 * (self.sty - stp), stpf);
                }
            } else {
                stpf = if (stpc - stp).abs() > (stpq - stp).abs() {
                    stpc
                } else {
                    stpq
                };
                stpf = stpf.min(self.stpmax).max(self.stpmin);
            }
        } else if self.bracket {
            let theta = 3.0 * (fp - self.fy) / (self.sty - stp) + self.gy + gp;
            let s = theta.abs().max(self.gy.abs()).max(gp.abs());
            let gamma = {
                let mut value = s * ((theta / s).powi(2) - (self.gy / s) * (gp / s)).sqrt();
                if stp > self.sty {
                    value = -value;
                }
                value
            };
            let p = (gamma - gp) + theta;
            let q = ((gamma - gp) + gamma) + self.gy;
            let r = p / q;
            stpf = stp + r * (self.sty - stp);
        } else if stp > self.stx {
            stpf = self.stpmax;
        } else {
            stpf = self.stpmin;
        }

        if fp > self.fx {
            self.sty = stp;
            self.fy = fp;
            self.gy = gp;
        } else {
            if sign < 0.0 {
                self.sty = self.stx;
                self.fy = self.fx;
                self.gy = self.gx;
            }
            self.stx = stp;
            self.fx = fp;
            self.gx = gp;
        }

        self.determine_step(stpf, x, direction, controller)
    }

    fn determine_step<C>(
        &self,
        stp: Real,
        x: &[Real],
        direction: &[Real],
        controller: &C,
    ) -> Result<Real>
    where
        C: StepController,
    {
        controller.clip_alpha_step(x, direction, self.old_stp, stp)
    }
}

fn more_thuente_line_search<T, F, C>(
    x: &[Real],
    value: Real,
    gradient: &[Real],
    direction: &[Real],
    settings: &LbfgsSettings,
    objective: &mut F,
    evaluations: &mut usize,
    controller: &C,
) -> Result<Option<LineSearchOutcome<T>>>
where
    T: Clone,
    F: FnMut(&[Real]) -> Result<LbfgsEvaluation<T>>,
    C: StepController,
{
    let ginit = dot(gradient, direction);
    if !ginit.is_finite() {
        return Err(Error::Numerical(
            "invalid line-search directional derivative".to_string(),
        ));
    }
    if ginit >= 0.0 {
        return Ok(None);
    }

    let mut state = MoreThuenteState::new(settings);
    let mut alpha = 1.0;
    let mut phi = value;
    let mut derivative = ginit;
    let mut accepted: Option<LineSearchOutcome<T>> = None;

    for _ in 0..settings.max_line_search_steps {
        alpha = state.step(
            alpha,
            phi,
            derivative,
            settings.wolfe_c1,
            settings.wolfe_c2,
            x,
            direction,
            controller,
        )?;

        match state.task {
            MoreThuenteTask::FunctionGradient => {
                let mut trial_x = x.to_vec();
                axpy(&mut trial_x, alpha, direction);
                let trial = match objective(&trial_x) {
                    Ok(trial) => {
                        *evaluations += 1;
                        trial
                    }
                    Err(err) => match err {
                        Error::Convergence(_) | Error::ScfSolver(_) | Error::Numerical(_) => {
                            return Ok(None)
                        }
                        other => return Err(other),
                    },
                };
                phi = trial.value;
                derivative = dot(&trial.gradient, direction);
                state.old_stp = alpha;
                accepted = Some(LineSearchOutcome {
                    x: trial_x,
                    evaluation: trial,
                    alpha,
                });
                if state.no_update {
                    return Ok(accepted);
                }
            }
            MoreThuenteTask::Convergence => return Ok(accepted),
            MoreThuenteTask::Warning | MoreThuenteTask::Error => return Ok(None),
            MoreThuenteTask::Start => unreachable!("line search returned to START"),
        }
    }

    Ok(None)
}

fn line_search<T, F, C>(
    x: &[Real],
    value: Real,
    gradient: &[Real],
    direction: &[Real],
    settings: &LbfgsSettings,
    max_alpha: Real,
    objective: &mut F,
    evaluations: &mut usize,
    controller: &C,
) -> Result<Option<LineSearchOutcome<T>>>
where
    T: Clone,
    F: FnMut(&[Real]) -> Result<LbfgsEvaluation<T>>,
    C: StepController,
{
    match settings.line_search {
        LineSearchMode::Armijo => armijo_line_search(
            x,
            value,
            gradient,
            direction,
            settings,
            max_alpha,
            objective,
            controller.integrate_slopes(),
            evaluations,
        ),
        LineSearchMode::MoreThuente => more_thuente_line_search(
            x,
            value,
            gradient,
            direction,
            settings,
            objective,
            evaluations,
            controller,
        ),
    }
}

pub fn minimize<T, F, C, G>(
    x0: &[Real],
    initial: LbfgsEvaluation<T>,
    settings: &LbfgsSettings,
    controller: &C,
    mut objective: F,
    mut converged: G,
) -> Result<LbfgsResult<T>>
where
    T: Clone,
    F: FnMut(&[Real]) -> Result<LbfgsEvaluation<T>>,
    C: StepController,
    G: FnMut(&LbfgsEvaluation<T>, Real, usize) -> bool,
{
    if x0.len() != initial.gradient.len() {
        return Err(Error::InvalidInput(format!(
            "optimizer dimension mismatch: x={} grad={}",
            x0.len(),
            initial.gradient.len()
        )));
    }
    if settings.max_iterations == 0 {
        return Err(Error::InvalidInput(
            "L-BFGS requires max_iterations > 0".to_string(),
        ));
    }

    let mut x = x0.to_vec();
    let mut accepted = initial;
    let mut history = Vec::<HistoryEntry>::new();
    let mut evaluations = 1usize;
    let mut last_step_norm = Real::INFINITY;
    let mut trace = Vec::<LbfgsTraceEntry>::new();

    for iteration in 0..settings.max_iterations {
        if converged(&accepted, last_step_norm, iteration) {
            let converged_now = true;
            return Ok(LbfgsResult {
                x,
                value: accepted.value,
                gradient: accepted.gradient,
                iterations: iteration,
                evaluations,
                converged: converged_now,
                trace,
                aux: accepted.aux,
            });
        }

        let mut direction = compute_direction(&accepted.gradient, &history, settings);
        let history_len_for_direction = history.len();
        if settings.damping != 1.0 {
            scale(&mut direction, settings.damping);
        }
        if !direction.iter().all(|value| value.is_finite()) {
            if settings.line_search == LineSearchMode::MoreThuente {
                return Err(Error::Numerical(
                    "ASE L-BFGS produced a non-finite search direction".to_string(),
                ));
            } else {
                history.clear();
                direction = accepted.gradient.iter().map(|value| -value).collect();
            }
        }
        let max_alpha = controller.max_step_alpha(&x, &direction)?;
        if settings.line_search == LineSearchMode::Armijo {
            controller.scale_direction(&x, &mut direction)?;
        }
        if norm(&direction) < settings.min_step {
            let converged_now = converged(&accepted, 0.0, iteration);
            return Ok(LbfgsResult {
                x,
                value: accepted.value,
                gradient: accepted.gradient,
                iterations: iteration,
                evaluations,
                converged: converged_now,
                trace,
                aux: accepted.aux,
            });
        }

        let accepted_trial = match line_search(
            &x,
            accepted.value,
            &accepted.gradient,
            &direction,
            settings,
            max_alpha,
            &mut objective,
            &mut evaluations,
            controller,
        )? {
            Some(result) => Some(result),
            None => {
                if settings.line_search == LineSearchMode::MoreThuente {
                    return Err(Error::Numerical(
                        "ASE More-Thuente line search failed".to_string(),
                    ));
                }
                history.clear();
                let mut steepest = accepted
                    .gradient
                    .iter()
                    .map(|value| -value)
                    .collect::<Vec<_>>();
                if settings.damping != 1.0 {
                    scale(&mut steepest, settings.damping);
                }
                let steepest_max_alpha = controller.max_step_alpha(&x, &steepest)?;
                if settings.line_search == LineSearchMode::Armijo {
                    controller.scale_direction(&x, &mut steepest)?;
                }
                line_search(
                    &x,
                    accepted.value,
                    &accepted.gradient,
                    &steepest,
                    settings,
                    steepest_max_alpha,
                    &mut objective,
                    &mut evaluations,
                    controller,
                )?
            }
        };

        let Some(outcome) = accepted_trial else {
            return Ok(LbfgsResult {
                x,
                value: accepted.value,
                gradient: accepted.gradient,
                iterations: iteration + 1,
                evaluations,
                converged: false,
                trace,
                aux: accepted.aux,
            });
        };

        let trial_x = outcome.x;
        let trial = outcome.evaluation;
        let s = difference(&trial_x, &x);
        let y = difference(&trial.gradient, &accepted.gradient);
        let curvature = dot(&s, &y);
        if settings.line_search == LineSearchMode::MoreThuente {
            let rho = 1.0 / curvature;
            history.push(HistoryEntry {
                s: s.clone(),
                y,
                rho,
            });
            while history.len() > settings.history_size {
                history.remove(0);
            }
        } else if curvature > settings.curvature_epsilon {
            let rho = 1.0 / curvature;
            history.push(HistoryEntry {
                s: s.clone(),
                y,
                rho,
            });
            while history.len() > settings.history_size {
                history.remove(0);
            }
        } else {
            history.clear();
        }

        last_step_norm = controller.step_norm(&x, &s)?;
        let gradient_norm = controller.gradient_norm(&trial.gradient)?;
        trace.push(LbfgsTraceEntry {
            step: iteration + 1,
            evaluations,
            value: trial.value,
            gradient_norm,
            alpha: outcome.alpha,
            max_displacement: last_step_norm,
            history_len: history_len_for_direction,
            curvature,
        });
        x = trial_x;
        accepted = trial;
    }

    let converged_now = converged(&accepted, last_step_norm, settings.max_iterations);
    Ok(LbfgsResult {
        x,
        value: accepted.value,
        gradient: accepted.gradient,
        iterations: settings.max_iterations,
        evaluations,
        converged: converged_now,
        trace,
        aux: accepted.aux,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct IdentityController;

    impl StepController for IdentityController {
        fn max_step_alpha(&self, _x: &[Real], _direction: &[Real]) -> Result<Real> {
            Ok(Real::INFINITY)
        }

        fn scale_direction(&self, _x: &[Real], _direction: &mut [Real]) -> Result<()> {
            Ok(())
        }
    }

    struct BoundedController {
        max_step: Real,
    }

    impl StepController for BoundedController {
        fn max_step_alpha(&self, _x: &[Real], direction: &[Real]) -> Result<Real> {
            let length = norm(direction);
            if length > 0.0 {
                Ok(self.max_step / length)
            } else {
                Ok(Real::INFINITY)
            }
        }

        fn scale_direction(&self, _x: &[Real], direction: &mut [Real]) -> Result<()> {
            let length = norm(direction);
            if length > self.max_step {
                scale(direction, self.max_step / length);
            }
            Ok(())
        }
    }

    #[test]
    fn more_thuente_trace_records_accepted_alpha_and_history_used() {
        let x0 = vec![0.0];
        let initial = LbfgsEvaluation {
            value: 0.0,
            gradient: vec![-1.0],
            aux: (),
        };
        let settings = LbfgsSettings {
            max_iterations: 1,
            line_search: LineSearchMode::MoreThuente,
            initial_inverse_hessian: 1.0,
            adaptive_initial_inverse_hessian: false,
            max_line_search_steps: 4,
            ..LbfgsSettings::default()
        };
        let result = minimize(
            &x0,
            initial,
            &settings,
            &BoundedController { max_step: 0.25 },
            |x| {
                let value = -x[0] + 2.0 * x[0] * x[0];
                let gradient = -1.0 + 4.0 * x[0];
                Ok(LbfgsEvaluation {
                    value,
                    gradient: vec![gradient],
                    aux: (),
                })
            },
            |_, _, _| false,
        )
        .unwrap();

        assert_eq!(result.trace.len(), 1);
        assert!((result.trace[0].alpha - 0.25).abs() < 1.0e-12);
        assert!((result.trace[0].max_displacement - 0.25).abs() < 1.0e-12);
        assert_eq!(result.trace[0].history_len, 0);
    }

    #[test]
    fn test_lbfgs_converges_quadratic_bowl() {
        let x0 = vec![3.0, -2.0];
        let eval = LbfgsEvaluation {
            value: 13.0,
            gradient: vec![6.0, -4.0],
            aux: (),
        };
        let result = minimize(
            &x0,
            eval,
            &LbfgsSettings::default(),
            &IdentityController,
            |x| {
                Ok(LbfgsEvaluation {
                    value: x.iter().map(|value| value * value).sum(),
                    gradient: x.iter().map(|value| 2.0 * value).collect(),
                    aux: (),
                })
            },
            |eval, step_norm, _| norm(&eval.gradient) < 1.0e-8 || step_norm < 1.0e-10,
        )
        .unwrap();
        assert!(result.converged);
        assert!(norm(&result.gradient) < 1.0e-6);
    }
}
