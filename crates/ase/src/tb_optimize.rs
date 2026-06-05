use crate::{Atoms, Result, TbCalculator};
use mctc::env::Real;
use tblite::optimize::lbfgs::{LbfgsTraceEntry, LineSearchMode};

const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
const HARTREE_TO_EV: Real = 27.211_386_245_988;

/// Backend-native tblite/xTB LBFGS shortcut.
///
/// This is intentionally separate from the ASE-style [`crate::Optimizable`]
/// optimizer stack. It delegates the full optimization to the tblite backend,
/// so it is useful for fast xTB-only workflows but does not provide the generic
/// optimizer/filter behavior used by `BFGS`, NEB, or dimer.
#[derive(Debug, Clone)]
pub struct TbOptimizer {
    max_steps: usize,
    fmax: Real,
    maxstep_bohr: Real,
    alpha: Real,
    memory: usize,
    damping: Real,
    line_search: LineSearchMode,
    max_line_search_steps: usize,
    optimize_cell: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub converged: bool,
    pub steps: usize,
    pub final_energy: Real,
    pub evaluations: usize,
    pub trace: Vec<LbfgsTraceEntry>,
    pub final_force_rms: Real,
    pub final_force_max: Real,
    pub final_cell_gradient_rms: Real,
    pub final_cell_gradient_max: Real,
}

impl TbOptimizer {
    pub fn lbfgs() -> Self {
        Self {
            max_steps: 250,
            fmax: 1.0e-4,
            maxstep_bohr: 0.2 / BOHR_TO_ANGSTROM,
            alpha: 70.0,
            memory: 100,
            damping: 1.0,
            line_search: LineSearchMode::Armijo,
            max_line_search_steps: 20,
            optimize_cell: None,
        }
    }

    pub fn lbfgs_line_search() -> Self {
        Self {
            line_search: LineSearchMode::MoreThuente,
            max_line_search_steps: 50,
            ..Self::lbfgs()
        }
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_fmax(mut self, fmax: Real) -> Self {
        self.fmax = fmax;
        self
    }

    pub fn with_maxstep_angstrom(mut self, maxstep: Real) -> Self {
        self.maxstep_bohr = maxstep / BOHR_TO_ANGSTROM;
        self
    }

    pub fn with_maxstep_bohr(mut self, maxstep: Real) -> Self {
        self.maxstep_bohr = maxstep;
        self
    }

    pub fn with_alpha(mut self, alpha: Real) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_memory(mut self, memory: usize) -> Self {
        self.memory = memory;
        self
    }

    pub fn with_damping(mut self, damping: Real) -> Self {
        self.damping = damping;
        self
    }

    pub fn with_line_search(mut self, line_search: LineSearchMode) -> Self {
        self.line_search = line_search;
        self
    }

    pub fn with_max_line_search_steps(mut self, max_line_search_steps: usize) -> Self {
        self.max_line_search_steps = max_line_search_steps;
        self
    }

    pub fn with_optimize_cell(mut self, optimize_cell: bool) -> Self {
        self.optimize_cell = Some(optimize_cell);
        self
    }

    pub fn run(&self, atoms: &mut Atoms, calc: &mut TbCalculator) -> Result<OptimizationResult> {
        let mut settings = calc.optimize_settings();
        self.apply_to_tblite_settings(&mut settings);
        settings.fixed_atoms = atoms.fixed_atom_mask();

        let result = calc.tb().optimize(atoms.structure_mut(), &settings)?;
        calc.reset();

        Ok(OptimizationResult {
            converged: result.converged,
            steps: result.cycles,
            final_energy: result.final_singlepoint.energy,
            evaluations: result.evaluations,
            trace: result.trace,
            final_force_rms: result.metrics.force_rms,
            final_force_max: result.metrics.force_max,
            final_cell_gradient_rms: result.metrics.cell_gradient_rms,
            final_cell_gradient_max: result.metrics.cell_gradient_max,
        })
    }

    fn apply_to_tblite_settings(&self, settings: &mut tblite::xtb::OptimizationSettings) {
        settings.max_cycles = self.max_steps;
        settings.max_atom_step = self.maxstep_bohr;
        settings.lbfgs_alpha = self.alpha * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM / HARTREE_TO_EV;
        settings.lbfgs_adaptive_scaling = false;
        settings.history_size = self.memory;
        settings.damping = self.damping;
        settings.line_search = self.line_search;
        settings.max_line_search_steps = self.max_line_search_steps;
        settings.force_rms_tolerance = self.fmax;
        settings.force_max_tolerance = self.fmax;
        settings.cell_rms_tolerance = self.fmax;
        settings.cell_max_tolerance = self.fmax;
        if let Some(optimize_cell) = self.optimize_cell {
            settings.optimize_cell = optimize_cell;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmax_maps_to_max_force_tolerance() {
        let optimizer = TbOptimizer::lbfgs().with_max_steps(7).with_fmax(0.125);
        let mut settings = tblite::xtb::OptimizationSettings::default();
        optimizer.apply_to_tblite_settings(&mut settings);

        assert_eq!(settings.max_cycles, 7);
        assert_eq!(settings.force_max_tolerance, 0.125);
        assert_eq!(settings.force_rms_tolerance, 0.125);
    }

    #[test]
    fn line_search_optimizer_exposes_ase_style_controls() {
        let optimizer = TbOptimizer::lbfgs_line_search()
            .with_max_steps(7)
            .with_fmax(0.125)
            .with_maxstep_angstrom(0.2)
            .with_alpha(70.0)
            .with_memory(100)
            .with_max_line_search_steps(8);
        let mut settings = tblite::xtb::OptimizationSettings::default();
        optimizer.apply_to_tblite_settings(&mut settings);

        assert_eq!(settings.max_cycles, 7);
        assert_eq!(settings.history_size, 100);
        assert_eq!(settings.max_line_search_steps, 8);
        assert_eq!(
            settings.line_search,
            tblite::optimize::lbfgs::LineSearchMode::MoreThuente
        );
        let expected_alpha = 70.0 * 0.529_177_210_92 * 0.529_177_210_92 / 27.211_386_245_988;
        assert!((settings.lbfgs_alpha - expected_alpha).abs() < 1.0e-12);
        assert!((settings.max_atom_step - 0.2 / 0.529_177_210_92).abs() < 1.0e-12);
    }
}
