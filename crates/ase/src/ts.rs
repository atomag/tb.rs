use crate::{
    Atoms, Calculator, ClimbingImageNeb, DimerControl, DimerOptimizable, Error, MinModeAtoms,
    NebMethod, NebOptimizable, Optimizable, OptimizerRunResult, Result, Vibrations, BFGS,
};
use mctc::env::Real;
use nalgebra::Vector3;

#[derive(Debug, Clone)]
pub struct TransitionStateWorkflowSettings {
    neb_max_steps: usize,
    dimer_max_steps: usize,
    fmax: Real,
    maxstep_bohr: Real,
    spring_constant: Real,
    vibration_check: bool,
}

#[derive(Debug, Clone)]
pub struct TransitionStateWorkflow {
    settings: TransitionStateWorkflowSettings,
}

#[derive(Debug, Clone)]
pub struct TransitionStateWorkflowResult {
    pub neb: OptimizerRunResult,
    pub dimer: Option<OptimizerRunResult>,
    pub saddle_image: usize,
    pub saddle_atoms: Atoms,
    pub vibrations: TransitionStateVibrationCheck,
    pub saddle_quality: SaddleQuality,
}

#[derive(Debug, Clone)]
pub struct TransitionStateVibrationCheck {
    pub checked: bool,
    pub has_imaginary_mode: bool,
    pub imaginary_modes: usize,
    pub lowest_frequency_cm_inv: Option<Real>,
}

#[derive(Debug, Clone)]
pub struct SaddleQuality {
    pub imaginary_modes: usize,
    pub neb_residual: Option<Real>,
    pub dimer_fmax: Option<Real>,
}

impl Default for TransitionStateWorkflowSettings {
    fn default() -> Self {
        Self::new()
    }
}

impl TransitionStateWorkflowSettings {
    pub fn new() -> Self {
        Self {
            neb_max_steps: 100,
            dimer_max_steps: 50,
            fmax: 0.05 / 27.211_386_245_988 * 0.529_177_210_92,
            maxstep_bohr: 0.2 / 0.529_177_210_92,
            spring_constant: 0.1,
            vibration_check: true,
        }
    }

    pub fn with_neb_max_steps(mut self, neb_max_steps: usize) -> Self {
        self.neb_max_steps = neb_max_steps;
        self
    }

    pub fn with_dimer_max_steps(mut self, dimer_max_steps: usize) -> Self {
        self.dimer_max_steps = dimer_max_steps;
        self
    }

    pub fn with_fmax(mut self, fmax: Real) -> Self {
        self.fmax = fmax;
        self
    }

    pub fn with_maxstep_bohr(mut self, maxstep_bohr: Real) -> Self {
        self.maxstep_bohr = maxstep_bohr;
        self
    }

    pub fn with_vibration_check(mut self, vibration_check: bool) -> Self {
        self.vibration_check = vibration_check;
        self
    }
}

impl Default for TransitionStateWorkflow {
    fn default() -> Self {
        Self::new()
    }
}

impl TransitionStateWorkflow {
    pub fn new() -> Self {
        Self {
            settings: TransitionStateWorkflowSettings::new(),
        }
    }

    pub fn with_settings(mut self, settings: TransitionStateWorkflowSettings) -> Self {
        self.settings = settings;
        self
    }

    pub fn run<C: Calculator>(
        &self,
        images: Vec<Atoms>,
        calculators: &mut [C],
    ) -> Result<TransitionStateWorkflowResult> {
        if images.len() < 3 {
            return Err(Error::InvalidInput(
                "transition-state workflow requires at least three NEB images".to_string(),
            ));
        }
        if calculators.len() != images.len() {
            return Err(Error::InvalidInput(format!(
                "calculator/image length mismatch: got {} calculators for {} images",
                calculators.len(),
                images.len()
            )));
        }

        let mut neb = ClimbingImageNeb::new(images)
            .with_climb(true)
            .with_method(NebMethod::ImprovedTangent)
            .with_spring_constant(self.settings.spring_constant);
        let neb_result = {
            let mut optimizable = NebOptimizable::new(&mut neb, calculators);
            BFGS::new()
                .with_max_steps(self.settings.neb_max_steps.max(1))
                .with_fmax(self.settings.fmax)
                .with_maxstep_bohr(self.settings.maxstep_bohr)
                .run(&mut optimizable)?
        };
        if neb.highest_image().is_none() {
            let mut optimizable = NebOptimizable::new(&mut neb, calculators);
            let _ = optimizable.get_gradient()?;
        }
        let saddle_image = neb
            .highest_image()
            .unwrap_or(images_midpoint(neb.images().len()));
        let mut saddle_atoms = neb.images()[saddle_image].clone();
        let neb_residual = neb.residual();

        let dimer = if self.settings.dimer_max_steps > 0 {
            let eigenmode = tangent_mode(neb.images(), saddle_image)?;
            let control = DimerControl::new()
                .with_initial_eigenmode_method("displacement")
                .with_displacement_method("vector")
                .with_max_num_rot(3)
                .with_maximum_translation(self.settings.maxstep_bohr);
            let mut minmode =
                MinModeAtoms::new(saddle_atoms.clone(), control).with_eigenmode(eigenmode);
            let mut dimer_optimizable =
                DimerOptimizable::new(&mut minmode, &mut calculators[saddle_image]);
            let result = BFGS::new()
                .with_max_steps(self.settings.dimer_max_steps)
                .with_fmax(self.settings.fmax)
                .with_maxstep_bohr(self.settings.maxstep_bohr)
                .run(&mut dimer_optimizable)?;
            saddle_atoms = minmode.atoms().clone();
            Some(result)
        } else {
            None
        };

        let vibrations = if self.settings.vibration_check {
            vibration_check(&saddle_atoms, &mut calculators[saddle_image])?
        } else {
            TransitionStateVibrationCheck {
                checked: false,
                has_imaginary_mode: false,
                imaginary_modes: 0,
                lowest_frequency_cm_inv: None,
            }
        };
        let saddle_quality = SaddleQuality {
            imaginary_modes: vibrations.imaginary_modes,
            neb_residual,
            dimer_fmax: dimer.as_ref().map(|result| result.final_fmax),
        };
        Ok(TransitionStateWorkflowResult {
            neb: neb_result,
            dimer,
            saddle_image,
            saddle_atoms,
            vibrations,
            saddle_quality,
        })
    }
}

fn vibration_check<C: Calculator>(
    atoms: &Atoms,
    calc: &mut C,
) -> Result<TransitionStateVibrationCheck> {
    let data = Vibrations::new(atoms).calculate(atoms, calc)?;
    let frequencies = data.frequencies_cm_inv();
    let imaginary_modes = frequencies
        .iter()
        .filter(|frequency| frequency.imaginary.abs() > 0.0)
        .count();
    let lowest_frequency_cm_inv = frequencies.first().map(|frequency| {
        if frequency.imaginary.abs() > 0.0 {
            -frequency.imaginary.abs()
        } else {
            frequency.real
        }
    });
    Ok(TransitionStateVibrationCheck {
        checked: true,
        has_imaginary_mode: imaginary_modes > 0,
        imaginary_modes,
        lowest_frequency_cm_inv,
    })
}

fn tangent_mode(images: &[Atoms], index: usize) -> Result<Vec<Vector3<Real>>> {
    if index == 0 || index + 1 >= images.len() {
        return Err(Error::InvalidInput(
            "cannot build dimer tangent from endpoint image".to_string(),
        ));
    }
    let left = images[index - 1].positions();
    let right = images[index + 1].positions();
    if left.len() != right.len() {
        return Err(Error::InvalidInput(
            "NEB tangent images have different atom counts".to_string(),
        ));
    }
    let mut mode = left
        .iter()
        .zip(right.iter())
        .map(|(l, r)| r - l)
        .collect::<Vec<_>>();
    let norm = mode
        .iter()
        .map(|vector| vector.norm_squared())
        .sum::<Real>()
        .sqrt();
    if norm <= 0.0 {
        return Err(Error::InvalidInput(
            "NEB tangent for dimer initialization has zero norm".to_string(),
        ));
    }
    for vector in &mut mode {
        *vector /= norm;
    }
    Ok(mode)
}

fn images_midpoint(nimages: usize) -> usize {
    nimages / 2
}
