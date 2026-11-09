//! Geometry-preserving molecular response from one variational scalar.
//!
//! At fixed geometry let W(F) be the coupled retained/external minimum of the
//! matched core, with the explicit Q level shift removed and only the core
//! P--Q block subtracted. The scalar is
//! E(R,F) = E_g(R,0) + W(R,F) - W(R,0) - F . mu_nuc(R).
//! Its zero-field surface is exactly E_g. Dipoles and numerical field response
//! belong to W, including relaxation in both orbital blocks. Rebuild this object
//! at displaced geometries for IR and Raman derivatives.
//!
//! The reference and core counterterm stay fixed under field perturbations.
//! The auxiliary model retains its Gaussian, RI, grid and pseudopotential
//! approximations. It is distinct from all-electron omegaB97M-V/def2-TZVPD.
//! Derivation and source provenance: docs/wgxtb-geometry-matching-2026-11-09.md.

use super::{
    array, invalid, matrix, ElectronicState, MatchedExternalEvaluation, MatchedExternalWb97mV,
    Wb97mVExternalSpace, WgxtbProgressCallback,
};
use crate::error::{Error, Result};
use crate::properties::MolecularPolarizability;
use crate::xtb::{Gxtb, GxtbCalculation, ScfOptions};
use mctc::Structure;
use nalgebra::DMatrix;
use ndarray::Array2;

/// Converged scalar and electrical observables at one field.
#[derive(Clone, Debug)]
pub struct MatchedResponsePoint {
    /// Composite energy in Hartree.
    pub energy_hartree: f64,
    /// Total nuclear plus electronic dipole in e Bohr.
    pub dipole_au: [f64; 3],
    /// Euclidean norm of the complete auxiliary orbital gradient.
    pub orbital_residual: f64,
    /// Iterations used for this auxiliary solve.
    pub iterations: usize,
    /// Auxiliary matched-core energy, including the electronic field term.
    pub auxiliary_energy_hartree: f64,
    /// Native zero-field g-xTB energy in Hartree.
    pub reference_energy_hartree: f64,
    /// Electron population in the S-orthogonal external Q subspace.
    pub external_population: f64,
}

/// Fixed-geometry, CPU reference implementation of relaxed zero-field matching.
///
/// Both spin channels are supported. This explicit model preserves native
/// zero-field forces and retains the full nonlinear auxiliary field response.
/// The separate nonvariational CC postprocessing is excluded from its scalar.
pub struct GeometryMatchedWgxtb {
    native: GxtbCalculation,
    anchor: ElectronicState,
    options: ScfOptions,
    space: Wb97mVExternalSpace,
    native_energy: f64,
    native_gradient: Array2<f64>,
    nuclear_dipole: [f64; 3],
    orbital_tolerance: f64,
    max_iterations: usize,
    reference: Option<(Vec<f64>, MatchedExternalEvaluation, usize)>,
    core_coupling_before: f64,
    core_coupling_after: f64,
    progress: Option<WgxtbProgressCallback>,
}

fn remove_core_cross_block(
    h: &DMatrix<f64>,
    s: &DMatrix<f64>,
    cp: &DMatrix<f64>,
    cq: &DMatrix<f64>,
) -> DMatrix<f64> {
    let hpq = cp.transpose() * h * cq;
    let correction = (s * cp) * hpq * (s * cq).transpose();
    h - &correction - correction.transpose()
}

fn maximum_absolute(a: &DMatrix<f64>) -> f64 {
    a.iter().fold(0.0_f64, |largest, v| largest.max(v.abs()))
}

impl GeometryMatchedWgxtb {
    /// Prepare an isolated zero-temperature molecule with a zero-field native anchor.
    ///
    /// The external projector penalty is omitted. The remaining core P--Q block
    /// is removed with the AO metric; the PP and QQ blocks are preserved.
    /// The option external_electric_field must be absent or zero. Fields are
    /// supplied only to [Self::energy_and_dipole], after reference construction.
    pub fn prepare(
        structure: Structure,
        options: ScfOptions,
        radial_scales: &[f64],
        grid_level: usize,
        orbital_tolerance: f64,
        max_iterations: usize,
    ) -> Result<Self> {
        if structure.periodic != dftd4::PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "geometry-matched wgxtb requires an isolated molecule".into(),
            ));
        }
        if options
            .external_electric_field
            .is_some_and(|f| f.iter().any(|&v| v != 0.0))
            || !orbital_tolerance.is_finite()
            || orbital_tolerance <= 0.0
            || max_iterations == 0
        {
            return Err(invalid("invalid zero-field geometry-matching controls"));
        }
        let mut options = options;
        options.external_electric_field = None;
        let mut model = Gxtb::default();
        if structure.num_unpaired > 0 {
            model = model.with_spin_polarization();
        }
        let mut native = model.prepare(structure)?;
        let result = native.gradient(&options)?;
        if !result.energy.convergence.converged {
            return Err(Error::Convergence(
                "geometry-matching native SCF failed".into(),
            ));
        }
        if !result.energy.total.is_finite() || result.gradient.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite native reference in geometry matching"));
        }
        let anchor = native
            .state()?
            .ok_or_else(|| invalid("missing native state"))?
            .clone();
        if anchor.kt != 0.0 {
            return Err(invalid(
                "geometry-matched response requires zero electronic temperature",
            ));
        }
        let mut space = Wb97mVExternalSpace::from_native_storage(
            &native,
            radial_scales,
            grid_level,
            true,
            false,
            None,
        )?;
        let s = matrix(&space.physical.overlap);
        let h = matrix(&space.physical.hcore);
        let cp = matrix(&space.embedding) * matrix(&anchor.coeff[0]);
        let cq = matrix(&space.external);
        let core_coupling_before = maximum_absolute(&(cp.transpose() * &h * &cq));
        let matched_h = remove_core_cross_block(&h, &s, &cp, &cq);
        let core_coupling_after = maximum_absolute(&(cp.transpose() * &matched_h * &cq));
        if !core_coupling_after.is_finite()
            || core_coupling_after > 1e-8 * (1.0 + core_coupling_before)
        {
            return Err(invalid("unresolved metric core P-Q subtraction"));
        }
        space.physical.hcore = array(&matched_h);
        let t = matrix(&space.sph_to_cart);
        space.spherical_hcore = array(&(t.transpose() * matched_h * t));
        let mut nuclear_dipole = [0.0; 3];
        for (&charge, position) in space
            .valence_charges
            .iter()
            .zip(&native.structure().positions)
        {
            for axis in 0..3 {
                nuclear_dipole[axis] += charge * position[axis];
            }
        }
        Ok(Self {
            native,
            anchor,
            options,
            space,
            native_energy: result.energy.total,
            native_gradient: result.gradient,
            nuclear_dipole,
            orbital_tolerance,
            max_iterations,
            reference: None,
            core_coupling_before,
            core_coupling_after,
            progress: None,
        })
    }

    /// Observe auxiliary solver iterations without changing convergence controls.
    pub fn with_progress_callback(mut self, progress: WgxtbProgressCallback) -> Self {
        self.progress = Some(progress);
        self
    }

    /// Borrow this immutable geometry (Cartesian coordinates in Bohr).
    pub fn structure(&self) -> &Structure {
        self.native.structure()
    }

    /// Maximum absolute P--Q core matrix element before and after subtraction.
    pub fn core_coupling_diagnostic(&self) -> (f64, f64) {
        (self.core_coupling_before, self.core_coupling_after)
    }

    /// Exact native zero-field scalar, available without an auxiliary solve.
    pub fn zero_field_energy(&self) -> f64 {
        self.native_energy
    }

    /// Native analytical nuclear gradient of the composite zero-field scalar.
    ///
    /// This is the derivative of E(R,0)=E_g(R,0), including the relaxed scalar
    /// counterterm. The gradient was accepted with the frozen native anchor
    /// during preparation; reading it leaves every field reference unchanged.
    pub fn zero_field_gradient(&self) -> Result<Array2<f64>> {
        Ok(self.native_gradient.clone())
    }

    fn matched(&self) -> Result<MatchedExternalWb97mV<'_>> {
        let mut matched = MatchedExternalWb97mV::prepare_from_space(
            &self.native,
            &self.options,
            &self.anchor,
            &self.space,
        )?;
        if let Some(progress) = &self.progress {
            matched = matched.with_progress_callback(progress.clone());
        }
        Ok(matched)
    }

    fn minimize_auxiliary(
        &self,
        matched: &MatchedExternalWb97mV<'_>,
        initial: &[f64],
        potential: Option<&Array2<f64>>,
    ) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)> {
        // Use the exact native-density energy throughout the coupled solve.
        // The anchor shortcut is suitable only while retained orbitals stay fixed.
        if matched.anchor_native_eval.borrow_mut().take().is_some() {
            *matched.retained_cache.borrow_mut() = None;
        }
        if matched
            .spin_anchor_native_eval
            .borrow_mut()
            .take()
            .is_some()
        {
            *matched.spin_retained_cache.borrow_mut() = None;
        }
        let (start, _, external_iterations) = matched.minimize_external(
            initial,
            potential,
            (5.0 * self.orbital_tolerance).max(5e-4),
            self.max_iterations,
        )?;
        let p = matched.retained_dimension();
        let diagonal = matched.diagonal_preconditioner(&start[..p])?;
        let (coordinates, evaluation, iterations) = super::minimize_orbital_chart_with_policy(
            matched.dimension(),
            &start,
            &diagonal,
            self.orbital_tolerance,
            self.max_iterations,
            |x| matched.evaluate(x, potential),
            self.progress.as_ref(),
            true,
        )?;
        let residual = evaluation.gradient.iter().fold(0.0_f64, |n, g| n.hypot(*g));
        if !residual.is_finite() || residual > self.orbital_tolerance {
            return Err(Error::Convergence(format!(
                "geometry-matched auxiliary residual {residual:e} exceeds {:e}",
                self.orbital_tolerance,
            )));
        }
        Ok((coordinates, evaluation, external_iterations + iterations))
    }

    fn ensure_reference(&mut self) -> Result<()> {
        if self.reference.is_none() {
            if let Some(progress) = &self.progress {
                progress.stage("zero-field reference", 0, 1);
            }
            let matched = self.matched()?;
            let initial = vec![0.0; matched.dimension()];
            let reference = self.minimize_auxiliary(&matched, &initial, None)?;
            self.reference = Some(reference);
        }
        Ok(())
    }

    fn point(
        &self,
        field: [f64; 3],
        evaluation: &MatchedExternalEvaluation,
        iterations: usize,
        reference_energy: f64,
    ) -> MatchedResponsePoint {
        let mut dipole = self.nuclear_dipole;
        for (axis, operator) in self.space.dipoles.iter().enumerate() {
            dipole[axis] -= evaluation
                .density
                .iter()
                .zip(operator.iter())
                .map(|(p, d)| p * d)
                .sum::<f64>();
        }
        let sq = matrix(&self.space.physical.overlap) * matrix(&self.space.external);
        let q_density = sq.transpose() * matrix(&evaluation.density) * sq;
        let energy_hartree = if field == [0.0; 3] {
            self.native_energy
        } else {
            self.native_energy + (evaluation.energy_hartree - reference_energy)
                - field
                    .iter()
                    .zip(self.nuclear_dipole)
                    .map(|(f, mu)| f * mu)
                    .sum::<f64>()
        };
        MatchedResponsePoint {
            energy_hartree,
            dipole_au: dipole,
            orbital_residual: evaluation.gradient.iter().fold(0.0_f64, |n, g| n.hypot(*g)),
            iterations,
            auxiliary_energy_hartree: evaluation.energy_hartree,
            reference_energy_hartree: self.native_energy,
            external_population: q_density.trace(),
        }
    }

    /// Evaluate the matched energy and its stationary electric dipole at a field.
    ///
    /// Field units are atomic units. Each finite-field solve starts from the
    /// same converged zero-field state. The native anchor, core subtraction,
    /// and auxiliary zero-field scalar remain fixed across field evaluations.
    pub fn energy_and_dipole(&mut self, field: [f64; 3]) -> Result<MatchedResponsePoint> {
        if field.iter().any(|f| !f.is_finite()) {
            return Err(invalid("non-finite electric field"));
        }
        self.ensure_reference()?;
        let (coordinates, reference, reference_iterations) = self.reference.as_ref().unwrap();
        if field == [0.0; 3] {
            return Ok(self.point(
                field,
                reference,
                *reference_iterations,
                reference.energy_hartree,
            ));
        }
        let n = self.space.physical.dimension();
        let mut potential = Array2::zeros((n, n));
        for (axis, &strength) in field.iter().enumerate() {
            if strength != 0.0 {
                potential.scaled_add(strength, &self.space.dipoles[axis]);
            }
        }
        let matched = self.matched()?;
        let (_, evaluation, iterations) =
            self.minimize_auxiliary(&matched, coordinates, Some(&potential))?;
        Ok(self.point(field, &evaluation, iterations, reference.energy_hartree))
    }

    /// Central finite-field polarizability from six converged dipole evaluations.
    ///
    /// This includes the full nonlinear retained/external response and preserves
    /// the raw tensor asymmetry for convergence checks. Compare two field steps
    /// before using the tensor in Raman differences.
    pub fn polarizability(&mut self, step: f64) -> Result<MolecularPolarizability> {
        if !step.is_finite() || !(1e-6..=1e-2).contains(&step) {
            return Err(invalid(
                "geometry-matched field step must be in [1e-6,1e-2]",
            ));
        }
        let mut tensor = [[0.0; 3]; 3];
        for beta in 0..3 {
            let mut field = [0.0; 3];
            field[beta] = step;
            let plus = self.energy_and_dipole(field)?;
            field[beta] = -step;
            let minus = self.energy_and_dipole(field)?;
            for alpha in 0..3 {
                tensor[alpha][beta] =
                    (plus.dipole_au[alpha] - minus.dipole_au[alpha]) / (2.0 * step);
            }
        }
        Ok(MolecularPolarizability::from_tensor(tensor, step))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "opt-in CH3 full orbital-Hessian local stability diagnostic"]
    fn ch3_geometry_matched_orbital_hessian_is_locally_stable() {
        use crate::xtb::ElectronicTemperature;
        use mctc::Element;
        use nalgebra::Point3;

        let mut structure = Structure::new(
            vec![Element::Carbon, Element::H, Element::H, Element::H],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(2.04, 0.0, 0.0),
                Point3::new(-1.02, 1.7667, 0.0),
                Point3::new(-1.02, -1.7667, 0.0),
            ],
        )
        .unwrap();
        structure.num_unpaired = 1;
        let options = ScfOptions {
            energy_threshold: 1e-12,
            density_threshold: 1e-10,
            electronic_temperature: ElectronicTemperature::Explicit(0.0),
            ..Default::default()
        };
        let mut model =
            GeometryMatchedWgxtb::prepare(structure, options, &[1.0], 0, 2e-8, 160).unwrap();
        model.ensure_reference().unwrap();
        let (coordinates, reference, iterations) = model.reference.as_ref().unwrap();
        let point = model.point([0.0; 3], reference, *iterations, reference.energy_hartree);
        assert!(point.orbital_residual <= 2e-8);
        let matched = model.matched().unwrap();
        if matched.anchor_native_eval.borrow_mut().take().is_some() {
            *matched.retained_cache.borrow_mut() = None;
        }
        if matched
            .spin_anchor_native_eval
            .borrow_mut()
            .take()
            .is_some()
        {
            *matched.spin_retained_cache.borrow_mut() = None;
        }
        let dimension = matched.dimension();
        let mut failures = Vec::new();
        for step in [1e-4, 5e-5] {
            let mut hessian = DMatrix::<f64>::zeros(dimension, dimension);
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            for column in 0..dimension {
                plus[column] += step;
                minus[column] -= step;
                let g_plus = matched.evaluate(&plus, None).unwrap().gradient;
                let g_minus = matched.evaluate(&minus, None).unwrap().gradient;
                for (entry, (gp, gm)) in hessian
                    .column_mut(column)
                    .iter_mut()
                    .zip(g_plus.iter().zip(&g_minus))
                {
                    *entry = (gp - gm) / (2.0 * step);
                }
                plus[column] = coordinates[column];
                minus[column] = coordinates[column];
            }
            assert!(hessian.iter().all(|v| v.is_finite()));
            let raw_asymmetry = maximum_absolute(&(&hessian - hessian.transpose()));
            let symmetric = 0.5 * (&hessian + hessian.transpose());
            let eigenvalues = symmetric.symmetric_eigen().eigenvalues;
            assert!(eigenvalues.iter().all(|v| v.is_finite()));
            let minimum = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
            println!(
                "MATCHED_ORBITAL_STABILITY {}",
                serde_json::json!({
                    "molecule":"CH3", "dimension":dimension,
                    "retained_dimension":matched.retained_dimension(),
                    "step":step, "orbital_residual":point.orbital_residual,
                    "external_population":point.external_population,
                    "raw_hessian_asymmetry":raw_asymmetry,
                    "minimum_eigenvalue":minimum,
                    "minimum_eigenvalue_tolerance":-1e-5,
                    "raw_asymmetry_tolerance":1e-4
                })
            );
            if minimum <= -1e-5 || raw_asymmetry >= 1e-4 {
                failures.push(format!(
                    "step={step:e}: minimum={minimum:e}, raw asymmetry={raw_asymmetry:e}"
                ));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    #[ignore = "opt-in caffeine coupled orbital-gradient finite-difference diagnostic"]
    fn caffeine_coupled_orbital_gradient_matches_energy_differences() {
        use crate::xtb::ElectronicTemperature;
        use mctc::Element;
        use nalgebra::Point3;

        // Frozen caffeine geometry from the 2026-11-09 native optimization:
        // 60 iterations, max |gradient| = 4.274616364819519e-5 Ha/Bohr.
        // Atom order matches the spectroscopy integration fixture; coordinates are Bohr.
        let positions = [
            [16.986350228547092, 16.88136932227201, 16.36969689359785],
            [16.07035324988503, 14.473076603329373, 16.369862306897044],
            [15.426212802658734, 19.076689434836382, 16.36987613533048],
            [11.841224663514664, 15.961057480790432, 16.370086670030474],
            [20.020978814282845, 14.141320961405484, 16.370220574668615],
            [12.663928084193032, 11.384054637183072, 16.370995503403712],
            [21.397208953018957, 18.690865539434533, 16.370403697002583],
            [10.999525756430014, 20.41056221184166, 16.37090370070963],
            [21.90270570739609, 13.372691113031792, 16.370495527082454],
            [13.36737104794647, 10.408002567656345, 14.699781454425882],
            [10.614079744460469, 11.438300038704941, 16.371274881892003],
            [13.367857678518321, 10.409317466959989, 18.042783266594416],
            [23.2932325685999, 17.885718535176494, 16.37006073542559],
            [21.118395245006568, 19.86372553339095, 14.704011048724539],
            [21.11864838269934, 19.86280628488828, 18.03749907295192],
            [12.021540096031968, 22.18466354097194, 16.369012877310787],
            [9.806947671621003, 20.25887192509238, 18.038560277473472],
            [9.803492963875913, 20.257053343138317, 14.705939753628904],
            [13.542375489286375, 13.986313528507802, 16.369893751453613],
            [19.582072853422957, 16.635463512855512, 16.369961418889563],
            [12.869347559835896, 18.384518898380616, 16.36998887792785],
            [17.949669928354794, 12.737973525395512, 16.370152089943254],
            [16.1371285757791, 21.257174090242753, 16.370003597937966],
            [9.573398706686051, 15.629330450876632, 16.370360609345163],
        ];
        let mut elements = vec![Element::Carbon; 8];
        elements.extend([Element::H; 10]);
        elements.extend([Element::Nitrogen; 4]);
        elements.extend([Element::Oxygen; 2]);
        let structure = Structure::new(
            elements,
            positions
                .iter()
                .map(|p| Point3::new(p[0], p[1], p[2]))
                .collect(),
        )
        .unwrap();
        let options = ScfOptions {
            energy_threshold: 1e-12,
            density_threshold: 1e-10,
            electronic_temperature: ElectronicTemperature::Explicit(0.0),
            ..Default::default()
        };
        let model =
            GeometryMatchedWgxtb::prepare(structure, options, &[1.0], 0, 2e-8, 160).unwrap();
        let matched = model.matched().unwrap();
        if matched.anchor_native_eval.borrow_mut().take().is_some() {
            *matched.retained_cache.borrow_mut() = None;
        }
        if matched
            .spin_anchor_native_eval
            .borrow_mut()
            .take()
            .is_some()
        {
            *matched.spin_retained_cache.borrow_mut() = None;
        }
        let dimension = matched.dimension();
        let retained = matched.retained_dimension();
        let nao = model.space.physical.dimension();
        assert!(
            nao > 120,
            "diagnostic must exercise the large molecular path"
        );
        assert!(retained > 0 && retained < dimension);
        let norm = |v: &[f64]| v.iter().fold(0.0_f64, |acc, &x| acc.hypot(x));
        let mut failures = Vec::new();
        for amplitude in [0.0_f64, 0.02] {
            let x: Vec<f64> = (0..dimension)
                .map(|k| {
                    amplitude * (((17 * k + 3) % 29) as f64 - 14.0)
                        / (14.0 * (dimension as f64).sqrt())
                })
                .collect();
            let base = matched.evaluate(&x, None).unwrap();
            let gradient_norm = norm(&base.gradient);
            assert!(gradient_norm.is_finite() && gradient_norm > 1e-8);
            let p_norm = norm(&base.gradient[..retained]);
            let q_norm = norm(&base.gradient[retained..]);
            let gradient_direction: Vec<f64> =
                base.gradient.iter().map(|g| g / gradient_norm).collect();
            let mut independent: Vec<f64> = (0..dimension)
                .map(|k| ((13 * k + 7) % 31) as f64 - 15.0)
                .collect();
            let independent_norm = norm(&independent);
            for value in &mut independent {
                *value /= independent_norm;
            }
            for (label, direction) in [
                ("gradient", gradient_direction.as_slice()),
                ("independent", independent.as_slice()),
            ] {
                let expected: f64 = base
                    .gradient
                    .iter()
                    .zip(direction)
                    .map(|(g, d)| g * d)
                    .sum();
                for step in [1e-4, 5e-5] {
                    let plus: Vec<f64> =
                        x.iter().zip(direction).map(|(x, d)| x + step * d).collect();
                    let minus: Vec<f64> =
                        x.iter().zip(direction).map(|(x, d)| x - step * d).collect();
                    let e_plus = matched.evaluate(&plus, None).unwrap().energy_hartree;
                    let e_minus = matched.evaluate(&minus, None).unwrap().energy_hartree;
                    let numerical = (e_plus - e_minus) / (2.0 * step);
                    let error = (numerical - expected).abs();
                    let threshold = 2e-5 * expected.abs().max(1.0);
                    println!(
                        "CAFFEINE_ORBITAL_GRADIENT {}",
                        serde_json::json!({
                            "nao": nao, "dimension": dimension, "retained_dimension": retained,
                            "coordinate_amplitude": amplitude, "coordinate_norm": norm(&x),
                            "direction": label, "step": step,
                            "gradient_norm": gradient_norm, "p_gradient_norm": p_norm,
                            "q_gradient_norm": q_norm, "expected": expected,
                            "finite_difference": numerical, "absolute_error": error,
                            "threshold": threshold, "energy_hartree": base.energy_hartree
                        })
                    );
                    if !error.is_finite() || error > threshold {
                        failures.push(format!(
                            "amplitude={amplitude:e} direction={label} step={step:e}: \
                             derivative error {error:e} exceeds {threshold:e}"
                        ));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn scaled_minimum_crosses_negative_curvature_without_deflation() {
        let initial = 0.1_f64;
        assert!(12.0 * initial * initial - 4.0 < 0.0);
        let tolerance = 1e-10;
        let (coordinates, evaluation, iterations) =
            super::super::minimize_orbital_chart_with_policy(
                1,
                &[initial],
                &[1.0],
                tolerance,
                160,
                |x| {
                    let square_minus_one = x[0] * x[0] - 1.0;
                    Ok(MatchedExternalEvaluation {
                        energy_hartree: square_minus_one * square_minus_one,
                        native_energy_hartree: 0.0,
                        external_increment_hartree: 0.0,
                        probe_energy_hartree: 0.0,
                        gradient: vec![4.0 * x[0] * square_minus_one],
                        density: Array2::zeros((0, 0)),
                        native_density: Array2::zeros((0, 0)),
                    })
                },
                None,
                true,
            )
            .unwrap();
        assert!((coordinates[0] - 1.0).abs() < 1e-8);
        assert!(evaluation.energy_hartree < 1e-16);
        assert!(evaluation.gradient[0].abs() <= tolerance);
        assert!(iterations < 160);
    }

    #[test]
    fn external_shift_removal_preserves_other_integrals_and_native_blocks() {
        use super::super::super::gaussian_integrals::EnlargedGaussianBasis;
        use mctc::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.6)],
        )
        .unwrap();
        let native = Gxtb::default().prepare(structure).unwrap();
        let overlap = native.overlap().unwrap();
        let shifted = EnlargedGaussianBasis::one_electron_from_basis(
            native.structure(),
            native.basis(),
            Some(overlap),
            &[1.0],
            10,
            Some(0.3),
        )
        .unwrap();
        let unshifted = EnlargedGaussianBasis::one_electron_from_basis_with_external_shift(
            native.structure(),
            native.basis(),
            Some(overlap),
            &[1.0],
            10,
            Some(0.3),
            false,
        )
        .unwrap();

        assert_eq!(shifted.2, unshifted.2);
        assert_eq!(shifted.3, unshifted.3);
        assert_eq!(shifted.4, unshifted.4);
        assert_eq!(shifted.6, unshifted.6);
        assert_eq!(shifted.8, unshifted.8);
        assert_eq!(shifted.9, unshifted.9);
        assert_eq!(shifted.10, unshifted.10);
        assert_eq!(shifted.11, unshifted.11);
        assert_eq!(shifted.12, unshifted.12);
        let delta = matrix(&shifted.7) - matrix(&unshifted.7);
        let cp = matrix(&unshifted.9);
        let cq = matrix(&unshifted.10);
        assert!(maximum_absolute(&delta) > 1.0);
        assert!(maximum_absolute(&(cp.transpose() * &delta * &cp)) < 1e-8);
        assert!(maximum_absolute(&(cp.transpose() * &delta * &cq)) < 1e-8);
        let qq = cq.transpose() * &delta * &cq;
        assert!(qq.symmetric_eigen().eigenvalues.iter().all(|v| *v > 1.0));
        let t = matrix(&unshifted.2);
        let spherical_delta = matrix(&shifted.5) - matrix(&unshifted.5);
        assert!(maximum_absolute(&(spherical_delta - t.transpose() * delta * t)) < 1e-10);
    }

    #[test]
    fn metric_core_subtraction_preserves_blocks_and_field_coupling() {
        let s = DMatrix::from_row_slice(3, 3, &[2.0, 0.3, 0.1, 0.3, 1.4, -0.2, 0.1, -0.2, 0.9]);
        let l = s.clone().cholesky().unwrap().l();
        let c = l.transpose().try_inverse().unwrap();
        let cp = c.columns(0, 2).into_owned();
        let cq = c.columns(2, 1).into_owned();
        let h = DMatrix::from_row_slice(3, 3, &[-1.2, 0.4, 0.3, 0.4, -0.6, -0.2, 0.3, -0.2, 0.7]);
        let fixed = remove_core_cross_block(&h, &s, &cp, &cq);
        assert!(maximum_absolute(&(cp.transpose() * &h * &cq)) > 0.01);
        assert!(maximum_absolute(&(cp.transpose() * &fixed * &cq)) < 1e-14);
        assert!(maximum_absolute(&(cp.transpose() * (&fixed - &h) * &cp)) < 1e-14);
        assert!(maximum_absolute(&(cq.transpose() * (&fixed - &h) * &cq)) < 1e-14);
        let rotate = DMatrix::from_row_slice(2, 2, &[0.8, -0.6, 0.6, 0.8]);
        let rotated = remove_core_cross_block(&h, &s, &(&cp * rotate), &cq);
        assert!(maximum_absolute(&(&fixed - rotated)) < 1e-14);
        let shifted = remove_core_cross_block(&(&h + 0.7 * &s), &s, &cp, &cq);
        assert!(maximum_absolute(&(shifted - &fixed - 0.7 * &s)) < 1e-14);
        let again = remove_core_cross_block(&fixed, &s, &cp, &cq);
        assert!(maximum_absolute(&(again - &fixed)) < 1e-14);
        let field = DMatrix::from_row_slice(3, 3, &[0.1, 0.0, 0.2, 0.0, -0.2, 0.1, 0.2, 0.1, 0.3]);
        assert!(
            maximum_absolute(
                &(cp.transpose() * (&fixed + &field) * &cq - cp.transpose() * field * cq)
            ) < 1e-14
        );
    }
}
