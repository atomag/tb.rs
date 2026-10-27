use crate::error::{Error, Result};
use crate::lapack;
use crate::scf::types::ScfTrahOrbitalUpdate;
use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};

const DEFAULT_OCCUPATION_THRESHOLD: f64 = 1.0e-10;
const DEFAULT_MIN_GAP: f64 = 1.0e-6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct OrbitalRotationPair {
    pub spin: usize,
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub occupation_delta: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OrbitalRotationLayout {
    pairs: Vec<OrbitalRotationPair>,
    spin_ranges: Vec<std::ops::Range<usize>>,
    orbital_counts: Vec<usize>,
}

impl OrbitalRotationLayout {
    pub(crate) fn from_occupations(occupations: &[Array1<f64>], nspin: usize) -> Result<Self> {
        Self::from_occupations_with_threshold(occupations, nspin, DEFAULT_OCCUPATION_THRESHOLD)
    }

    pub(crate) fn from_occupations_with_threshold(
        occupations: &[Array1<f64>],
        nspin: usize,
        threshold: f64,
    ) -> Result<Self> {
        let nspin = nspin.max(1);
        if occupations.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "orbital-rotation layout needs {nspin} occupation channels, got {}",
                occupations.len()
            )));
        }

        let mut pairs = Vec::new();
        let mut spin_ranges = Vec::with_capacity(nspin);
        let mut orbital_counts = Vec::with_capacity(nspin);
        let threshold = threshold.max(0.0);
        for spin in 0..nspin {
            let start = pairs.len();
            let occ = &occupations[spin];
            orbital_counts.push(occ.len());
            for occupied in 0..occ.len() {
                let occ_value = occ[occupied];
                if !occ_value.is_finite() || occ_value <= threshold {
                    continue;
                }
                for virtual_orbital in 0..occ.len() {
                    let virt_value = occ[virtual_orbital];
                    let occupation_delta = occ_value - virt_value;
                    if occupation_delta > threshold {
                        pairs.push(OrbitalRotationPair {
                            spin,
                            occupied,
                            virtual_orbital,
                            occupation_delta,
                        });
                    }
                }
            }
            let end = pairs.len();
            spin_ranges.push(start..end);
        }

        Ok(Self {
            pairs,
            spin_ranges,
            orbital_counts,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.pairs.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub(crate) fn pairs(&self) -> &[OrbitalRotationPair] {
        &self.pairs
    }

    fn spin_range(&self, spin: usize) -> Option<std::ops::Range<usize>> {
        self.spin_ranges.get(spin).cloned()
    }

    fn orbital_count(&self, spin: usize) -> Option<usize> {
        self.orbital_counts.get(spin).copied()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct OrbitalRotationProblem {
    pub layout: OrbitalRotationLayout,
    pub gradient: Array1<f64>,
    pub hessian_diagonal: Array1<f64>,
    projected_focks: Vec<Array2<f64>>,
    coefficients: Vec<Array2<f64>>,
    occupations: Vec<Array1<f64>>,
    nspin: usize,
}

impl OrbitalRotationProblem {
    pub(crate) fn build(
        focks: &[Array2<f64>],
        coefficients: &[Array2<f64>],
        energies: &[Array1<f64>],
        occupations: &[Array1<f64>],
        nspin: usize,
        min_gap: f64,
    ) -> Result<Self> {
        let nspin = nspin.max(1);
        if focks.len() < nspin || coefficients.len() < nspin || energies.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "orbital-rotation problem needs {nspin} spin channels, got focks={} coeff={} energies={}",
                focks.len(),
                coefficients.len(),
                energies.len()
            )));
        }
        let layout = OrbitalRotationLayout::from_occupations(occupations, nspin)?;
        let mut projected_focks = Vec::with_capacity(nspin);
        for spin in 0..nspin {
            projected_focks.push(project_fock_to_mo(
                focks[spin].view(),
                coefficients[spin].view(),
            )?);
        }
        let gradient = occupied_virtual_gradient_from_projected(&layout, &projected_focks)?;
        validate_orbital_energy_channels(&layout, energies)?;
        let hessian_diagonal = diagonal_orbital_hessian_from_projected_focks(
            &layout,
            &projected_focks,
            min_gap.max(DEFAULT_MIN_GAP),
        )?;

        Ok(Self {
            layout,
            gradient,
            hessian_diagonal,
            projected_focks,
            coefficients: coefficients.iter().take(nspin).cloned().collect(),
            occupations: occupations.iter().take(nspin).cloned().collect(),
            nspin,
        })
    }

    pub(crate) fn gradient_norm(&self) -> f64 {
        vector_norm(self.gradient.view())
    }

    pub(crate) fn perturbative_update(&self, max_norm: f64) -> Array1<f64> {
        perturbative_update(self.gradient.view(), self.hessian_diagonal.view(), max_norm)
    }

    pub(crate) fn nspin(&self) -> usize {
        self.nspin
    }

    pub(crate) fn density_response(&self, step: ArrayView1<'_, f64>) -> Result<Vec<Array2<f64>>> {
        if step.len() != self.layout.len() {
            return Err(Error::InvalidInput(format!(
                "orbital-rotation density response step dimension {} does not match layout dimension {}",
                step.len(),
                self.layout.len()
            )));
        }
        let mut responses = Vec::with_capacity(self.nspin);
        for spin in 0..self.nspin {
            let coeff = self.coefficients.get(spin).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing coefficient channel {spin} for orbital density response"
                ))
            })?;
            let norb = self
                .occupations
                .get(spin)
                .map(|occupation| occupation.len())
                .unwrap_or(coeff.ncols())
                .min(coeff.ncols());
            let mut density_mo = Array2::<f64>::zeros((coeff.ncols(), coeff.ncols()));
            if let Some(range) = self.layout.spin_range(spin) {
                for idx in range {
                    let pair = self.layout.pairs()[idx];
                    if pair.occupied >= norb || pair.virtual_orbital >= norb {
                        continue;
                    }
                    let value = pair.occupation_delta * step[idx];
                    density_mo[[pair.virtual_orbital, pair.occupied]] += value;
                    density_mo[[pair.occupied, pair.virtual_orbital]] += value;
                }
            }
            responses.push(coeff.dot(&density_mo).dot(&coeff.t()));
        }
        Ok(responses)
    }

    pub(crate) fn density_response_with_response_focks(
        &self,
        step: ArrayView1<'_, f64>,
        response_focks: &[Array2<f64>],
        temperature: f64,
    ) -> Result<Vec<Array2<f64>>> {
        self.density_response_with_optional_response_focks(step, Some(response_focks), temperature)
    }

    fn density_response_with_optional_response_focks(
        &self,
        step: ArrayView1<'_, f64>,
        response_focks: Option<&[Array2<f64>]>,
        temperature: f64,
    ) -> Result<Vec<Array2<f64>>> {
        let mut responses = self.density_response(step)?;
        if temperature <= 0.0 {
            return Ok(responses);
        }
        if step.len() != self.layout.len() {
            return Err(Error::InvalidInput(format!(
                "orbital-rotation occupation response step dimension {} does not match layout dimension {}",
                step.len(),
                self.layout.len()
            )));
        }

        for spin in 0..self.nspin {
            let Some(coeff) = self.coefficients.get(spin) else {
                continue;
            };
            let Some(occupation) = self.occupations.get(spin) else {
                continue;
            };
            let mut delta_energy = self.orbital_energy_response_from_rotation(step, spin)?;
            if let Some(response_focks) = response_focks {
                let response_fock = response_focks.get(spin).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing AO response Fock for occupation response spin channel {spin}"
                    ))
                })?;
                let projected_response = project_fock_to_mo(response_fock.view(), coeff.view())?;
                if projected_response.dim() != (delta_energy.len(), delta_energy.len()) {
                    let expected = delta_energy.len();
                    return Err(Error::InvalidInput(format!(
                        "projected occupation-response Fock for spin {spin} has shape {:?}, expected ({expected}, {expected})",
                        projected_response.dim(),
                    )));
                }
                for orbital in 0..delta_energy.len() {
                    delta_energy[orbital] += projected_response[[orbital, orbital]];
                }
            }
            let max_occupation = if self.nspin == 1 { 2.0 } else { 1.0 };
            let delta_occupation = fermi_occupation_linear_response(
                occupation,
                &delta_energy,
                temperature,
                max_occupation,
            );
            if delta_occupation.iter().all(|value| value.abs() <= 0.0) {
                continue;
            }
            if delta_occupation.len() != coeff.ncols() {
                return Err(Error::InvalidInput(format!(
                    "occupation response for spin {spin} has length {}, expected {}",
                    delta_occupation.len(),
                    coeff.ncols()
                )));
            }
            let mut density_mo = Array2::<f64>::zeros((coeff.ncols(), coeff.ncols()));
            for orbital in 0..coeff.ncols() {
                density_mo[[orbital, orbital]] = delta_occupation[orbital];
            }
            if let Some(response) = responses.get_mut(spin) {
                *response += &coeff.dot(&density_mo).dot(&coeff.t());
            }
        }
        Ok(responses)
    }

    fn orbital_energy_response_from_rotation(
        &self,
        step: ArrayView1<'_, f64>,
        spin: usize,
    ) -> Result<Array1<f64>> {
        let fock = self.projected_focks.get(spin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "missing projected Fock for occupation response spin channel {spin}"
            ))
        })?;
        let norb = self.layout.orbital_count(spin).unwrap_or(fock.ncols());
        if fock.nrows() != fock.ncols() || fock.ncols() < norb {
            return Err(Error::InvalidInput(format!(
                "projected Fock channel {spin} has dimension {:?}, occupation response needs {norb}",
                fock.dim()
            )));
        }
        let kappa = orbital_rotation_generator(&self.layout, step, spin, fock.ncols());
        let delta_fock = fock.dot(&kappa) - kappa.dot(fock);
        Ok(delta_fock.diag().to_owned())
    }

    pub(crate) fn sigma_from_response_focks(
        &self,
        step: ArrayView1<'_, f64>,
        response_focks: &[Array2<f64>],
    ) -> Result<Array1<f64>> {
        if step.len() != self.layout.len() {
            return Err(Error::InvalidInput(format!(
                "TRAH sigma step dimension {} does not match layout dimension {}",
                step.len(),
                self.layout.len()
            )));
        }
        let mut sigma = self.fixed_fock_sigma(step)?;
        let response = occupied_virtual_response_from_ao_focks(
            &self.layout,
            response_focks,
            &self.coefficients,
            self.nspin,
        )?;
        sigma += &response;
        Ok(sigma)
    }

    pub(crate) fn fixed_fock_sigma(&self, step: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        if step.len() != self.layout.len() {
            return Err(Error::InvalidInput(format!(
                "TRAH fixed-Fock sigma step dimension {} does not match layout dimension {}",
                step.len(),
                self.layout.len()
            )));
        }
        let mut response_focks = Vec::with_capacity(self.nspin);
        for spin in 0..self.nspin {
            let fock = self.projected_focks.get(spin).ok_or_else(|| {
                Error::InvalidInput(format!("missing projected Fock for spin channel {spin}"))
            })?;
            let norb = self.layout.orbital_count(spin).unwrap_or(fock.ncols());
            if fock.nrows() != fock.ncols() || fock.ncols() < norb {
                return Err(Error::InvalidInput(format!(
                    "projected Fock channel {spin} has dimension {:?}, layout needs {norb}",
                    fock.dim()
                )));
            }
            let kappa = orbital_rotation_generator(&self.layout, step, spin, fock.ncols());
            let delta_fock = fock.dot(&kappa) - kappa.dot(fock);
            response_focks.push(delta_fock);
        }
        occupied_virtual_gradient_from_projected(&self.layout, &response_focks)
    }
}

fn fermi_occupation_linear_response(
    occupations: &Array1<f64>,
    delta_energies: &Array1<f64>,
    temperature: f64,
    max_occupation: f64,
) -> Array1<f64> {
    assert_eq!(
        occupations.len(),
        delta_energies.len(),
        "Fermi occupation response length mismatch"
    );
    let len = occupations.len();
    let mut slopes = Array1::<f64>::zeros(occupations.len());
    if temperature <= 0.0 || max_occupation <= 0.0 || len == 0 {
        return slopes;
    }
    let mut slope_sum = 0.0;
    let mut weighted_energy_sum = 0.0;
    for idx in 0..len {
        let occupation = occupations[idx].clamp(0.0, max_occupation);
        let slope = -(occupation * (1.0 - occupation / max_occupation)) / temperature;
        if slope.is_finite() {
            slopes[idx] = slope;
            slope_sum += slope;
            weighted_energy_sum += slope * delta_energies[idx];
        }
    }
    if slope_sum.abs() <= 1.0e-30 {
        slopes.fill(0.0);
        return slopes;
    }
    let delta_mu = weighted_energy_sum / slope_sum;
    for idx in 0..len {
        slopes[idx] *= delta_energies[idx] - delta_mu;
    }
    slopes
}

pub(crate) fn project_fock_to_mo(
    fock: ArrayView2<'_, f64>,
    coefficients: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    validate_square("orbital-rotation Fock", fock)?;
    if coefficients.nrows() != fock.nrows() {
        return Err(Error::InvalidInput(format!(
            "orbital-rotation coefficient row count {} does not match Fock dimension {}",
            coefficients.nrows(),
            fock.nrows()
        )));
    }
    Ok(coefficients.t().dot(&fock).dot(&coefficients))
}

pub(crate) fn occupied_virtual_gradient_from_projected(
    layout: &OrbitalRotationLayout,
    projected_focks: &[Array2<f64>],
) -> Result<Array1<f64>> {
    let mut gradient = Array1::<f64>::zeros(layout.len());
    for (idx, pair) in layout.pairs().iter().copied().enumerate() {
        let fock = projected_focks.get(pair.spin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "missing projected Fock for spin channel {}",
                pair.spin
            ))
        })?;
        if pair.occupied >= fock.ncols() || pair.virtual_orbital >= fock.nrows() {
            return Err(Error::InvalidInput(format!(
                "orbital-gradient pair ({},{}) exceeds projected Fock dimension {:?}",
                pair.virtual_orbital,
                pair.occupied,
                fock.dim()
            )));
        }
        gradient[idx] = 2.0 * pair.occupation_delta * fock[[pair.virtual_orbital, pair.occupied]];
    }
    Ok(gradient)
}

pub(crate) fn occupied_virtual_response_from_ao_focks(
    layout: &OrbitalRotationLayout,
    response_focks: &[Array2<f64>],
    coefficients: &[Array2<f64>],
    nspin: usize,
) -> Result<Array1<f64>> {
    let nspin = nspin.max(1);
    if response_focks.len() < nspin || coefficients.len() < nspin {
        return Err(Error::InvalidInput(format!(
            "orbital response projection needs {nspin} spin channels, got focks={} coeff={}",
            response_focks.len(),
            coefficients.len()
        )));
    }
    let mut projected_focks = Vec::with_capacity(nspin);
    for spin in 0..nspin {
        projected_focks.push(project_fock_to_mo(
            response_focks[spin].view(),
            coefficients[spin].view(),
        )?);
    }
    occupied_virtual_gradient_from_projected(layout, &projected_focks)
}

fn validate_orbital_energy_channels(
    layout: &OrbitalRotationLayout,
    energies: &[Array1<f64>],
) -> Result<()> {
    for pair in layout.pairs().iter().copied() {
        let spin_energies = energies.get(pair.spin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "missing orbital energies for spin channel {}",
                pair.spin
            ))
        })?;
        if pair.occupied >= spin_energies.len() || pair.virtual_orbital >= spin_energies.len() {
            return Err(Error::InvalidInput(format!(
                "orbital-Hessian pair ({},{}) exceeds energy length {}",
                pair.virtual_orbital,
                pair.occupied,
                spin_energies.len()
            )));
        }
    }
    Ok(())
}

pub(crate) fn diagonal_orbital_hessian_from_projected_focks(
    layout: &OrbitalRotationLayout,
    projected_focks: &[Array2<f64>],
    min_gap: f64,
) -> Result<Array1<f64>> {
    let min_gap = min_gap.max(DEFAULT_MIN_GAP);
    let mut diagonal = Array1::<f64>::zeros(layout.len());
    for (idx, pair) in layout.pairs().iter().copied().enumerate() {
        let fock = projected_focks.get(pair.spin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "missing projected Fock for spin channel {}",
                pair.spin
            ))
        })?;
        if pair.occupied >= fock.nrows()
            || pair.occupied >= fock.ncols()
            || pair.virtual_orbital >= fock.nrows()
            || pair.virtual_orbital >= fock.ncols()
        {
            return Err(Error::InvalidInput(format!(
                "orbital-Hessian pair ({},{}) exceeds projected Fock dimension {:?}",
                pair.virtual_orbital,
                pair.occupied,
                fock.dim()
            )));
        }
        let raw_gap = fock[[pair.virtual_orbital, pair.virtual_orbital]]
            - fock[[pair.occupied, pair.occupied]];
        let gap = if raw_gap.is_finite() {
            if raw_gap.abs() >= min_gap {
                raw_gap
            } else if raw_gap.is_sign_negative() {
                -min_gap
            } else {
                min_gap
            }
        } else {
            min_gap
        };
        diagonal[idx] = 2.0 * pair.occupation_delta * gap;
    }
    Ok(diagonal)
}

pub(crate) fn perturbative_update(
    gradient: ArrayView1<'_, f64>,
    hessian_diagonal: ArrayView1<'_, f64>,
    max_norm: f64,
) -> Array1<f64> {
    assert_eq!(
        gradient.len(),
        hessian_diagonal.len(),
        "perturbative orbital-update length mismatch"
    );
    let mut step = Array1::<f64>::zeros(gradient.len());
    for idx in 0..gradient.len() {
        let denom = hessian_diagonal[idx].abs().max(DEFAULT_MIN_GAP);
        step[idx] = -gradient[idx] / denom;
    }
    scale_to_trust_radius(&mut step, max_norm);
    step
}

pub(crate) fn apply_orbital_rotation(
    coefficients: &[Array2<f64>],
    layout: &OrbitalRotationLayout,
    step: ArrayView1<'_, f64>,
    nspin: usize,
    update_method: ScfTrahOrbitalUpdate,
) -> Result<Vec<Array2<f64>>> {
    if step.len() != layout.len() {
        return Err(Error::InvalidInput(format!(
            "orbital-rotation step dimension {} does not match layout dimension {}",
            step.len(),
            layout.len()
        )));
    }
    let nspin = nspin.max(1);
    if coefficients.len() < nspin {
        return Err(Error::InvalidInput(format!(
            "orbital rotation needs {nspin} coefficient channels, got {}",
            coefficients.len()
        )));
    }
    let mut rotated = Vec::with_capacity(nspin);
    for spin in 0..nspin {
        let coeff = &coefficients[spin];
        let norb = layout.orbital_count(spin).unwrap_or(coeff.ncols());
        if coeff.ncols() < norb {
            return Err(Error::InvalidInput(format!(
                "coefficient channel {spin} has {} columns but layout needs {norb}",
                coeff.ncols()
            )));
        }
        let kappa = orbital_rotation_generator(layout, step, spin, coeff.ncols());
        let mut update = match update_method {
            ScfTrahOrbitalUpdate::Taylor => Array2::<f64>::eye(coeff.ncols()),
            ScfTrahOrbitalUpdate::Cayley => cayley_update_matrix(kappa.view())?,
        };
        if !layout.is_empty() {
            if update_method == ScfTrahOrbitalUpdate::Taylor {
                update = update + &kappa + &(0.5 * kappa.dot(&kappa));
                orthonormalize_columns(&mut update);
            }
        }
        rotated.push(coeff.dot(&update));
    }
    Ok(rotated)
}

fn orbital_rotation_generator(
    layout: &OrbitalRotationLayout,
    step: ArrayView1<'_, f64>,
    spin: usize,
    norb: usize,
) -> Array2<f64> {
    let mut kappa = Array2::<f64>::zeros((norb, norb));
    if let Some(range) = layout.spin_range(spin) {
        for idx in range {
            let pair = layout.pairs()[idx];
            if pair.occupied >= norb || pair.virtual_orbital >= norb {
                continue;
            }
            let theta = step[idx];
            kappa[[pair.virtual_orbital, pair.occupied]] += theta;
            kappa[[pair.occupied, pair.virtual_orbital]] -= theta;
        }
    }
    kappa
}

fn cayley_update_matrix(kappa: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    validate_square("Cayley orbital-rotation generator", kappa)?;
    let identity = Array2::<f64>::eye(kappa.nrows());
    if kappa.is_empty() {
        return Ok(identity);
    }
    let lhs = &identity - &(0.5 * &kappa);
    let rhs = &identity + &(0.5 * &kappa);
    let inverse = lapack::invert(&lhs)?;
    Ok(inverse.dot(&rhs))
}

pub(crate) fn canonicalize_inactive_orbitals(
    focks: &[Array2<f64>],
    coefficients: &[Array2<f64>],
    occupations: &[Array1<f64>],
    nspin: usize,
) -> Result<(Vec<Array2<f64>>, Vec<Array1<f64>>)> {
    let nspin = nspin.max(1);
    if focks.len() < nspin || coefficients.len() < nspin || occupations.len() < nspin {
        return Err(Error::InvalidInput(format!(
            "inactive canonicalization needs {nspin} spin channels, got focks={} coeff={} occupations={}",
            focks.len(),
            coefficients.len(),
            occupations.len()
        )));
    }

    let mut canonical = Vec::with_capacity(nspin);
    let mut energies = Vec::with_capacity(nspin);
    for spin in 0..nspin {
        let coeff = &coefficients[spin];
        let fock = &focks[spin];
        validate_square("inactive canonicalization Fock", fock.view())?;
        if coeff.nrows() != fock.nrows() || coeff.ncols() != occupations[spin].len()
            || !coeff.iter().chain(fock.iter()).chain(occupations[spin].iter()).all(|v| v.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "inactive canonicalization channel {spin} has inconsistent dimensions or nonfinite input"
            )));
        }

        // Equal-occupation rotations commute with the occupation matrix and
        // preserve C f C^T. Only diagonal occupation blocks are needed. Solve
        // H_bb U_b = U_b e_b directly; an identity generalized metric and a
        // second projection of the rotated frame would duplicate cubic work.
        let mut rotated = Array2::<f64>::zeros(coeff.dim());
        let mut levels = Array1::<f64>::zeros(coeff.ncols());
        // A layout threshold may discard tiny active rotations, but it cannot
        // make unequal occupations commute with an inactive gauge rotation.
        for range in equal_occupation_ranges(&occupations[spin], 0.0) {
            let columns = coeff.slice(s![.., range.clone()]);
            let product = fock.dot(&columns);
            let mut block = columns.t().dot(&product);
            let size = range.len();
            for row in 0..size {
                for col in row + 1..size {
                    let value = 0.5 * block[[row, col]] + 0.5 * block[[col, row]];
                    block[[row, col]] = value;
                    block[[col, row]] = value;
                }
            }
            if size == 1 {
                levels[range.start] = block[[0, 0]];
                rotated.slice_mut(s![.., range]).assign(&columns);
            } else {
                let (block_levels, vectors) = lapack::eigenvalues_eigenvectors(&block)?;
                levels.slice_mut(s![range.clone()]).assign(&block_levels);
                rotated.slice_mut(s![.., range]).assign(&columns.dot(&vectors));
            }
        }
        energies.push(levels);
        canonical.push(rotated);
    }

    Ok((canonical, energies))
}

fn equal_occupation_ranges(
    occupations: &Array1<f64>,
    threshold: f64,
) -> Vec<std::ops::Range<usize>> {
    if occupations.is_empty() {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let threshold = threshold.max(0.0);
    let mut start = 0usize;
    for idx in 1..occupations.len() {
        if (occupations[idx] - occupations[start]).abs() > threshold {
            ranges.push(start..idx);
            start = idx;
        }
    }
    ranges.push(start..occupations.len());
    ranges
}

pub(crate) fn rotated_projected_fock_diagonal(
    focks: &[Array2<f64>],
    rotated_coefficients: &[Array2<f64>],
    nspin: usize,
) -> Result<Vec<Array1<f64>>> {
    let nspin = nspin.max(1);
    if focks.len() < nspin || rotated_coefficients.len() < nspin {
        return Err(Error::InvalidInput(format!(
            "rotated projected Fock diagonal needs {nspin} channels, got focks={} coeff={}",
            focks.len(),
            rotated_coefficients.len()
        )));
    }
    let mut diagonals = Vec::with_capacity(nspin);
    for spin in 0..nspin {
        let projected = project_fock_to_mo(focks[spin].view(), rotated_coefficients[spin].view())?;
        diagonals.push(projected.diag().to_owned());
    }
    Ok(diagonals)
}

pub(crate) fn vector_norm(vector: ArrayView1<'_, f64>) -> f64 {
    vector.dot(&vector).sqrt()
}

pub(crate) fn scale_to_trust_radius(step: &mut Array1<f64>, trust_radius: f64) {
    if trust_radius <= 0.0 {
        step.fill(0.0);
        return;
    }
    let norm = vector_norm(step.view());
    if norm.is_finite() && norm > trust_radius {
        let scale = trust_radius / norm;
        step.mapv_inplace(|value| value * scale);
    }
}

fn orthonormalize_columns(matrix: &mut Array2<f64>) {
    let ncols = matrix.ncols();
    let nrows = matrix.nrows();
    for col in 0..ncols {
        for prev in 0..col {
            let projection = matrix.column(prev).dot(&matrix.column(col));
            for row in 0..nrows {
                matrix[[row, col]] -= projection * matrix[[row, prev]];
            }
        }
        let norm = matrix.column(col).dot(&matrix.column(col)).sqrt();
        if norm > 0.0 && norm.is_finite() {
            for row in 0..nrows {
                matrix[[row, col]] /= norm;
            }
        } else {
            matrix.slice_mut(s![.., col]).fill(0.0);
            if col < nrows {
                matrix[[col, col]] = 1.0;
            }
        }
    }
}

fn validate_square(name: &str, matrix: ArrayView2<'_, f64>) -> Result<()> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "{name} must be square, got {:?}",
            matrix.dim()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::types::ScfTrahOrbitalUpdate;
    use ndarray::array;

    #[test]
    fn occupied_virtual_layout_uses_occupation_differences() {
        let occupations = vec![array![2.0, 0.0, 1.0]];
        let layout =
            OrbitalRotationLayout::from_occupations_with_threshold(&occupations, 1, 1.0e-12)
                .unwrap();

        let pairs = layout.pairs();
        assert_eq!(pairs.len(), 3);
        assert_eq!(pairs[0].occupied, 0);
        assert_eq!(pairs[0].virtual_orbital, 1);
        assert!((pairs[0].occupation_delta - 2.0).abs() < 1.0e-14);
        assert_eq!(pairs[1].occupied, 0);
        assert_eq!(pairs[1].virtual_orbital, 2);
        assert!((pairs[1].occupation_delta - 1.0).abs() < 1.0e-14);
        assert_eq!(pairs[2].occupied, 2);
        assert_eq!(pairs[2].virtual_orbital, 1);
        assert!((pairs[2].occupation_delta - 1.0).abs() < 1.0e-14);
    }

    #[test]
    fn gradient_and_preconditioner_give_first_order_rotation() {
        let fock = array![[1.0, 0.25], [0.25, 3.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![1.0, 3.0]];
        let occupations = vec![array![2.0, 0.0]];

        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let step = problem.perturbative_update(10.0);

        assert_eq!(problem.layout.len(), 1);
        assert!((problem.gradient[0] - 1.0).abs() < 1.0e-14);
        assert!((problem.hessian_diagonal[0] - 8.0).abs() < 1.0e-14);
        assert!((step[0] + 0.125).abs() < 1.0e-14);
    }

    #[test]
    fn taylor_rotation_reduces_two_level_offdiagonal_fock() {
        let fock = array![[0.0, 0.1], [0.1, 1.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem = OrbitalRotationProblem::build(
            &[fock.clone()],
            &[coeff.clone()],
            &energies,
            &occupations,
            1,
            1.0e-8,
        )
        .unwrap();
        let step = problem.perturbative_update(10.0);
        let rotated = apply_orbital_rotation(
            &[coeff],
            &problem.layout,
            step.view(),
            1,
            ScfTrahOrbitalUpdate::Taylor,
        )
        .unwrap();
        let projected = project_fock_to_mo(fock.view(), rotated[0].view()).unwrap();

        assert!(projected[[1, 0]].abs() < 2.0e-3);
    }

    #[test]
    fn cayley_rotation_is_orthonormal_for_large_step() {
        let coeff = Array2::eye(2);
        let occupations = vec![array![2.0, 0.0]];
        let layout = OrbitalRotationLayout::from_occupations(&occupations, 1).unwrap();
        let step = array![0.75];

        let rotated = apply_orbital_rotation(
            &[coeff.clone()],
            &layout,
            step.view(),
            1,
            ScfTrahOrbitalUpdate::Cayley,
        )
        .unwrap();
        let overlap = rotated[0].t().dot(&rotated[0]);
        let taylor = apply_orbital_rotation(
            &[coeff],
            &layout,
            step.view(),
            1,
            ScfTrahOrbitalUpdate::Taylor,
        )
        .unwrap();

        assert!((overlap[[0, 0]] - 1.0).abs() < 1.0e-12);
        assert!((overlap[[1, 1]] - 1.0).abs() < 1.0e-12);
        assert!(overlap[[0, 1]].abs() < 1.0e-12);
        assert!(
            (&rotated[0] - &taylor[0])
                .iter()
                .any(|value| value.abs() > 1.0e-3),
            "Cayley should not collapse to the truncated Taylor update for large rotations"
        );
    }

    #[test]
    fn inactive_canonicalization_diagonalizes_equal_occupation_blocks() {
        let fock = array![[0.0, 0.25, 0.0], [0.25, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let coeff = Array2::eye(3);
        let occupations = vec![array![2.0, 2.0, 0.0]];

        let (canonical, energies) =
            canonicalize_inactive_orbitals(&[fock.clone()], &[coeff], &occupations, 1).unwrap();
        let projected = project_fock_to_mo(fock.view(), canonical[0].view()).unwrap();

        assert!(projected[[0, 1]].abs() < 1.0e-12);
        assert!(projected[[1, 0]].abs() < 1.0e-12);
        assert!((energies[0][2] - 2.0).abs() < 1.0e-12);
    }


    #[test]
    fn inactive_canonicalization_near_equal_occupations_are_not_gauge() {
        let c = Array2::eye(3);
        let f = array![[0.0, 0.3, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 2.0]];
        for value in [1.0, 0.5] {
            let occ = array![value, value - 5e-11, 0.0];
            let (out, _) =
                canonicalize_inactive_orbitals(&[f.clone()], &[c.clone()], &[occ.clone()], 1).unwrap();
            assert_eq!(out[0], c, "unequal occupations cannot share a gauge block");
            let p = out[0].dot(&Array2::from_diag(&occ)).dot(&out[0].t());
            assert_eq!(p, Array2::from_diag(&occ));
        }
        for value in [1.0, 0.5] {
            let occ = array![value, value, 0.0];
            let (out, _) =
                canonicalize_inactive_orbitals(&[f.clone()], &[c.clone()], &[occ.clone()], 1).unwrap();
            assert!(out[0][[0, 1]].abs() > 0.1);
            let p = out[0].dot(&Array2::from_diag(&occ)).dot(&out[0].t());
            assert!((&p - &Array2::from_diag(&occ))
                .iter()
                .all(|v| v.abs() < 1e-14));
        }
    }

    #[test]
    fn inactive_canonicalization_preserves_metric_density_and_fractional_blocks() {
        let n = 17;
        let metric_scale = Array1::from_iter((0..n).map(|i| 1.0 + 0.03 * i as f64));
        let y = Array2::from_diag(&metric_scale);
        let c = Array2::from_diag(&metric_scale.mapv(|v| 1.0 / v));
        let s = y.dot(&y);
        let occupations = Array1::from_iter((0..n).map(|i| match i {
            0..=5 => 2.0, 6 => 1.5, 7..=10 => 1.0, _ => 0.0,
        }));
        let mut h = Array2::from_diag(&Array1::from_iter((0..n).map(|i| -2.0 + 0.2 * (i / 3) as f64)));
        for i in 0..n { for j in i+1..n {
            let coupling = if occupations[i] == occupations[j] { 0.013 * ((i+j)%5) as f64 } else { 0.0001 };
            h[[i,j]] = coupling; h[[j,i]] = coupling;
        }}
        let f = y.dot(&h).dot(&y);
        let p = c.dot(&Array2::from_diag(&occupations)).dot(&c.t());
        let (out, levels) = canonicalize_inactive_orbitals(&[f.clone(), f.clone()],
            &[c.clone(), c], &[occupations.clone(), occupations.clone()], 2).unwrap();
        for spin in 0..2 {
            let d = out[spin].dot(&Array2::from_diag(&occupations)).dot(&out[spin].t());
            assert!((&d-&p).iter().all(|v|v.abs()<2e-12), "canonicalization must preserve density");
            let metric = out[spin].t().dot(&s).dot(&out[spin]);
            assert!((&metric-Array2::<f64>::eye(n)).iter().all(|v|v.abs()<2e-12));
            let projected = out[spin].t().dot(&f).dot(&out[spin]);
            for i in 0..n {
                assert!((projected[[i,i]]-levels[spin][i]).abs()<2e-12);
                for j in i+1..n { if occupations[i] == occupations[j] {
                    assert!(projected[[i,j]].abs()<2e-12);
                }}
            }
        }
        assert!(canonicalize_inactive_orbitals(&[f], &out[..1],
            &[Array1::from_elem(n,f64::NAN)],1).is_err());
    }

    #[test]
    fn ao_response_sigma_projects_density_dependent_fock_term() {
        let fock = array![[0.0, 0.0], [0.0, 2.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 2.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();

        let step = array![0.5];
        let density_response = problem.density_response(step.view()).unwrap();
        let response_fock = array![[0.0, 0.25], [0.25, 0.0]];
        let sigma = problem
            .sigma_from_response_focks(step.view(), &[response_fock])
            .unwrap();

        assert!((density_response[0][[0, 1]] - 1.0).abs() < 1.0e-14);
        assert!((density_response[0][[1, 0]] - 1.0).abs() < 1.0e-14);
        assert!((sigma[0] - 5.0).abs() < 1.0e-14);
        assert!(
            (sigma[0] - problem.hessian_diagonal[0] * step[0]).abs() > 1.0e-6,
            "AO response contribution must be present"
        );
    }

    #[test]
    fn finite_temperature_density_response_includes_occupation_response() {
        let fock = array![[0.0, 0.1], [0.1, 0.02]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 0.02]];
        let occupations = vec![array![1.1, 0.9]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let step = array![0.25];

        let rotation_only = problem.density_response(step.view()).unwrap();
        let zero_response_focks = vec![Array2::zeros((2, 2))];
        let with_occupation = problem
            .density_response_with_response_focks(step.view(), &zero_response_focks, 0.05)
            .unwrap();

        assert!(rotation_only[0][[0, 0]].abs() < 1.0e-14);
        assert!(rotation_only[0][[1, 1]].abs() < 1.0e-14);
        assert!(
            with_occupation[0][[0, 0]].abs() > 1.0e-8,
            "finite-temperature occupation response should add diagonal AO density"
        );
        assert!(
            with_occupation[0][[1, 1]].abs() > 1.0e-8,
            "finite-temperature occupation response should conserve charge through compensating diagonal density"
        );
        assert!(
            (with_occupation[0][[0, 0]] + with_occupation[0][[1, 1]]).abs() < 1.0e-12,
            "occupation response must conserve electron count"
        );
    }

    #[test]
    fn finite_temperature_density_response_uses_projected_response_fock_energies() {
        let fock = array![[0.0, 0.0], [0.0, 0.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 0.0]];
        let occupations = vec![array![1.2, 0.8]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let step = array![0.0];
        let response_fock = array![[-0.02, 0.0], [0.0, 0.02]];

        let rotation_only = problem.density_response(step.view()).unwrap();
        let with_occupation = problem
            .density_response_with_response_focks(step.view(), &[response_fock], 0.05)
            .unwrap();

        assert!(rotation_only[0][[0, 0]].abs() < 1.0e-14);
        assert!(rotation_only[0][[1, 1]].abs() < 1.0e-14);
        assert!(
            with_occupation[0][[0, 0]] > 1.0e-4,
            "projected response Fock must increase the lower-energy fractional occupation"
        );
        assert!(
            with_occupation[0][[1, 1]] < -1.0e-4,
            "projected response Fock must decrease the higher-energy fractional occupation"
        );
        assert!(
            (with_occupation[0][[0, 0]] + with_occupation[0][[1, 1]]).abs() < 1.0e-12,
            "projected response Fock occupation response must conserve electron count"
        );
    }
}
