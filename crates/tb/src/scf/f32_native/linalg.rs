#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScfSpectralOutputF32 {
    /// One ascending eigenvalue vector per logical spin channel.
    pub eigenvalues: Vec<Vec<f32>>,
    /// One row-major AO coefficient matrix per logical spin channel.
    pub coefficients: Vec<Vec<f32>>,
    /// Physical alpha and beta Aufbau occupations.
    pub occupations: [Vec<f32>; 2],
    /// One row-major AO density matrix per logical spin channel.
    pub densities: Vec<Vec<f32>>,
    /// One row-major AO energy-weighted density per logical spin channel.
    pub weighted_densities: Vec<Vec<f32>>,
    /// Optional compact shell/atom state produced in the same GPU submission.
    pub mulliken: Option<super::GxtbMullikenStateF32>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GeneralizedEigenOutputF32 {
    /// Ascending generalized eigenvalues.
    pub eigenvalues: Vec<f32>,
    /// Row-major AO coefficients satisfying `F C = S C ε`.
    pub coefficients: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CompensatedSumF32 {
    sum: f32,
    correction: f32,
}

impl CompensatedSumF32 {
    #[inline]
    pub(super) fn add(&mut self, value: f32) {
        let updated = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - updated) + value;
        } else {
            self.correction += (value - updated) + self.sum;
        }
        self.sum = updated;
    }

    #[inline]
    pub(super) fn total(self) -> f32 {
        self.sum + self.correction
    }
}
