//! VV10 uses the CPU spatial plan and bounds with a WGSL pair contraction.
use super::*;
use crate::scf::f32_native::RevgxtbGpu;

#[cfg(test)]
mod tests;

fn index(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::InvalidInput("revgxtb: VV10 GPU index overflow".into()))
}

impl Vv10Parameters {
    /// Constants for the resident evaluator, independent of the electronic state.
    pub(crate) fn device_settings(self, tolerance: f64) -> Result<[f64; 8]> {
        if !self.b.is_finite() || self.b <= 0.0 || !self.c.is_finite() || self.c < 0.0
            || !self.density_threshold.is_finite() || self.density_threshold < 0.0
            || !tolerance.is_finite() || tolerance < 0.0 {
            return Err(Error::InvalidInput("revgxtb: invalid VV10 settings".into()));
        }
        Ok([self.density_threshold, self.c, self.b * 1.5 * PI * (9.0 * PI).powf(-1.0 / 6.0),
            (3.0 / (self.b * self.b)).powf(0.75) / 32.0,
            4.0 * PI / 3.0, 2.0 * PI / 3.0, tolerance, 1.0 + 1e-12])
    }
}

impl Vv10Plan {
    /// Pack the immutable spatial plan; density-dependent pruning executes on device.
    pub(crate) fn device_geometry(&self, weights: &[f64], grid_indices: &[usize])
        -> Result<(Vec<f64>, Vec<u32>, usize)> {
        if weights.len() != self.coords.len() || grid_indices.len() != self.coords.len()
            || weights.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidInput("revgxtb: invalid resident VV10 geometry".into()));
        }
        let mut data = Vec::with_capacity(4 * self.coords.len() + 6 * self.tiles.len());
        let mut topology = Vec::with_capacity(2 * self.tiles.len() + self.coords.len());
        for &i in &self.order {
            data.extend_from_slice(&self.coords[i]); data.push(weights[i]);
        }
        for tile in &self.tiles {
            data.extend_from_slice(&tile.lo); data.extend_from_slice(&tile.hi);
            topology.extend([index(tile.range.start)?, index(tile.range.end)?]);
        }
        for &i in &self.order { topology.push(index(grid_indices[i])?); }
        Ok((data, topology, self.tiles.len()))
    }

    #[cfg(test)]
    pub(crate) fn evaluate_webgpu(
        &self,
        gpu: &RevgxtbGpu,
        params: Vv10Parameters,
        tolerance: f64,
        weights: &[f64],
        rho: &[f64],
        sigma: &[f64],
    ) -> Result<(Vv10Output, Vv10Diagnostics)> {
        self.evaluate_impl(params, tolerance, weights, rho, sigma, Some(gpu))
    }

    #[allow(dead_code)]
    pub(super) fn finish_webgpu(
        &self,
        gpu: &RevgxtbGpu,
        params: Vv10Parameters,
        tolerance: f64,
        beta: f64,
        weights: &[f64],
        rho: &[f64],
        points: &[Point],
        indices: &[usize],
        tiles: &[Tile],
    ) -> Result<(Vv10Output, Vv10Diagnostics)> {
        let n = self.coords.len();
        let mut out = Vv10Output {
            energy: 0.0,
            exc: vec![0.0; n],
            vrho: vec![0.0; n],
            vsigma: vec![0.0; n],
        };
        let mut stats = Vv10Diagnostics {
            active_points: points.len(),
            ..Default::default()
        };
        if points.is_empty() {
            return Ok((out, stats));
        }
        let ranges: Vec<_> = tiles
            .iter()
            .map(|t| Ok([index(t.range.start)?, index(t.range.end)?]))
            .collect::<Result<_>>()?;
        let mut offsets = Vec::with_capacity(tiles.len() + 1);
        let mut neighbors = Vec::new();
        offsets.push(0);
        for a in tiles {
            let mut error = Bound::default();
            for (j, b) in tiles.iter().enumerate() {
                if let Some(ab) = screened_bound(a, b, tolerance, points.len()) {
                    error.exc += ab.exc;
                    error.rho += ab.rho;
                    error.sigma += ab.sigma;
                    stats.omitted_pairs += (a.range.len() * b.range.len()) as u64;
                } else {
                    neighbors.push(index(j)?);
                }
            }
            offsets.push(index(neighbors.len())?);
            stats.energy_error_bound += a.weight_abs_sum * error.exc;
            stats.vrho_error_bound = stats.vrho_error_bound.max(error.rho);
            stats.vsigma_error_bound = stats.vsigma_error_bound.max(error.sigma);
        }
        let packed: Vec<_> = points
            .iter()
            .map(|p| {
                [
                    p.position[0],
                    p.position[1],
                    p.position[2],
                    p.omega,
                    p.kappa,
                    p.weighted_rho,
                ]
            })
            .collect();
        let sums = gpu.vv10_sums(&packed, &ranges, &offsets, &neighbors)?;
        for ((p, &i), sum) in points.iter().zip(indices).zip(sums) {
            let row = potential_row(params, beta, p, sum);
            if row.iter().any(|v| !v.is_finite()) {
                return Err(Error::Numerical(
                    "revgxtb: VV10 GPU potential overflow".into(),
                ));
            }
            out.exc[i] = row[0];
            out.vrho[i] = row[1];
            out.vsigma[i] = row[2];
        }
        out.energy = (0..n).map(|i| weights[i] * rho[i] * out.exc[i]).sum();
        if !out.energy.is_finite() {
            return Err(Error::Numerical("revgxtb: VV10 GPU energy overflow".into()));
        }
        stats.evaluated_pairs = (points.len() as u64) * (points.len() as u64) - stats.omitted_pairs;
        Ok((out, stats))
    }
}
