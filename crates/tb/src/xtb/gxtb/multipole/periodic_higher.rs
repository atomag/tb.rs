//! Absolutely convergent DQ (R^-4) and QQ (R^-5) lattice extension of SI 116.
//! SI source: papers/gxtb-supporting-information.pdf, pp. 61-62,
//! SHA256 a148c1ff2cdb90882bcffb54e4e447d0a3cdb6e13845236797805f763ef083d0.
//! Every scalar and moment response uses the same bare pair tensors. Geometry
//! derivatives independently reuse aes_pair_rank_dual_energies (SI 116/117).
//! A quintic radial window has its derivative included in forces and strain.
//! Radius convergence is a separate numerical gate; no infinite-tail claim is made.
use super::*;

#[derive(Debug, Clone, PartialEq)]
pub(super) struct HigherRankPair {
    i: usize,
    j: usize,
    dq: [Real; 18],
    qq: [Real; 36],
}
#[derive(Debug, Clone, PartialEq)]
pub(super) struct HigherRankCache {
    signature: u64,
    cutoff: [Real; 2],
    pairs: Vec<HigherRankPair>,
}

fn window(r: Real, cutoff: [Real; 2]) -> (Real, Real) {
    let [radius, width] = cutoff;
    if r >= radius {
        return (0.0, 0.0);
    }
    if r <= radius - width {
        return (1.0, 0.0);
    }
    let x = (radius - r) / width;
    (
        x * x * x * (10.0 + x * (-15.0 + 6.0 * x)),
        -30.0 * x * x * (1.0 - x) * (1.0 - x) / width,
    )
}

impl Electrostatics {
    /// Set the DQ/QQ radial cutoff and quintic window width, both in Bohr.
    /// The default is 80/10 Bohr. This is an explicit numerical truncation of
    /// absolutely convergent lattice sums and needs independent convergence.
    /// Energy, Fock, CN, force and strain all use the same window.
    pub fn with_periodic_higher_rank_cutoff(mut self, radius: Real, width: Real) -> Result<Self> {
        if !radius.is_finite() || !width.is_finite() || width <= 0.0 || radius <= width {
            return Err(Error::InvalidInput(
                "DQ/QQ cutoff requires finite radius > width > 0".into(),
            ));
        }
        self.higher_rank_cutoff = [radius, width];
        self.higher_rank_cache.get_mut().take();
        Ok(self)
    }

    fn physical_higher_ranks(&self) -> bool {
        self.periodic_convention == GxtbAesPeriodicConvention::Variational
    }

    fn higher_rank_images(&self, structure: &Structure) -> Result<Vec<[Real; 3]>> {
        if structure.periodic != PeriodicBoundary::Bulk {
            return Err(Error::InvalidInput(
                "physical periodic DQ/QQ currently requires bulk PBC".into(),
            ));
        }
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("DQ/QQ requires lattice".into()))?;
        let inv = lattice
            .vectors
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("DQ/QQ lattice is singular".into()))?;
        if !inv.iter().all(|x| x.is_finite()) || structure.natoms == 0 {
            return Err(Error::InvalidInput("invalid DQ/QQ cell".into()));
        }
        let mut lo = structure.positions[0].coords;
        let mut hi = lo;
        for r in &structure.positions {
            for a in 0..3 {
                lo[a] = lo[a].min(r[a]);
                hi[a] = hi[a].max(r[a]);
            }
        }
        let search = self.higher_rank_cutoff[0] + (hi - lo).norm();
        let mut count = 1usize;
        for a in 0..3 {
            let bound = (inv.row(a).norm() * search).ceil() + 1.0;
            if !bound.is_finite() || bound > 1_000_000.0 {
                return Err(Error::InvalidInput("DQ/QQ image extent overflow".into()));
            }
            count = count
                .checked_mul(2 * bound as usize + 1)
                .ok_or_else(|| Error::InvalidInput("DQ/QQ image count overflow".into()))?;
        }
        let pairs = structure
            .natoms
            .checked_mul(structure.natoms + 1)
            .and_then(|x| x.checked_div(2))
            .ok_or_else(|| Error::InvalidInput("DQ/QQ pair count overflow".into()))?;
        if count > 2_000_000 || count.checked_mul(pairs).is_none_or(|x| x > 200_000_000) {
            return Err(Error::InvalidInput(
                "DQ/QQ lattice work exceeds declared image/pair budget".into(),
            ));
        }
        mctc::lattice::lattice_translations_for_cutoff(structure, search)
            .map_err(|e| Error::InvalidInput(format!("DQ/QQ images: {e}")))
    }

    fn higher_rank_pairs(
        &self,
        structure: &Structure,
    ) -> Result<std::cell::Ref<'_, HigherRankCache>> {
        let signature = Self::periodic_structure_signature(structure);
        let rebuild = self
            .higher_rank_cache
            .borrow()
            .as_ref()
            .is_none_or(|c| c.signature != signature || c.cutoff != self.higher_rank_cutoff);
        if rebuild {
            let images = self.higher_rank_images(structure)?;
            let n = structure.natoms;
            let mut pairs = Vec::with_capacity(n * (n + 1) / 2);
            for i in 0..n {
                for j in i..n {
                    let mut entry = HigherRankPair {
                        i,
                        j,
                        dq: [0.0; 18],
                        qq: [0.0; 36],
                    };
                    for &t in &images {
                        if i == j && t.iter().all(|v| v.abs() <= 1e-14) {
                            continue;
                        }
                        let d = structure.positions[j] - structure.positions[i]
                            + nalgebra::Vector3::from(t);
                        let r = d.norm();
                        if r >= self.higher_rank_cutoff[0] {
                            continue;
                        }
                        let pair = self.pair_geometry_with_translation(structure, i, j, t)?;
                        let (w, _) = window(r, self.higher_rank_cutoff);
                        let factor = if i == j { 0.5 * w } else { w };
                        let (b, a) = bare_tensors(pair);
                        for (x, y) in entry.dq.iter_mut().zip(b) {
                            *x += factor * y;
                        }
                        for (x, y) in entry.qq.iter_mut().zip(a) {
                            *x += factor * y;
                        }
                    }
                    pairs.push(entry);
                }
            }
            *self.higher_rank_cache.borrow_mut() = Some(HigherRankCache {
                signature,
                cutoff: self.higher_rank_cutoff,
                pairs,
            });
        }
        Ok(std::cell::Ref::map(self.higher_rank_cache.borrow(), |c| {
            c.as_ref().expect("built DQ/QQ cache")
        }))
    }

    pub(super) fn higher_rank_energy_and_scale(
        &self,
        structure: &Structure,
        mu: &Array2<Real>,
        q: &Array2<Real>,
    ) -> Result<(Real, Real, Array1<Real>)> {
        let mut scale = Array1::zeros(structure.natoms);
        if !self.physical_higher_ranks() {
            return Ok((0.0, 0.0, scale));
        }
        let cache = self.higher_rank_pairs(structure)?;
        let mut dq = 0.0;
        let mut qq = 0.0;
        for pair in &cache.pairs {
            let (i, j) = (pair.i, pair.j);
            for a in 0..3 {
                for b in 0..6 {
                    let left = mu[[a, i]] * pair.dq[6 * a + b] * q[[b, j]];
                    let right = mu[[a, j]] * pair.dq[6 * a + b] * q[[b, i]];
                    dq += self.dipole_response_scale[i] * left
                        - self.dipole_response_scale[j] * right;
                    scale[i] += left;
                    scale[j] -= right;
                }
            }
            for a in 0..6 {
                for b in 0..6 {
                    qq += q[[a, i]] * pair.qq[6 * a + b] * q[[b, j]];
                }
            }
        }
        Ok((dq, qq, scale))
    }

    pub(super) fn higher_rank_potential(
        &self,
        structure: &Structure,
        mu: &Array2<Real>,
        q: &Array2<Real>,
        pot: &mut ScfPotentialScratch,
        spin: usize,
    ) -> Result<()> {
        if !self.physical_higher_ranks() {
            return Ok(());
        }
        let cache = self.higher_rank_pairs(structure)?;
        let wdq = self.fock_weights.dipole_quadrupole;
        let wqq = self.fock_weights.quadrupole_quadrupole;
        for pair in &cache.pairs {
            let (i, j) = (pair.i, pair.j);
            for a in 0..3 {
                for b in 0..6 {
                    let v = wdq * pair.dq[6 * a + b];
                    let m = FORTRAN_TO_INTERNAL_QPAT_INDEX[b];
                    pot.vdp[[a, i, spin]] += self.dipole_response_scale[i] * v * q[[b, j]];
                    pot.vdp[[a, j, spin]] -= self.dipole_response_scale[j] * v * q[[b, i]];
                    pot.vqp[[m, j, spin]] += self.dipole_response_scale[i] * v * mu[[a, i]];
                    pot.vqp[[m, i, spin]] -= self.dipole_response_scale[j] * v * mu[[a, j]];
                }
            }
            for a in 0..6 {
                for b in 0..6 {
                    let v = wqq * pair.qq[6 * a + b];
                    pot.vqp[[FORTRAN_TO_INTERNAL_QPAT_INDEX[a], i, spin]] += v * q[[b, j]];
                    pot.vqp[[FORTRAN_TO_INTERNAL_QPAT_INDEX[b], j, spin]] += v * q[[a, i]];
                }
            }
        }
        Ok(())
    }

    pub(super) fn higher_rank_derivatives(
        &self,
        structure: &Structure,
        mu: &Array2<Real>,
        q: &Array2<Real>,
        ranks: &mut RankDerivatives,
    ) -> Result<()> {
        if !self.physical_higher_ranks() {
            return Ok(());
        }
        let images = self.higher_rank_images(structure)?;
        let n = structure.natoms;
        for i in 0..n {
            for j in i..n {
                for &t in &images {
                    if i == j && t.iter().all(|v| v.abs() <= 1e-14) {
                        continue;
                    }
                    let r = (structure.positions[j] - structure.positions[i]
                        + nalgebra::Vector3::from(t))
                    .norm();
                    if r >= self.higher_rank_cutoff[0] {
                        continue;
                    }
                    let pair = self.pair_geometry_with_translation(structure, i, j, t)?;
                    let energies = aes_pair_rank_dual_energies(
                        pair,
                        0.0,
                        0.0,
                        dipole_at(mu, i),
                        dipole_at(mu, j),
                        quadrupole_at(q, i),
                        quadrupole_at(q, j),
                        self.dipole_response_scale[i],
                        self.dipole_response_scale[j],
                        self.damping,
                    );
                    let (w, dw) = window(r, self.higher_rank_cutoff);
                    let factor = if i == j { 0.5 } else { 1.0 };
                    for k in [3, 4] {
                        for a in 0..3 {
                            let g = factor
                                * (w * energies[k].derivative[a]
                                    + dw * energies[k].value * pair.vec[a] / r);
                            if i != j {
                                ranks.gradient[k][[i, a]] -= g;
                                ranks.gradient[k][[j, a]] += g;
                            }
                            for b in 0..3 {
                                ranks.sigma[k][[a, b]] += g * pair.vec[b];
                            }
                        }
                    }
                }
            }
        }
        ranks.scale_adjoint[3] = self.higher_rank_energy_and_scale(structure, mu, q)?.2;
        Ok(())
    }
}

// Linear basis for symmetric quadrupoles in (xx,xy,yy,xz,yz,zz) order.
// E_DQ = s_i mu_i^T B Q_j - s_j mu_j^T B Q_i; E_QQ = Q_i^T A Q_j.
fn bare_tensors(pair: AesPair) -> ([Real; 18], [Real; 36]) {
    let r = pair.vec;
    let r2 = pair.r2;
    let r5 = pair.distance * r2 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;
    let v = [
        [r[0], 0.0, 0.0],
        [r[1], r[0], 0.0],
        [0.0, r[1], 0.0],
        [r[2], 0.0, r[0]],
        [0.0, r[2], r[1]],
        [0.0, 0.0, r[2]],
    ];
    let u = [
        r[0] * r[0],
        2.0 * r[0] * r[1],
        r[1] * r[1],
        2.0 * r[0] * r[2],
        2.0 * r[1] * r[2],
        r[2] * r[2],
    ];
    let mut dq = [0.0; 18];
    let mut qq = [0.0; 36];
    for a in 0..3 {
        for b in 0..6 {
            dq[6 * a + b] = pair.damping.f7 * (5.0 * r[a] * u[b] - 2.0 * r2 * v[b][a]) / r7;
        }
    }
    for a in 0..6 {
        for b in 0..6 {
            let trace = if a == b {
                if matches!(a, 1 | 3 | 4) {
                    2.0
                } else {
                    1.0
                }
            } else {
                0.0
            };
            qq[6 * a + b] = pair.damping.f9
                * (35.0 * u[a] * u[b] - 20.0 * r2 * dot3(v[a], v[b]) + 3.0 * r2 * r2 * trace)
                / (3.0 * r9);
        }
    }
    (dq, qq)
}
