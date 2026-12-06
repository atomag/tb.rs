//! Absolutely convergent DQ (R^-4) and QQ (R^-5) lattice extension of SI 116.
//! SI source: papers/gxtb-supporting-information.pdf, pp. 61-62,
//! SHA256 a148c1ff2cdb90882bcffb54e4e447d0a3cdb6e13845236797805f763ef083d0.
//! Every scalar and moment response uses the same bare pair tensors. Geometry
//! derivatives independently reuse aes_pair_rank_dual_energies (SI 116/117).
//! A quintic radial window has its derivative included in forces and strain.
//! Radius convergence is a separate numerical gate; no infinite-tail claim is made.
use super::*;
use crate::coulomb::multipole::CARTESIAN_PAIRS;
use mctc::hyperdual::{GeometryScalar, HyperDual};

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
    #[cfg(all(test, feature="webgpu", not(target_arch="wasm32")))]
    pub(super) fn pack_higher_rank_kernel(&self, structure:&Structure, packed:&mut [f32])->Result<()> {
        if !self.physical_higher_ranks(){return Ok(());}
        let n=structure.natoms;
        for pair in &self.higher_rank_pairs(structure)?.pairs {
            let (i,j)=(pair.i,pair.j);
            for a in 0..3{for b in 0..6{
                let value=self.fock_weights.dipole_quadrupole*pair.dq[6*a+b];
                packed[(i*n+j)*72+18+6*a+b]+=(self.dipole_response_scale[i]*value) as f32;
                packed[(j*n+i)*72+18+6*a+b]-=(self.dipole_response_scale[j]*value) as f32;
            }}
            for a in 0..6{for b in 0..6{
                let value=(self.fock_weights.quadrupole_quadrupole*pair.qq[6*a+b]) as f32;
                packed[(i*n+j)*72+36+6*a+b]+=value;
                packed[(j*n+i)*72+36+6*b+a]+=value;
            }}
        }
        Ok(())
    }
    pub(crate) fn periodic_higher_rank_cutoff(&self) -> [Real; 2] {
        self.higher_rank_cutoff
    }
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

    pub(crate) fn higher_rank_images(&self, structure: &Structure) -> Result<Vec<[Real; 3]>> {
        let mut lo = structure.positions.first().ok_or_else(|| Error::InvalidInput("empty DQ/QQ structure".into()))?.coords;
        let mut hi = lo;
        for position in &structure.positions {
            lo = lo.inf(&position.coords);
            hi = hi.sup(&position.coords);
        }
        self.higher_rank_images_with_diameter(structure, (hi - lo).norm())
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn moving_higher_rank_images(&self, structure: &Structure) -> Result<Vec<[Real; 3]>> {
        let cell = &structure.lattice.as_ref().ok_or_else(|| Error::InvalidInput("DQ/QQ requires lattice".into()))?.vectors;
        let mut diameter = 0.0_f64;
        for second in [-1.0, 1.0] {
            for third in [-1.0, 1.0] {
                diameter = diameter.max((cell.column(0) + second * cell.column(1) + third * cell.column(2)).norm());
            }
        }
        self.higher_rank_images_with_diameter(structure, diameter)
    }

    fn higher_rank_images_with_diameter(&self, structure: &Structure, diameter: Real) -> Result<Vec<[Real; 3]>> {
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
        // If |T| > cutoff + diameter, every |r_j-r_i+T| exceeds the cutoff.
        // The small relative margin covers rounding in the norm comparisons.
        let search = (self.higher_rank_cutoff[0] + diameter)
            * (1.0 + 64.0 * Real::EPSILON);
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
        if count > 2_000_000 {
            return Err(Error::InvalidInput(
                "DQ/QQ lattice work exceeds declared image/pair budget".into(),
            ));
        }
        let images = mctc::lattice::bounded_lattice_translations_for_cutoff(structure, search)
            .map_err(|e| Error::InvalidInput(format!("DQ/QQ images: {e}")))?;
        if images.len().checked_mul(pairs).is_none_or(|x| x > 200_000_000) {
            return Err(Error::InvalidInput(
                "DQ/QQ lattice work exceeds declared image/pair budget".into(),
            ));
        }
        Ok(images)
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
        weights: TermWeights,
    ) -> Result<()> {
        if !self.physical_higher_ranks() {
            return Ok(());
        }
        let cache = self.higher_rank_pairs(structure)?;
        let wdq = weights.dipole_quadrupole;
        let wqq = weights.quadrupole_quadrupole;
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

#[cfg(test)]
mod image_tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::{Matrix3, Point3, Vector3};

    fn model(n: usize) -> Electrostatics {
        Electrostatics::from_reference_distances(
            Array2::from_elem((n, n), 3.0),
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::all_multipole_terms(),
        )
        .unwrap()
    }

    #[test]
    fn higher_rank_images_preserve_every_contributing_pair_image() {
        for lattice in [
            Matrix3::identity() * 12.0,
            Matrix3::new(8.5, 2.3, -1.4, 0.0, 7.9, 1.8, 0.0, 0.0, 9.2),
            Matrix3::from_diagonal(&Vector3::new(5.5, 14.0, 27.0)),
        ] {
            let positions = [
                Vector3::new(0.1, 0.2, 0.3),
                Vector3::new(0.9, 0.8, 0.7),
                Vector3::new(-0.25, 1.3, 0.4),
            ]
            .map(|fractional| Point3::from(lattice * fractional));
            let structure = Structure::new(vec![Element::Hydrogen; 3], positions.to_vec())
                .unwrap()
                .with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk);
            let model = model(3).with_periodic_higher_rank_cutoff(11.0, 2.0).unwrap();
            let kept = model.higher_rank_images(&structure).unwrap();
            let mut lo = positions[0].coords;
            let mut hi = lo;
            for p in positions {
                lo = lo.inf(&p.coords);
                hi = hi.sup(&p.coords);
            }
            let reference = mctc::lattice::lattice_translations_for_cutoff(
                &structure, 11.0 + (hi - lo).norm(),
            )
            .unwrap();
            assert!(kept.len() < reference.len());
            let mut contributing_count = 0;
            for i in 0..3 {
                for j in i..3 {
                    let contributing = |images: &[[Real; 3]]| {
                        images.iter().copied().filter(|t| {
                            !(i == j && t.iter().all(|v| v.abs() <= 1e-14))
                                && (structure.positions[j] - structure.positions[i]
                                    + Vector3::from(*t)).norm() < 11.0
                        }).collect::<Vec<_>>()
                    };
                    let expected = contributing(&reference);
                    contributing_count += expected.len();
                    assert_eq!(contributing(&kept), expected);
                }
            }
            assert!(contributing_count > 0);
        }
    }

    #[test]
    fn higher_rank_images_budget_counts_retained_work_and_still_rejects_excess() {
        let mut positions = Vec::new();
        for x in 0..8 {
            for y in 0..8 {
                for z in 0..8 {
                    for offset in [0.0, 0.5] {
                        positions.push(Point3::new(
                            (x as Real + offset) * 8.5,
                            (y as Real + offset) * 8.5,
                            (z as Real + offset) * 8.5,
                        ));
                    }
                }
            }
        }
        let mut structure = Structure::new(vec![Element::Hydrogen; positions.len()], positions)
            .unwrap()
            .with_lattice(Lattice::new(Matrix3::identity() * 68.0), PeriodicBoundary::Bulk);
        let model = model(structure.natoms);
        let pairs = structure.natoms * (structure.natoms + 1) / 2;
        assert!(729 * pairs > 200_000_000);
        let images = model.higher_rank_images(&structure).unwrap();
        assert_eq!(images.len(), 81);
        assert_eq!(images.len() * pairs, 42_508_800);
        for point in &mut structure.positions {
            *point = Point3::from(point.coords * 0.25);
        }
        structure.lattice = Some(Lattice::new(Matrix3::identity() * 17.0));
        let error = model.higher_rank_images(&structure).unwrap_err();
        assert!(error.to_string().contains("image/pair budget"));
    }

    #[test]
    fn higher_rank_images_keep_a_rounding_boundary_contribution() {
        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::new(1.0, 1.0, 1.0), Point3::origin()],
        ).unwrap().with_lattice(Lattice::new(Matrix3::identity() * 12.0), PeriodicBoundary::Bulk);
        let translation = [12.0, 12.0, 12.0];
        let distance = (structure.positions[1] - structure.positions[0]
            + Vector3::from(translation)).norm();
        let cutoff = distance.next_up();
        let model = model(2).with_periodic_higher_rank_cutoff(cutoff, 2.0).unwrap();
        assert!(distance < cutoff);
        let images = model.higher_rank_images(&structure).unwrap();
        assert!(images.contains(&translation));
        assert!(images.contains(&translation.map(|value| -value)));
    }

    #[test]
    fn higher_rank_gradient_and_strain_rotate_with_the_cell() {
        let lattice = Matrix3::new(8.5, 2.3, -1.4, 0.0, 7.9, 1.8, 0.0, 0.0, 9.2);
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Fluorine],
            vec![Point3::new(-0.3, 0.2, 0.1), Point3::new(1.4, -0.5, 0.8), Point3::new(-0.7, 1.1, -0.9)],
        ).unwrap().with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk);
        let weights = TermWeights { charge_dipole: 0.0, dipole_dipole: 0.0,
            charge_quadrupole: 0.0, dipole_quadrupole: 1.0, quadrupole_quadrupole: 1.0 };
        let model = Electrostatics::from_reference_distances(
            Array2::from_elem((3, 3), 3.0), DampingParameters::gxtb_2025_defaults(), weights,
        ).unwrap().with_periodic_higher_rank_cutoff(11.0, 2.0).unwrap();
        let mu = Array2::from_shape_fn((3, 3), |(axis, atom)| 0.1 * ((axis + 2 * atom + 1) as Real).sin());
        let q = Array2::from_shape_fn((6, 3), |(axis, atom)| 0.08 * ((2 * axis + atom + 1) as Real).cos());
        let derivatives = |s, dipoles, quadrupoles| {
            let mut gradient = Array2::zeros((3, 3));
            let mut sigma = Array2::zeros((3, 3));
            model
                .gradient_sigma_into(
                    s,
                    &[0.0; 3],
                    dipoles,
                    quadrupoles,
                    &mut gradient,
                    &mut sigma,
                )
                .unwrap();
            (gradient, sigma)
        };
        let (gradient, sigma) = derivatives(&structure, &mu, &q);
        assert!(gradient.iter().any(|value| value.abs() > 1e-8));
        assert!(sigma.iter().any(|value| value.abs() > 1e-8));
        let axes = [1, 2, 0];
        let rotation = Matrix3::from_fn(|a, b| Real::from(axes[a] == b));
        let mut rotated = structure
            .clone()
            .with_lattice(Lattice::new(rotation * lattice), PeriodicBoundary::Bulk);
        for position in &mut rotated.positions {
            *position = Point3::from(rotation * position.coords);
        }
        let dipoles = Array2::from_shape_fn(mu.dim(), |(a, i)| mu[[axes[a], i]]);
        let components = [2, 4, 5, 1, 3, 0];
        let quadrupoles = Array2::from_shape_fn(q.dim(), |(a, i)| q[[components[a], i]]);
        let (rotated_gradient, rotated_sigma) = derivatives(&rotated, &dipoles, &quadrupoles);
        for a in 0..3 {
            for b in 0..3 {
                assert!((rotated_gradient[[a, b]] - gradient[[a, axes[b]]]).abs() < 1e-13);
                assert!((rotated_sigma[[a, b]] - sigma[[axes[a], axes[b]]]).abs() < 1e-13);
            }
        }
    }
}

// Linear basis for symmetric quadrupoles in (xx,xy,yy,xz,yz,zz) order.
// E_DQ = s_i mu_i^T B Q_j - s_j mu_j^T B Q_i; E_QQ = Q_i^T A Q_j.
fn bare_tensors(pair: AesPair) -> ([Real; 18], [Real; 36]) {
    higher_rank_tensors(
        pair.vec,
        pair.r2,
        pair.distance,
        pair.damping.f7,
        pair.damping.f9,
    )
}

fn higher_rank_tensors<T: GeometryScalar>(
    r: [T; 3],
    r2: T,
    distance: T,
    f7: T,
    f9: T,
) -> ([T; 18], [T; 36]) {
    let r5 = distance * r2 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;
    let zero = T::constant(0.0);
    let v = [
        [r[0], zero, zero],
        [r[1], r[0], zero],
        [zero, r[1], zero],
        [r[2], zero, r[0]],
        [zero, r[2], r[1]],
        [zero, zero, r[2]],
    ];
    let u = [
        r[0] * r[0],
        r[0] * 2.0 * r[1],
        r[1] * r[1],
        r[0] * 2.0 * r[2],
        r[1] * 2.0 * r[2],
        r[2] * r[2],
    ];
    let mut dq = [zero; 18];
    let mut qq = [zero; 36];
    for a in 0..3 {
        for b in 0..6 {
            dq[6 * a + b] = f7 * (r[a] * 5.0 * u[b] - r2 * 2.0 * v[b][a]) / r7;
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
            qq[6 * a + b] = f9
                * (u[a] * 35.0 * u[b] - r2 * 20.0 * dot3(v[a], v[b]) + r2 * 3.0 * r2 * trace)
                / (r9 * 3.0);
        }
    }
    (dq, qq)
}

pub(super) type HigherRankCurvature = [([HyperDual; 18], [HyperDual; 36]); 6];

impl Electrostatics {
    /// Sum the damped DQ and QQ tensor derivatives before contracting the sources.
    pub(super) fn higher_rank_pair_curvature(
        &self,
        structure: &Structure,
        i: usize,
        j: usize,
        images: &[[Real; 3]],
        hessian_requested: bool,
    ) -> Result<HigherRankCurvature> {
        let mut curvature = [([HyperDual::default(); 18], [HyperDual::default(); 36]); 6];
        let [cutoff, width] = self.higher_rank_cutoff;
        let extent = if i == j { 1 } else { 6 };
        let active = Real::from(i != j);
        for &image in images {
            if i == j && image.iter().all(|v| v.abs() <= 1.0e-14) {
                continue;
            }
            let pair = self.pair_geometry_with_translation(structure, i, j, image)?;
            let r = pair.distance;
            if r >= cutoff {
                continue;
            }
            let (w, dw) = window(r, self.higher_rank_cutoff);
            let x = (cutoff - r) / width;
            let ddw = if hessian_requested && r > cutoff - width {
                60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / (width * width)
            } else {
                0.0
            };
            let damping = [
                (pair.damping.f7, self.damping.k7, self.damping.k7s),
                (pair.damping.f9, self.damping.k9, self.damping.k9s),
            ]
            .map(|(value, k, ks)| {
                let [value, first, second] =
                    super::curvature::damping_curvature(value, k, ks, r, pair.reference_distance);
                [
                    w * value,
                    w * first + dw * value,
                    w * second + 2.0 * dw * first + ddw * value,
                ]
            });
            for (&(a, b), (dq, qq)) in CARTESIAN_PAIRS.iter().zip(&mut curvature[..extent]) {
                if !hessian_requested && a != b { continue; }
                let vector = std::array::from_fn(|c| HyperDual {
                    value: pair.vec[c],
                    x: active * Real::from(a == c),
                    y: active * Real::from(hessian_requested && b == c),
                    xy: 0.0,
                });
                let r2 = dot3(vector, vector);
                let radius = r2.sqrt();
                let [f7, f9] = damping.map(|[v, f, h]| radius.compose(v, f, h));
                let (d, q) = higher_rank_tensors(vector, r2, radius, f7, f9);
                for (target, v) in dq.iter_mut().zip(d) {
                    *target = *target + v;
                }
                for (target, v) in qq.iter_mut().zip(q) {
                    *target = *target + v;
                }
            }
        }
        Ok(curvature)
    }
}
