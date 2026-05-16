//! Domain-decomposition ddCOSMO scaffolding.
//!
//! Reference: `tblite/src/tblite/solvation/cpcm_dd.f90`

use std::f64::consts::PI;
use std::fmt::Write as _;

use mctc::env::{Error, Real, Result};
use ndarray::{Array1, Array2, Array3, ArrayView1};

use super::lebedev::{LebedevGrid, LebedevOrder};

const SE: Real = -1.0;
const FOUR_PI: Real = 4.0 * PI;
const SQRT2: Real = std::f64::consts::SQRT_2;
const NDIIS: usize = 25;
const SOLVE_COSMO_MAX_ITER: usize = 200;

/// Input parameters for the ddCOSMO domain-decomposition model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DomainDecompositionInput {
    /// Maximum angular momentum in the spherical-harmonic basis.
    pub lmax: usize,
    /// Convergence threshold for the iterative solver.
    pub conv: Real,
    /// Regularization width for the cavity switching function.
    pub eta: Real,
}

impl Default for DomainDecompositionInput {
    fn default() -> Self {
        Self {
            lmax: 6,
            conv: 1.0e-8,
            eta: 0.1,
        }
    }
}

/// Translated ddCOSMO cavity/state container.
#[derive(Debug, Clone)]
pub struct DomainDecomposition {
    pub input: DomainDecompositionInput,
    pub nat: usize,
    pub ngrid: usize,
    pub ncav: usize,
    pub nylm: usize,
    pub grad: bool,
    pub inl: Vec<usize>,
    pub nl: Vec<usize>,
    pub rvdw: Array1<Real>,
    pub xyz: Array2<Real>,
    pub ccav: Array2<Real>,
    pub w: Array1<Real>,
    pub grid: Array2<Real>,
    pub basis: Array2<Real>,
    pub fact: Array1<Real>,
    pub facl: Array1<Real>,
    pub facs: Array1<Real>,
    pub fi: Array2<Real>,
    pub ui: Array2<Real>,
    pub zi: Option<Array3<Real>>,
}

/// Minimal direct ddCOSMO state for the energy equation `L sigma = g`.
#[derive(Debug, Clone)]
pub struct DirectCosmoState {
    /// Potential on the external cavity points.
    pub phi: Array1<Real>,
    /// Weighted cavity potential on each sphere grid.
    pub g: Array2<Real>,
    /// Multipolar right-hand side assembled from `g`.
    pub rhs: Array2<Real>,
    /// Diagonal inverse guess used as the Jacobi starting vector.
    pub sigma_guess: Array2<Real>,
}

/// Result of the translated Jacobi direct solver.
#[derive(Debug, Clone)]
pub struct DirectSolveResult {
    /// Final direct-equation solution.
    pub sigma: Array2<Real>,
    /// Number of Jacobi iterations used.
    pub iterations: usize,
    /// Final H-norm update magnitude.
    pub residual: Real,
    /// Whether the requested tolerance was reached.
    pub converged: bool,
}

/// Result of the translated adjoint ddCOSMO solver.
#[derive(Debug, Clone)]
pub struct AdjointSolveResult {
    /// Final adjoint-equation solution.
    pub sigma: Array2<Real>,
    /// Number of iterations used.
    pub iterations: usize,
    /// Final H-norm update magnitude.
    pub residual: Real,
    /// Whether the requested tolerance was reached.
    pub converged: bool,
}

/// Result of the translated Jacobi/DIIS ddCOSMO solver.
#[derive(Debug, Clone)]
pub struct JacobiDiisResult {
    /// Final linear-system solution.
    pub x: Array2<Real>,
    /// Number of Jacobi iterations used.
    pub iterations: usize,
    /// Final update norm.
    pub residual: Real,
    /// Whether the requested tolerance was reached.
    pub converged: bool,
}

/// Matrix-vector operation used by the translated ddCOSMO Jacobi/DIIS solver.
pub type DdMatvec = fn(&DomainDecomposition, &Array2<Real>) -> Result<Array2<Real>>;

/// Update norm used by the translated ddCOSMO Jacobi/DIIS solver.
pub type DdNorm = fn(&DomainDecomposition, &Array2<Real>) -> Result<Real>;

/// Initialize a ddCOSMO domain-decomposition state.
///
/// Mirrors upstream `new_domain_decomposition` from
/// `tblite/src/tblite/solvation/cpcm_dd.f90`.
pub fn new_domain_decomposition(
    input: DomainDecompositionInput,
    rvdw: Array1<Real>,
    wang: &Array1<Real>,
    grid: &Array2<Real>,
) -> Result<DomainDecomposition> {
    DomainDecomposition::new(input, rvdw, wang, grid)
}

#[derive(Debug, Clone)]
struct DiisState {
    nmat: usize,
    x: Vec<Array1<Real>>,
    e: Vec<Array1<Real>>,
    b: Array2<Real>,
}

impl DiisState {
    fn new(diis_max: usize, n: usize) -> Self {
        Self {
            nmat: 1,
            x: vec![Array1::zeros(n); diis_max],
            e: vec![Array1::zeros(n); diis_max],
            b: Array2::zeros((diis_max + 1, diis_max + 1)),
        }
    }

    fn extrapolate(&mut self, xnew: &mut Array1<Real>) -> Result<()> {
        let ndiis = self.x.len();
        if self.nmat >= ndiis {
            let shift = 10.min(self.nmat.saturating_sub(1));
            let keep = self.nmat - shift;
            for j in 0..keep {
                self.x[j] = self.x[j + shift].clone();
                self.e[j] = self.e[j + shift].clone();
            }
            for j in 1..keep {
                for k in 1..keep {
                    self.b[[j, k]] = self.b[[j + shift, k + shift]];
                }
            }
            self.nmat = keep;
        }

        self.make_b();
        let nmat1 = self.nmat + 1;
        let mut bloc = self.b.slice(ndarray::s![0..nmat1, 0..nmat1]).to_owned();
        let mut cex = Array2::zeros((nmat1, 1));
        cex[[0, 0]] = 1.0;
        if gauss_jordan_solve(&mut bloc, &mut cex).is_err() {
            self.nmat = 1;
            return Ok(());
        }

        let mut mixed = Array1::zeros(xnew.len());
        for i in 0..self.nmat {
            mixed = mixed + &self.x[i] * cex[[i + 1, 0]];
        }
        *xnew = mixed;
        self.nmat += 1;
        Ok(())
    }

    fn make_b(&mut self) {
        if self.nmat == 1 {
            self.b[[0, 0]] = 0.0;
            self.b[[0, 1]] = 1.0;
            self.b[[1, 0]] = 1.0;
            self.b[[1, 1]] = self.e[0].dot(&self.e[0]);
            return;
        }

        let row = self.nmat;
        self.b[[row, 0]] = 1.0;
        self.b[[0, row]] = 1.0;
        for i in 0..(self.nmat - 1) {
            let bij = self.e[i].dot(&self.e[self.nmat - 1]);
            self.b[[row, i + 1]] = bij;
            self.b[[i + 1, row]] = bij;
        }
        self.b[[row, row]] = self.e[self.nmat - 1].dot(&self.e[self.nmat - 1]);
    }
}

impl DomainDecomposition {
    /// Build a ddCOSMO domain decomposition from normalized angular weights and unit-sphere grid points.
    pub fn new(
        input: DomainDecompositionInput,
        rvdw: Array1<Real>,
        wang: &Array1<Real>,
        grid: &Array2<Real>,
    ) -> Result<Self> {
        let nat = rvdw.len();
        let ngrid = wang.len();
        if grid.nrows() != 3 || grid.ncols() != ngrid {
            return Err(Error::InvalidInput(
                "ddCOSMO grid must have shape (3, ngrid)".to_string(),
            ));
        }
        let nylm = (input.lmax + 1) * (input.lmax + 1);
        let fact_len = usize::max(2 * input.lmax + 1, 2);

        let mut dd = Self {
            input,
            nat,
            ngrid,
            ncav: 0,
            nylm,
            grad: true,
            inl: vec![0; nat + 1],
            nl: Vec::with_capacity(nat * nat),
            rvdw,
            xyz: Array2::zeros((3, nat)),
            ccav: Array2::zeros((3, 0)),
            w: wang.mapv(|value| value * FOUR_PI),
            grid: grid.clone(),
            basis: Array2::zeros((nylm, ngrid)),
            fact: Array1::zeros(fact_len),
            facl: Array1::zeros(nylm),
            facs: Array1::zeros(nylm),
            fi: Array2::zeros((ngrid, nat)),
            ui: Array2::zeros((ngrid, nat)),
            zi: Some(Array3::zeros((3, ngrid, nat))),
        };
        dd.initialize_basis();
        Ok(dd)
    }

    /// Convenience constructor using the existing Rust Lebedev grids.
    pub fn from_lebedev(
        input: DomainDecompositionInput,
        rvdw: Array1<Real>,
        order: LebedevOrder,
    ) -> Result<Self> {
        let lebedev = LebedevGrid::new(order);
        let mut grid = Array2::zeros((3, lebedev.npoints));
        for point in 0..lebedev.npoints {
            grid[[0, point]] = lebedev.points[[point, 0]];
            grid[[1, point]] = lebedev.points[[point, 1]];
            grid[[2, point]] = lebedev.points[[point, 2]];
        }
        let weights = lebedev.weights.mapv(|value| value / FOUR_PI);
        Self::new(input, rvdw, &weights, &grid)
    }

    /// Update sphere centers and rebuild geometry-dependent cavity data.
    pub fn update_geometry(&mut self, xyz: &Array2<Real>) -> Result<()> {
        if xyz.nrows() != 3 || xyz.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO coordinates must have shape (3, nat)".to_string(),
            ));
        }
        self.xyz.assign(xyz);
        self.build_neighbor_list();
        self.build_fi_ui();
        self.build_cavity_points();
        Ok(())
    }

    /// Update sphere centers and rebuild geometry-dependent cavity data.
    ///
    /// Mirrors upstream `ddupdate`.
    pub fn ddupdate(&mut self, xyz: &Array2<Real>) -> Result<()> {
        self.update_geometry(xyz)
    }

    /// Dump spherical-harmonic coefficients using the upstream ddCOSMO layout.
    ///
    /// Mirrors upstream `prtsph`.
    pub fn prtsph(
        &self,
        label: &str,
        ncol: usize,
        icol: usize,
        x: &Array2<Real>,
    ) -> Result<String> {
        if ncol == 0 {
            return Err(Error::InvalidInput(
                "ddCOSMO prtsph requires at least one column".to_string(),
            ));
        }
        if x.nrows() != self.nylm || x.ncols() < ncol {
            return Err(Error::InvalidInput(
                "ddCOSMO prtsph input must have shape (nylm, ncol)".to_string(),
            ));
        }

        let mut out = String::new();
        if ncol == 1 {
            writeln!(&mut out, "   {label} (column {icol:>4})")
                .expect("writing to String cannot fail");
            for l in 0..=self.input.lmax {
                let ind = l * l + l;
                for offset in 0..=(2 * l) {
                    let idx = ind - l + offset;
                    let m = offset as isize - l as isize;
                    writeln!(&mut out, " {:>3}{:>4}{:>14.8}", l, m, x[[idx, 0]])
                        .expect("writing to String cannot fail");
                }
            }
        } else {
            writeln!(&mut out, "   {label}").expect("writing to String cannot fail");
            for start in (0..ncol).step_by(5) {
                let end = usize::min(start + 5, ncol);
                write!(&mut out, "{:8}", "").expect("writing to String cannot fail");
                for col in start..end {
                    write!(&mut out, "{:>14}", col + 1).expect("writing to String cannot fail");
                }
                writeln!(&mut out).expect("writing to String cannot fail");

                for l in 0..=self.input.lmax {
                    let ind = l * l + l;
                    for offset in 0..=(2 * l) {
                        let idx = ind - l + offset;
                        let m = offset as isize - l as isize;
                        write!(&mut out, " {:>3}{:>4}", l, m)
                            .expect("writing to String cannot fail");
                        for col in start..end {
                            write!(&mut out, "{:>14.8}", x[[idx, col]])
                                .expect("writing to String cannot fail");
                        }
                        writeln!(&mut out).expect("writing to String cannot fail");
                    }
                }
            }
        }

        Ok(out)
    }

    /// Integrate a pointwise value on sphere `iat` against the spherical-harmonic basis.
    pub fn intrhs(&self, _iat: usize, values: &Array1<Real>) -> Result<Array1<Real>> {
        if values.len() != self.ngrid {
            return Err(Error::InvalidInput(
                "ddCOSMO integration vector must match ngrid".to_string(),
            ));
        }
        let mut xlm = Array1::zeros(self.nylm);
        for ig in 0..self.ngrid {
            let weight = self.w[ig] * values[ig];
            for ilm in 0..self.nylm {
                xlm[ilm] += self.basis[[ilm, ig]] * weight;
            }
        }
        Ok(xlm)
    }

    /// Weight potential on cavity points by the characteristic function `-ui`.
    pub fn weighted_potential(&self, phi: &Array1<Real>) -> Result<Array2<Real>> {
        if phi.len() != self.ncav {
            return Err(Error::InvalidInput(
                "ddCOSMO cavity potential must match ncav".to_string(),
            ));
        }
        let mut g = Array2::zeros((self.ngrid, self.nat));
        let mut ic = 0usize;
        for iat in 0..self.nat {
            for ig in 0..self.ngrid {
                if self.ui[[ig, iat]] != 0.0 {
                    g[[ig, iat]] = -self.ui[[ig, iat]] * phi[ic];
                    ic += 1;
                }
            }
        }
        debug_assert_eq!(ic, self.ncav);
        Ok(g)
    }

    /// Weight potential on cavity points by the characteristic function `-ui`.
    ///
    /// Mirrors upstream `wghpot`.
    pub fn wghpot(&self, phi: &Array1<Real>) -> Result<Array2<Real>> {
        self.weighted_potential(phi)
    }

    /// Assemble the direct ddCOSMO right-hand side from a cavity potential vector.
    pub fn direct_rhs_from_phi(&self, phi: &Array1<Real>) -> Result<Array2<Real>> {
        let g = self.weighted_potential(phi)?;
        let mut rhs = Array2::zeros((self.nylm, self.nat));
        for iat in 0..self.nat {
            let projected = self.intrhs(iat, &g.column(iat).to_owned())?;
            rhs.column_mut(iat).assign(&projected);
        }
        Ok(rhs)
    }

    /// Apply the inverse diagonal block used as the Jacobi initial guess.
    pub fn diagonal_guess(&self, rhs: &Array2<Real>) -> Result<Array2<Real>> {
        if rhs.nrows() != self.nylm || rhs.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO RHS must have shape (nylm, nat)".to_string(),
            ));
        }
        let mut sigma = rhs.clone();
        for iat in 0..self.nat {
            for ilm in 0..self.nylm {
                sigma[[ilm, iat]] *= self.facl[ilm];
            }
        }
        Ok(sigma)
    }

    /// Build the direct ddCOSMO state used by the energy equation before iterative refinement.
    pub fn direct_state_from_phi(&self, phi: &Array1<Real>) -> Result<DirectCosmoState> {
        let g = self.weighted_potential(phi)?;
        let mut rhs = Array2::zeros((self.nylm, self.nat));
        for iat in 0..self.nat {
            let projected = self.intrhs(iat, &g.column(iat).to_owned())?;
            rhs.column_mut(iat).assign(&projected);
        }
        let sigma_guess = self.diagonal_guess(&rhs)?;
        Ok(DirectCosmoState {
            phi: phi.clone(),
            g,
            rhs,
            sigma_guess,
        })
    }

    /// Apply the inverse diagonal block of the ddCOSMO direct operator.
    pub fn ldm1x(&self, x: &Array2<Real>) -> Result<Array2<Real>> {
        self.diagonal_guess(x)
    }

    /// Compute the multipolar interaction kernel used by `calcv`.
    pub fn intmlp(&self, t: Real, sigma: &Array1<Real>, basloc: &Array1<Real>) -> Result<Real> {
        if sigma.len() != self.nylm || basloc.len() != self.nylm {
            return Err(Error::InvalidInput(
                "ddCOSMO multipole vectors must match nylm".to_string(),
            ));
        }
        Ok(self.intmlp_slice(t, sigma.as_slice().unwrap(), basloc.as_slice().unwrap()))
    }

    fn intmlp_slice(&self, t: Real, sigma: &[Real], basloc: &[Real]) -> Real {
        let mut tt = 1.0;
        let mut ss = 0.0;
        for l in 0..=self.input.lmax {
            let ind = l * l + l;
            let fac = tt / self.facl[ind];
            for offset in 0..=(2 * l) {
                let idx = ind - l + offset;
                ss += fac * basloc[idx] * sigma[idx];
            }
            tt *= t;
        }
        ss
    }

    fn intmlp_view(&self, t: Real, sigma: ArrayView1<'_, Real>, basloc: &[Real]) -> Real {
        let mut tt = 1.0;
        let mut ss = 0.0;
        for l in 0..=self.input.lmax {
            let ind = l * l + l;
            let fac = tt / self.facl[ind];
            for offset in 0..=(2 * l) {
                let idx = ind - l + offset;
                ss += fac * basloc[idx] * sigma[idx];
            }
            tt *= t;
        }
        ss
    }

    /// Compute the off-diagonal COSMO action on sphere `iat` for a given trial `sigma`.
    pub fn calcv(&self, first: bool, iat: usize, sigma: &Array2<Real>) -> Result<Array1<Real>> {
        if iat >= self.nat {
            return Err(Error::InvalidInput(
                "sphere index out of bounds".to_string(),
            ));
        }
        if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO sigma must have shape (nylm, nat)".to_string(),
            ));
        }
        let mut pot = Array1::zeros(self.ngrid);
        if first {
            return Ok(pot);
        }

        let mut plm = vec![0.0; self.nylm];
        let mut vcos = vec![0.0; self.input.lmax + 1];
        let mut vsin = vec![0.0; self.input.lmax + 1];
        let mut basloc = vec![0.0; self.nylm];

        for its in 0..self.ngrid {
            if self.ui[[its, iat]] >= 1.0 {
                continue;
            }
            for ij in self.inl[iat]..self.inl[iat + 1] {
                let jat = self.nl[ij];
                let vij = [
                    self.xyz[[0, iat]] + self.rvdw[iat] * self.grid[[0, its]] - self.xyz[[0, jat]],
                    self.xyz[[1, iat]] + self.rvdw[iat] * self.grid[[1, its]] - self.xyz[[1, jat]],
                    self.xyz[[2, iat]] + self.rvdw[iat] * self.grid[[2, its]] - self.xyz[[2, jat]],
                ];
                let vv = (vij[0] * vij[0] + vij[1] * vij[1] + vij[2] * vij[2]).sqrt();
                if vv <= 1.0e-14 {
                    continue;
                }
                let tij = vv / self.rvdw[jat];
                if tij >= 1.0 {
                    continue;
                }
                let sij = [vij[0] / vv, vij[1] / vv, vij[2] / vv];
                let xij = fsw(tij, SE, self.input.eta);
                let oij = if self.fi[[its, iat]] > 1.0 {
                    xij / self.fi[[its, iat]]
                } else {
                    xij
                };
                self.ylmbas(&sij, &mut basloc, &mut plm, &mut vcos, &mut vsin);
                let kernel = self.intmlp(
                    tij,
                    &sigma.column(jat).to_owned(),
                    &Array1::from_vec(basloc.clone()),
                )?;
                pot[its] += oij * kernel;
            }
        }
        Ok(pot)
    }

    /// Compute the negative action of the off-diagonal ddCOSMO blocks.
    pub fn lx(&self, x: &Array2<Real>) -> Result<Array2<Real>> {
        if x.nrows() != self.nylm || x.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO vector must have shape (nylm, nat)".to_string(),
            ));
        }
        let mut y = Array2::zeros((self.nylm, self.nat));
        for iat in 0..self.nat {
            let pot = self.calcv(false, iat, x)?;
            let projected = self.intrhs(iat, &pot)?;
            for ilm in 0..self.nylm {
                y[[ilm, iat]] = -projected[ilm];
            }
        }
        Ok(y)
    }

    /// Assemble the adjoint right-hand side for one sphere.
    ///
    /// Mirrors upstream `adjrhs`.
    pub fn adjrhs(&self, iat: usize, xi: &Array2<Real>) -> Result<Array1<Real>> {
        if iat >= self.nat {
            return Err(Error::InvalidInput(
                "sphere index out of bounds".to_string(),
            ));
        }
        if xi.nrows() != self.ngrid || xi.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO expanded grid tensor must have shape (ngrid, nat)".to_string(),
            ));
        }

        let mut vlm = Array1::zeros(self.nylm);
        let mut plm = vec![0.0; self.nylm];
        let mut vcos = vec![0.0; self.input.lmax + 1];
        let mut vsin = vec![0.0; self.input.lmax + 1];
        let mut basloc = vec![0.0; self.nylm];

        let threshold = 1.0 + 0.5 * (SE + 1.0) * self.input.eta;
        for ij in self.inl[iat]..self.inl[iat + 1] {
            let jat = self.nl[ij];
            for ig in 0..self.ngrid {
                let vji = [
                    self.xyz[[0, jat]] + self.rvdw[jat] * self.grid[[0, ig]] - self.xyz[[0, iat]],
                    self.xyz[[1, jat]] + self.rvdw[jat] * self.grid[[1, ig]] - self.xyz[[1, iat]],
                    self.xyz[[2, jat]] + self.rvdw[jat] * self.grid[[2, ig]] - self.xyz[[2, iat]],
                ];
                let vvji = (vji[0] * vji[0] + vji[1] * vji[1] + vji[2] * vji[2]).sqrt();
                if vvji <= 1.0e-14 {
                    continue;
                }
                let tji = vvji / self.rvdw[iat];
                if tji >= threshold {
                    continue;
                }

                let sji = [vji[0] / vvji, vji[1] / vvji, vji[2] / vvji];
                let xji = fsw(tji, SE, self.input.eta);
                let oji = if self.fi[[ig, jat]] > 1.0 {
                    xji / self.fi[[ig, jat]]
                } else {
                    xji
                };

                self.ylmbas(&sji, &mut basloc, &mut plm, &mut vcos, &mut vsin);

                let mut t = 1.0;
                let fac = self.w[ig] * xi[[ig, jat]] * oji;
                for l in 0..=self.input.lmax {
                    let ind = l * l + l;
                    let ffac = fac * t / self.facl[ind];
                    for offset in 0..=(2 * l) {
                        let idx = ind - l + offset;
                        vlm[idx] += ffac * basloc[idx];
                    }
                    t *= tji;
                }
            }
        }

        Ok(vlm)
    }

    /// Compute the negative action of the off-diagonal adjoint ddCOSMO blocks.
    pub fn lstarx(&self, x: &Array2<Real>) -> Result<Array2<Real>> {
        if x.nrows() != self.nylm || x.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO vector must have shape (nylm, nat)".to_string(),
            ));
        }

        let mut xi = Array2::zeros((self.ngrid, self.nat));
        for iat in 0..self.nat {
            for ig in 0..self.ngrid {
                xi[[ig, iat]] = x.column(iat).dot(&self.basis.column(ig));
            }
        }

        let mut y = Array2::zeros((self.nylm, self.nat));
        for iat in 0..self.nat {
            let projected = self.adjrhs(iat, &xi)?;
            for ilm in 0..self.nylm {
                y[[ilm, iat]] = -projected[ilm];
            }
        }
        Ok(y)
    }

    /// Compute the sphere-local H^{-1/2} norm used by the Fortran solver.
    pub fn hsnorm(&self, u: &Array1<Real>) -> Result<Real> {
        if u.len() != self.nylm {
            return Err(Error::InvalidInput(
                "ddCOSMO hsnorm vector must match nylm".to_string(),
            ));
        }
        let mut unorm = 0.0;
        for l in 0..=self.input.lmax {
            let ind = l * l + l;
            let fac = 1.0 / (1.0 + l as Real);
            for offset in 0..=(2 * l) {
                let idx = ind - l + offset;
                unorm += fac * u[idx] * u[idx];
            }
        }
        Ok(unorm.sqrt())
    }

    /// Compute the RMS H^{-1/2} norm over all spheres.
    pub fn hnorm(&self, x: &Array2<Real>) -> Result<Real> {
        if x.nrows() != self.nylm || x.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO hnorm tensor must have shape (nylm, nat)".to_string(),
            ));
        }
        let mut sum_sq = 0.0;
        for iat in 0..self.nat {
            let ui = self.hsnorm(&x.column(iat).to_owned())?;
            sum_sq += ui * ui;
        }
        Ok((sum_sq / self.nat as Real).sqrt())
    }

    /// Jacobi/DIIS solver for ddCOSMO linear systems.
    ///
    /// Mirrors upstream `jacobi_diis`.
    pub fn jacobi_diis(
        &self,
        rhs: &Array2<Real>,
        x: &mut Array2<Real>,
        max_iter: usize,
        tol: Real,
        diis_max: usize,
        matvec: DdMatvec,
        dm1vec: DdMatvec,
        norm: DdNorm,
    ) -> Result<JacobiDiisResult> {
        if rhs.nrows() != self.nylm || rhs.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO RHS must have shape (nylm, nat)".to_string(),
            ));
        }
        if x.nrows() != self.nylm || x.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO solution tensor must have shape (nylm, nat)".to_string(),
            ));
        }

        let mut current = x.clone();
        let mut diis = if diis_max == 0 {
            None
        } else {
            Some(DiisState::new(diis_max, self.nylm * self.nat))
        };
        let mut residual = Real::INFINITY;
        let mut converged = false;
        let mut iterations = 0usize;

        for iter in 0..max_iter {
            let offdiag = matvec(self, &current)?;
            let trial_rhs = rhs - &offdiag;
            let mut next = dm1vec(self, &trial_rhs)?;

            if let Some(diis) = diis.as_mut() {
                diis.x[diis.nmat - 1] = flatten_array2(&next);
                let delta = &next - &current;
                diis.e[diis.nmat - 1] = flatten_array2(&delta);
                let mut mixed = diis.x[diis.nmat - 1].clone();
                diis.extrapolate(&mut mixed)?;
                next = unflatten_array2(&mixed, self.nylm, self.nat)?;
            }

            let increment = &next - &current;
            residual = norm(self, &increment)?;
            current = next;
            iterations = iter + 1;
            if residual <= tol {
                converged = true;
                break;
            }
        }

        x.assign(&current);
        Ok(JacobiDiisResult {
            x: current,
            iterations,
            residual,
            converged,
        })
    }

    /// Jacobi solve for the direct ddCOSMO equation using the translated direct operator.
    pub fn solve_cosmo_direct_jacobi(
        &self,
        rhs: &Array2<Real>,
        sigma: Option<Array2<Real>>,
        max_iter: usize,
        tol: Real,
    ) -> Result<DirectSolveResult> {
        if rhs.nrows() != self.nylm || rhs.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO RHS must have shape (nylm, nat)".to_string(),
            ));
        }
        let mut current = if let Some(sigma) = sigma {
            if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
                return Err(Error::InvalidInput(
                    "ddCOSMO restart sigma must have shape (nylm, nat)".to_string(),
                ));
            }
            sigma
        } else {
            self.ldm1x(rhs)?
        };

        let solved = self.jacobi_diis(
            rhs,
            &mut current,
            max_iter,
            tol,
            0,
            DomainDecomposition::lx,
            DomainDecomposition::ldm1x,
            DomainDecomposition::hnorm,
        )?;

        Ok(DirectSolveResult {
            sigma: solved.x,
            iterations: solved.iterations,
            residual: solved.residual,
            converged: solved.converged,
        })
    }

    /// DIIS-accelerated direct ddCOSMO solve following the Fortran Jacobi/DIIS path.
    pub fn solve_cosmo_direct_diis(
        &self,
        rhs: &Array2<Real>,
        sigma: Option<Array2<Real>>,
        max_iter: usize,
        tol: Real,
        diis_max: usize,
    ) -> Result<DirectSolveResult> {
        if rhs.nrows() != self.nylm || rhs.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO RHS must have shape (nylm, nat)".to_string(),
            ));
        }
        let mut current = if let Some(sigma) = sigma {
            if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
                return Err(Error::InvalidInput(
                    "ddCOSMO restart sigma must have shape (nylm, nat)".to_string(),
                ));
            }
            sigma
        } else {
            self.ldm1x(rhs)?
        };

        let solved = self.jacobi_diis(
            rhs,
            &mut current,
            max_iter,
            tol,
            diis_max,
            DomainDecomposition::lx,
            DomainDecomposition::ldm1x,
            DomainDecomposition::hnorm,
        )?;

        Ok(DirectSolveResult {
            sigma: solved.x,
            iterations: solved.iterations,
            residual: solved.residual,
            converged: solved.converged,
        })
    }

    /// Jacobi/DIIS solve for the adjoint ddCOSMO equation using the translated adjoint operator.
    pub fn solve_cosmo_adjoint_diis(
        &self,
        rhs: &Array2<Real>,
        sigma: Option<Array2<Real>>,
        max_iter: usize,
        tol: Real,
        diis_max: usize,
    ) -> Result<AdjointSolveResult> {
        if rhs.nrows() != self.nylm || rhs.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO RHS must have shape (nylm, nat)".to_string(),
            ));
        }
        let mut current = if let Some(sigma) = sigma {
            if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
                return Err(Error::InvalidInput(
                    "ddCOSMO initial guess must have shape (nylm, nat)".to_string(),
                ));
            }
            sigma
        } else {
            self.diagonal_guess(rhs)?
        };

        let solved = self.jacobi_diis(
            rhs,
            &mut current,
            max_iter,
            tol,
            diis_max,
            DomainDecomposition::lstarx,
            DomainDecomposition::ldm1x,
            DomainDecomposition::hnorm,
        )?;

        Ok(AdjointSolveResult {
            sigma: solved.x,
            iterations: solved.iterations,
            residual: solved.residual,
            converged: solved.converged,
        })
    }

    /// Convenience wrapper for the translated direct ddCOSMO solve starting from cavity potentials.
    pub fn solve_cosmo_direct_from_phi_jacobi(
        &self,
        phi: &Array1<Real>,
        sigma: Option<Array2<Real>>,
        max_iter: usize,
        tol: Real,
    ) -> Result<(DirectCosmoState, DirectSolveResult)> {
        let state = self.direct_state_from_phi(phi)?;
        let result = self.solve_cosmo_direct_jacobi(&state.rhs, sigma, max_iter, tol)?;
        Ok((state, result))
    }

    /// Solve the direct ddCOSMO equation.
    ///
    /// Mirrors upstream `solve_cosmo_direct`: when `cart` is true, `phi` is the
    /// cavity-point potential and the RHS is assembled internally; otherwise
    /// `glm` is used as the multipolar RHS. `sigma` is used as the restart guess
    /// only when `restart` is true and is overwritten with the converged solution.
    pub fn solve_cosmo_direct(
        &self,
        cart: bool,
        phi: &Array1<Real>,
        glm: &Array2<Real>,
        sigma: &mut Array2<Real>,
        restart: bool,
    ) -> Result<DirectSolveResult> {
        if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO sigma tensor must have shape (nylm, nat)".to_string(),
            ));
        }
        let rhs = if cart {
            self.direct_rhs_from_phi(phi)?
        } else {
            if glm.nrows() != self.nylm || glm.ncols() != self.nat {
                return Err(Error::InvalidInput(
                    "ddCOSMO glm tensor must have shape (nylm, nat)".to_string(),
                ));
            }
            glm.clone()
        };
        let initial = if restart { Some(sigma.clone()) } else { None };
        let result = self.solve_cosmo_direct_diis(
            &rhs,
            initial,
            SOLVE_COSMO_MAX_ITER,
            self.input.conv,
            NDIIS,
        )?;
        sigma.assign(&result.sigma);
        Ok(result)
    }

    /// Jacobi solve for the adjoint ddCOSMO equation using the translated adjoint operator.
    pub fn solve_cosmo_adjoint_jacobi(
        &self,
        rhs: &Array2<Real>,
        sigma: Option<Array2<Real>>,
        max_iter: usize,
        tol: Real,
    ) -> Result<AdjointSolveResult> {
        if rhs.nrows() != self.nylm || rhs.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO RHS must have shape (nylm, nat)".to_string(),
            ));
        }

        let mut current = if let Some(sigma) = sigma {
            if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
                return Err(Error::InvalidInput(
                    "ddCOSMO initial guess must have shape (nylm, nat)".to_string(),
                ));
            }
            sigma
        } else {
            self.diagonal_guess(rhs)?
        };

        let solved = self.jacobi_diis(
            rhs,
            &mut current,
            max_iter,
            tol,
            0,
            DomainDecomposition::lstarx,
            DomainDecomposition::ldm1x,
            DomainDecomposition::hnorm,
        )?;

        Ok(AdjointSolveResult {
            sigma: solved.x,
            iterations: solved.iterations,
            residual: solved.residual,
            converged: solved.converged,
        })
    }

    /// Solve the adjoint ddCOSMO equation.
    ///
    /// Mirrors upstream `solve_cosmo_adjoint`. `sigma` is used as the restart
    /// guess only when `restart` is true and is overwritten with the converged
    /// solution.
    pub fn solve_cosmo_adjoint(
        &self,
        psi: &Array2<Real>,
        sigma: &mut Array2<Real>,
        restart: bool,
        accuracy: Option<Real>,
    ) -> Result<AdjointSolveResult> {
        if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO sigma tensor must have shape (nylm, nat)".to_string(),
            ));
        }
        let initial = if restart { Some(sigma.clone()) } else { None };
        let result = self.solve_cosmo_adjoint_diis(
            psi,
            initial,
            SOLVE_COSMO_MAX_ITER,
            accuracy.unwrap_or(self.input.conv),
            NDIIS,
        )?;
        sigma.assign(&result.sigma);
        Ok(result)
    }

    /// Build the cavity-space xi intermediate from multipolar coefficients.
    pub fn ddmkxi(&self, s: &Array2<Real>) -> Result<Array1<Real>> {
        if s.nrows() != self.nylm || s.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO coefficient tensor must have shape (nylm, nat)".to_string(),
            ));
        }

        let mut xi = Array1::zeros(self.ncav);
        let mut ii = 0usize;
        for iat in 0..self.nat {
            for its in 0..self.ngrid {
                if self.ui[[its, iat]] > 0.0 {
                    xi[ii] = self.w[its]
                        * self.ui[[its, iat]]
                        * self.basis.column(its).dot(&s.column(iat));
                    ii += 1;
                }
            }
        }
        debug_assert_eq!(ii, self.ncav);
        Ok(xi)
    }

    /// Compute the ddCOSMO zeta vector in cavity-point order.
    pub fn get_zeta(&self, keps: Real, s: &Array2<Real>) -> Result<Array1<Real>> {
        Ok(self.ddmkxi(s)?.mapv(|value| keps * value))
    }

    /// Compute the `A` derivative contribution for one sphere.
    ///
    /// Mirrors upstream `fdoka`.
    pub fn fdoka(&self, iat: usize, sigma: &Array2<Real>, xi: &Array1<Real>) -> Result<[Real; 3]> {
        if iat >= self.nat {
            return Err(Error::InvalidInput(
                "sphere index out of bounds".to_string(),
            ));
        }
        if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO sigma tensor must have shape (nylm, nat)".to_string(),
            ));
        }
        if xi.len() != self.ngrid {
            return Err(Error::InvalidInput(
                "ddCOSMO xi vector must match ngrid".to_string(),
            ));
        }

        let zi = self.zi.as_ref().ok_or_else(|| {
            Error::InvalidInput("ddCOSMO derivative cache zi is not initialized".to_string())
        })?;
        let tlow = 1.0 - 0.5 * (1.0 - SE) * self.input.eta;
        let thigh = 1.0 + 0.5 * (1.0 + SE) * self.input.eta;

        let mut fx = [0.0; 3];
        let mut basloc = vec![0.0; self.nylm];
        let mut vplm = vec![0.0; self.nylm];
        let mut vcos = vec![0.0; self.input.lmax + 1];
        let mut vsin = vec![0.0; self.input.lmax + 1];
        let mut dbsloc = Array2::zeros((3, self.nylm));

        for ig in 0..self.ngrid {
            let mut va = [0.0; 3];
            for ij in self.inl[iat]..self.inl[iat + 1] {
                let jat = self.nl[ij];
                let vij = [
                    self.xyz[[0, iat]] + self.rvdw[iat] * self.grid[[0, ig]] - self.xyz[[0, jat]],
                    self.xyz[[1, iat]] + self.rvdw[iat] * self.grid[[1, ig]] - self.xyz[[1, jat]],
                    self.xyz[[2, iat]] + self.rvdw[iat] * self.grid[[2, ig]] - self.xyz[[2, jat]],
                ];
                let vvij = (vij[0] * vij[0] + vij[1] * vij[1] + vij[2] * vij[2]).sqrt();
                if vvij <= 1.0e-14 {
                    continue;
                }
                let tij = vvij / self.rvdw[jat];
                if tij >= thigh {
                    continue;
                }

                let sij = [vij[0] / vvij, vij[1] / vvij, vij[2] / vvij];
                self.dbasis(
                    &sij,
                    &mut basloc,
                    &mut dbsloc,
                    &mut vplm,
                    &mut vcos,
                    &mut vsin,
                );

                let mut alp = [0.0; 3];
                let mut t = 1.0;
                for l in 1..=self.input.lmax {
                    let ind = l * l + l;
                    let fl = l as Real;
                    let fac = t / self.facl[ind];
                    for offset in 0..=(2 * l) {
                        let idx = ind - l + offset;
                        let f2 = fac * sigma[[idx, jat]];
                        let f1 = f2 * fl * basloc[idx];
                        for axis in 0..3 {
                            alp[axis] += f1 * sij[axis] + f2 * dbsloc[[axis, idx]];
                        }
                    }
                    t *= tij;
                }

                let beta = self.intmlp_view(tij, sigma.column(jat), &basloc);
                let xij = fsw(tij, SE, self.input.eta);
                let (oij, f2) = if self.fi[[ig, iat]] > 1.0 {
                    let oij = xij / self.fi[[ig, iat]];
                    (oij, -oij / self.fi[[ig, iat]])
                } else {
                    (xij, 0.0)
                };
                let f1 = oij / self.rvdw[jat];
                for axis in 0..3 {
                    va[axis] += f1 * alp[axis] + beta * f2 * zi[[axis, ig, iat]];
                }
                if tij > tlow {
                    let mut f3 = beta * dfsw(tij, SE, self.input.eta) / self.rvdw[jat];
                    if self.fi[[ig, iat]] > 1.0 {
                        f3 /= self.fi[[ig, iat]];
                    }
                    for axis in 0..3 {
                        va[axis] += f3 * sij[axis];
                    }
                }
            }
            for axis in 0..3 {
                fx[axis] += self.w[ig] * xi[ig] * va[axis];
            }
        }

        Ok(fx)
    }

    /// Compute the `B` derivative contribution for one sphere.
    ///
    /// Mirrors upstream `fdokb`.
    pub fn fdokb(&self, iat: usize, sigma: &Array2<Real>, xi: &Array2<Real>) -> Result<[Real; 3]> {
        if iat >= self.nat {
            return Err(Error::InvalidInput(
                "sphere index out of bounds".to_string(),
            ));
        }
        if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO sigma tensor must have shape (nylm, nat)".to_string(),
            ));
        }
        if xi.nrows() != self.ngrid || xi.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO expanded xi tensor must have shape (ngrid, nat)".to_string(),
            ));
        }

        let tlow = 1.0 - 0.5 * (1.0 - SE) * self.input.eta;
        let thigh = 1.0 + 0.5 * (1.0 + SE) * self.input.eta;

        let mut fx = [0.0; 3];
        let mut basloc = vec![0.0; self.nylm];
        let mut vplm = vec![0.0; self.nylm];
        let mut vcos = vec![0.0; self.input.lmax + 1];
        let mut vsin = vec![0.0; self.input.lmax + 1];
        let mut dbsloc = Array2::zeros((3, self.nylm));

        for ig in 0..self.ngrid {
            let mut vb = [0.0; 3];
            let mut vc = [0.0; 3];
            for ji in self.inl[iat]..self.inl[iat + 1] {
                let jat = self.nl[ji];
                let vji = [
                    self.xyz[[0, jat]] + self.rvdw[jat] * self.grid[[0, ig]] - self.xyz[[0, iat]],
                    self.xyz[[1, jat]] + self.rvdw[jat] * self.grid[[1, ig]] - self.xyz[[1, iat]],
                    self.xyz[[2, jat]] + self.rvdw[jat] * self.grid[[2, ig]] - self.xyz[[2, iat]],
                ];
                let vvji = (vji[0] * vji[0] + vji[1] * vji[1] + vji[2] * vji[2]).sqrt();
                if vvji <= 1.0e-14 {
                    continue;
                }
                let tji = vvji / self.rvdw[iat];
                if tji > thigh {
                    continue;
                }

                let sji = [vji[0] / vvji, vji[1] / vvji, vji[2] / vvji];
                self.dbasis(
                    &sji,
                    &mut basloc,
                    &mut dbsloc,
                    &mut vplm,
                    &mut vcos,
                    &mut vsin,
                );

                let mut alp = [0.0; 3];
                let mut t = 1.0;
                for l in 1..=self.input.lmax {
                    let ind = l * l + l;
                    let fl = l as Real;
                    let fac = t / self.facl[ind];
                    for offset in 0..=(2 * l) {
                        let idx = ind - l + offset;
                        let f2 = fac * sigma[[idx, iat]];
                        let f1 = f2 * fl * basloc[idx];
                        for axis in 0..3 {
                            alp[axis] += f1 * sji[axis] + f2 * dbsloc[[axis, idx]];
                        }
                    }
                    t *= tji;
                }

                let xji = fsw(tji, SE, self.input.eta);
                let oji = if self.fi[[ig, jat]] > 1.0 {
                    xji / self.fi[[ig, jat]]
                } else {
                    xji
                };
                let f1 = oji / self.rvdw[iat];
                for axis in 0..3 {
                    vb[axis] += f1 * alp[axis] * xi[[ig, jat]];
                }

                if tji > tlow {
                    let beta = self.intmlp_view(tji, sigma.column(iat), &basloc);
                    let (di, fac) = if self.fi[[ig, jat]] > 1.0 {
                        let di = 1.0 / self.fi[[ig, jat]];
                        (di, di * xji)
                    } else {
                        (1.0, 0.0)
                    };

                    if self.fi[[ig, jat]] > 1.0 {
                        let mut proc = false;
                        let mut b = 0.0;
                        for jk in self.inl[jat]..self.inl[jat + 1] {
                            let kat = self.nl[jk];
                            let vjk = [
                                self.xyz[[0, jat]] + self.rvdw[jat] * self.grid[[0, ig]]
                                    - self.xyz[[0, kat]],
                                self.xyz[[1, jat]] + self.rvdw[jat] * self.grid[[1, ig]]
                                    - self.xyz[[1, kat]],
                                self.xyz[[2, jat]] + self.rvdw[jat] * self.grid[[2, ig]]
                                    - self.xyz[[2, kat]],
                            ];
                            let vvjk = (vjk[0] * vjk[0] + vjk[1] * vjk[1] + vjk[2] * vjk[2]).sqrt();
                            if vvjk <= 1.0e-14 {
                                continue;
                            }
                            let tjk = vvjk / self.rvdw[kat];
                            if kat != iat && tjk <= thigh {
                                proc = true;
                                let sjk = [vjk[0] / vvjk, vjk[1] / vvjk, vjk[2] / vvjk];
                                self.ylmbas(&sjk, &mut basloc, &mut vplm, &mut vcos, &mut vsin);
                                let g1 = self.intmlp_view(tjk, sigma.column(kat), &basloc);
                                let xjk = fsw(tjk, SE, self.input.eta);
                                b += g1 * xjk;
                            }
                        }
                        if proc {
                            let g1 = di * di * dfsw(tji, SE, self.input.eta) / self.rvdw[iat];
                            let g2 = g1 * xi[[ig, jat]] * b;
                            for axis in 0..3 {
                                vc[axis] += g2 * sji[axis];
                            }
                        }
                    }

                    let f2 = (1.0 - fac) * di * dfsw(tji, SE, self.input.eta) / self.rvdw[iat];
                    for axis in 0..3 {
                        vb[axis] += f2 * xi[[ig, jat]] * beta * sji[axis];
                    }
                }
            }
            for axis in 0..3 {
                fx[axis] -= self.w[ig] * (vb[axis] - vc[axis]);
            }
        }

        Ok(fx)
    }

    /// Translate the ddCOSMO derivative driver.
    pub fn get_deriv(
        &self,
        keps: Real,
        phi: &Array1<Real>,
        sigma: &Array2<Real>,
        s: &Array2<Real>,
    ) -> Result<Array2<Real>> {
        if sigma.nrows() != self.nylm || sigma.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO sigma tensor must have shape (nylm, nat)".to_string(),
            ));
        }
        if s.nrows() != self.nylm || s.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO coefficient tensor must have shape (nylm, nat)".to_string(),
            ));
        }
        if phi.len() != self.ncav {
            return Err(Error::InvalidInput(
                "ddCOSMO cavity potential must match ncav".to_string(),
            ));
        }

        let mut xi = Array2::zeros((self.ngrid, self.nat));
        for iat in 0..self.nat {
            for ig in 0..self.ngrid {
                xi[[ig, iat]] = self.basis.column(ig).dot(&s.column(iat));
            }
        }

        let mut ii = 0usize;
        let mut phiexp = Array2::zeros((self.ngrid, self.nat));
        for iat in 0..self.nat {
            for ig in 0..self.ngrid {
                if self.ui[[ig, iat]] > 0.0 {
                    phiexp[[ig, iat]] = phi[ii];
                    ii += 1;
                }
            }
        }
        debug_assert_eq!(ii, self.ncav);

        let mut gradient = Array2::zeros((3, self.nat));
        for iat in 0..self.nat {
            let mut fx = self.fdoka(iat, sigma, &xi.column(iat).to_owned())?;
            let fxb = self.fdokb(iat, sigma, &xi)?;
            let fxg = self.fdoga(iat, &xi, &phiexp)?;
            for axis in 0..3 {
                fx[axis] += fxb[axis] + fxg[axis];
                gradient[[axis, iat]] = fx[axis];
            }
        }
        gradient *= keps;
        Ok(gradient)
    }

    fn initialize_basis(&mut self) {
        self.fact[0] = 1.0;
        if self.fact.len() > 1 {
            self.fact[1] = 1.0;
        }
        for idx in 2..self.fact.len() {
            self.fact[idx] = idx as Real * self.fact[idx - 1];
        }

        for l in 0..=self.input.lmax {
            let ind = l * l + l;
            let fl = (2.0 * l as Real + 1.0) / FOUR_PI;
            let ffl = fl.sqrt();
            for offset in 0..=(2 * l) {
                self.facl[ind - l + offset] = fl;
            }
            self.facs[ind] = ffl;
            for m in 1..=l {
                let mut fnorm = SQRT2 * ffl * (self.fact[l - m] / self.fact[l + m]).sqrt();
                if m % 2 == 1 {
                    fnorm = -fnorm;
                }
                self.facs[ind + m] = fnorm;
                self.facs[ind - m] = fnorm;
            }
        }

        let mut plm = vec![0.0; self.nylm];
        let mut vcos = vec![0.0; self.input.lmax + 1];
        let mut vsin = vec![0.0; self.input.lmax + 1];
        let mut basloc = vec![0.0; self.nylm];
        for ig in 0..self.ngrid {
            let x = [self.grid[[0, ig]], self.grid[[1, ig]], self.grid[[2, ig]]];
            self.ylmbas(&x, &mut basloc, &mut plm, &mut vcos, &mut vsin);
            for ilm in 0..self.nylm {
                self.basis[[ilm, ig]] = basloc[ilm];
            }
        }
    }

    fn build_neighbor_list(&mut self) {
        self.nl.clear();
        self.inl.fill(0);
        for iat in 0..self.nat {
            self.inl[iat] = self.nl.len();
            for jat in 0..self.nat {
                if iat == jat {
                    continue;
                }
                let dx = self.xyz[[0, iat]] - self.xyz[[0, jat]];
                let dy = self.xyz[[1, iat]] - self.xyz[[1, jat]];
                let dz = self.xyz[[2, iat]] - self.xyz[[2, jat]];
                let d2 = dx * dx + dy * dy + dz * dz;
                let rsum = self.rvdw[iat] + self.rvdw[jat];
                if d2 <= rsum * rsum {
                    self.nl.push(jat);
                }
            }
        }
        self.inl[self.nat] = self.nl.len();
    }

    fn build_fi_ui(&mut self) {
        self.fi.fill(0.0);
        self.ui.fill(0.0);
        if let Some(zi) = &mut self.zi {
            zi.fill(0.0);
        }
        let swthr = 1.0 + (SE + 1.0) * self.input.eta / 2.0;

        for iat in 0..self.nat {
            for ig in 0..self.ngrid {
                for ii in self.inl[iat]..self.inl[iat + 1] {
                    let jat = self.nl[ii];
                    let vx = self.xyz[[0, iat]] + self.rvdw[iat] * self.grid[[0, ig]]
                        - self.xyz[[0, jat]];
                    let vy = self.xyz[[1, iat]] + self.rvdw[iat] * self.grid[[1, ig]]
                        - self.xyz[[1, jat]];
                    let vz = self.xyz[[2, iat]] + self.rvdw[iat] * self.grid[[2, ig]]
                        - self.xyz[[2, jat]];
                    let vv = (vx * vx + vy * vy + vz * vz).sqrt();
                    let t = vv / self.rvdw[jat];
                    let xt = fsw(t, SE, self.input.eta);
                    if let Some(zi) = &mut self.zi {
                        if t < swthr && t > swthr - self.input.eta && vv > 1.0e-14 {
                            let fac = dfsw(t, SE, self.input.eta) / self.rvdw[jat];
                            zi[[0, ig, iat]] += fac * vx / vv;
                            zi[[1, ig, iat]] += fac * vy / vv;
                            zi[[2, ig, iat]] += fac * vz / vv;
                        }
                    }
                    self.fi[[ig, iat]] += xt;
                }
                if self.fi[[ig, iat]] <= 1.0 {
                    self.ui[[ig, iat]] = 1.0 - self.fi[[ig, iat]];
                }
            }
        }
    }

    fn build_cavity_points(&mut self) {
        let mut points = Vec::new();
        for iat in 0..self.nat {
            for ig in 0..self.ngrid {
                if self.ui[[ig, iat]] > 0.0 {
                    points.push([
                        self.xyz[[0, iat]] + self.rvdw[iat] * self.grid[[0, ig]],
                        self.xyz[[1, iat]] + self.rvdw[iat] * self.grid[[1, ig]],
                        self.xyz[[2, iat]] + self.rvdw[iat] * self.grid[[2, ig]],
                    ]);
                }
            }
        }
        self.ncav = points.len();
        self.ccav = Array2::zeros((3, self.ncav));
        for (idx, point) in points.into_iter().enumerate() {
            self.ccav[[0, idx]] = point[0];
            self.ccav[[1, idx]] = point[1];
            self.ccav[[2, idx]] = point[2];
        }
    }

    fn ylmbas(
        &self,
        x: &[Real; 3],
        basloc: &mut [Real],
        vplm: &mut [Real],
        vcos: &mut [Real],
        vsin: &mut [Real],
    ) {
        let cthe = x[2];
        let sthe = (1.0 - cthe * cthe).max(0.0).sqrt();
        let (cphi, sphi) = if sthe != 0.0 {
            (x[0] / sthe, x[1] / sthe)
        } else {
            (0.0, 0.0)
        };

        if sthe != 0.0 {
            self.trgev(cphi, sphi, vcos, vsin);
        } else {
            vcos.fill(1.0);
            vsin.fill(0.0);
        }
        self.polleg(cthe, sthe, vplm);

        basloc.fill(0.0);
        for l in 0..=self.input.lmax {
            let ind = l * l + l;
            basloc[ind] = self.facs[ind] * vplm[ind];
            for m in 1..=l {
                let plm = vplm[ind + m];
                basloc[ind + m] = self.facs[ind + m] * plm * vcos[m];
                basloc[ind - m] = self.facs[ind - m] * plm * vsin[m];
            }
        }
    }

    fn dbasis(
        &self,
        x: &[Real; 3],
        basloc: &mut [Real],
        dbsloc: &mut Array2<Real>,
        vplm: &mut [Real],
        vcos: &mut [Real],
        vsin: &mut [Real],
    ) {
        let cthe = x[2];
        let sthe = (1.0 - cthe * cthe).max(0.0).sqrt();
        let (cphi, sphi) = if sthe != 0.0 {
            (x[0] / sthe, x[1] / sthe)
        } else {
            (1.0, 0.0)
        };

        let et = [cthe * cphi, cthe * sphi, -sthe];
        let ep = if sthe != 0.0 {
            [-sphi / sthe, cphi / sthe, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };

        if sthe != 0.0 {
            self.trgev(cphi, sphi, vcos, vsin);
        } else {
            vcos.fill(1.0);
            vsin.fill(0.0);
        }
        let vc = 0.0;
        let vs = cthe;

        self.polleg(cthe, sthe, vplm);

        basloc.fill(0.0);
        dbsloc.fill(0.0);
        for l in 0..=self.input.lmax {
            let ind = l * l + l;
            let fln = self.facs[ind];
            basloc[ind] = fln * vplm[ind];
            if l > 0 {
                for axis in 0..3 {
                    dbsloc[[axis, ind]] = fln * vplm[ind + 1] * et[axis];
                }
            }

            for m in 1..=l {
                let fln = self.facs[ind + m];
                let plm = fln * vplm[ind + m];
                let pp1 = if m < l { -0.5 * vplm[ind + m + 1] } else { 0.0 };
                let pm1 = 0.5 * ((l + m) as Real * (l - m + 1) as Real * vplm[ind + m - 1]);
                let pp = pp1 + pm1;

                basloc[ind + m] = plm * vcos[m];
                basloc[ind - m] = plm * vsin[m];

                for axis in 0..3 {
                    if sthe != 0.0 {
                        dbsloc[[axis, ind + m]] =
                            -fln * pp * vcos[m] * et[axis] - m as Real * plm * vsin[m] * ep[axis];
                        dbsloc[[axis, ind - m]] =
                            -fln * pp * vsin[m] * et[axis] + m as Real * plm * vcos[m] * ep[axis];
                    } else {
                        dbsloc[[axis, ind + m]] =
                            -fln * pp * vcos[m] * et[axis] - fln * pp * ep[axis] * vc;
                        dbsloc[[axis, ind - m]] =
                            -fln * pp * vsin[m] * et[axis] - fln * pp * ep[axis] * vs;
                    }
                }
            }
        }
    }

    fn polleg(&self, x: Real, y: Real, plm: &mut [Real]) {
        plm.fill(0.0);
        let mut fact = 1.0;
        let mut pmm = 1.0;
        let somx2 = y;

        for m in 0..=self.input.lmax {
            let ind = m * (m + 2);
            plm[ind] = pmm;
            if m == self.input.lmax {
                return;
            }
            let fm = m as Real;
            let mut pmm1 = x * (2.0 * fm + 1.0) * pmm;
            let ind2 = ind + 2 * m + 2;
            plm[ind2] = pmm1;
            let pmmo = pmm;
            for l in (m + 2)..=self.input.lmax {
                let fl = l as Real;
                let pll = (x * (2.0 * fl - 1.0) * pmm1 - (fl + fm - 1.0) * pmm) / (fl - fm);
                let idx = l * l + l + m;
                plm[idx] = pll;
                pmm = pmm1;
                pmm1 = pll;
            }
            pmm = -pmmo * fact * somx2;
            fact += 2.0;
        }
    }

    fn trgev(&self, x: Real, y: Real, cx: &mut [Real], sx: &mut [Real]) {
        cx[0] = 1.0;
        sx[0] = 0.0;
        if self.input.lmax == 0 {
            return;
        }
        cx[1] = x;
        sx[1] = y;
        for m in 2..=self.input.lmax {
            cx[m] = 2.0 * x * cx[m - 1] - cx[m - 2];
            sx[m] = 2.0 * x * sx[m - 1] - sx[m - 2];
        }
    }

    /// Compute the `G` derivative contribution for one sphere.
    ///
    /// Mirrors upstream `fdoga`.
    pub fn fdoga(&self, iat: usize, xi: &Array2<Real>, phi: &Array2<Real>) -> Result<[Real; 3]> {
        if iat >= self.nat {
            return Err(Error::InvalidInput(
                "sphere index out of bounds".to_string(),
            ));
        }
        if xi.nrows() != self.ngrid || xi.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO expanded xi tensor must have shape (ngrid, nat)".to_string(),
            ));
        }
        if phi.nrows() != self.ngrid || phi.ncols() != self.nat {
            return Err(Error::InvalidInput(
                "ddCOSMO expanded phi tensor must have shape (ngrid, nat)".to_string(),
            ));
        }

        let mut fx = [0.0; 3];
        let swthr = 1.0 + (SE + 1.0) * self.input.eta / 2.0;
        let zi = self.zi.as_ref().ok_or_else(|| {
            Error::InvalidInput("ddCOSMO derivative cache zi is not initialized".to_string())
        })?;

        for ig in 0..self.ngrid {
            let mut alp = [0.0; 3];
            if self.ui[[ig, iat]] > 0.0 && self.ui[[ig, iat]] < 1.0 {
                let pref = phi[[ig, iat]] * xi[[ig, iat]];
                for axis in 0..3 {
                    alp[axis] += pref * zi[[axis, ig, iat]];
                }
            }

            for ji in self.inl[iat]..self.inl[iat + 1] {
                let jat = self.nl[ji];
                let vji = [
                    self.xyz[[0, jat]] + self.rvdw[jat] * self.grid[[0, ig]] - self.xyz[[0, iat]],
                    self.xyz[[1, jat]] + self.rvdw[jat] * self.grid[[1, ig]] - self.xyz[[1, iat]],
                    self.xyz[[2, jat]] + self.rvdw[jat] * self.grid[[2, ig]] - self.xyz[[2, iat]],
                ];
                let vvji = (vji[0] * vji[0] + vji[1] * vji[1] + vji[2] * vji[2]).sqrt();
                if vvji <= 1.0e-14 {
                    continue;
                }
                let tji = vvji / self.rvdw[iat];
                if !(tji < swthr && tji > swthr - self.input.eta && self.ui[[ig, jat]] > 0.0) {
                    continue;
                }

                let sji = [vji[0] / vvji, vji[1] / vvji, vji[2] / vvji];
                let fac = -dfsw(tji, SE, self.input.eta) / self.rvdw[iat];
                let pref = fac * phi[[ig, jat]] * xi[[ig, jat]];
                for axis in 0..3 {
                    alp[axis] += pref * sji[axis];
                }
            }

            for axis in 0..3 {
                fx[axis] += self.w[ig] * alp[axis];
            }
        }

        Ok(fx)
    }
}

/// Fifth-degree cavity switch function.
pub fn fsw(t: Real, s: Real, eta: Real) -> Real {
    let x = t - (s + 1.0) * eta / 2.0;
    let flow = 1.0 - eta;
    if x >= 1.0 {
        0.0
    } else if x <= flow {
        1.0
    } else {
        let a = 15.0 * eta - 12.0;
        let b = 10.0 * eta * eta - 15.0 * eta + 6.0;
        ((x - 1.0) * (x - 1.0) * (1.0 - x) * (6.0 * x * x + a * x + b)) / eta.powi(5)
    }
}

/// First derivative of the cavity switch function.
pub fn dfsw(t: Real, s: Real, eta: Real) -> Real {
    let x = t - (s + 1.0) * eta / 2.0;
    let flow = 1.0 - eta;
    if x >= 1.0 || x <= flow {
        0.0
    } else {
        30.0 * (1.0 - x) * (x - 1.0) * (x - 1.0 + eta) * (x - 1.0 + eta) / eta.powi(5)
    }
}

fn flatten_array2(array: &Array2<Real>) -> Array1<Real> {
    Array1::from_iter(array.iter().copied())
}

fn unflatten_array2(values: &Array1<Real>, nrows: usize, ncols: usize) -> Result<Array2<Real>> {
    Array2::from_shape_vec((nrows, ncols), values.to_vec())
        .map_err(|err| Error::InvalidInput(format!("failed to reshape ddCOSMO vector: {err}")))
}

fn gauss_jordan_solve(a: &mut Array2<Real>, b: &mut Array2<Real>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n || b.nrows() != n {
        return Err(Error::InvalidInput(
            "Gauss-Jordan system dimensions do not match".to_string(),
        ));
    }

    let nrhs = b.ncols();
    let mut indxc = vec![0usize; n];
    let mut indxr = vec![0usize; n];
    let mut piv = vec![0usize; n];

    for i in 0..n {
        let mut big = 0.0;
        let mut irow = 0usize;
        let mut icol = 0usize;
        for j in 0..n {
            if piv[j] == 1 {
                continue;
            }
            for k in 0..n {
                if piv[k] == 0 {
                    let candidate = a[[j, k]].abs();
                    if candidate > big {
                        big = candidate;
                        irow = j;
                        icol = k;
                    }
                }
            }
        }

        piv[icol] += 1;
        if piv[icol] > 1 {
            return Err(Error::Numerical("singular DIIS matrix".to_string()));
        }

        if irow != icol {
            for col in 0..n {
                a.swap([irow, col], [icol, col]);
            }
            for col in 0..nrhs {
                b.swap([irow, col], [icol, col]);
            }
        }

        indxr[i] = irow;
        indxc[i] = icol;

        if a[[icol, icol]] == 0.0 {
            return Err(Error::Numerical("singular DIIS matrix".to_string()));
        }

        let pinv = 1.0 / a[[icol, icol]];
        a[[icol, icol]] = 1.0;
        for col in 0..n {
            a[[icol, col]] *= pinv;
        }
        for col in 0..nrhs {
            b[[icol, col]] *= pinv;
        }

        for row in 0..n {
            if row == icol {
                continue;
            }
            let dum = a[[row, icol]];
            a[[row, icol]] = 0.0;
            for col in 0..n {
                a[[row, col]] -= a[[icol, col]] * dum;
            }
            for col in 0..nrhs {
                b[[row, col]] -= b[[icol, col]] * dum;
            }
        }
    }

    for j in (0..n).rev() {
        if indxr[j] != indxc[j] {
            for row in 0..n {
                a.swap([row, indxr[j]], [row, indxc[j]]);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coupled_two_sphere_dd(lmax: usize) -> DomainDecomposition {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax,
                conv: 1.0e-10,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0, 1.1]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 2), vec![0.0, 1.55, 0.0, 0.15, 0.0, -0.05]).unwrap();
        dd.update_geometry(&xyz).unwrap();
        assert!(dd.inl[1] > dd.inl[0]);
        assert!(dd.inl[2] > dd.inl[1]);
        dd
    }

    fn max_abs_array2(values: &Array2<Real>) -> Real {
        values.iter().fold(0.0, |acc, value| acc.max(value.abs()))
    }

    fn assert_direct_fixed_point(
        dd: &DomainDecomposition,
        rhs: &Array2<Real>,
        sigma: &Array2<Real>,
    ) {
        let next = dd.ldm1x(&(rhs - &dd.lx(sigma).unwrap())).unwrap();
        let residual = max_abs_array2(&(&next - sigma));
        assert!(
            residual < 1.0e-8,
            "direct fixed-point residual too large: {residual}"
        );
    }

    fn assert_adjoint_fixed_point(
        dd: &DomainDecomposition,
        rhs: &Array2<Real>,
        sigma: &Array2<Real>,
    ) {
        let next = dd.ldm1x(&(rhs - &dd.lstarx(sigma).unwrap())).unwrap();
        let residual = max_abs_array2(&(&next - sigma));
        assert!(
            residual < 1.0e-8,
            "adjoint fixed-point residual too large: {residual}"
        );
    }

    #[test]
    fn test_domain_decomposition_initializes_basis() {
        let dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.4]),
            LebedevOrder::Order5,
        )
        .unwrap();
        assert_eq!(dd.nylm, 4);
        let y00 = 1.0 / FOUR_PI.sqrt();
        assert!((dd.basis[[0, 0]].abs() - y00).abs() < 1.0e-12);
    }

    #[test]
    fn test_domain_decomposition_neighbor_and_cavity_update() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput::default(),
            Array1::from_vec(vec![1.0, 1.0]),
            LebedevOrder::Order5,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 2), vec![0.0, 1.5, 0.0, 0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();
        assert_eq!(dd.inl, vec![0, 1, 2]);
        assert_eq!(dd.nl, vec![1, 0]);
        assert!(dd.ncav > 0);
        assert!(dd.ncav < 2 * dd.ngrid);
    }

    #[test]
    fn test_domain_decomposition_intrhs_constant_projects_to_s_component() {
        let dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let rhs = dd.intrhs(0, &Array1::ones(dd.ngrid)).unwrap();
        assert!((rhs[0] - FOUR_PI.sqrt()).abs() < 1.0e-10);
        for ilm in 1..rhs.len() {
            assert!(rhs[ilm].abs() < 1.0e-10);
        }
    }

    #[test]
    fn test_switch_function_derivative_zero_outside_window() {
        assert_eq!(fsw(0.2, SE, 0.1), 1.0);
        assert_eq!(fsw(1.1, SE, 0.1), 0.0);
        assert_eq!(dfsw(0.2, SE, 0.1), 0.0);
        assert_eq!(dfsw(1.1, SE, 0.1), 0.0);
    }

    #[test]
    fn test_weighted_potential_and_direct_rhs_for_single_sphere() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 1), vec![0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();

        let phi = Array1::from_elem(dd.ncav, 2.0);
        let state = dd.direct_state_from_phi(&phi).unwrap();
        assert_eq!(state.g.shape(), &[dd.ngrid, 1]);
        assert!(state
            .g
            .column(0)
            .iter()
            .all(|value| (*value + 2.0).abs() < 1.0e-12));
        assert!((state.rhs[[0, 0]] + 2.0 * FOUR_PI.sqrt()).abs() < 1.0e-10);
        for ilm in 1..dd.nylm {
            assert!(state.rhs[[ilm, 0]].abs() < 1.0e-10);
        }
        assert!((state.sigma_guess[[0, 0]] - state.rhs[[0, 0]] / FOUR_PI).abs() < 1.0e-10);
    }

    #[test]
    fn test_constructor_and_ddupdate_match_existing_api() {
        let lebedev = LebedevGrid::new(LebedevOrder::Order5);
        let mut grid = Array2::zeros((3, lebedev.npoints));
        for point in 0..lebedev.npoints {
            grid[[0, point]] = lebedev.points[[point, 0]];
            grid[[1, point]] = lebedev.points[[point, 1]];
            grid[[2, point]] = lebedev.points[[point, 2]];
        }
        let weights = lebedev.weights.mapv(|value| value / FOUR_PI);

        let mut dd = new_domain_decomposition(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0, 1.0]),
            &weights,
            &grid,
        )
        .unwrap();

        let xyz = Array2::from_shape_vec((3, 2), vec![0.0, 1.5, 0.0, 0.0, 0.0, 0.0]).unwrap();
        dd.ddupdate(&xyz).unwrap();
        assert_eq!(dd.inl, vec![0, 1, 2]);
        assert_eq!(dd.nl, vec![1, 0]);
        assert!(dd.ncav > 0);
    }

    #[test]
    fn test_wghpot_matches_weighted_potential() {
        let dd = coupled_two_sphere_dd(1);
        let phi = Array1::from_iter((0..dd.ncav).map(|idx| 0.25 + 0.01 * idx as Real));

        let named = dd.wghpot(&phi).unwrap();
        let existing = dd.weighted_potential(&phi).unwrap();
        assert_eq!(named, existing);
    }

    #[test]
    fn test_solve_cosmo_direct_mutates_sigma() {
        let dd = coupled_two_sphere_dd(1);
        let phi = Array1::from_iter((0..dd.ncav).map(|idx| -0.2 + 0.02 * idx as Real));
        let state = dd.direct_state_from_phi(&phi).unwrap();
        let mut sigma = Array2::zeros((dd.nylm, dd.nat));
        let glm = Array2::zeros((dd.nylm, dd.nat));

        let solved = dd
            .solve_cosmo_direct(true, &phi, &glm, &mut sigma, false)
            .unwrap();

        assert!(solved.converged);
        assert_eq!(sigma, solved.sigma);
        assert_direct_fixed_point(&dd, &state.rhs, &sigma);
    }

    #[test]
    fn test_solve_cosmo_adjoint_mutates_sigma() {
        let dd = coupled_two_sphere_dd(1);
        let psi = Array2::from_shape_fn((dd.nylm, dd.nat), |(ilm, iat)| {
            let atom_scale = if iat == 0 { 0.2 } else { -0.15 };
            atom_scale * (ilm as Real + 1.0)
        });
        let mut sigma = Array2::zeros((dd.nylm, dd.nat));

        let solved = dd
            .solve_cosmo_adjoint(&psi, &mut sigma, false, Some(1.0e-10))
            .unwrap();

        assert!(solved.converged);
        assert_eq!(sigma, solved.sigma);
        assert_adjoint_fixed_point(&dd, &psi, &sigma);
    }

    #[test]
    fn test_calcv_zero_for_first_iteration_and_isolated_sphere() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 1), vec![0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();
        let sigma = Array2::ones((dd.nylm, dd.nat));
        let pot_first = dd.calcv(true, 0, &sigma).unwrap();
        let pot_isolated = dd.calcv(false, 0, &sigma).unwrap();
        assert!(pot_first.iter().all(|value| value.abs() < 1.0e-12));
        assert!(pot_isolated.iter().all(|value| value.abs() < 1.0e-12));
    }

    #[test]
    fn test_lx_and_jacobi_solver_for_isolated_sphere() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 1), vec![0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();

        let rhs = Array2::from_shape_vec((dd.nylm, dd.nat), vec![1.5, 0.0, 0.0, 0.0]).unwrap();
        let offdiag = dd.lx(&rhs).unwrap();
        assert!(offdiag.iter().all(|value| value.abs() < 1.0e-12));

        let solved = dd
            .solve_cosmo_direct_jacobi(&rhs, None, 10, 1.0e-12)
            .unwrap();
        assert!(solved.converged);
        assert_eq!(solved.iterations, 1);
        assert!((solved.sigma[[0, 0]] - rhs[[0, 0]] / FOUR_PI).abs() < 1.0e-12);
        for ilm in 1..dd.nylm {
            assert!(solved.sigma[[ilm, 0]].abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_hnorm_zero_for_zero_increment() {
        let dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput::default(),
            Array1::from_vec(vec![1.0, 1.0]),
            LebedevOrder::Order5,
        )
        .unwrap();
        let zero = Array2::zeros((dd.nylm, dd.nat));
        assert_eq!(dd.hnorm(&zero).unwrap(), 0.0);
    }

    #[test]
    fn test_direct_diis_solver_for_isolated_sphere_matches_jacobi_limit() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 1), vec![0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();

        let rhs = Array2::from_shape_vec((dd.nylm, dd.nat), vec![2.0, 0.0, 0.0, 0.0]).unwrap();
        let solved = dd
            .solve_cosmo_direct_diis(&rhs, None, 10, 1.0e-12, 4)
            .unwrap();
        assert!(solved.converged);
        assert!((solved.sigma[[0, 0]] - rhs[[0, 0]] / FOUR_PI).abs() < 1.0e-12);
    }

    #[test]
    fn test_direct_diis_matches_jacobi_on_coupled_two_sphere_system() {
        let dd = coupled_two_sphere_dd(1);
        let phi = Array1::from_iter((0..dd.ncav).map(|idx| -0.4 + 0.03 * idx as Real));
        let state = dd.direct_state_from_phi(&phi).unwrap();

        let jacobi = dd
            .solve_cosmo_direct_jacobi(&state.rhs, Some(state.sigma_guess.clone()), 200, 1.0e-10)
            .unwrap();
        let diis = dd
            .solve_cosmo_direct_diis(&state.rhs, Some(state.sigma_guess), 80, 1.0e-10, 6)
            .unwrap();

        assert!(jacobi.converged, "Jacobi direct solve should converge");
        assert!(diis.converged, "DIIS direct solve should converge");
        assert_direct_fixed_point(&dd, &state.rhs, &jacobi.sigma);
        assert_direct_fixed_point(&dd, &state.rhs, &diis.sigma);

        let delta = max_abs_array2(&(&jacobi.sigma - &diis.sigma));
        assert!(
            delta < 1.0e-7,
            "direct Jacobi/DIIS mismatch too large: {delta}"
        );
    }

    #[test]
    fn test_lstarx_and_adjoint_solver_for_isolated_sphere() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 1), vec![0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();

        let rhs = Array2::from_shape_vec((dd.nylm, dd.nat), vec![3.0, 0.0, 0.0, 0.0]).unwrap();
        let offdiag = dd.lstarx(&rhs).unwrap();
        assert!(offdiag.iter().all(|value| value.abs() < 1.0e-12));

        let solved = dd
            .solve_cosmo_adjoint_diis(&rhs, None, 10, 1.0e-12, 4)
            .unwrap();
        assert!(solved.converged);
        assert_eq!(solved.iterations, 1);
        assert!((solved.sigma[[0, 0]] - rhs[[0, 0]] / FOUR_PI).abs() < 1.0e-12);
        for ilm in 1..dd.nylm {
            assert!(solved.sigma[[ilm, 0]].abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_adjoint_diis_matches_jacobi_on_coupled_two_sphere_system() {
        let dd = coupled_two_sphere_dd(1);
        let rhs = Array2::from_shape_fn((dd.nylm, dd.nat), |(ilm, iat)| {
            let atom_scale = if iat == 0 { 1.0 } else { -0.6 };
            atom_scale * (ilm as Real + 1.0) * 0.15
        });

        let jacobi = dd
            .solve_cosmo_adjoint_jacobi(&rhs, None, 200, 1.0e-10)
            .unwrap();
        let diis = dd
            .solve_cosmo_adjoint_diis(&rhs, None, 80, 1.0e-10, 6)
            .unwrap();

        assert!(jacobi.converged, "Jacobi adjoint solve should converge");
        assert!(diis.converged, "DIIS adjoint solve should converge");
        assert_adjoint_fixed_point(&dd, &rhs, &jacobi.sigma);
        assert_adjoint_fixed_point(&dd, &rhs, &diis.sigma);

        let delta = max_abs_array2(&(&jacobi.sigma - &diis.sigma));
        assert!(
            delta < 1.0e-7,
            "adjoint Jacobi/DIIS mismatch too large: {delta}"
        );
    }

    #[test]
    fn test_dbasis_returns_zero_gradient_for_s_state() {
        let dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 1,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();

        let x = [
            0.3,
            -0.4,
            (1.0_f64 - 0.3_f64 * 0.3_f64 - 0.4_f64 * 0.4_f64).sqrt(),
        ];
        let mut basloc = vec![0.0; dd.nylm];
        let mut vplm = vec![0.0; dd.nylm];
        let mut vcos = vec![0.0; dd.input.lmax + 1];
        let mut vsin = vec![0.0; dd.input.lmax + 1];
        let mut dbsloc = Array2::zeros((3, dd.nylm));
        dd.dbasis(
            &x,
            &mut basloc,
            &mut dbsloc,
            &mut vplm,
            &mut vcos,
            &mut vsin,
        );

        let y00 = 1.0 / FOUR_PI.sqrt();
        assert!((basloc[0] - y00).abs() < 1.0e-12);
        for axis in 0..3 {
            assert!(dbsloc[[axis, 0]].abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_get_deriv_zero_sigma_returns_real_fdoga_path() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 0,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0, 1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 2), vec![0.0, 1.5, 0.0, 0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();

        let phi = Array1::from_elem(dd.ncav, 1.0);
        let sigma = Array2::zeros((dd.nylm, dd.nat));
        let s = Array2::from_shape_vec((dd.nylm, dd.nat), vec![1.0, 1.0]).unwrap();
        let grad = dd.get_deriv(0.5, &phi, &sigma, &s).unwrap();

        assert!(grad.iter().all(|value| value.is_finite()));
        let sum_x = grad[[0, 0]] + grad[[0, 1]];
        let sum_y = grad[[1, 0]] + grad[[1, 1]];
        let sum_z = grad[[2, 0]] + grad[[2, 1]];
        assert!(sum_x.abs() < 1.0e-10);
        assert!(sum_y.abs() < 1.0e-10);
        assert!(sum_z.abs() < 1.0e-10);
    }

    #[test]
    fn test_get_deriv_nonzero_sigma_returns_finite_gradient() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 0,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0, 1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 2), vec![0.0, 1.5, 0.0, 0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();

        let phi = Array1::from_elem(dd.ncav, 1.0);
        let sigma = Array2::from_shape_vec((dd.nylm, dd.nat), vec![1.0, 1.0]).unwrap();
        let s = Array2::from_shape_vec((dd.nylm, dd.nat), vec![1.0, 1.0]).unwrap();
        let grad = dd.get_deriv(0.5, &phi, &sigma, &s).unwrap();
        assert!(grad.iter().all(|value| value.is_finite()));
        let sum_x = grad[[0, 0]] + grad[[0, 1]];
        let sum_y = grad[[1, 0]] + grad[[1, 1]];
        let sum_z = grad[[2, 0]] + grad[[2, 1]];
        assert!(sum_x.abs() < 1.0e-8);
        assert!(sum_y.abs() < 1.0e-8);
        assert!(sum_z.abs() < 1.0e-8);
    }

    #[test]
    fn test_get_deriv_scales_linearly_with_keps_on_coupled_system() {
        let dd = coupled_two_sphere_dd(1);
        let phi = Array1::from_iter((0..dd.ncav).map(|idx| 0.2 - 0.015 * idx as Real));
        let direct_state = dd.direct_state_from_phi(&phi).unwrap();
        let sigma = dd
            .solve_cosmo_direct_diis(
                &direct_state.rhs,
                Some(direct_state.sigma_guess),
                80,
                1.0e-10,
                6,
            )
            .unwrap()
            .sigma;
        let s_rhs = Array2::from_shape_fn((dd.nylm, dd.nat), |(ilm, iat)| {
            let atom_sign = if iat == 0 { 1.0 } else { -0.8 };
            atom_sign * (ilm as Real + 1.0) * 0.07
        });
        let s = dd
            .solve_cosmo_adjoint_diis(&s_rhs, None, 80, 1.0e-10, 6)
            .unwrap()
            .sigma;

        let grad_half = dd.get_deriv(0.5, &phi, &sigma, &s).unwrap();
        let grad_quarter = dd.get_deriv(0.25, &phi, &sigma, &s).unwrap();
        let scaled_difference = &grad_half - &grad_quarter.mapv(|value| 2.0 * value);

        assert!(
            max_abs_array2(&scaled_difference) < 1.0e-10,
            "get_deriv should scale linearly with keps"
        );
    }

    #[test]
    fn test_get_deriv_zero_coefficients_returns_zero_gradient() {
        let dd = coupled_two_sphere_dd(1);
        let phi = Array1::from_iter((0..dd.ncav).map(|idx| 0.1 + 0.02 * idx as Real));
        let direct_state = dd.direct_state_from_phi(&phi).unwrap();
        let sigma = dd
            .solve_cosmo_direct_diis(
                &direct_state.rhs,
                Some(direct_state.sigma_guess),
                80,
                1.0e-10,
                6,
            )
            .unwrap()
            .sigma;
        let s = Array2::zeros((dd.nylm, dd.nat));
        let grad = dd.get_deriv(0.5, &phi, &sigma, &s).unwrap();

        assert!(
            max_abs_array2(&grad) < 1.0e-12,
            "zero adjoint coefficients should yield zero derivative"
        );
    }

    #[test]
    fn test_get_deriv_requires_initialized_zi_cache() {
        let mut dd = coupled_two_sphere_dd(0);
        let phi = Array1::from_elem(dd.ncav, 1.0);
        let sigma = Array2::zeros((dd.nylm, dd.nat));
        let s = Array2::ones((dd.nylm, dd.nat));
        dd.zi = None;

        let err = dd.get_deriv(0.5, &phi, &sigma, &s).unwrap_err();
        assert!(err
            .to_string()
            .contains("ddCOSMO derivative cache zi is not initialized"));
    }

    #[test]
    fn test_get_zeta_matches_cavity_length_and_is_finite() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 0,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0, 1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 2), vec![0.0, 1.5, 0.0, 0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();

        let s = Array2::from_shape_vec((dd.nylm, dd.nat), vec![1.0, 1.0]).unwrap();
        let zeta = dd.get_zeta(0.5, &s).unwrap();

        assert_eq!(zeta.len(), dd.ncav);
        assert!(zeta.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_get_zeta_matches_scaled_ddmkxi_identity() {
        let mut dd = DomainDecomposition::from_lebedev(
            DomainDecompositionInput {
                lmax: 0,
                conv: 1.0e-8,
                eta: 0.1,
            },
            Array1::from_vec(vec![1.0, 1.0]),
            LebedevOrder::Order17,
        )
        .unwrap();
        let xyz = Array2::from_shape_vec((3, 2), vec![0.0, 1.5, 0.0, 0.0, 0.0, 0.0]).unwrap();
        dd.update_geometry(&xyz).unwrap();

        let s = Array2::from_shape_vec((dd.nylm, dd.nat), vec![1.0, -0.5]).unwrap();
        let xi = dd.ddmkxi(&s).unwrap();
        let zeta = dd.get_zeta(0.5, &s).unwrap();

        assert_eq!(xi.len(), dd.ncav);
        assert_eq!(zeta.len(), dd.ncav);
        for (expected, actual) in xi.iter().map(|value| 0.5 * value).zip(zeta.iter()) {
            assert!((expected - actual).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_get_zeta_zero_coefficients_returns_zero_vector() {
        let dd = coupled_two_sphere_dd(1);
        let s = Array2::zeros((dd.nylm, dd.nat));
        let zeta = dd.get_zeta(0.5, &s).unwrap();

        assert_eq!(zeta.len(), dd.ncav);
        assert!(zeta.iter().all(|value| value.abs() < 1.0e-12));
    }

    #[test]
    fn test_gauss_jordan_solve_simple_system() {
        let mut a = Array2::from_shape_vec((2, 2), vec![2.0, 1.0, 1.0, 3.0]).unwrap();
        let mut b = Array2::from_shape_vec((2, 1), vec![1.0, 2.0]).unwrap();
        gauss_jordan_solve(&mut a, &mut b).unwrap();
        assert!((b[[0, 0]] - 0.2).abs() < 1.0e-12);
        assert!((b[[1, 0]] - 0.6).abs() < 1.0e-12);
    }
}
