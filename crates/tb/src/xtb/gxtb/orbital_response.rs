//! Closed-shell canonical-orbital response and its adjoint (Z-vector) form.
//!
//! # Setting
//!
//! Restricted closed shell, generalized eigenproblem `F C = S C eps`,
//! `C^T S C = 1`, `P = 2 C_o C_o^T`, `F = F[P; x]`, `S = S(x)` for a perturbation
//! `x` (a nuclear coordinate, a field, ...). Let `F_x = dF/dx |_P` and
//! `S_x = dS/dx` be the *explicit* AO derivatives (fixed `P`), and
//! `F'[dP] = (dF/dP) . dP` the Fock Jacobian-vector product
//! ([`GxtbFockResponse::apply`](crate::xtb::gxtb::GxtbFockResponse::apply) for g-xTB).
//! The total Fock change is `dF = F_x + F'[dP]`.
//!
//! # Orbital derivative (`dC = C U`)
//!
//! With `~` denoting the MO transform `C^T . C`:
//!
//! * orthonormality: `U_pq + U_qp = -S~_pq`;
//! * eigen equation: `U_pq (eps_q - eps_p) = F~_pq - eps_q S~_pq` (`p != q`) and
//!   `d eps_p = F~_pp - eps_p S~_pp`, where `F~ = C^T dF C` is the *total* change;
//! * density: `dP = 2 [C_v U_vo C_o^T + h.c.] - 2 C_o S~_oo C_o^T =: dP_ov(U) + dP_S`.
//!
//! The occupied-virtual block therefore solves the coupled-perturbed equation
//!
//! ```text
//! A U = -b,   (A U)_ai = (eps_a - eps_i) U_ai + (C_v^T F'[dP_ov(U)] C_o)_ai
//!             b_ai    = F~x_ai + (C_v^T F'[dP_S] C_o)_ai - eps_i S~_ai
//! ```
//!
//! `A` is symmetric (because `F'` is a Hessian) and positive definite for a stable
//! reference; it is solved by preconditioned conjugate gradients with the diagonal
//! preconditioner `1/(eps_a - eps_i)`. Afterwards the occupied-occupied and
//! virtual-virtual blocks follow from the *total* `F~` over eigenvalue gaps. Pairs
//! with `|eps_p - eps_q|` below the degeneracy threshold have no defined
//! antisymmetric rotation (it depends on the degenerate-subspace gauge); they are
//! reported in `degenerate_pairs` and, by default, rejected.
//!
//! # Adjoint form (what a gradient owner needs)
//!
//! For a scalar `Phi(C, eps)` with partials `Phi_C` (`n x n`, `dPhi/dC_{mu p}`) and
//! `Phi_eps`, `dPhi/dx = sum_{qp} Gamma_qp U_qp + Phi_eps . d eps` with
//! `Gamma = C^T Phi_C`. Collecting coefficients,
//!
//! ```text
//! X_qp  = Gamma_qp/(eps_p - eps_q)   (p != q, same block),  X_pp = Phi_eps_p
//! Y_qp  = -Gamma_qp eps_p/(eps_p - eps_q),  Y_pp = -Phi_eps_p eps_p - Gamma_pp/2,
//!         Y_ia = -Gamma_ia                                       (ov)
//! G_ai  = Gamma_ai - Gamma_ia
//! D_X   = C sym(X) C^T,    g = G + 4 C_v^T F'[D_X] C_o
//! A z   = -g                                  (one Z-vector solve, any number of x)
//! H_z   = 2 [C_v z C_o^T + h.c.],   D_tot = D_X + H_z/4
//! D_F   = D_X + sym(C_v z C_o^T)
//! Y'_ij = Y_ij - 2 (C_o^T F'[D_tot] C_o)_ij   (oo),   Y'_ai = Y_ai - z_ai eps_i
//! D_S   = C sym(Y') C^T
//!
//! dPhi/dx = Tr[D_F F_x] + Tr[D_S S_x]
//! ```
//!
//! The caller contracts `D_F` with `dF/dx|_P` (the mixed derivative
//! `d^2E/dP dx`) and `D_S` with `dS/dx`; no per-coordinate CPKS is needed.

use crate::error::{Error, Result};
use mctc::env::Real;
use ndarray::{s, Array1, Array2};

mod nuclear;
pub use nuclear::{NuclearEnergyTerm, NuclearOrbitalResponse};

/// Shell-space SCC Hessian inputs for exact matrix-free Woodbury CPKS preconditioning.
#[derive(Debug, Clone)]
pub struct ShellPreconditionerInputs {
    /// Starting AO index of each shell (`len == nsh`).
    pub iao_sh: Vec<usize>,
    /// Number of AOs in each shell (`len == nsh`).
    pub nao_sh: Vec<usize>,
    /// Owning shell index of each AO (`len == nao`).
    pub ao2sh: Vec<usize>,
    /// AO overlap matrix (`nao x nao`).
    pub overlap: Array2<Real>,
    /// Symmetric `(nsh, nsh)` shell-charge SCC Hessian `dV_sh / dq_sh`.
    pub shell_hessian: Array2<Real>,
}

/// Fock Jacobian-vector product `dF/dP . dP` for a fixed reference density.
pub trait FockJacobian {
    /// Apply the Jacobian to a symmetric AO density change.
    fn apply_jacobian(&mut self, d_density: &Array2<Real>) -> Result<Array2<Real>>;

    /// Optional shell-space SCC Hessian for exact Woodbury CPKS preconditioning.
    fn scc_shell_preconditioner_inputs(&mut self) -> Result<Option<ShellPreconditionerInputs>> {
        Ok(None)
    }
}

impl FockJacobian for crate::xtb::gxtb::GxtbFockResponse<'_> {
    fn apply_jacobian(&mut self, d_density: &Array2<Real>) -> Result<Array2<Real>> {
        self.apply(d_density)
    }

    fn scc_shell_preconditioner_inputs(&mut self) -> Result<Option<ShellPreconditionerInputs>> {
        let mut kernels = self.shell_preconditioner_kernels()?;
        let Some(shell_hessian) = kernels.pop() else {
            return Ok(None);
        };
        let basis = self.basis();
        let overlap = self.overlap_ref()?.clone();
        Ok(Some(ShellPreconditionerInputs {
            iao_sh: basis.iao_sh.clone(),
            nao_sh: basis.nao_sh.clone(),
            ao2sh: basis.ao2sh.clone(),
            overlap,
            shell_hessian,
        }))
    }
}

/// Policy for occupied-occupied / virtual-virtual (near-)degenerate orbital pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DegeneratePolicy {
    /// Return an error naming the first degenerate pair.
    Error,
    /// Drop the undefined antisymmetric rotation and list the pairs in the result.
    Flag,
}

/// Solver controls.
#[derive(Debug, Clone, Copy)]
pub struct CpksOptions {
    /// Convergence threshold on the max-norm of the CPKS residual (Hartree).
    pub tolerance: Real,
    /// Maximum conjugate-gradient iterations (each costs one Jacobian product).
    pub max_iterations: usize,
    /// Orbital-energy gap below which a same-block pair counts as degenerate (Hartree).
    pub degeneracy_threshold: Real,
    /// Handling of degenerate pairs.
    pub degenerate_policy: DegeneratePolicy,
}

impl Default for CpksOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-11,
            max_iterations: 200,
            degeneracy_threshold: 1e-6,
            degenerate_policy: DegeneratePolicy::Error,
        }
    }
}

/// Orbital derivative for one explicit perturbation.
#[derive(Debug, Clone)]
pub struct OrbitalDerivative {
    /// `dC = C U` (`n x n`, all orbitals).
    pub u: Array2<Real>,
    /// `d eps_p/dx`.
    pub d_eps: Array1<Real>,
    /// `dC/dx`.
    pub d_c: Array2<Real>,
    /// Total AO density change `dP/dx`.
    pub d_density: Array2<Real>,
    /// Same-block pairs `(p, q)`, `p < q`, below the degeneracy threshold.
    pub degenerate_pairs: Vec<(usize, usize)>,
    /// CPKS conjugate-gradient iterations used.
    pub iterations: usize,
    /// Final max-norm CPKS residual.
    pub residual: Real,
}

/// Adjoint densities: `dPhi/dx = Tr[fock_density F_x] + Tr[overlap_density S_x]`.
#[derive(Debug, Clone)]
pub struct OrbitalAdjoint {
    /// Weight to contract with the explicit Fock derivative `dF/dx|_P`.
    pub fock_density: Array2<Real>,
    /// Weight to contract with the overlap derivative `dS/dx`.
    pub overlap_density: Array2<Real>,
    /// Same-block degenerate pairs that were dropped (empty under `Error`).
    pub degenerate_pairs: Vec<(usize, usize)>,
    /// Z-vector conjugate-gradient iterations used.
    pub iterations: usize,
    /// Final max-norm Z-vector residual.
    pub residual: Real,
}

/// Cached matrix-free Woodbury preconditioner `(D + M^T H_sh^+ M)^{-1}` in `O(nsh^2 + nao^2)` memory.
struct WoodburyShellPreconditioner {
    d_inv: Array2<Real>,
    k_eff: Array2<Real>,
    c_o: Array2<Real>,
    c_v: Array2<Real>,
    sc_o: Array2<Real>,
    sc_v: Array2<Real>,
    iao_sh: Vec<usize>,
    nao_sh: Vec<usize>,
    ao2sh: Vec<usize>,
}

impl WoodburyShellPreconditioner {
    fn build(
        c: &Array2<Real>,
        eps: &Array1<Real>,
        nocc: usize,
        inputs: ShellPreconditionerInputs,
    ) -> Result<Option<Self>> {
        let nao = c.nrows();
        let nv = nao - nocc;
        let nsh = inputs.iao_sh.len();
        if nsh == 0 || nv == 0 || nocc == 0 || inputs.shell_hessian.dim() != (nsh, nsh) {
            return Ok(None);
        }
        let c_o = c.slice(s![.., ..nocc]).to_owned();
        let c_v = c.slice(s![.., nocc..]).to_owned();
        let sc_o = inputs.overlap.dot(&c_o);
        let sc_v = inputs.overlap.dot(&c_v);

        let d_inv = Array2::from_shape_fn((nv, nocc), |(a, i)| {
            1.0 / (eps[nocc + a] - eps[i]).max(1e-3)
        });
        let d_inv_sqrt = d_inv.mapv(Real::sqrt);

        // Build `chi_0 = M diag(D^{-1}) M^T` (`nsh x nsh`) in occupied-orbital batches,
        // avoiding any `O(nsh * nv * nocc)` allocation.
        let mut chi0 = Array2::<Real>::zeros((nsh, nsh));
        let batch_occ = 16usize.min(nocc).max(1);
        let mut m_blk = Array2::<Real>::zeros((nsh, batch_occ * nv));
        for occ_start in (0..nocc).step_by(batch_occ) {
            let occ_end = (occ_start + batch_occ).min(nocc);
            let width = (occ_end - occ_start) * nv;
            let mut blk = m_blk.slice_mut(s![.., ..width]);
            for (local_i, i) in (occ_start..occ_end).enumerate() {
                let col0 = local_i * nv;
                for s in 0..nsh {
                    let ao0 = inputs.iao_sh[s];
                    let ao1 = ao0 + inputs.nao_sh[s];
                    for a in 0..nv {
                        let mut sum = 0.0;
                        for mu in ao0..ao1 {
                            sum += c_v[[mu, a]] * sc_o[[mu, i]] + sc_v[[mu, a]] * c_o[[mu, i]];
                        }
                        blk[[s, col0 + a]] = sum * d_inv_sqrt[[a, i]];
                    }
                }
            }
            algebra::blas::gemm_update_into(blk.view(), blk.t(), chi0.view_mut(), 1.0, 1.0)
                .map_err(|e| Error::Linalg(e.to_string()))?;
        }

        // Factor the positive-semidefinite part `H_sh^+ = L L^T`.
        let h_sym = (&inputs.shell_hessian + &inputs.shell_hessian.t()) * 0.5;
        let (h_vals, h_vecs) = crate::lapack::eigenvalues_eigenvectors(&h_sym)?;
        let pos_cols: Vec<usize> = h_vals
            .iter()
            .enumerate()
            .filter_map(|(k, &v)| (v > 1e-12).then_some(k))
            .collect();
        if pos_cols.is_empty() {
            return Ok(None);
        }
        let r = pos_cols.len();
        let mut l_mat = Array2::<Real>::zeros((nsh, r));
        for (col, &k) in pos_cols.iter().enumerate() {
            let scale = h_vals[k].sqrt();
            for s in 0..nsh {
                l_mat[[s, col]] = h_vecs[[s, k]] * scale;
            }
        }

        // Invert `G = I + L^T chi_0 L` (`r x r`, SPD with eigenvalues >= 1) and form
        // `K_eff = L G^{-1} L^T` (`nsh x nsh`).
        let chi_l = chi0.dot(&l_mat);
        let mut gram = l_mat.t().dot(&chi_l);
        gram.diag_mut().mapv_inplace(|v| v + 1.0);
        let gram_sym = (&gram + &gram.t()) * 0.5;
        let (g_vals, g_vecs) = crate::lapack::eigenvalues_eigenvectors(&gram_sym)?;
        let g_inv_sqrt = g_vals.mapv(|v| v.max(1.0).sqrt().recip());
        let l_u = l_mat.dot(&g_vecs);
        let mut l_tilde = Array2::<Real>::zeros((nsh, r));
        for col in 0..r {
            let s = g_inv_sqrt[col];
            for row in 0..nsh {
                l_tilde[[row, col]] = l_u[[row, col]] * s;
            }
        }
        let k_eff = l_tilde.dot(&l_tilde.t());
        if k_eff.iter().any(|x| !x.is_finite()) {
            return Ok(None);
        }

        Ok(Some(Self {
            d_inv,
            k_eff,
            c_o,
            c_v,
            sc_o,
            sc_v,
            iao_sh: inputs.iao_sh,
            nao_sh: inputs.nao_sh,
            ao2sh: inputs.ao2sh,
        }))
    }

    fn apply(&self, r_ov: &Array2<Real>) -> Array2<Real> {
        let z0 = &self.d_inv * r_ov;
        let nao = self.c_o.nrows();
        let nocc = self.c_o.ncols();
        let nsh = self.iao_sh.len();

        // q = M * z0 (`nsh`)
        let x = self.c_v.dot(&z0);
        let y = self.sc_v.dot(&z0);
        let mut q = Array1::<Real>::zeros(nsh);
        for s in 0..nsh {
            let ao0 = self.iao_sh[s];
            let ao1 = ao0 + self.nao_sh[s];
            let mut sum = 0.0;
            for mu in ao0..ao1 {
                for i in 0..nocc {
                    sum += x[[mu, i]] * self.sc_o[[mu, i]] + y[[mu, i]] * self.c_o[[mu, i]];
                }
            }
            q[s] = sum;
        }

        // v = K_eff * q (`nsh`)
        let v = self.k_eff.dot(&q);

        // w = M^T * v (`nv x nocc`)
        let mut v_sc_o = Array2::<Real>::zeros((nao, nocc));
        let mut v_c_o = Array2::<Real>::zeros((nao, nocc));
        for mu in 0..nao {
            let vm = v[self.ao2sh[mu]];
            for i in 0..nocc {
                v_sc_o[[mu, i]] = vm * self.sc_o[[mu, i]];
                v_c_o[[mu, i]] = vm * self.c_o[[mu, i]];
            }
        }
        let w = self.c_v.t().dot(&v_sc_o) + self.sc_v.t().dot(&v_c_o);

        // z = z0 - D^{-1} * w
        let mut z = z0;
        ndarray::Zip::from(&mut z)
            .and(&self.d_inv)
            .and(&w)
            .for_each(|z, &d, &w| *z -= d * w);
        z
    }
}

/// Canonical orbitals of one converged closed-shell state plus its Fock Jacobian.
pub struct ClosedShellOrbitalResponse<J: FockJacobian> {
    jacobian: J,
    c: Array2<Real>,
    eps: Array1<Real>,
    nocc: usize,
    jacobian_products: usize,
    shell_preconditioner: Option<Option<WoodburyShellPreconditioner>>,
}

fn symmetrize(m: &Array2<Real>) -> Array2<Real> {
    (m + &m.t()) * 0.5
}

/// Solve `F C = S C eps` with `C^T S C = 1` (Cholesky reduction, ascending `eps`).
pub fn generalized_eigh(f: &Array2<Real>, s: &Array2<Real>) -> Result<(Array1<Real>, Array2<Real>)> {
    use nalgebra::{DMatrix, SymmetricEigen};
    let n = s.nrows();
    if s.dim() != (n, n) || f.dim() != (n, n) {
        return Err(Error::InvalidInput("generalized eigenproblem shape mismatch".into()));
    }
    let sm = DMatrix::from_fn(n, n, |i, j| 0.5 * (s[[i, j]] + s[[j, i]]));
    let fm = DMatrix::from_fn(n, n, |i, j| 0.5 * (f[[i, j]] + f[[j, i]]));
    let l = sm
        .cholesky()
        .ok_or_else(|| Error::Numerical("overlap is not positive definite".into()))?
        .l();
    let linv = l
        .clone()
        .try_inverse()
        .ok_or_else(|| Error::Numerical("overlap Cholesky factor is singular".into()))?;
    let a = &linv * fm * linv.transpose();
    let a = (&a + a.transpose()) * 0.5;
    let eig = SymmetricEigen::new(a);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
    let c = linv.transpose() * &eig.eigenvectors;
    let eps = Array1::from_iter(order.iter().map(|&k| eig.eigenvalues[k]));
    let cc = Array2::from_shape_fn((n, n), |(mu, p)| c[(mu, order[p])]);
    Ok((eps, cc))
}

impl<J: FockJacobian> ClosedShellOrbitalResponse<J> {
    /// Diagonalize the Fock `f` in metric `s` and keep the lowest `nocc` orbitals occupied.
    pub fn new(jacobian: J, f: &Array2<Real>, s: &Array2<Real>, nocc: usize) -> Result<Self> {
        let (eps, c) = generalized_eigh(f, s)?;
        Self::from_orbitals(jacobian, c, eps, nocc)
    }

    /// Use explicit orthonormal orbitals (`C^T S C = 1` is the caller's contract).
    pub fn from_orbitals(
        jacobian: J,
        c: Array2<Real>,
        eps: Array1<Real>,
        nocc: usize,
    ) -> Result<Self> {
        let n = c.nrows();
        if c.ncols() != n || eps.len() != n || nocc == 0 || nocc >= n {
            return Err(Error::InvalidInput(
                "closed-shell response needs a square orbital set with 0 < nocc < n".into(),
            ));
        }
        if eps[nocc] - eps[nocc - 1] <= 1e-8 {
            return Err(Error::Numerical(format!(
                "HOMO-LUMO gap {:e} is not positive; orbital response is undefined",
                eps[nocc] - eps[nocc - 1]
            )));
        }
        Ok(Self {
            jacobian,
            c,
            eps,
            nocc,
            jacobian_products: 0,
            shell_preconditioner: None,
        })
    }

    /// Orbital coefficients (`n x n`, columns are orbitals).
    pub fn coefficients(&self) -> &Array2<Real> {
        &self.c
    }

    /// Orbital energies (ascending).
    pub fn energies(&self) -> &Array1<Real> {
        &self.eps
    }

    /// Number of doubly occupied orbitals.
    pub fn nocc(&self) -> usize {
        self.nocc
    }

    /// Number of Fock Jacobian-vector products evaluated so far.
    pub fn jacobian_products(&self) -> usize {
        self.jacobian_products
    }

    /// Mutable access to the underlying Fock Jacobian operator.
    pub fn jacobian_mut(&mut self) -> &mut J {
        &mut self.jacobian
    }

    fn jvp(&mut self, d: &Array2<Real>) -> Result<Array2<Real>> {
        self.jacobian_products += 1;
        self.jacobian.apply_jacobian(d)
    }

    fn co(&self) -> Array2<Real> {
        self.c.slice(s![.., ..self.nocc]).to_owned()
    }

    fn cv(&self) -> Array2<Real> {
        self.c.slice(s![.., self.nocc..]).to_owned()
    }

    /// `dP_ov(U) = 2 [C_v U C_o^T + h.c.]` for `U` of shape `(nv, no)`.
    fn d_density_ov(&self, u: &Array2<Real>) -> Array2<Real> {
        let half = self.cv().dot(u).dot(&self.co().t());
        (&half + &half.t()) * 2.0
    }

    /// `A U` (see module docs).
    fn apply_a(&mut self, u: &Array2<Real>) -> Result<Array2<Real>> {
        let dp = self.d_density_ov(u);
        let df = self.jvp(&dp)?;
        let (cv, co) = (self.cv(), self.co());
        let mut out = cv.t().dot(&df).dot(&co);
        let no = self.nocc;
        for a in 0..out.nrows() {
            for i in 0..no {
                out[[a, i]] += (self.eps[no + a] - self.eps[i]) * u[[a, i]];
            }
        }
        Ok(out)
    }

    /// Preconditioned conjugate gradients for `A x = rhs`, with preconditioned GMRES fallback
    /// when `A` has non-positive curvature along a search direction (e.g. periodic gamma-point cells).
    fn solve_a(
        &mut self,
        rhs: &Array2<Real>,
        options: &CpksOptions,
    ) -> Result<(Array2<Real>, usize, Real)> {
        if self.shell_preconditioner.is_none() {
            let built = match self.jacobian.scc_shell_preconditioner_inputs()? {
                Some(inputs) => {
                    WoodburyShellPreconditioner::build(&self.c, &self.eps, self.nocc, inputs)?
                }
                None => None,
            };
            self.shell_preconditioner = Some(built);
        }
        if let Some(woodbury) = self.shell_preconditioner.take().flatten() {
            let res = solve_cp_response(rhs, options, |x| woodbury.apply(x), |x| self.apply_a(x));
            self.shell_preconditioner = Some(Some(woodbury));
            return res;
        }
        let no = self.nocc;
        let precond = Array2::from_shape_fn(rhs.raw_dim(), |(a, i)| {
            1.0 / (self.eps[no + a] - self.eps[i]).max(1e-3)
        });
        solve_cp_response(rhs, options, |x| &precond * x, |x| self.apply_a(x))
    }
}

fn solve_cp_response(
    rhs: &Array2<Real>,
    options: &CpksOptions,
    precondition: impl Fn(&Array2<Real>) -> Array2<Real>,
    mut apply: impl FnMut(&Array2<Real>) -> Result<Array2<Real>>,
) -> Result<(Array2<Real>, usize, Real)> {
    let max_norm = |m: &Array2<Real>| m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let mut x = precondition(rhs);
    let ax = apply(&x)?;
    let mut r = rhs - &ax;
    let mut residual = max_norm(&r);
    if residual < options.tolerance {
        return Ok((x, 0, residual));
    }
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz = response_dot(&r, &z);
    for iteration in 1..=options.max_iterations {
        let ap = apply(&p)?;
        let curvature = response_dot(&p, &ap);
        let alpha = rz / curvature;
        // The residual and direction shrink together. A fixed curvature floor
        // would switch away from CG even for a positive definite operator.
        if curvature <= 0.0 || !curvature.is_finite() || !alpha.is_finite() || alpha <= 0.0 {
            return solve_cp_gmres(rhs, precondition, x, r, iteration - 1, options, apply);
        }
        x.scaled_add(alpha, &p);
        r.scaled_add(-alpha, &ap);
        residual = max_norm(&r);
        if residual < options.tolerance {
            return Ok((x, iteration, residual));
        }
        z = precondition(&r);
        let rz_new = response_dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return solve_cp_gmres(rhs, precondition, x, r, iteration, options, apply);
        }
        let beta = rz_new / rz;
        rz = rz_new;
        ndarray::Zip::from(&mut p).and(&z).for_each(|p, &z| *p = z + beta * *p);
    }
    solve_cp_gmres(rhs, precondition, x, r, options.max_iterations, options, apply)
}

fn response_dot(a: &Array2<Real>, b: &Array2<Real>) -> Real {
    ndarray::Zip::from(a).and(b).fold(0.0, |sum, &a, &b| sum + a * b)
}

fn solve_cp_gmres(
    rhs: &Array2<Real>,
    precondition: impl Fn(&Array2<Real>) -> Array2<Real>,
    mut x: Array2<Real>,
    mut r: Array2<Real>,
    mut total_iters: usize,
    options: &CpksOptions,
    mut apply: impl FnMut(&Array2<Real>) -> Result<Array2<Real>>,
) -> Result<(Array2<Real>, usize, Real)> {
    let max_norm = |m: &Array2<Real>| m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let dim = rhs.len();
    if dim == 0 {
        return Ok((x, total_iters, 0.0));
    }
    let m_max = dim.min(options.max_iterations.max(40)).min(80);
    for _restart in 0..3 {
        let mut residual = max_norm(&r);
        if residual < options.tolerance {
            return Ok((x, total_iters, residual));
        }
        let r_norm = response_dot(&r, &r).sqrt();
        if !r_norm.is_finite() {
            return Err(Error::Numerical("CPKS residual is non-finite".into()));
        }
        if r_norm <= 1e-30 {
            return Ok((x, total_iters, residual));
        }
        let mut v_basis: Vec<Array2<Real>> = Vec::with_capacity(m_max + 1);
        v_basis.push(&r * (1.0 / r_norm));
        let mut h_mat = vec![vec![0.0_f64; m_max]; m_max + 1];
        let mut cs = vec![0.0_f64; m_max];
        let mut sn = vec![0.0_f64; m_max];
        let mut g_vec = vec![0.0_f64; m_max + 1];
        g_vec[0] = r_norm;
        let mut k_used = 0usize;

        for j in 0..m_max {
            let z_j = precondition(&v_basis[j]);
            let mut w = apply(&z_j)?;
            total_iters += 1;
            for _ in 0..2 {
                for i in 0..=j {
                    let hij = response_dot(&w, &v_basis[i]);
                    h_mat[i][j] += hij;
                    w.scaled_add(-hij, &v_basis[i]);
                }
            }
            let h_next = response_dot(&w, &w).sqrt();
            h_mat[j + 1][j] = h_next;
            if h_next > 1e-15 {
                v_basis.push(&w * (1.0 / h_next));
            } else {
                v_basis.push(Array2::zeros(rhs.raw_dim()));
            }
            for i in 0..j {
                let temp = cs[i] * h_mat[i][j] + sn[i] * h_mat[i + 1][j];
                h_mat[i + 1][j] = -sn[i] * h_mat[i][j] + cs[i] * h_mat[i + 1][j];
                h_mat[i][j] = temp;
            }
            let a = h_mat[j][j];
            let b = h_mat[j + 1][j];
            let denom = a.hypot(b);
            if denom <= 1e-18 {
                return Err(Error::Numerical(
                    "CPKS operator is singular along the Krylov subspace".into(),
                ));
            }
            cs[j] = a / denom;
            sn[j] = b / denom;
            h_mat[j][j] = denom;
            h_mat[j + 1][j] = 0.0;
            let g_j = g_vec[j];
            g_vec[j] = cs[j] * g_j;
            g_vec[j + 1] = -sn[j] * g_j;
            k_used = j + 1;
            if g_vec[j + 1].abs() < options.tolerance * 0.25 || h_next <= 1e-15 {
                break;
            }
        }
        let mut y = vec![0.0_f64; k_used];
        for i in (0..k_used).rev() {
            let mut sum = g_vec[i];
            for l in (i + 1)..k_used {
                sum -= h_mat[i][l] * y[l];
            }
            if h_mat[i][i].abs() <= 1e-18 {
                return Err(Error::Numerical(
                    "CPKS upper Hessenberg system is singular".into(),
                ));
            }
            y[i] = sum / h_mat[i][i];
        }
        let mut update = Array2::zeros(rhs.dim());
        for (v, &yj) in v_basis.iter().zip(&y) {
            update.scaled_add(yj, v);
        }
        x += &precondition(&update);
        let ax = apply(&x)?;
        r = rhs - &ax;
        residual = max_norm(&r);
        if residual < options.tolerance {
            return Ok((x, total_iters, residual));
        }
    }
    let residual = max_norm(&r);
    Err(Error::Numerical(format!(
        "CPKS did not converge in {} iterations (residual {residual:e})",
        total_iters
    )))
}

impl<J: FockJacobian> ClosedShellOrbitalResponse<J> {
    fn degenerate_pairs(&self, options: &CpksOptions) -> Result<Vec<(usize, usize)>> {
        let n = self.eps.len();
        let mut pairs = Vec::new();
        for p in 0..n {
            for q in p + 1..n {
                let same_block = (p < self.nocc) == (q < self.nocc);
                if same_block && (self.eps[p] - self.eps[q]).abs() < options.degeneracy_threshold {
                    pairs.push((p, q));
                }
            }
        }
        if let (Some(&(p, q)), DegeneratePolicy::Error) = (pairs.first(), options.degenerate_policy) {
            return Err(Error::Numerical(format!(
                "orbitals {p} and {q} are degenerate (gap {:e} Ha); their relative rotation is \
                 gauge dependent. Use DegeneratePolicy::Flag to drop it explicitly.",
                (self.eps[p] - self.eps[q]).abs()
            )));
        }
        Ok(pairs)
    }

    fn is_degenerate(pairs: &[(usize, usize)], p: usize, q: usize) -> bool {
        let key = if p < q { (p, q) } else { (q, p) };
        pairs.contains(&key)
    }

    /// Orbital derivative for explicit AO perturbations `fock_x = dF/dx|_P`, `overlap_x = dS/dx`.
    pub fn derivative(
        &mut self,
        fock_x: &Array2<Real>,
        overlap_x: Option<&Array2<Real>>,
        options: &CpksOptions,
    ) -> Result<OrbitalDerivative> {
        let n = self.c.nrows();
        let no = self.nocc;
        let nv = n - no;
        if fock_x.dim() != (n, n) {
            return Err(Error::InvalidInput("explicit Fock derivative has the wrong shape".into()));
        }
        let degenerate = self.degenerate_pairs(options)?;
        let c = self.c.clone();
        let (co, cv) = (self.co(), self.cv());
        let s_mo = match overlap_x {
            Some(sx) => c.t().dot(sx).dot(&c),
            None => Array2::zeros((n, n)),
        };
        let fx_mo = c.t().dot(fock_x).dot(&c);
        // dP_S = -2 C_o S~_oo C_o^T
        let s_oo = s_mo.slice(s![..no, ..no]).to_owned();
        let dp_s = co.dot(&s_oo).dot(&co.t()) * -2.0;
        let df_s = if overlap_x.is_some() {
            self.jvp(&dp_s)?
        } else {
            Array2::zeros((n, n))
        };
        let df_s_vo = cv.t().dot(&df_s).dot(&co);
        let mut b = Array2::<Real>::zeros((nv, no));
        for a in 0..nv {
            for i in 0..no {
                b[[a, i]] = fx_mo[[no + a, i]] + df_s_vo[[a, i]] - self.eps[i] * s_mo[[no + a, i]];
            }
        }
        let (u_vo, iterations, residual) = self.solve_a(&(-&b), options)?;
        let d_density = &dp_s + &self.d_density_ov(&u_vo);
        let jacobian_part = self.jvp(&d_density)?;
        let df_total = fock_x + &jacobian_part;
        let f_mo = c.t().dot(&df_total).dot(&c);
        let mut u = Array2::<Real>::zeros((n, n));
        for a in 0..nv {
            for i in 0..no {
                u[[no + a, i]] = u_vo[[a, i]];
                u[[i, no + a]] = -s_mo[[i, no + a]] - u_vo[[a, i]];
            }
        }
        for p in 0..n {
            u[[p, p]] = -0.5 * s_mo[[p, p]];
            for q in 0..n {
                if p == q || (p < no) != (q < no) {
                    continue;
                }
                if Self::is_degenerate(&degenerate, p, q) {
                    u[[p, q]] = -0.5 * s_mo[[p, q]];
                } else {
                    u[[p, q]] = (f_mo[[p, q]] - self.eps[q] * s_mo[[p, q]]) / (self.eps[q] - self.eps[p]);
                }
            }
        }
        let d_eps = Array1::from_iter((0..n).map(|p| f_mo[[p, p]] - self.eps[p] * s_mo[[p, p]]));
        let d_c = c.dot(&u);
        Ok(OrbitalDerivative {
            u,
            d_eps,
            d_c,
            d_density,
            degenerate_pairs: degenerate,
            iterations,
            residual,
        })
    }

    /// Adjoint densities for a functional with partials `phi_c = dPhi/dC` (`n x n`) and `phi_eps`.
    pub fn adjoint(
        &mut self,
        phi_c: &Array2<Real>,
        phi_eps: &Array1<Real>,
        options: &CpksOptions,
    ) -> Result<OrbitalAdjoint> {
        self.adjoint_with_fock_and_overlap(phi_c, phi_eps, None, None, options)
    }

    /// Adjoint densities for a functional with canonical-orbital partials `phi_c = dPhi/dC`,
    /// `phi_eps = dPhi/d eps`, and optional direct AO Fock/overlap partials `phi_fock = dPhi/dF`,
    /// `phi_overlap = dPhi/dS`.
    pub fn adjoint_with_fock_and_overlap(
        &mut self,
        phi_c: &Array2<Real>,
        phi_eps: &Array1<Real>,
        phi_fock: Option<&Array2<Real>>,
        phi_overlap: Option<&Array2<Real>>,
        options: &CpksOptions,
    ) -> Result<OrbitalAdjoint> {
        let n = self.c.nrows();
        let no = self.nocc;
        let nv = n - no;
        if phi_c.dim() != (n, n) || phi_eps.len() != n {
            return Err(Error::InvalidInput("adjoint weights have the wrong shape".into()));
        }
        let degenerate = self.degenerate_pairs(options)?;
        let c = self.c.clone();
        let (co, cv) = (self.co(), self.cv());
        let gamma = c.t().dot(phi_c);
        let mut x = Array2::<Real>::zeros((n, n));
        let mut y = Array2::<Real>::zeros((n, n));
        for p in 0..n {
            x[[p, p]] += phi_eps[p];
            y[[p, p]] += -phi_eps[p] * self.eps[p] - 0.5 * gamma[[p, p]];
            for q in 0..n {
                if p == q {
                    continue;
                }
                if (p < no) != (q < no) {
                    // ov / vo pairs: Y_ia = -Gamma_ia for q=i occupied, p=a virtual (term Gamma_qp U_qp)
                    if q < no {
                        y[[q, p]] += -gamma[[q, p]];
                    }
                    continue;
                }
                let g_sym = 0.5 * (gamma[[q, p]] + gamma[[p, q]]);
                let g_anti = 0.5 * (gamma[[q, p]] - gamma[[p, q]]);
                y[[q, p]] += -0.5 * g_sym;
                if !Self::is_degenerate(&degenerate, p, q) && g_anti.abs() > 1e-14 {
                    let denom = self.eps[p] - self.eps[q];
                    x[[q, p]] += g_anti / denom;
                    y[[q, p]] += -0.5 * g_anti * (self.eps[p] + self.eps[q]) / denom;
                }
            }
        }
        let x_sym = symmetrize(&x);
        let mut d_x = c.dot(&x_sym).dot(&c.t());
        if let Some(pf) = phi_fock {
            d_x = &d_x + &symmetrize(pf);
        }
        let mut g = Array2::<Real>::zeros((nv, no));
        let jx = self.jvp(&d_x)?;
        let jx_vo = cv.t().dot(&jx).dot(&co);
        for a in 0..nv {
            for i in 0..no {
                g[[a, i]] = (gamma[[no + a, i]] - gamma[[i, no + a]]) + 4.0 * jx_vo[[a, i]];
            }
        }
        let (z, iterations, residual) = self.solve_a(&(-&g), options)?;
        let h_z = self.d_density_ov(&z);
        let d_tot = &d_x + &(&h_z * 0.25);
        let j_tot = self.jvp(&d_tot)?;
        let j_tot_oo = co.t().dot(&j_tot).dot(&co);
        for i in 0..no {
            for j in 0..no {
                y[[i, j]] += -2.0 * j_tot_oo[[i, j]];
            }
        }
        for a in 0..nv {
            for i in 0..no {
                y[[no + a, i]] += -z[[a, i]] * self.eps[i];
            }
        }
        let d_z = cv.dot(&z).dot(&co.t());
        let fock_density = &d_x + &symmetrize(&d_z);
        let mut overlap_density = c.dot(&symmetrize(&y)).dot(&c.t());
        if let Some(ps) = phi_overlap {
            overlap_density = &overlap_density + &symmetrize(ps);
        }
        Ok(OrbitalAdjoint {
            fock_density,
            overlap_density,
            degenerate_pairs: degenerate,
            iterations,
            residual,
        })
    }
}

/// Unrestricted (`nspin == 2`) Fock Jacobian-vector product `dF[P_a, P_b] . [dP_a, dP_b]`.
pub trait UnrestrictedFockJacobian {
    /// Apply the coupled 2-channel Jacobian to symmetric AO density changes `[dP_a, dP_b]`.
    fn apply_jacobian(&mut self, d_density: &[Array2<Real>; 2]) -> Result<[Array2<Real>; 2]>;
}

impl UnrestrictedFockJacobian for crate::xtb::gxtb::GxtbUnrestrictedFockResponse<'_> {
    fn apply_jacobian(&mut self, d_density: &[Array2<Real>; 2]) -> Result<[Array2<Real>; 2]> {
        self.apply(d_density)
    }
}

/// Adjoint densities for an unrestricted (`nspin == 2`) state:
/// `dPhi/dx = sum_s Tr[fock_density[s] F_{x, s}] + Tr[overlap_density S_x]`.
#[derive(Debug, Clone)]
pub struct UnrestrictedOrbitalAdjoint {
    /// Weights `[D_Fa, D_Fb]` to contract with the explicit Fock derivatives `dF_s/dx|_{P_a, P_b}`.
    pub fock_density: [Array2<Real>; 2],
    /// Weight `D_S = D_{S, a} + D_{S, b}` to contract with the overlap derivative `dS/dx`.
    pub overlap_density: Array2<Real>,
    /// Per-channel overlap weights `[D_{S, a}, D_{S, b}]`.
    pub spin_overlap_density: [Array2<Real>; 2],
    /// Same-block degenerate pairs per spin channel.
    pub degenerate_pairs: [Vec<(usize, usize)>; 2],
    /// Z-vector conjugate-gradient iterations used.
    pub iterations: usize,
    /// Final max-norm Z-vector residual.
    pub residual: Real,
}

/// Canonical orbitals of one converged unrestricted (`nspin == 2`) state plus its Fock Jacobian.
///
/// Here `P_s = C_{o, s} C_{o, s}^T` (occupation 1 per spin orbital, `0 <= nocc[s] <= n`).
pub struct UnrestrictedOrbitalResponse<J: UnrestrictedFockJacobian> {
    jacobian: J,
    c: [Array2<Real>; 2],
    eps: [Array1<Real>; 2],
    nocc: [usize; 2],
    jacobian_products: usize,
}

impl<J: UnrestrictedFockJacobian> UnrestrictedOrbitalResponse<J> {
    /// Diagonalize the spin Fock matrices `f = [F_a, F_b]` in metric `s` and keep the lowest
    /// `nocc = [n_a, n_b]` orbitals occupied.
    pub fn new(
        jacobian: J,
        f: &[Array2<Real>; 2],
        s: &Array2<Real>,
        nocc: [usize; 2],
    ) -> Result<Self> {
        let (eps_a, c_a) = generalized_eigh(&f[0], s)?;
        let (eps_b, c_b) = generalized_eigh(&f[1], s)?;
        Self::from_orbitals(jacobian, [c_a, c_b], [eps_a, eps_b], nocc)
    }

    /// Use explicit orthonormal orbitals (`C_s^T S C_s = 1` is the caller's contract).
    pub fn from_orbitals(
        jacobian: J,
        c: [Array2<Real>; 2],
        eps: [Array1<Real>; 2],
        nocc: [usize; 2],
    ) -> Result<Self> {
        let n = c[0].nrows();
        if n == 0 || nocc[0] + nocc[1] == 0 {
            return Err(Error::InvalidInput(
                "unrestricted response requires non-empty basis and at least one electron".into(),
            ));
        }
        for s in 0..2 {
            if c[s].dim() != (n, n) || eps[s].len() != n || nocc[s] > n {
                return Err(Error::InvalidInput(
                    "unrestricted response needs square orbital sets with 0 <= nocc[s] <= n".into(),
                ));
            }
            if nocc[s] > 0 && nocc[s] < n && eps[s][nocc[s]] - eps[s][nocc[s] - 1] <= 1e-8 {
                return Err(Error::Numerical(format!(
                    "spin channel {s} HOMO-LUMO gap {:e} is not positive; orbital response is undefined",
                    eps[s][nocc[s]] - eps[s][nocc[s] - 1]
                )));
            }
        }
        Ok(Self {
            jacobian,
            c,
            eps,
            nocc,
            jacobian_products: 0,
        })
    }

    pub fn coefficients(&self) -> &[Array2<Real>; 2] {
        &self.c
    }

    pub fn energies(&self) -> &[Array1<Real>; 2] {
        &self.eps
    }

    pub fn nocc(&self) -> [usize; 2] {
        self.nocc
    }

    pub fn jacobian_products(&self) -> usize {
        self.jacobian_products
    }

    pub fn jacobian_mut(&mut self) -> &mut J {
        &mut self.jacobian
    }

    fn jvp(&mut self, d: &[Array2<Real>; 2]) -> Result<[Array2<Real>; 2]> {
        self.jacobian_products += 1;
        self.jacobian.apply_jacobian(d)
    }

    fn co(&self, s: usize) -> Array2<Real> {
        self.c[s].slice(s![.., ..self.nocc[s]]).to_owned()
    }

    fn cv(&self, s: usize) -> Array2<Real> {
        self.c[s].slice(s![.., self.nocc[s]..]).to_owned()
    }

    /// `dP_{ov, s}(U_s) = C_{v,s} U_s C_{o,s}^T + h.c.` (occupation 1 per spin orbital).
    fn d_density_ov(&self, u: &[Array2<Real>; 2]) -> [Array2<Real>; 2] {
        let n = self.c[0].nrows();
        std::array::from_fn(|s| {
            if u[s].nrows() == 0 || u[s].ncols() == 0 {
                Array2::zeros((n, n))
            } else {
                let half = self.cv(s).dot(&u[s]).dot(&self.co(s).t());
                &half + &half.t()
            }
        })
    }

    fn apply_a(&mut self, u: &[Array2<Real>; 2]) -> Result<[Array2<Real>; 2]> {
        let dp = self.d_density_ov(u);
        let df = self.jvp(&dp)?;
        Ok(std::array::from_fn(|s| {
            let no = self.nocc[s];
            let nv = self.c[s].nrows() - no;
            if no == 0 || nv == 0 {
                return Array2::zeros((nv, no));
            }
            let (cv, co) = (self.cv(s), self.co(s));
            let mut out = cv.t().dot(&df[s]).dot(&co);
            for a in 0..nv {
                for i in 0..no {
                    out[[a, i]] += (self.eps[s][no + a] - self.eps[s][i]) * u[s][[a, i]];
                }
            }
            out
        }))
    }

    fn solve_a(
        &mut self,
        rhs: &[Array2<Real>; 2],
        options: &CpksOptions,
    ) -> Result<([Array2<Real>; 2], usize, Real)> {
        let precond: [Array2<Real>; 2] = std::array::from_fn(|s| {
            let no = self.nocc[s];
            Array2::from_shape_fn(rhs[s].raw_dim(), |(a, i)| {
                1.0 / (self.eps[s][no + a] - self.eps[s][i]).max(1e-3)
            })
        });
        let max_norm = |m: &[Array2<Real>; 2]| -> Real {
            m[0].iter()
                .chain(m[1].iter())
                .fold(0.0_f64, |acc, v| acc.max(v.abs()))
        };
        let dot_pair = |a: &[Array2<Real>; 2], b: &[Array2<Real>; 2]| -> Real {
            (&a[0] * &b[0]).sum() + (&a[1] * &b[1]).sum()
        };
        let mut x = [&precond[0] * &rhs[0], &precond[1] * &rhs[1]];
        if rhs[0].is_empty() && rhs[1].is_empty() {
            return Ok((x, 0, 0.0));
        }
        let ax = self.apply_a(&x)?;
        let mut r = [&rhs[0] - &ax[0], &rhs[1] - &ax[1]];
        let mut residual = max_norm(&r);
        if residual < options.tolerance {
            return Ok((x, 0, residual));
        }
        let mut z = [&precond[0] * &r[0], &precond[1] * &r[1]];
        let mut p = z.clone();
        let mut rz = dot_pair(&r, &z);
        for iteration in 1..=options.max_iterations {
            let ap = self.apply_a(&p)?;
            let curvature = dot_pair(&p, &ap);
            if !(curvature > 1e-16) || !curvature.is_finite() || !rz.is_finite() || rz.abs() <= 1e-30 {
                return self.solve_a_gmres(rhs, &precond, x, r, iteration - 1, options);
            }
            let alpha = rz / curvature;
            for s in 0..2 {
                x[s] = &x[s] + &(&p[s] * alpha);
                r[s] = &r[s] - &(&ap[s] * alpha);
            }
            residual = max_norm(&r);
            if residual < options.tolerance {
                return Ok((x, iteration, residual));
            }
            for s in 0..2 {
                z[s] = &precond[s] * &r[s];
            }
            let rz_new = dot_pair(&r, &z);
            if !rz_new.is_finite() || rz_new <= 0.0 {
                return self.solve_a_gmres(rhs, &precond, x, r, iteration, options);
            }
            let beta = rz_new / rz;
            rz = rz_new;
            for s in 0..2 {
                p[s] = &z[s] + &(&p[s] * beta);
            }
        }
        self.solve_a_gmres(rhs, &precond, x, r, options.max_iterations, options)
    }

    fn solve_a_gmres(
        &mut self,
        rhs: &[Array2<Real>; 2],
        precond: &[Array2<Real>; 2],
        mut x: [Array2<Real>; 2],
        mut r: [Array2<Real>; 2],
        mut total_iters: usize,
        options: &CpksOptions,
    ) -> Result<([Array2<Real>; 2], usize, Real)> {
        let max_norm = |m: &[Array2<Real>; 2]| -> Real {
            m[0].iter()
                .chain(m[1].iter())
                .fold(0.0_f64, |acc, v| acc.max(v.abs()))
        };
        let dot_pair = |a: &[Array2<Real>; 2], b: &[Array2<Real>; 2]| -> Real {
            (&a[0] * &b[0]).sum() + (&a[1] * &b[1]).sum()
        };
        let dim = rhs[0].len() + rhs[1].len();
        if dim == 0 {
            return Ok((x, total_iters, 0.0));
        }
        let m_max = dim.min(options.max_iterations.max(40)).min(80);
        for _restart in 0..3 {
            let mut residual = max_norm(&r);
            if residual < options.tolerance {
                return Ok((x, total_iters, residual));
            }
            let r_norm = dot_pair(&r, &r).sqrt();
            if !r_norm.is_finite() {
                return Err(Error::Numerical(
                    "unrestricted CPKS residual is non-finite".into(),
                ));
            }
            if r_norm <= 1e-30 {
                return Ok((x, total_iters, residual));
            }
            let mut v_basis: Vec<[Array2<Real>; 2]> = Vec::with_capacity(m_max + 1);
            let mut z_basis: Vec<[Array2<Real>; 2]> = Vec::with_capacity(m_max);
            v_basis.push([&r[0] * (1.0 / r_norm), &r[1] * (1.0 / r_norm)]);
            let mut h_mat = vec![vec![0.0_f64; m_max]; m_max + 1];
            let mut cs = vec![0.0_f64; m_max];
            let mut sn = vec![0.0_f64; m_max];
            let mut g_vec = vec![0.0_f64; m_max + 1];
            g_vec[0] = r_norm;
            let mut k_used = 0usize;

            for j in 0..m_max {
                let z_j = [&precond[0] * &v_basis[j][0], &precond[1] * &v_basis[j][1]];
                let mut w = self.apply_a(&z_j)?;
                total_iters += 1;
                z_basis.push(z_j);
                for _ in 0..2 {
                    for i in 0..=j {
                        let hij = dot_pair(&w, &v_basis[i]);
                        h_mat[i][j] += hij;
                        w[0] = &w[0] - &(&v_basis[i][0] * hij);
                        w[1] = &w[1] - &(&v_basis[i][1] * hij);
                    }
                }
                let h_next = dot_pair(&w, &w).sqrt();
                h_mat[j + 1][j] = h_next;
                if h_next > 1e-15 {
                    v_basis.push([&w[0] * (1.0 / h_next), &w[1] * (1.0 / h_next)]);
                } else {
                    v_basis.push([
                        Array2::zeros(rhs[0].raw_dim()),
                        Array2::zeros(rhs[1].raw_dim()),
                    ]);
                }
                for i in 0..j {
                    let temp = cs[i] * h_mat[i][j] + sn[i] * h_mat[i + 1][j];
                    h_mat[i + 1][j] = -sn[i] * h_mat[i][j] + cs[i] * h_mat[i + 1][j];
                    h_mat[i][j] = temp;
                }
                let a = h_mat[j][j];
                let b = h_mat[j + 1][j];
                let denom = a.hypot(b);
                if denom <= 1e-18 {
                    return Err(Error::Numerical(
                        "unrestricted CPKS operator is singular along the Krylov subspace".into(),
                    ));
                }
                cs[j] = a / denom;
                sn[j] = b / denom;
                h_mat[j][j] = denom;
                h_mat[j + 1][j] = 0.0;
                let g_j = g_vec[j];
                g_vec[j] = cs[j] * g_j;
                g_vec[j + 1] = -sn[j] * g_j;
                k_used = j + 1;
                if g_vec[j + 1].abs() < options.tolerance * 0.25 || h_next <= 1e-15 {
                    break;
                }
            }
            let mut y = vec![0.0_f64; k_used];
            for i in (0..k_used).rev() {
                let mut sum = g_vec[i];
                for l in (i + 1)..k_used {
                    sum -= h_mat[i][l] * y[l];
                }
                if h_mat[i][i].abs() <= 1e-18 {
                    return Err(Error::Numerical(
                        "unrestricted CPKS upper Hessenberg system is singular".into(),
                    ));
                }
                y[i] = sum / h_mat[i][i];
            }
            for (j, &yj) in y.iter().enumerate() {
                x[0] = &x[0] + &(&z_basis[j][0] * yj);
                x[1] = &x[1] + &(&z_basis[j][1] * yj);
            }
            let ax = self.apply_a(&x)?;
            r = [&rhs[0] - &ax[0], &rhs[1] - &ax[1]];
            residual = max_norm(&r);
            if residual < options.tolerance {
                return Ok((x, total_iters, residual));
            }
        }
        let residual = max_norm(&r);
        Err(Error::Numerical(format!(
            "unrestricted CPKS did not converge in {} iterations (residual {residual:e})",
            total_iters
        )))
    }

    fn degenerate_pairs_for_spin(
        &self,
        s: usize,
        options: &CpksOptions,
    ) -> Result<Vec<(usize, usize)>> {
        let n = self.eps[s].len();
        let no = self.nocc[s];
        let mut pairs = Vec::new();
        for p in 0..n {
            for q in p + 1..n {
                let same_block = (p < no) == (q < no);
                if same_block && (self.eps[s][p] - self.eps[s][q]).abs() < options.degeneracy_threshold {
                    pairs.push((p, q));
                }
            }
        }
        if let (Some(&(p, q)), DegeneratePolicy::Error) = (pairs.first(), options.degenerate_policy) {
            return Err(Error::Numerical(format!(
                "spin {s} orbitals {p} and {q} are degenerate (gap {:e} Ha); their relative rotation is \
                 gauge dependent. Use DegeneratePolicy::Flag to drop it explicitly.",
                (self.eps[s][p] - self.eps[s][q]).abs()
            )));
        }
        Ok(pairs)
    }

    /// Adjoint densities `[D_Fa, D_Fb]` and `D_S` for a scalar functional with partials
    /// `phi_c = [dPhi/dC_a, dPhi/dC_b]` and `phi_eps = [dPhi/d eps_a, dPhi/d eps_b]`.
    pub fn adjoint(
        &mut self,
        phi_c: &[Array2<Real>; 2],
        phi_eps: &[Array1<Real>; 2],
        options: &CpksOptions,
    ) -> Result<UnrestrictedOrbitalAdjoint> {
        self.adjoint_with_fock_and_overlap(phi_c, phi_eps, None, None, options)
    }

    /// Adjoint densities `[D_Fa, D_Fb]` and `D_S` for a scalar functional with canonical-orbital
    /// partials `phi_c`, `phi_eps` and optional direct AO Fock/overlap partials `phi_fock`, `phi_overlap`.
    pub fn adjoint_with_fock_and_overlap(
        &mut self,
        phi_c: &[Array2<Real>; 2],
        phi_eps: &[Array1<Real>; 2],
        phi_fock: Option<&[Array2<Real>; 2]>,
        phi_overlap: Option<&Array2<Real>>,
        options: &CpksOptions,
    ) -> Result<UnrestrictedOrbitalAdjoint> {
        let n = self.c[0].nrows();
        for s in 0..2 {
            if phi_c[s].dim() != (n, n) || phi_eps[s].len() != n {
                return Err(Error::InvalidInput(
                    "unrestricted adjoint weights have the wrong shape".into(),
                ));
            }
        }
        let degenerate = [
            self.degenerate_pairs_for_spin(0, options)?,
            self.degenerate_pairs_for_spin(1, options)?,
        ];
        let mut gamma = [Array2::<Real>::zeros((n, n)), Array2::<Real>::zeros((n, n))];
        let mut x = [Array2::<Real>::zeros((n, n)), Array2::<Real>::zeros((n, n))];
        let mut y = [Array2::<Real>::zeros((n, n)), Array2::<Real>::zeros((n, n))];
        let mut d_x = [Array2::<Real>::zeros((n, n)), Array2::<Real>::zeros((n, n))];

        for s in 0..2 {
            let no = self.nocc[s];
            gamma[s] = self.c[s].t().dot(&phi_c[s]);
            for p in 0..n {
                x[s][[p, p]] += phi_eps[s][p];
                y[s][[p, p]] += -phi_eps[s][p] * self.eps[s][p] - 0.5 * gamma[s][[p, p]];
                for q in 0..n {
                    if p == q {
                        continue;
                    }
                    if (p < no) != (q < no) {
                        if q < no {
                            y[s][[q, p]] += -gamma[s][[q, p]];
                        }
                        continue;
                    }
                    let g_sym = 0.5 * (gamma[s][[q, p]] + gamma[s][[p, q]]);
                    let g_anti = 0.5 * (gamma[s][[q, p]] - gamma[s][[p, q]]);
                    y[s][[q, p]] += -0.5 * g_sym;
                    if !ClosedShellOrbitalResponse::<crate::xtb::gxtb::GxtbFockResponse<'_>>::is_degenerate(
                        &degenerate[s],
                        p,
                        q,
                    ) && g_anti.abs() > 1e-14
                    {
                        let denom = self.eps[s][p] - self.eps[s][q];
                        x[s][[q, p]] += g_anti / denom;
                        y[s][[q, p]] += -0.5 * g_anti * (self.eps[s][p] + self.eps[s][q]) / denom;
                    }
                }
            }
            let x_sym = symmetrize(&x[s]);
            d_x[s] = self.c[s].dot(&x_sym).dot(&self.c[s].t());
            if let Some(pf) = phi_fock {
                d_x[s] = &d_x[s] + &symmetrize(&pf[s]);
            }
        }

        let jx = self.jvp(&d_x)?;
        let neg_g: [Array2<Real>; 2] = std::array::from_fn(|s| {
            let no = self.nocc[s];
            let nv = n - no;
            if no == 0 || nv == 0 {
                return Array2::zeros((nv, no));
            }
            let (cv, co) = (self.cv(s), self.co(s));
            let jx_vo = cv.t().dot(&jx[s]).dot(&co);
            let mut g_s = Array2::<Real>::zeros((nv, no));
            for a in 0..nv {
                for i in 0..no {
                    g_s[[a, i]] =
                        -((gamma[s][[no + a, i]] - gamma[s][[i, no + a]]) + 2.0 * jx_vo[[a, i]]);
                }
            }
            g_s
        });

        let (z, iterations, residual) = self.solve_a(&neg_g, options)?;
        let h_z = self.d_density_ov(&z);
        // For occupation 1 per spin orbital, d_density_ov(z)[s] = C_v z C_o^T + C_o z^T C_v^T = 2 sym(C_v z C_o^T),
        // so D_{F, s} = D_{X, s} + 0.5 * h_z[s] = D_{X, s} + sym(C_v z C_o^T).
        let fock_density: [Array2<Real>; 2] =
            std::array::from_fn(|s| &d_x[s] + &(&h_z[s] * 0.5));
        let j_tot = self.jvp(&fock_density)?;
        let mut spin_overlap_density = [Array2::<Real>::zeros((n, n)), Array2::<Real>::zeros((n, n))];
        for s in 0..2 {
            let no = self.nocc[s];
            let nv = n - no;
            if no > 0 {
                let co = self.co(s);
                let j_tot_oo = co.t().dot(&j_tot[s]).dot(&co);
                for i in 0..no {
                    for j in 0..no {
                        y[s][[i, j]] += -j_tot_oo[[i, j]];
                    }
                }
            }
            for a in 0..nv {
                for i in 0..no {
                    y[s][[no + a, i]] += -z[s][[a, i]] * self.eps[s][i];
                }
            }
            spin_overlap_density[s] = self.c[s].dot(&symmetrize(&y[s])).dot(&self.c[s].t());
        }
        let mut overlap_density = &spin_overlap_density[0] + &spin_overlap_density[1];
        if let Some(ps) = phi_overlap {
            overlap_density = &overlap_density + &symmetrize(ps);
        }
        Ok(UnrestrictedOrbitalAdjoint {
            fock_density,
            overlap_density,
            spin_overlap_density,
            degenerate_pairs: degenerate,
            iterations,
            residual,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Toy self-consistent model with an explicit nonlinear F[P] and parametric S(x).
    /// F[P] = H + G.(P) (linear mean-field via a fixed symmetric 4-index-like map)
    ///        + 0.3 * diag(P_ii^2) (nonlinearity) ; S(x) = S0 + x Sx.
    struct Toy {
        h: Array2<Real>,
        g: Array2<Real>, // n^2 x n^2 flattened symmetric coupling
        nl: Real,
    }

    impl Toy {
        fn fock(&self, p: &Array2<Real>, hx: &Array2<Real>) -> Array2<Real> {
            let n = p.nrows();
            let flat = p.iter().copied().collect::<Vec<_>>();
            let mut v = Array2::<Real>::zeros((n, n));
            for mu in 0..n {
                for nu in 0..n {
                    for k in 0..n * n {
                        v[[mu, nu]] += self.g[[mu * n + nu, k]] * flat[k];
                    }
                }
            }
            let mut f = self.h.clone() + hx + (&v + &v.t()) * 0.5;
            for mu in 0..n {
                f[[mu, mu]] += self.nl * p[[mu, mu]] * p[[mu, mu]];
            }
            f
        }
        fn jvp(&self, p: &Array2<Real>, d: &Array2<Real>) -> Array2<Real> {
            let n = p.nrows();
            let flat = d.iter().copied().collect::<Vec<_>>();
            let mut v = Array2::<Real>::zeros((n, n));
            for mu in 0..n {
                for nu in 0..n {
                    for k in 0..n * n {
                        v[[mu, nu]] += self.g[[mu * n + nu, k]] * flat[k];
                    }
                }
            }
            let mut f = (&v + &v.t()) * 0.5;
            for mu in 0..n {
                f[[mu, mu]] += 2.0 * self.nl * p[[mu, mu]] * d[[mu, mu]];
            }
            f
        }
    }

    struct ToyJac<'a> {
        toy: &'a Toy,
        p: Array2<Real>,
    }
    impl FockJacobian for ToyJac<'_> {
        fn apply_jacobian(&mut self, d: &Array2<Real>) -> Result<Array2<Real>> {
            Ok(self.toy.jvp(&self.p, d))
        }
    }

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    fn sym(n: usize, seed: &mut u64, scale: f64) -> Array2<Real> {
        let mut m = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            for j in 0..=i {
                let v = lcg(seed) * scale;
                m[[i, j]] = v;
                m[[j, i]] = v;
            }
        }
        m
    }

    /// Converge the toy SCF at overlap `s`, extra one-electron term `hx`.
    fn scf(toy: &Toy, s: &Array2<Real>, hx: &Array2<Real>, nocc: usize) -> (Array2<Real>, Array2<Real>, Array1<Real>, Array2<Real>) {
        let n = s.nrows();
        let mut p = Array2::<Real>::zeros((n, n));
        for _ in 0..500 {
            let f = toy.fock(&p, hx);
            let (eps, c) = generalized_eigh(&f, s).unwrap();
            let co = c.slice(s![.., ..nocc]).to_owned();
            let pn = co.dot(&co.t()) * 2.0;
            let diff = (&pn - &p).iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            p = &p * 0.5 + &pn * 0.5;
            if diff < 1e-14 {
                let f = toy.fock(&p, hx);
                let (eps, c) = generalized_eigh(&f, s).unwrap();
                return (p, f, eps, c);
            }
            let _ = (eps, c);
        }
        panic!("toy SCF did not converge");
    }

    fn setup(n: usize, nocc: usize) -> (Toy, Array2<Real>, Array2<Real>, Array2<Real>) {
        let mut seed = 12345u64;
        let mut h = sym(n, &mut seed, 1.0);
        for i in 0..n {
            h[[i, i]] += i as f64 * 0.9 - 2.0;
        }
        let mut g = Array2::<Real>::zeros((n * n, n * n));
        let raw = sym(n * n, &mut seed, 0.02);
        for a in 0..n * n {
            for b in 0..n * n {
                g[[a, b]] = raw[[a, b]];
            }
        }
        let toy = Toy { h, g, nl: 0.25 };
        let mut s0 = Array2::<Real>::eye(n);
        let off = sym(n, &mut seed, 0.15);
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    s0[[i, j]] = off[[i, j]];
                }
            }
        }
        let sx = sym(n, &mut seed, 0.3);
        let hx = sym(n, &mut seed, 0.7);
        let _ = nocc;
        (toy, s0, sx, hx)
    }

    #[test]
    fn orbital_response_satisfies_the_eigenproblem_and_adjoint_identity() {
        let (n, nocc) = (7usize, 3usize);
        let (toy, s0, sx, hx) = setup(n, nocc);
        let zero = Array2::<Real>::zeros((n, n));
        let (p0, f0, eps0, c0) = scf(&toy, &s0, &zero, nocc);
        let jac = ToyJac { toy: &toy, p: p0.clone() };
        let mut resp = ClosedShellOrbitalResponse::new(jac, &f0, &s0, nocc).unwrap();
        assert!((resp.energies() - &eps0).iter().all(|v| v.abs() < 1e-10));
        // Explicit derivatives at fixed P: F_x = hx (one-electron perturbation), S_x = sx.
        let opts = CpksOptions { degeneracy_threshold: 1e-9, ..Default::default() };
        let deriv = resp.derivative(&hx, Some(&sx), &opts).unwrap();
        // Differentiate F C = S C eps and Cᵀ S C = I in the original AO frame.
        let df = &hx + &toy.jvp(&p0, &deriv.d_density);
        let eps = Array2::from_diag(&eps0);
        let de = Array2::from_diag(&deriv.d_eps);
        let sc = s0.dot(&c0);
        let eigen_residual = df.dot(&c0) + f0.dot(&deriv.d_c)
            - (sx.dot(&c0) + s0.dot(&deriv.d_c)).dot(&eps)
            - sc.dot(&de);
        let metric_term = deriv.d_c.t().dot(&sc);
        let metric_residual = &metric_term + &metric_term.t() + c0.t().dot(&sx).dot(&c0);
        assert!(eigen_residual.iter().all(|x| x.abs() < 1e-9));
        assert!(metric_residual.iter().all(|x| x.abs() < 1e-10));

        // Adjoint identity against the direct derivative for random Phi_C, Phi_eps.
        let mut seed = 99u64;
        let phi_c = Array2::from_shape_fn((n, n), |_| lcg(&mut seed));
        let phi_eps = Array1::from_shape_fn(n, |_| lcg(&mut seed));
        let direct: f64 = (&phi_c * &deriv.d_c).sum() + (&phi_eps * &deriv.d_eps).sum();
        let adj = resp.adjoint(&phi_c, &phi_eps, &opts).unwrap();
        let contracted = (&adj.fock_density * &hx).sum() + (&adj.overlap_density * &sx).sum();
        println!("TOY adjoint direct={direct:.12e} adjoint={contracted:.12e} diff={:.3e}", (direct - contracted).abs());
        assert!((direct - contracted).abs() < 1e-10);
    }

    #[test]
    fn degenerate_orbitals_are_flagged_or_rejected() {
        let n = 4;
        let mut h = Array2::<Real>::zeros((n, n));
        h[[0, 0]] = -2.0;
        h[[1, 1]] = -1.0;
        h[[2, 2]] = 1.0;
        h[[3, 3]] = 1.0; // exactly degenerate virtual pair
        let toy = Toy { h, g: Array2::zeros((n * n, n * n)), nl: 0.0 };
        let s = Array2::<Real>::eye(n);
        let zero = Array2::<Real>::zeros((n, n));
        let (p, f, _, _) = scf(&toy, &s, &zero, 2);
        let make = || ClosedShellOrbitalResponse::new(ToyJac { toy: &toy, p: p.clone() }, &f, &s, 2).unwrap();
        let mut fx = Array2::<Real>::zeros((n, n));
        fx[[0, 2]] = 0.1;
        fx[[2, 0]] = 0.1;
        fx[[2, 3]] = 0.05;
        fx[[3, 2]] = 0.05;
        assert!(make().derivative(&fx, None, &CpksOptions::default()).is_err());
        let flagged = CpksOptions { degenerate_policy: DegeneratePolicy::Flag, ..Default::default() };
        let d = make().derivative(&fx, None, &flagged).unwrap();
        assert_eq!(d.degenerate_pairs, vec![(2, 3)]);
    }
}
