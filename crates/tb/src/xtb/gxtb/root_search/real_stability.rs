//! Explicit all-orbital real stability search. No work is added to primary SCF.
//!
//! For P=C f C^T and C(t)=C exp(t K), dP=C[K,f]C^T and
//! d(C^T F C)=C^T dF C + [C^T F C,K]. The orbital gradient is
//! g_ij=2(f_i-f_j)(C^T F C)_ji. This retains the moving-frame/gap term
//! and the actual fractional occupations. See PySCF scf.stability and
//! soscf.newton_ah (Seeger/Pople, JCP 66, 3045, DOI:10.1063/1.434318).
//! The matrix-free operator includes all unequal-occupation directions. A
//! positive Ritz value never proves global stability. Negative directions
//! require independent, particle-conserving scalar-energy stencils.
use super::*;
use crate::xtb::gxtb::CpuDensityRequest;
use nalgebra::DMatrix;
use ndarray::{Array1, Array2};

/// Explicit variational space; particle counts are fixed in both choices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuRealStabilitySpace {
    /// Preserve the number of independently optimized spin channels.
    ExistingSpin,
    /// Expand a balanced restricted state to independent alpha/beta channels.
    Unrestricted,
}

/// Evidence from an explicitly requested real-orbital search.
/// None of these variants certifies a global electronic ground state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CpuRealStabilityStatus {
    /// No stability search has been executed on this retained root.
    #[default]
    NotAssessed,
    /// A negative direction passed independent scalar-energy stencils.
    NegativeModeConfirmed,
    /// The bounded Ritz search has an unresolved residual or near-zero mode.
    Inconclusive,
    /// The converged Ritz search found no negative direction within its scope.
    /// Complex/noncollinear variations and other roots remain untested.
    NoNegativeModeResolved,
}

/// Bounded, explicit stability work. No material-specific thresholds are used.
#[derive(Clone, Copy, Debug)]
pub struct CpuRealStabilityOptions {
    /// Allowed spin variations.
    pub space: CpuRealStabilitySpace,
    /// Maximum Hessian-vector products, including the final step-size check.
    pub max_products: usize,
    /// Central-difference step for the full physical Fock response.
    pub response_step: f64,
    /// Absolute Ritz residual target, in Hartree per squared radian.
    pub residual_tolerance: f64,
    /// Explicit energy-monotone orbital preconditioning steps after a negative
    /// mode, before ordinary SCF. Zero disables this optional work.
    pub max_descent_steps: usize,
}
impl Default for CpuRealStabilityOptions {
    fn default() -> Self {
        Self { space: CpuRealStabilitySpace::Unrestricted, max_products: 40,
            response_step: 1e-3, residual_tolerance: 1e-6, max_descent_steps: 0 }
    }
}

/// Numerical evidence, deliberately separate from a stationary-root certificate.
#[derive(Clone, Debug)]
pub struct CpuRealStabilityReport {
    /// Frozen center energy in Hartree.
    pub center_energy: f64,
    /// Number of all allowed real unequal-occupation rotations.
    pub dimension: usize,
    /// Actual matrix-free response products.
    pub products: usize,
    /// Full-Fock evaluations, excluding energy-only stencils.
    pub fock_evaluations: usize,
    /// Lowest Ritz curvature, in Hartree per squared radian.
    pub lowest_curvature: f64,
    /// Residual of the returned Ritz vector against the physical operator.
    pub residual: f64,
    /// Difference between the final response at h and h/2, same vector.
    pub response_step_error: f64,
    /// Scalar-energy second differences at 0.01 and 0.005 radian.
    pub scalar_curvatures: [f64; 2],
    /// True only for a negative mode corroborated by scalar energies.
    pub negative_mode_confirmed: bool,
    /// Whether the physical Ritz residual meets the requested search tolerance.
    pub ritz_converged: bool,
    /// Conservative classification, distinct from stationarity and global stability.
    pub status: CpuRealStabilityStatus,
    /// Best explicit orbital-rotation seed energy, before any new SCF solve.
    pub seed_energy: Option<f64>,
    /// Initial and accepted preconditioning energies. Each appended step must
    /// lower the complete energy; these are never admitted as SCF results.
    pub descent_energies: Vec<f64>,
    /// Overlap of normalized alpha and beta rotation vectors when comparable.
    /// Values near -1 identify opposite-spin modes; +1 identifies charge modes.
    pub spin_mode_overlap: Option<f64>,
    /// Always false: this finite search omits complex/noncollinear directions.
    pub global_stability_certified: bool,
}

/// Stability result and optional, separately qualified zero-temperature recovery.
#[derive(Debug)]
pub struct CpuRealStabilityTrial {
    /// All response and independent scalar checks.
    pub stability: CpuRealStabilityReport,
    /// Absent when no corroborated negative mode gives a lower-energy seed,
    /// or when explicitly requested Newton polishing exhausts its work budget.
    pub selection: Option<CpuRootTrialReport>,
    /// Present only for the explicit negative-mode-to-Newton recovery route.
    /// Optimizer convergence never replaces the final SCF/restart certificate.
    pub orbital_recovery: Option<CpuOrbitalRecoveryTrial>,
}

#[derive(Clone, Copy)]
struct Direction { spin: usize, i: usize, j: usize, df: f64 }
struct Frame {
    c: Vec<Array2<f64>>,
    f: Vec<Array1<f64>>,
    p: Vec<Array2<f64>>,
    fm: Vec<Array2<f64>>,
    directions: Vec<Direction>,
}
fn fail(message: &str) -> Error { Error::Numerical(message.into()) }
fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x,y)|x*y).sum() }
fn norm(a: &[f64]) -> f64 { dot(a,a).sqrt() }

impl Frame {
    fn new(c: Vec<Array2<f64>>, f: Vec<Array1<f64>>, p: Vec<Array2<f64>>,
           overlap: &Array2<f64>, fock: &[Array2<f64>]) -> Result<Self> {
        let frame=Self::from_slater(c,f,p,overlap,fock)?;
        if frame.directions.iter().any(|d|
            (2.0*d.df*frame.fm[d.spin][[d.j,d.i]]).abs()>2e-7) {
            return Err(fail("orbital-stability center is not stationary"));
        }
        Ok(frame)
    }
    // Optimization needs a valid variational determinant, not an already
    // converged stationary point. All metric/representation guards are shared.
    fn from_slater(c: Vec<Array2<f64>>, f: Vec<Array1<f64>>, p: Vec<Array2<f64>>,
           overlap: &Array2<f64>, fock: &[Array2<f64>]) -> Result<Self> {
        let n=overlap.nrows(); let spins=c.len();
        if n==0 || overlap.dim()!=(n,n) || overlap.iter().any(|x|!x.is_finite()) || !matches!(spins,1|2)
            || f.len()!=spins || p.len()!=spins || fock.len()!=spins {
            return Err(fail("invalid orbital-stability frame layout"));
        }
        let mut directions=Vec::new(); let mut fm=Vec::new();
        for spin in 0..spins {
            if c[spin].dim()!=(n,n) || p[spin].dim()!=(n,n) || fock[spin].dim()!=(n,n)
                || f[spin].len()!=n || c[spin].iter().chain(p[spin].iter()).chain(fock[spin].iter())
                    .chain(f[spin].iter()).any(|v|!v.is_finite())
                || f[spin].iter().any(|v|*v<0.0 || *v>if spins==1 {2.0}else{1.0}) {
                return Err(fail("nonfinite or invalid orbital-stability channels"));
            }
            let metric=c[spin].t().dot(overlap).dot(&c[spin]);
            if metric.indexed_iter().any(|((i,j),v)|!v.is_finite() || (v-if i==j{1.0}else{0.0}).abs()>1e-8) {
                return Err(fail("orbital-stability coefficient metric failed"));
            }
            let mut cf=c[spin].clone();
            for (mut col,&occ) in cf.columns_mut().into_iter().zip(&f[spin]) {col*=occ;}
            let represented=cf.dot(&c[spin].t());
            if represented.iter().zip(&p[spin]).any(|(x,y)|(x-y).abs()>1e-8) {
                return Err(fail("orbital-stability density is not represented by its native occupations"));
            }
            let mo=c[spin].t().dot(&fock[spin]).dot(&c[spin]);
            for i in 0..n {for j in i+1..n {
                let df=f[spin][i]-f[spin][j];
                if df!=0.0 {
                    directions.push(Direction{spin,i,j,df});
                }
            }}
            fm.push(mo);
        }
        if directions.is_empty() {return Err(fail("orbital-stability frame has no allowed rotations"));}
        Ok(Self{c,f,p,fm,directions})
    }
    fn generators(&self, x:&[f64]) -> Result<Vec<Array2<f64>>> {
        if x.len()!=self.directions.len() || x.iter().any(|v|!v.is_finite()) {
            return Err(fail("invalid orbital-stability search vector"));
        }
        let n=self.c[0].nrows();let mut ks=vec![Array2::zeros((n,n));self.c.len()];
        for (d,&v) in self.directions.iter().zip(x) {ks[d.spin][[d.j,d.i]]=v;ks[d.spin][[d.i,d.j]]=-v;}
        Ok(ks)
    }
    fn action(&self,x:&[f64],h:f64, evaluate:&mut impl FnMut(&[Array2<f64>])->Result<Vec<Array2<f64>>>) -> Result<Vec<f64>> {
        let ks=self.generators(x)?;let mut plus=self.p.clone();let mut minus=self.p.clone();
        for spin in 0..self.c.len() {
            let mut tangent=ks[spin].clone();
            for ((i,j),v) in tangent.indexed_iter_mut() {*v*=self.f[spin][j]-self.f[spin][i];}
            let dp=self.c[spin].dot(&tangent).dot(&self.c[spin].t());
            plus[spin].scaled_add(h,&dp);minus[spin].scaled_add(-h,&dp);
        }
        let fp=evaluate(&plus)?;let fm=evaluate(&minus)?;
        if fp.len()!=self.c.len() || fm.len()!=self.c.len() {return Err(fail("missing stability Fock channel"));}
        let mut response=Vec::new();
        for spin in 0..self.c.len() {
            if fp[spin].dim()!=self.p[spin].dim() || fm[spin].dim()!=self.p[spin].dim() {return Err(fail("invalid stability Fock extent"));}
            let df=(&fp[spin]-&fm[spin])/(2.0*h);
            let moved=self.fm[spin].dot(&ks[spin])-ks[spin].dot(&self.fm[spin]);
            response.push(self.c[spin].t().dot(&df).dot(&self.c[spin])+moved);
        }
        let out:Vec<_>=self.directions.iter().map(|d|2.0*d.df*response[d.spin][[d.j,d.i]]).collect();
        if out.iter().any(|v|!v.is_finite()) {return Err(fail("nonfinite orbital Hessian action"));}
        Ok(out)
    }
    // Cayley retraction is exactly orthogonal; its first and second derivatives
    // at zero equal exp(tK). Native occupation spectra are never rounded.
    fn rotated(&self,x:&[f64],t:f64) -> Result<(Vec<Array2<f64>>,Vec<Array2<f64>>)> {
        let ks=self.generators(x)?;let n=self.c[0].nrows();let mut cs=Vec::new();let mut ps=Vec::new();
        for spin in 0..self.c.len() {
            let k=DMatrix::from_fn(n,n,|i,j|ks[spin][[i,j]]*(0.5*t));
            let id=DMatrix::<f64>::identity(n,n);
            let u=(&id-&k).lu().solve(&(&id+&k)).ok_or_else(||fail("singular Cayley rotation"))?;
            let u=Array2::from_shape_fn((n,n),|(i,j)|u[(i,j)]);
            let c=self.c[spin].dot(&u);let mut cf=c.clone();
            for (mut col,&f) in cf.columns_mut().into_iter().zip(&self.f[spin]) {col*=f;}
            ps.push(cf.dot(&c.t()));cs.push(c);
        }
        Ok((cs,ps))
    }
}
fn descending_direction(frame:&Frame)->Option<(Vec<f64>,f64)> {
    let gradient:Vec<_>=frame.directions.iter().map(|d|2.0*d.df*frame.fm[d.spin][[d.j,d.i]]).collect();
    if norm(&gradient)<1e-8 {return None;}
    let mut direction:Vec<_>=frame.directions.iter().zip(&gradient).map(|(d,g)| {
        let curvature=(2.0*d.df*(frame.fm[d.spin][[d.j,d.j]]-frame.fm[d.spin][[d.i,d.i]])).abs();
        -g/curvature.max(1e-3)
    }).collect();
    let length=norm(&direction);if !length.is_finite() || length<1e-15 {return None;}
    for v in &mut direction {*v/=length;}
    let slope=dot(&gradient,&direction);
    if !slope.is_finite() || slope>=0.0 {return None;}
    Some((direction,slope))
}

fn orthogonalize(x:&mut [f64],q:&[Vec<f64>]) -> bool {
    for _ in 0..2 {for v in q {let z=dot(x,v);for (a,b) in x.iter_mut().zip(v) {*a-=z*b;}}}
    let n=norm(x);if !n.is_finite() || n<1e-12 {return false;}
    for a in x {*a/=n;} true
}
struct Ritz {value:f64, vector:Vec<f64>, residual:f64, products:usize}
// Full-space Davidson/Rayleigh-Ritz iteration on the physical Hessian action.
// A deterministic soft diagonal orbital pair improves discovery of localized
// low-curvature modes; broad charge/spin seeds still explore coupled modes.
// Incrementally update Q^T A Q, avoiding O(m k^3) repeated high-dimensional
// dot products for m~1e5 orbital rotations and a caller-funded product cap.
fn lowest_from_action(
    diagonal: &[f64],
    directions: &[Direction],
    max_products: usize,
    residual_tolerance: f64,
    apply: &mut impl FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<Ritz> {
    let m = diagonal.len();
    let limit = max_products.min(m);
    if m == 0 || directions.len() != m || limit == 0
        || diagonal.iter().any(|v| !v.is_finite())
        || !residual_tolerance.is_finite() || residual_tolerance <= 0.0
    {
        return Err(fail("invalid all-orbital Ritz action or dimension"));
    }
    let softest = (0..m)
        .min_by(|&i, &j| diagonal[i].total_cmp(&diagonal[j]))
        .expect("nonempty orbital directions");
    let mut next = vec![0.0; m];
    next[softest] = 1.0;
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(limit);
    let mut aq: Vec<Vec<f64>> = Vec::with_capacity(limit);
    let mut projected = vec![0.0; limit * limit];
    loop {
        let applied = apply(&next)?;
        if applied.len() != m || applied.iter().any(|v| !v.is_finite()) {
            return Err(fail("invalid physical Hessian action"));
        }
        q.push(next);
        aq.push(applied);
        let k = q.len();
        let last = k - 1;
        for j in 0..k {
            projected[j * limit + last] = dot(&q[j], &aq[last]);
            projected[last * limit + j] = dot(&q[last], &aq[j]);
        }
        let raw = DMatrix::from_fn(k, k, |i, j| projected[i * limit + j]);
        if (&raw - raw.transpose()).norm() > 2e-5 {
            return Err(fail("physical Hessian response is asymmetric"));
        }
        let eig = super::spectral::checked_spectrum(&((&raw + raw.transpose()) * 0.5))?;
        let rank = (0..k)
            .min_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]))
            .expect("nonempty projected Hessian");
        let value = eig.eigenvalues[rank];
        let mut vector = vec![0.0; m];
        let mut av = vec![0.0; m];
        for j in 0..k {
            let weight = eig.eigenvectors[(j, rank)];
            for i in 0..m {
                vector[i] += weight * q[j][i];
                av[i] += weight * aq[j][i];
            }
        }
        let residual: Vec<f64> = av.iter().zip(&vector).map(|(a, v)| a - value * v).collect();
        let error = norm(&residual);
        if !error.is_finite() {
            return Err(fail("nonfinite Ritz residual"));
        }
        if k >= limit {
            return Ok(Ritz { value, vector, residual: error, products: k });
        }
        let mut correction = residual;
        let mut correction_value = value;
        if k >= 3 && error < residual_tolerance {
            // A converged Ritz pair need not be the global lowest pair.
            // Keep its residual certificate, then seek a nearby unresolved
            // Ritz mode before claiming the bounded search is complete.
            // The other Ritz vectors can expose coupled negative directions
            // even when the softest diagonal coordinate is already an exact
            // eigenvector (a common early-convergence trap).
            let mut ascending: Vec<_> = (0..k).collect();
            ascending.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
            let mut unexplored = None;
            for &other in ascending.iter().skip(1).take(3) {
                let other_value = eig.eigenvalues[other];
                let mut other_residual = vec![0.0; m];
                for j in 0..k {
                    let weight = eig.eigenvectors[(j, other)];
                    for i in 0..m {
                        other_residual[i] += weight * (aq[j][i] - other_value * q[j][i]);
                    }
                }
                let other_error = norm(&other_residual);
                if !other_error.is_finite() {
                    return Err(fail("nonfinite secondary Ritz residual"));
                }
                if other_error >= residual_tolerance {
                    unexplored = Some((other_residual, other_value));
                    break;
                }
            }
            if let Some((new_residual, new_value)) = unexplored {
                correction = new_residual;
                correction_value = new_value;
            } else {
                return Ok(Ritz { value, vector, residual: error, products: k });
            }
        }
        // After the soft pair, deliberately try extended and spin-odd seeds.
        // Subsequent corrections use the lowest *unresolved* Ritz residual.
        next = if k == 1 {
            (0..m).map(|i| ((i + 1) as f64 * 1.61803398875).sin()).collect()
        } else if k == 2 {
            directions.iter().map(|d| {
                (((d.i + 1) * 17 + (d.j + 1) * 13) as f64 * 0.371).sin()
                    * if d.spin == 1 { -1.0 } else { 1.0 }
            }).collect()
        } else {
            correction.iter().zip(diagonal).map(|(&r, &d)| {
                let den = d - correction_value;
                r / if den.abs() < 1e-4 {
                    if den < 0.0 { -1e-4 } else { 1e-4 }
                } else { den }
            }).collect()
        };
        if !orthogonalize(&mut next, &q) {
            next = correction;
            if !orthogonalize(&mut next, &q) {
                return Ok(Ritz { value, vector, residual: error, products: k });
            }
        }
    }
}

fn lowest(frame: &Frame, options: CpuRealStabilityOptions,
          evaluate: &mut impl FnMut(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>) -> Result<Ritz> {
    let diagonal: Vec<f64> = frame.directions.iter().map(|d| {
        2.0 * d.df * (frame.fm[d.spin][[d.j, d.j]] - frame.fm[d.spin][[d.i, d.i]])
    }).collect();
    lowest_from_action(
        &diagonal, &frame.directions,
        options.max_products - 1, options.residual_tolerance,
        &mut |x| frame.action(x, options.response_step, evaluate),
    )
}

impl GxtbCpuRootSearch {
    /// Probe all unequal-occupation real directions with an explicit product cap.
    /// A positive result is evidence from a Ritz search, never a stable-phase certificate.
    pub fn probe_real_stability(&mut self, options:CpuRealStabilityOptions) -> Result<CpuRealStabilityReport> {
        Ok(self.real_stability_operation(options,None,None)?.stability)
    }
    /// Follow a corroborated negative mode through a fresh protected SCF candidate.
    /// No warm energy or changed particle sector can be accepted. Ordinary root
    /// qualification and strict lower-energy selection remain the final gate.
    pub fn try_real_stability_candidate(&mut self, options:CpuRealStabilityOptions,
                                       additional_cycles:usize) -> Result<CpuRealStabilityTrial> {
        if additional_cycles<=CPU_ROOT_RESTART_CYCLES {return Err(fail("stability recovery needs a positive SCF and restart budget"));}
        self.real_stability_operation(options,Some(additional_cycles),None)
    }

    /// Follow a scalar-confirmed negative mode with full-functional Newton steps.
    ///
    /// The generated determinant, including any explicit RHF-to-UHF expansion,
    /// is polished before ordinary SCF sees it. Calling incumbent-only Newton
    /// after a rejected SCF trial would restart from the original saddle.
    /// Budgets, occupations and geometry are fixed. A failed polish leaves the
    /// retained root unchanged; successful polishing still requires the same
    /// lower-energy, physical-Fock and independent restart checks as every candidate.
    pub fn try_real_stability_newton_candidate(&mut self, options:CpuRealStabilityOptions,
        recovery:CpuOrbitalRecoveryOptions, additional_cycles:usize) -> Result<CpuRealStabilityTrial> {
        recovery.validate()?;
        if additional_cycles<=CPU_ROOT_RESTART_CYCLES {
            return Err(Error::InvalidInput("stability Newton recovery needs SCF plus eight reserved restart cycles".into()));
        }
        self.real_stability_operation(options,Some(additional_cycles),Some(recovery))
    }

    fn real_stability_operation(&mut self,options:CpuRealStabilityOptions,cycles:Option<usize>,
        recovery:Option<CpuOrbitalRecoveryOptions>) -> Result<CpuRealStabilityTrial> {
        if options.max_descent_steps>32 || !(4..=128).contains(&options.max_products) || !options.response_step.is_finite()
            || !(1e-5..=0.01).contains(&options.response_step) || !options.residual_tolerance.is_finite()
            || options.residual_tolerance<=0.0 || options.residual_tolerance>1e-3 {
            return Err(Error::InvalidInput("invalid explicit stability controls".into()));
        }
        if self.certificate.is_none() {return Err(fail("qualify the root before orbital stability analysis"));}
        let mut evaluations=0usize;
        let run=(|| -> Result<(CpuRealStabilityReport,Option<ElectronicState>)> {
            let calc=&self.current;let state=calc.state()?.ok_or_else(||fail("missing stability center"))?;
            let total=self.result.as_ref().ok_or_else(||fail("missing stability center energy"))?.total;
            let expand=options.space==CpuRealStabilitySpace::Unrestricted && state.nspin==1;
            if expand && (state.nel[0]!=state.nel[1] || state.focc[0]!=state.focc[1]) {
                return Err(fail("unrestricted stability expansion needs identical native alpha/beta populations"));
            }
            let (c,f,p)=if expand {(vec![state.coeff[0].clone();2],state.focc.clone(),vec![&state.density[0]*0.5;2])}
                else {(state.coeff.clone(),(0..state.nspin).map(|s|state.logical_occupation(s).unwrap()).collect(),state.density.clone())};
            evaluations+=1;
            let center=calc.evaluate_cpu_density(&p,&self.options,CpuDensityRequest::EnergyAndFock)?;
            if (center.total_energy-total).abs()>1e-8 {return Err(fail("spin expansion changed the center energy"));}
            let frame=Frame::new(c,f,p,calc.overlap()?,&center.fock.ok_or_else(||fail("missing center Fock"))?)?;
            let mut response=calc.cpu_density_fock_evaluator(&self.options)?;
            let mut evaluate=|p:&[Array2<f64>]| {
                evaluations+=1;
                response(p)
            };
            let ritz=lowest(&frame,options,&mut evaluate)?;
            let ah=frame.action(&ritz.vector,options.response_step*0.5,&mut evaluate)?;
            let refined=dot(&ritz.vector,&ah);let step_error=(refined-ritz.value).abs();
            let residual=norm(&ah.iter().zip(&ritz.vector).map(|(a,v)|a-refined*v).collect::<Vec<_>>());
            let mut scalar=[0.0;2];let mut both_lower=true;
            for (k,h) in [0.01,0.005].into_iter().enumerate() {
                let mut delta=[0.0;2];
                for (s,t) in [-h,h].into_iter().enumerate() {
                    let (_,p)=frame.rotated(&ritz.vector,t)?;
                    delta[s]=calc.evaluate_cpu_density(&p,&self.options,CpuDensityRequest::Energy)?.total_energy-total;
                }
                scalar[k]=(delta[0]+delta[1])/(h*h);both_lower &= delta.iter().all(|e|*e<0.0);
            }
            let scalar_step=(scalar[0]-scalar[1]).abs()/3.0;
            if (scalar[1]-refined).abs()>2e-5+4.0*scalar_step+4.0*step_error {
                return Err(fail("orbital response disagrees with independent scalar-energy curvature"));
            }
            let negative=refined< -1e-5 && scalar[1]< -1e-5 && both_lower;
            let mut seed=None;let mut best=total;
            if negative && cycles.is_some() {
                for angle in [0.1,-0.1,0.3,-0.3,1.0,-1.0,3.0,-3.0] {
                    let (c,p)=frame.rotated(&ritz.vector,angle)?;
                    let e=calc.evaluate_cpu_density(&p,&self.options,CpuDensityRequest::Energy)?;
                    if e.total_energy<best-self.options.energy_tolerance {
                        best=e.total_energy;let mut s=e.state;s.coeff=c;
                        s.emo=if expand {vec![state.emo[0].clone();2]}else{state.emo.clone()};
                        s.focc=state.focc.clone();s.nel=state.nel.clone();s.nocc=state.nocc;s.nuhf=state.nuhf;s.kt=0.0;
                        seed=Some(s);
                    }
                }
            }
            let mut descent_energies=Vec::new();
            if let Some(current)=seed.as_mut() {
                if options.max_descent_steps>0 {descent_energies.push(best);}
                for _ in 0..options.max_descent_steps {
                    evaluations+=1;
                    let evaluated=calc.evaluate_cpu_density(&current.density,&self.options,CpuDensityRequest::EnergyAndFock)?;
                    if (evaluated.total_energy-best).abs()>1e-8 {return Err(fail("orbital preconditioning energy changed on replay"));}
                    let fock=evaluated.fock.ok_or_else(||fail("missing preconditioning Fock"))?;
                    let fm=current.coeff.iter().zip(&fock).map(|(c,f)|c.t().dot(f).dot(c)).collect();
                    let moving=Frame{c:current.coeff.clone(),f:frame.f.clone(),p:current.density.clone(),
                        fm,directions:frame.directions.clone()};
                    let Some((direction,slope))=descending_direction(&moving) else {break;};
                    let mut accepted=false;
                    for backtrack in 0..8 {
                        let step=0.5_f64.powi(backtrack);
                        let (c,p)=moving.rotated(&direction,step)?;
                        let trial=calc.evaluate_cpu_density(&p,&self.options,CpuDensityRequest::Energy)?;
                        if trial.total_energy<best+1e-4*step*slope
                            && trial.total_energy<best-self.options.energy_tolerance {
                            best=trial.total_energy;let mut next=trial.state;next.coeff=c;
                            next.emo=current.emo.clone();next.focc=state.focc.clone();next.nel=state.nel.clone();
                            next.nocc=state.nocc;next.nuhf=state.nuhf;next.kt=0.0;
                            *current=next;descent_energies.push(best);accepted=true;break;
                        }
                    }
                    if !accepted {break;}
                }
            }
            let spin_mode_overlap=if expand {
                let half=ritz.vector.len()/2;
                let a=&ritz.vector[..half];let b=&ritz.vector[half..];
                let length=norm(a)*norm(b);
                if a.len()==b.len() && length>1e-15 {Some(dot(a,b)/length)}else{None}
            }else{None};
            let seed_energy=seed.as_ref().map(|_|best);
            let ritz_converged=residual.max(ritz.residual)<=options.residual_tolerance;
            let status=if negative {CpuRealStabilityStatus::NegativeModeConfirmed}
                else if !ritz_converged || refined<=options.residual_tolerance+4.0*step_error {
                    CpuRealStabilityStatus::Inconclusive
                } else {CpuRealStabilityStatus::NoNegativeModeResolved};
            Ok((CpuRealStabilityReport{center_energy:total,dimension:frame.directions.len(),products:ritz.products+1,
                fock_evaluations:evaluations,lowest_curvature:refined,residual:residual.max(ritz.residual),
                response_step_error:step_error,scalar_curvatures:scalar,negative_mode_confirmed:negative,
                seed_energy,descent_energies,spin_mode_overlap,ritz_converged,status,global_stability_certified:false},seed))
        })();
        self.work.physical_fock_checks+=evaluations;
        let (stability,seed)=match run {Ok(v)=>v,Err(e)=>{self.work.errored_operations+=1;return Err(e);}};
        if let Some(certificate)=self.certificate.as_mut() {
            // A missed mode in a later bounded search cannot erase a proven
            // negative mode on the same immutable root. A changed accepted
            // state receives a fresh NotAssessed certificate from qualify.rs.
            if certificate.real_stability!=CpuRealStabilityStatus::NegativeModeConfirmed {
                certificate.real_stability=stability.status;
            }
        }
        let mut orbital_recovery=None;
        let seed=match (seed,recovery) {
            (Some(state),Some(controls))=>{
                let mut report=CpuOrbitalRecoveryTrial::default();
                let result=orbital_recovery::orbital_seed_from_state(
                    &self.current,&self.options,state,controls,&mut report);
                self.work.physical_fock_checks+=report.fock_evaluations;
                let polished=match result {
                    Ok(seed)=>seed,
                    Err(error)=>{self.work.errored_operations+=1;return Err(error);}
                };
                orbital_recovery=Some(report);
                polished
            }
            (seed,_)=>seed,
        };
        let selection=if let (Some(s),Some(budget))=(seed,cycles) {
            let original=self.current.state()?.unwrap().nspin;
            let request=if original==1 && s.nspin==2 {CpuRootSeed::SpinExpandedRestart(s)}else{CpuRootSeed::Restart(s)};
            Some(self.try_candidate(request,None,budget)?)
        }else{None};
        Ok(CpuRealStabilityTrial{stability,selection,orbital_recovery})
    }
}

#[path = "orbital_polish.rs"]
mod orbital_polish;
#[path = "orbital_recovery.rs"]
mod orbital_recovery;
pub use orbital_recovery::{CpuOrbitalRecoveryOptions, CpuOrbitalRecoveryTrial};

#[cfg(test)]
#[path = "instability_probe.rs"]
mod instability_probe;
#[cfg(test)]
#[path = "translation_probe.rs"]
mod translation_probe;

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    #[test]
    fn matrix_free_ritz_resolves_localized_soft_orbital_without_dense_hessian() {
        let size = 64;
        let mut diagonal: Vec<f64> = (0..size).map(|i| 1.0 + i as f64 * 0.01).collect();
        diagonal[57] = 0.031;
        let directions = (0..size).map(|i| Direction { spin: i % 2, i, j: i + 1, df: 1.0 })
            .collect::<Vec<_>>();
        let mut calls = 0;
        let ritz = lowest_from_action(&diagonal, &directions, 12, 1e-10, &mut |v| {
            calls += 1;
            Ok(v.iter().zip(&diagonal).map(|(&x, &d)| x * d).collect())
        }).unwrap();
        assert!((ritz.value - 0.031).abs() < 1e-12);
        assert!(ritz.residual < 1e-10);
        assert_eq!(ritz.products, calls);
        assert!(ritz.products <= 12);
    }

    #[test]
    fn matrix_free_ritz_finds_coupled_negative_mode_above_softest_diagonal() {
        let size = 64;
        let mut diagonal = vec![1.5; size];
        diagonal[0] = 0.4;
        diagonal[55] = 1.0;
        diagonal[56] = 1.0;
        let directions = (0..size).map(|i| Direction { spin: i % 2, i, j: i + 1, df: 1.0 })
            .collect::<Vec<_>>();
        let mut calls = 0;
        let ritz = lowest_from_action(&diagonal, &directions, 32, 1e-10, &mut |v| {
            calls += 1;
            let mut y: Vec<_> = v.iter().zip(&diagonal).map(|(&x, &d)| x * d).collect();
            y[55] -= 1.8 * v[56];
            y[56] -= 1.8 * v[55];
            Ok(y)
        }).unwrap();
        assert!((ritz.value + 0.8).abs() < 1e-9, "lowest Ritz value={:.9e} residual={:.9e} products={}", ritz.value, ritz.residual, ritz.products);
        assert!(ritz.residual < 1e-8);
        assert_eq!(ritz.products, calls);
    }

    #[test]
    fn matrix_free_ritz_respects_work_cap_and_reports_unresolved_residual() {
        let size = 64;
        let diagonal: Vec<f64> = (0..size).map(|i| 0.5 + i as f64 * 0.01).collect();
        let directions = (0..size).map(|i| Direction { spin: i % 2, i, j: i + 1, df: 1.0 })
            .collect::<Vec<_>>();
        let ritz = lowest_from_action(&diagonal, &directions, 3, 1e-10, &mut |v| {
            let mut y = v.iter().zip(&diagonal).map(|(&x, &d)| x * d).collect::<Vec<_>>();
            for i in 0..size - 1 {
                y[i] += 0.08 * v[i + 1];
                y[i + 1] += 0.08 * v[i];
            }
            Ok(y)
        }).unwrap();
        assert_eq!(ritz.products, 3);
        assert!(ritz.residual > 1e-7);
    }

    #[test]
    fn moving_frame_and_native_fractional_occupations_are_retained() {
        for occ in [2.0,1.75,1e-9] {
            let f=vec![array![occ,0.0]];let p=vec![Array2::from_diag(&f[0])];
            let fock=array![[-0.3,0.0],[0.0,0.7]];
            let frame=Frame::new(vec![Array2::eye(2)],f,p.clone(),&Array2::eye(2),&[fock.clone()]).unwrap();
            let mut evaluate=|_:&[Array2<f64>]|Ok(vec![fock.clone()]);
            let h=frame.action(&[1.0],1e-3,&mut evaluate).unwrap()[0];
            assert!((h-2.0*occ).abs()<1e-12);
            let (c,d)=frame.rotated(&[1.0],0.2).unwrap();
            assert!((d[0].diag().sum()-occ).abs()<1e-14);
            assert!((c[0].t().dot(&c[0])-Array2::<f64>::eye(2)).iter().all(|x|x.abs()<1e-14));
            assert_eq!(frame.p,p);
        }
    }
    #[test]
    fn coupled_negative_spin_mode_is_found_beyond_positive_diagonals() {
        let p=Array2::from_diag(&array![1.0,0.0]);
        let frame=Frame::new(vec![Array2::eye(2);2],vec![array![1.0,0.0];2],vec![p;2],
            &Array2::eye(2),&vec![Array2::zeros((2,2));2]).unwrap();
        let mut eval=|p:&[Array2<f64>]| {
            let qa=p[0][[0,1]];let qb=p[1][[0,1]];
            Ok(vec![array![[0.0,(qa+2.0*qb)*0.5],[(qa+2.0*qb)*0.5,0.0]],
                array![[0.0,(qb+2.0*qa)*0.5],[(qb+2.0*qa)*0.5,0.0]]])
        };
        assert!((frame.action(&[1.0,0.0],1e-3,&mut eval).unwrap()[0]-1.0).abs()<1e-14);
        let r=lowest(&frame,CpuRealStabilityOptions::default(),&mut eval).unwrap();
        assert!((r.value+1.0).abs()<1e-12);assert!(r.residual<1e-12);
        let (_,d)=frame.rotated(&r.vector,0.005).unwrap();let a=d[0][[0,1]];let b=d[1][[0,1]];
        let energy=0.5*(a*a+b*b)+2.0*a*b;
        assert!(energy<0.0);assert!((2.0*energy/0.005_f64.powi(2)+1.0).abs()<3e-5);
    }
    #[test]
    fn preconditioned_gradient_step_lowers_energy_and_preserves_occupations() {
        let f=array![-0.3,0.7];let fock=Array2::from_diag(&f);
        let frame=Frame::new(vec![Array2::eye(2)],vec![array![2.0,0.0]],
            vec![Array2::from_diag(&array![2.0,0.0])],&Array2::eye(2),&[fock.clone()]).unwrap();
        let (c,p)=frame.rotated(&[1.0],0.3).unwrap();
        let moving=Frame{fm:vec![c[0].t().dot(&fock).dot(&c[0])],c,f:frame.f.clone(),p,
            directions:frame.directions.clone()};
        let (direction,slope)=descending_direction(&moving).unwrap();assert!(slope<0.0);
        let old=(&moving.p[0]*&fock).sum();let (_,new)=moving.rotated(&direction,0.05).unwrap();
        assert!((&new[0]*&fock).sum()<old);assert!((new[0].diag().sum()-2.0).abs()<1e-14);
        assert!((&new[0].dot(&new[0])-&new[0]*2.0).iter().all(|x|x.abs()<1e-14));
    }
    #[test]
    fn invalid_nonstationary_frames_fail_before_response() {
        let c=vec![Array2::eye(2)];let f=vec![array![2.0,0.0]];
        let p=vec![Array2::from_diag(&f[0])];
        assert!(Frame::new(c.clone(),f.clone(),p.clone(),&Array2::eye(2),&[array![[0.0,0.1],[0.1,0.0]]]).is_err());
        let mut broken=c;broken[0][[0,0]]=f64::NAN;
        assert!(Frame::new(broken,f,p,&Array2::eye(2),&[Array2::zeros((2,2))]).is_err());
    }
}
