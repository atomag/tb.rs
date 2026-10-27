//! Independent finite-BvK Bloch exchange oracle (SI148/153).
//! U[R,k]=exp(i k.R)/sqrt(N); matrices have two momentum indices.
//! Keeping k!=k' is essential for ordered densities and finite-q response.
//! This module has no production Fock, WS geometry, or SCF dependencies.
#![allow(dead_code)]
use nalgebra::Complex;
use ndarray::Array2;

pub type C = Complex<f64>;
pub type Blocks = Vec<Array2<C>>;

pub struct Grid {
    pub mesh: [usize; 3],
    pub cells: Vec<[usize; 3]>,
    pub aos: Vec<Vec<usize>>,
    pub phases: Array2<C>,
    pub count: usize,
    pub width: usize,
}

impl Grid {
    pub fn new(mesh: [usize; 3], aos: Vec<Vec<usize>>) -> Self {
        assert!(mesh.iter().all(|&m| m > 0));
        let count = mesh.iter().try_fold(1_usize, |a, &b| a.checked_mul(b)).unwrap();
        assert_eq!(aos.len(), count);
        let width = aos[0].len();
        assert!(width > 0 && aos.iter().all(|a| a.len() == width));
        let mut seen = vec![false; count.checked_mul(width).unwrap()];
        for &a in aos.iter().flatten() {
            assert!(a < seen.len() && !seen[a]);
            seen[a] = true;
        }
        let cells: Vec<_> = (0..mesh[0]).flat_map(|x| {
            (0..mesh[1]).flat_map(move |y| (0..mesh[2]).map(move |z| [x, y, z]))
        }).collect();
        let phases = Array2::from_shape_fn((count, count), |(r, k)| {
            let angle = std::f64::consts::TAU * (0..3).map(|a| {
                cells[r][a] as f64 * cells[k][a] as f64 / mesh[a] as f64
            }).sum::<f64>();
            C::new(angle.cos(), angle.sin()) / (count as f64).sqrt()
        });
        Self { mesh, cells, aos, phases, count, width }
    }

    pub fn difference(&self, a: usize, b: usize) -> usize {
        let d: [usize; 3] = std::array::from_fn(|i| {
            (self.cells[a][i] + self.mesh[i] - self.cells[b][i]) % self.mesh[i]
        });
        (d[0] * self.mesh[1] + d[1]) * self.mesh[2] + d[2]
    }

    fn zeros(&self) -> Blocks {
        vec![Array2::zeros((self.width, self.width)); self.count * self.count]
    }

    pub fn to_two_k(&self, real: &Array2<f64>) -> Blocks {
        let n = self.count;
        let m = self.width;
        assert_eq!(real.dim(), (n * m, n * m));
        assert!(real.iter().all(|x| x.is_finite()));
        let mut left = self.zeros();
        for k in 0..n { for t in 0..n { for r in 0..n {
            let phase = self.phases[[r, k]].conj();
            for i in 0..m { for j in 0..m {
                left[k * n + t][[i, j]] += phase * real[[self.aos[r][i], self.aos[t][j]]];
            }}
        }}}
        let mut out = self.zeros();
        for k in 0..n { for l in 0..n { for t in 0..n {
            let phase = self.phases[[t, l]];
            for i in 0..m { for j in 0..m {
                out[k * n + l][[i, j]] += left[k * n + t][[i, j]] * phase;
            }}
        }}}
        out
    }

    pub fn to_real(&self, blocks: &Blocks) -> Array2<f64> {
        self.validate(blocks);
        let n = self.count;
        let m = self.width;
        let mut left = self.zeros();
        for r in 0..n { for l in 0..n { for k in 0..n {
            let phase = self.phases[[r, k]];
            for i in 0..m { for j in 0..m {
                left[r * n + l][[i, j]] += phase * blocks[k * n + l][[i, j]];
            }}
        }}}
        let mut out = Array2::zeros((n * m, n * m));
        for r in 0..n { for t in 0..n { for i in 0..m { for j in 0..m {
            let value: C = (0..n).map(|l| {
                left[r * n + l][[i, j]] * self.phases[[t, l]].conj()
            }).sum();
            assert!(value.im.abs() < 1e-9, "two-k reconstruction has an imaginary part");
            out[[self.aos[r][i], self.aos[t][j]]] = value.re;
        }}}}
        out
    }

    pub fn validate(&self, blocks: &Blocks) {
        assert_eq!(blocks.len(), self.count * self.count);
        for block in blocks {
            assert_eq!(block.dim(), (self.width, self.width));
            assert!(block.iter().all(|x| x.re.is_finite() && x.im.is_finite()));
        }
    }

    /// Reject a projection that would discard finite-wavevector information.
    pub fn diagonal<'a>(&self, blocks: &'a Blocks, tolerance: f64) -> Result<Vec<&'a Array2<C>>, String> {
        self.validate(blocks);
        assert!(tolerance.is_finite() && tolerance >= 0.0);
        let mut out = Vec::with_capacity(self.count);
        for k in 0..self.count { for l in 0..self.count {
            let block = &blocks[k * self.count + l];
            if k == l { out.push(block); }
            else if block.iter().any(|x| x.norm() > tolerance) {
                return Err("density/operator breaks primitive translations; retain P(k,k')".into());
            }
        }}
        Ok(out)
    }

    /// Gamma(q) has no 1/N normalization. Gamma(R) is a coefficient field.
    pub fn kernel(&self, real: &Array2<f64>) -> Blocks {
        let n = self.count;
        let m = self.width;
        assert_eq!(real.dim(), (n * m, n * m));
        assert!(real.iter().all(|x| x.is_finite()));
        for r in 0..n { for t in 0..n {
            let d = self.difference(t, r);
            for i in 0..m { for j in 0..m {
                assert!((real[[self.aos[r][i], self.aos[t][j]]]
                    - real[[self.aos[0][i], self.aos[d][j]]]).abs() < 1e-10,
                    "coefficient field is not primitive-translation invariant");
            }}
        }}
        (0..n).map(|q| Array2::from_shape_fn((m, m), |(i, j)| {
            (0..n).map(|r| self.phases[[r, q]] * (n as f64).sqrt()
                * real[[self.aos[0][i], self.aos[r][j]]]).sum()
        })).collect()
    }

    /// Multiplication in real space transfers the same q to both momentum indices.
    pub fn contract(&self, gamma: &Blocks, x: &Blocks) -> Blocks {
        self.validate(x);
        assert_eq!(gamma.len(), self.count);
        let n = self.count;
        let m = self.width;
        let mut out = self.zeros();
        for k in 0..n { for l in 0..n { for q in 0..n {
            let source = &x[self.difference(k, q) * n + self.difference(l, q)];
            let target = &mut out[k * n + l];
            for i in 0..m { for j in 0..m {
                target[[i, j]] += gamma[q][[i, j]] * source[[i, j]] / n as f64;
            }}
        }}}
        out
    }

    pub fn mfx(&self, s: &Blocks, p: &Blocks, gamma: &Blocks) -> Blocks {
        self.validate(p);
        let sd = self.diagonal(s, 1e-10).expect("periodic overlap");
        let n = self.count;
        let sp: Blocks = (0..n * n).map(|a| sd[a / n].dot(&p[a])).collect();
        let ps: Blocks = (0..n * n).map(|a| p[a].dot(sd[a % n])).collect();
        let sps: Blocks = (0..n * n).map(|a| sp[a].dot(sd[a % n])).collect();
        let a = self.contract(gamma, &sp);
        let b = self.contract(gamma, &sps);
        let c = self.contract(gamma, p);
        let d = self.contract(gamma, &ps);
        (0..n * n).map(|x| {
            let left = sd[x / n];
            let right = sd[x % n];
            (a[x].dot(right) + &b[x] + left.dot(&c[x]).dot(right) + left.dot(&d[x]))
                * C::new(-0.125, 0.0)
        }).collect()
    }

    /// Finite BO scalar and its density derivative, in the spin-summed convention.
    pub fn bo(&self, s: &Blocks, p: &Blocks, coefficient: &Blocks) -> (f64, Blocks) {
        self.validate(p);
        let sd = self.diagonal(s, 1e-10).expect("periodic overlap");
        let n = self.count;
        let sp: Blocks = (0..n*n).map(|a| sd[a/n].dot(&p[a])).collect();
        let ps: Blocks = (0..n*n).map(|a| p[a].dot(sd[a%n])).collect();
        let bsp = self.contract(coefficient, &sp);
        let bps = self.contract(coefficient, &ps);
        let energy = 0.5*self.trace_pair(&sp, &bsp);
        let fock = (0..n*n).map(|a| {
            (bsp[a].dot(sd[a%n]) + sd[a/n].dot(&bps[a])) * C::new(0.5,0.0)
        }).collect();
        (energy, fock)
    }

    /// Trace pairing per primitive cell; both off-diagonal momentum sectors enter.
    pub fn trace_pair(&self, a: &Blocks, b: &Blocks) -> f64 {
        self.validate(a);
        self.validate(b);
        let n = self.count;
        let m = self.width;
        let mut sum = C::new(0.0, 0.0);
        for k in 0..n { for l in 0..n { for i in 0..m { for j in 0..m {
            sum += a[k * n + l][[i, j]] * b[l * n + k][[j, i]];
        }}}}
        assert!(sum.im.abs() < 1e-8);
        sum.re / n as f64
    }
}
