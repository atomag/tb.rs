//! Exact third derivatives of the local D3 energy. Leaves are Cartesian positions.
#[derive(Clone, Copy)]
enum Op {
    Leaf,
    Linear(usize, f64, usize, f64),
    Product(usize, usize),
    Unary(usize, [f64; 3]),
    Binary(usize, usize, [f64; 9]),
}
pub(super) struct Tape {
    nodes: Vec<Op>,
    values: Vec<f64>,
    pub leaves: usize,
}
impl Tape {
    pub fn bytes_per_node() -> usize {
        size_of::<Op>() + size_of::<f64>()
    }
    pub fn new(values: Vec<f64>) -> Self {
        let leaves = values.len();
        Self {
            nodes: vec![Op::Leaf; leaves],
            values,
            leaves,
        }
    }
    pub fn val(&self, i: usize) -> f64 {
        self.values[i]
    }
    fn push(&mut self, op: Op, val: f64) -> usize {
        let i = self.nodes.len();
        self.nodes.push(op);
        self.values.push(val);
        i
    }
    pub fn linear(&mut self, a: usize, x: f64, b: usize, y: f64, c: f64) -> usize {
        self.push(
            Op::Linear(a, x, b, y),
            x * self.val(a) + y * self.val(b) + c,
        )
    }
    pub fn offset(&mut self, a: usize, x: f64, c: f64) -> usize {
        self.linear(a, x, a, 0., c)
    }
    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        self.push(Op::Product(a, b), self.val(a) * self.val(b))
    }
    pub fn binary(&mut self, a: usize, b: usize, der: [f64; 10]) -> usize {
        self.push(Op::Binary(a, b, der[1..].try_into().unwrap()), der[0])
    }
    pub fn exp(&mut self, a: usize) -> usize {
        let v = self.val(a).exp();
        self.push(Op::Unary(a, [v; 3]), v)
    }
    pub fn pow(&mut self, a: usize, p: f64) -> usize {
        let x = self.val(a);
        let v = x.powf(p);
        let d = p * v / x;
        let d2 = (p - 1.) * d / x;
        self.push(Op::Unary(a, [d, d2, (p - 2.) * d2 / x]), v)
    }
    pub fn derivatives(&self, output: usize) -> Derivatives<'_> {
        let n = self.nodes.len();
        let mut adj = vec![0.; n];
        adj[output] = 1.;
        for i in (self.leaves..n).rev() {
            let l = adj[i];
            match self.nodes[i] {
                Op::Linear(a, x, b, y) => {
                    adj[a] += l * x;
                    adj[b] += l * y;
                }
                Op::Product(a, b) => {
                    adj[a] += l * self.val(b);
                    adj[b] += l * self.val(a);
                }
                Op::Binary(a, b, d) => {
                    adj[a] += l * d[0];
                    adj[b] += l * d[1];
                }
                Op::Unary(a, d) => adj[a] += l * d[0],
                Op::Leaf => unreachable!(),
            }
        }
        Derivatives { t: self, adj }
    }
}
pub(super) struct Direction {
    f: Vec<f64>,
    a: Vec<f64>,
}
pub(super) struct Derivatives<'a> {
    t: &'a Tape,
    adj: Vec<f64>,
}
impl Derivatives<'_> {
    pub fn direction(&self, seed: usize) -> Direction {
        let t = self.t;
        let n = t.nodes.len();
        let mut f = vec![0.; n];
        let mut a = vec![0.; n];
        f[seed] = 1.;
        for i in t.leaves..n {
            f[i] = match t.nodes[i] {
                Op::Linear(j, x, k, y) => x * f[j] + y * f[k],
                Op::Product(j, k) => t.val(j) * f[k] + t.val(k) * f[j],
                Op::Binary(j, k, d) => d[0] * f[j] + d[1] * f[k],
                Op::Unary(j, d) => d[0] * f[j],
                Op::Leaf => unreachable!(),
            };
        }
        for i in (t.leaves..n).rev() {
            let v = a[i];
            let l = self.adj[i];
            match t.nodes[i] {
                Op::Linear(j, x, k, y) => {
                    a[j] += x * v;
                    a[k] += y * v;
                }
                Op::Product(j, k) => {
                    a[j] += v * t.val(k) + l * f[k];
                    a[k] += v * t.val(j) + l * f[j];
                }
                Op::Binary(j, k, d) => {
                    a[j] += v * d[0] + l * (d[2] * f[j] + d[3] * f[k]);
                    a[k] += v * d[1] + l * (d[3] * f[j] + d[4] * f[k]);
                }
                Op::Unary(j, d) => a[j] += v * d[0] + l * d[1] * f[j],
                Op::Leaf => unreachable!(),
            }
        }
        Direction { f, a }
    }
    /// Differentiate one reverse Hessian action in a second independent direction.
    pub fn column(&self, v: &Direction, w: &Direction, f: &mut [f64], a: &mut [f64]) {
        let t = self.t;
        f[..t.leaves].fill(0.);
        a.fill(0.);
        for i in t.leaves..t.nodes.len() {
            f[i] = match t.nodes[i] {
                Op::Linear(j, x, k, y) => x * f[j] + y * f[k],
                Op::Product(j, k) => {
                    t.val(j) * f[k] + t.val(k) * f[j] + v.f[j] * w.f[k] + v.f[k] * w.f[j]
                }
                Op::Binary(j, k, d) => {
                    d[0] * f[j]
                        + d[1] * f[k]
                        + d[2] * v.f[j] * w.f[j]
                        + d[3] * (v.f[j] * w.f[k] + v.f[k] * w.f[j])
                        + d[4] * v.f[k] * w.f[k]
                }
                Op::Unary(j, d) => d[0] * f[j] + d[1] * v.f[j] * w.f[j],
                Op::Leaf => unreachable!(),
            };
        }
        for i in (t.leaves..t.nodes.len()).rev() {
            let z = a[i];
            let l = self.adj[i];
            match t.nodes[i] {
                Op::Linear(j, x, k, y) => {
                    a[j] += x * z;
                    a[k] += y * z;
                }
                Op::Product(j, k) => {
                    a[j] += z * t.val(k) + v.a[i] * w.f[k] + w.a[i] * v.f[k] + l * f[k];
                    a[k] += z * t.val(j) + v.a[i] * w.f[j] + w.a[i] * v.f[j] + l * f[j];
                }
                Op::Binary(j, k, d) => {
                    let (vj, vk, wj, wk) = (v.f[j], v.f[k], w.f[j], w.f[k]);
                    let (jj, jk, kk) = (vj * wj, vj * wk + vk * wj, vk * wk);
                    a[j] += z * d[0]
                        + v.a[i] * (d[2] * wj + d[3] * wk)
                        + w.a[i] * (d[2] * vj + d[3] * vk)
                        + l * (d[2] * f[j] + d[3] * f[k] + d[5] * jj + d[6] * jk + d[7] * kk);
                    a[k] += z * d[1]
                        + v.a[i] * (d[3] * wj + d[4] * wk)
                        + w.a[i] * (d[3] * vj + d[4] * vk)
                        + l * (d[3] * f[j] + d[4] * f[k] + d[6] * jj + d[7] * jk + d[8] * kk);
                }
                Op::Unary(j, d) => {
                    a[j] += z * d[0]
                        + d[1] * (v.a[i] * w.f[j] + w.a[i] * v.f[j] + l * f[j])
                        + l * d[2] * v.f[j] * w.f[j]
                }
                Op::Leaf => unreachable!(),
            }
        }
    }
    pub fn workspace(&self) -> Vec<f64> {
        vec![0.; self.adj.len()]
    }
}
