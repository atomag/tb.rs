//! Electric enthalpy of an insulating Gamma-point supercell.

use super::*;
use crate::periodic_pair::PeriodicPairList;
use ::integral::{
    fourier::fourier_pair_geometry_jet,
    math::{am::cart_components_ref, norm::shell_norm},
    Shell,
};
use mctc::io::Structure;
use nalgebra::{Complex, DMatrix};

type ComplexMatrix = Array2<Complex<f64>>;

fn check_occupation(fraction: f64) -> Result<()> {
    if !fraction.is_finite() || fraction.abs().min((1.0 - fraction).abs()) > 1e-8 {
        return Err(Error::UnsupportedProperty(format!("Gamma electric response requires spin-normalized occupations within 1e-8 of 0 or 1, found {fraction}")));
    }
    Ok(())
}

/// The tblite coefficients already include primitive normalization.
struct FourierShell {
    shell: Shell,
    rows: Vec<Vec<(usize, f64)>>,
}

impl FourierShell {
    fn new(cgto: &::integral::tblite::Cgto, center: [f64; 3]) -> Result<Self> {
        let l = cgto.angular;
        let coefficients = cgto
            .exponents
            .iter()
            .zip(&cgto.coefficients)
            .map(|(&e, &c)| c / shell_norm(e, l))
            .collect();
        let shell = Shell::new(l, center, cgto.exponents.clone(), coefficients)
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        let cart = cart_components_ref(l);
        let (powers, rotation) = ::integral::tblite::overlap::solid_harmonic_transform(l)
            .map_err(Error::InvalidInput)?;
        let rows = rotation
            .chunks_exact(cart.len())
            .map(|row| {
                row.iter()
                    .zip(&powers)
                    .filter(|(v, _)| **v != 0.0)
                    .map(|(&value, &power)| {
                        let i = cart
                            .iter()
                            .position(|&p| p == power.map(|x| x as usize))
                            .expect("Cartesian shell powers");
                        (i, value)
                    })
                    .collect()
            })
            .collect();
        Ok(Self { shell, rows })
    }

    fn value(&self, ket: &Self, block: &[Complex<f64>], i: usize, j: usize) -> Complex<f64> {
        let width = ket.shell.n_cart();
        self.rows[i]
            .iter()
            .map(|&(a, u)| {
                ket.rows[j]
                    .iter()
                    .map(|&(b, v)| block[a * width + b] * (u * v))
                    .sum::<Complex<f64>>()
            })
            .sum()
    }
}

pub(super) struct Links {
    blocks: [Option<SparseLink>; 6],
    weight: [[f64; 3]; 6],
    vectors: [[f64; 3]; 6],
    spin_links: Vec<Vec<Option<LinkFactor>>>,
    images: [Option<LinkImage>; 6],
}

struct LinkImage {
    source: usize,
    conjugate: bool,
    rows: symmetry::AoRows,
    rotation: nalgebra::Matrix3<f64>,
}

impl LinkImage {
    fn real(&self, m: &Matrix) -> Matrix {
        Matrix::from_shape_fn(m.dim(), |(i, j)| {
            symmetry::rotated_element(&self.rows, m, i, j)
        })
    }
}

struct LinkFactor {
    // Z=(M-S)C, Y=Z A^-1 and B=C A^-1, with A=CᵀMC.
    right: ComplexMatrix,
    solved: ComplexMatrix,
    inverse_columns: ComplexMatrix,
}

/// Fourier integral blocks summed over lattice images, indexed by bra AO.
struct SparseLink(Vec<Vec<(usize, Vec<Complex<f64>>)>>);

impl SparseLink {
    fn from_shells(basis: &BasisSet, blocks: BTreeMap<(usize, usize), ComplexMatrix>) -> Self {
        let mut rows = vec![Vec::new(); basis.nao];
        for ((si, sj), block) in blocks {
            for (u, row) in block.rows().into_iter().enumerate() {
                rows[basis.iao_sh[si] + u].push((basis.iao_sh[sj], row.to_vec()));
            }
        }
        Self(rows)
    }

    /// Apply the Fourier overlap to real columns. Only one strip of AO integral rows is dense.
    fn apply(&self, x: ndarray::ArrayView2<'_, f64>) -> Result<ComplexMatrix> {
        let m = self.0.len();
        let mut result = ComplexMatrix::zeros((m, x.ncols()));
        for first in (0..m).step_by(64) {
            let end = (first + 64).min(m);
            let mut re = Matrix::zeros((end - first, m));
            let mut im = Matrix::zeros(re.dim());
            for (u, blocks) in self.0[first..end].iter().enumerate() {
                for (j, values) in blocks {
                    for (v, z) in values.iter().enumerate() {
                        re[[u, j + v]] += z.re;
                        im[[u, j + v]] += z.im;
                    }
                }
            }
            let re = algebra::blas::gemm_views(re.view(), x)
                .map_err(|e| Error::Linalg(e.to_string()))?;
            let im = algebra::blas::gemm_views(im.view(), x)
                .map_err(|e| Error::Linalg(e.to_string()))?;
            ndarray::Zip::from(result.slice_mut(s![first..end, ..]))
                .and(&re)
                .and(&im)
                .for_each(|v, &r, &i| *v = Complex::new(r, i));
        }
        Ok(result)
    }
}

fn complex_product(
    a: ndarray::ArrayView2<'_, Complex<f64>>,
    b: ndarray::ArrayView2<'_, Complex<f64>>,
) -> Result<ComplexMatrix> {
    algebra::blas::zgemm_views(a, b).map_err(|e| Error::Linalg(e.to_string()))
}

/// Multiply a real AO operator by complex columns without expanding the operator.
fn real_times_complex(
    a: ndarray::ArrayView2<'_, f64>,
    b: ndarray::ArrayView2<'_, Complex<f64>>,
) -> Result<ComplexMatrix> {
    let re = algebra::blas::gemm_views(a, b.mapv(|z| z.re).view())
        .map_err(|e| Error::Linalg(e.to_string()))?;
    let im = algebra::blas::gemm_views(a, b.mapv(|z| z.im).view())
        .map_err(|e| Error::Linalg(e.to_string()))?;
    Ok(ndarray::Zip::from(&re)
        .and(&im)
        .map_collect(|&r, &i| Complex::new(r, i)))
}

/// Imaginary part of A Bᵀ. The Berry derivative uses the ordinary transpose.
fn imaginary_product(a: &ComplexMatrix, b: &ComplexMatrix) -> Result<Matrix> {
    let mut result = algebra::blas::gemm_views(a.mapv(|z| z.im).view(), b.mapv(|z| z.re).t())
        .map_err(|e| Error::Linalg(e.to_string()))?;
    algebra::blas::gemm_update_into(
        a.mapv(|z| z.re).view(),
        b.mapv(|z| z.im).t(),
        result.view_mut(),
        1.,
        1.,
    )
    .map_err(|e| Error::Linalg(e.to_string()))?;
    Ok(result)
}

impl LinkFactor {
    fn potential_columns(
        &self,
        m: &SparseLink,
        overlap: &Matrix,
        x: ndarray::ArrayView2<'_, f64>,
    ) -> Result<ComplexMatrix> {
        let mut v = m.apply(x)?;
        let sx = algebra::blas::gemm_views(overlap.view(), x)
            .map_err(|e| Error::Linalg(e.to_string()))?;
        ndarray::Zip::from(&mut v)
            .and(&sx)
            .for_each(|z, &s| z.re -= s);
        let rx = complex_product(self.right.t(), x.mapv(Complex::from).view())?;
        v -= &complex_product(self.solved.view(), rx.view())?;
        Ok(v)
    }
}

struct DerivativePanel {
    c: Matrix,
    b: ComplexMatrix,
    w: Vec<ComplexMatrix>,
    capacity: f64,
}

impl DerivativePanel {
    fn element(&self, i: usize, j: usize, component: usize) -> Complex<f64> {
        if component == 0 {
            return -self.capacity
                * self
                    .b
                    .row(i)
                    .iter()
                    .zip(self.c.row(j))
                    .map(|(&z, &v)| z * v)
                    .sum::<Complex<f64>>();
        }
        let w = &self.w[component - 1];
        -w.row(i)
            .iter()
            .zip(self.c.row(j))
            .zip(self.c.row(i).iter().zip(w.row(j)))
            .map(|((&a, &b), (&c, &d))| a * b + c * d)
            .sum::<Complex<f64>>()
    }
}

impl LinkImage {
    fn rotate_columns<T>(&self, a: &Array2<T>) -> Array2<T>
    where
        T: Copy + Default + std::ops::Mul<f64, Output = T> + std::ops::AddAssign,
    {
        Array2::from_shape_fn(a.dim(), |(i, c)| {
            let mut v = T::default();
            for &(j, r) in &self.rows[i] {
                v += a[[j, c]] * r;
            }
            v
        })
    }

    fn panel(&self, p: &DerivativePanel) -> DerivativePanel {
        let transform = |a: &ComplexMatrix| {
            let mut a = self.rotate_columns(a);
            if self.conjugate {
                a.mapv_inplace(|z| z.conj());
            }
            a
        };
        let w: Vec<_> = p.w.iter().map(transform).collect();
        DerivativePanel {
            c: self.rotate_columns(&p.c),
            b: transform(&p.b),
            capacity: p.capacity,
            w: (0..w.len())
                .map(|b| {
                    let mut out = ComplexMatrix::zeros(p.c.dim());
                    for (a, x) in w.iter().enumerate() {
                        let r = self.rotation[(b, a)];
                        if r != 0. {
                            out.scaled_add(Complex::new(r, 0.), x);
                        }
                    }
                    out
                })
                .collect(),
        }
    }
}

impl Links {
    /// A space operation permutes Fourier directions and adds a translation phase.
    pub(super) fn image(
        &self,
        op: &symmetry::Operation,
        k: usize,
    ) -> Option<(usize, bool, Complex<f64>)> {
        let image = op.rotation * nalgebra::Vector3::from(self.vectors[k]);
        for (j, target) in self.vectors.iter().enumerate() {
            if j / 3 != k / 3 {
                continue;
            }
            let v = nalgebra::Vector3::from(*target);
            for sign in [1., -1.] {
                if (image - sign * v).norm() < 1e-10 * v.norm() {
                    return Some((
                        j,
                        sign < 0.,
                        Complex::from_polar(1., -image.dot(&op.translation)),
                    ));
                }
            }
        }
        None
    }

    pub(super) fn new(structure: &Structure) -> Result<Self> {
        let cell = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("Berry polarization requires a cell".into()))?;
        // The integral engine uses exp(-iG.r). The polarization uses the positive phase.
        let vectors: [[f64; 3]; 6] = std::array::from_fn(|k| {
            std::array::from_fn(|x| -((1 + k / 3) as f64) * cell.reciprocal[(x, k % 3)])
        });
        let weight = std::array::from_fn(|k| {
            std::array::from_fn(|x| {
                cell.vectors[(x, k % 3)] / (2.0 * std::f64::consts::PI)
                    * if k < 3 { 4.0 / 3.0 } else { -1.0 / 6.0 }
            })
        });
        Ok(Self {
            blocks: std::array::from_fn(|_| None),
            weight,
            vectors,
            spin_links: Vec::new(),
            images: std::array::from_fn(|_| None),
        })
    }

    fn shell_pairs(
        structure: &Structure,
        basis: &BasisSet,
        mut emit: impl FnMut(usize, usize, [f64; 3], &FourierShell, &FourierShell) -> Result<()>,
    ) -> Result<()> {
        let shells = (0..basis.nsh)
            .map(|s| {
                FourierShell::new(
                    basis.shell_cgto(s)?,
                    structure.positions[basis.sh2at[s]].into(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let pairs = PeriodicPairList::new(structure, basis.realspace_cutoff(None))?;
        for pair in pairs.pairs() {
            let (i, j) = (pair.iat, pair.jat);
            let translation = pair.cartesian_translation(structure);
            let r2 = pair.displacement(structure).iter().map(|r| r * r).sum();
            for si in basis.ish_at[i]..basis.ish_at[i] + basis.nsh_at[i] {
                for sj in basis.ish_at[j]..basis.ish_at[j] + basis.nsh_at[j] {
                    if crate::integral::overlap::cgto_pair_screened(
                        basis.shell_cgto(si)?,
                        basis.shell_cgto(sj)?,
                        r2,
                        basis.intcut,
                    ) {
                        continue;
                    }
                    emit(si, sj, translation, &shells[si], &shells[sj])?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn operators<const N: usize>(
        &mut self,
        spins: &[SpinOrbitals; N],
        overlap: &Matrix,
        derivatives: bool,
        group: &symmetry::ResponseGroup,
        basis: &BasisSet,
        structure: &Structure,
    ) -> Result<Vec<[Matrix; 3]>> {
        for k in 0..6 {
            if self.images[k].is_some() {
                continue;
            }
            for op in &group.ops {
                let Some((j, conjugate, phase)) = self.image(op, k) else {
                    continue;
                };
                // The factors of M-S transform directly when the translation phase is one.
                if j <= k
                    || self.images[j].is_some()
                    || (phase - Complex::new(1., 0.)).norm() > 1e-12
                {
                    continue;
                }
                self.images[j] = Some(LinkImage {
                    source: k,
                    conjugate,
                    rotation: op.rotation,
                    rows: op.ao_rows(basis)?.expect("certified link operation"),
                });
            }
        }
        self.prepare_blocks(structure, basis)?;
        let result = spins
            .iter()
            .map(|s| self.field(s, overlap, derivatives))
            .collect();
        result
    }

    fn prepare_blocks(&mut self, structure: &Structure, basis: &BasisSet) -> Result<()> {
        let representatives: Vec<_> = (0..6).filter(|&k| self.images[k].is_none()).collect();
        let vectors: Vec<_> = representatives.iter().map(|&k| self.vectors[k]).collect();
        let mut blocks = vec![BTreeMap::<(usize, usize), ComplexMatrix>::new(); vectors.len()];
        Self::shell_pairs(structure, basis, |si, sj, t, a, b| {
            let jets =
                fourier_pair_geometry_jet(&a.shell, &b.shell, t, &vectors, false, basis.intcut)
                    .map_err(Error::InvalidInput)?;
            let size = a.shell.n_cart() * b.shell.n_cart();
            for (map, raw) in blocks.iter_mut().zip(jets[0].chunks_exact(size)) {
                let dim = (a.rows.len(), b.rows.len());
                let value = ComplexMatrix::from_shape_fn(dim, |(u, v)| a.value(b, raw, u, v));
                *map.entry((si, sj))
                    .or_insert_with(|| ComplexMatrix::zeros(dim)) += &value;
                if basis.sh2at[si] != basis.sh2at[sj] {
                    *map.entry((sj, si))
                        .or_insert_with(|| ComplexMatrix::zeros((dim.1, dim.0))) += &value.t();
                }
            }
            Ok(())
        })?;
        for (k, map) in representatives.into_iter().zip(blocks) {
            self.blocks[k] = Some(SparseLink::from_shells(basis, map));
        }
        Ok(())
    }

    fn field(
        &mut self,
        spin: &SpinOrbitals,
        overlap: &Matrix,
        derivatives: bool,
    ) -> Result<[Matrix; 3]> {
        for &f in &spin.occupation {
            check_occupation(f / spin.capacity)?;
        }
        let nocc = spin
            .occupation
            .iter()
            .take_while(|&&f| f / spin.capacity > 0.5)
            .count();
        if nocc > 0 && nocc < spin.energies.len() && spin.energies[nocc] <= spin.energies[nocc - 1]
        {
            return Err(Error::UnsupportedProperty(
                "Gamma electric response requires an insulating gap".into(),
            ));
        }
        let c = spin.coefficients.slice(s![.., ..nocc]);
        let sc = algebra::blas::gemm_views(overlap.view(), c)
            .map_err(|e| Error::Linalg(e.to_string()))?;
        let mut field = std::array::from_fn(|_| Matrix::zeros(overlap.dim()));
        let mut factors: Vec<_> = (0..6).map(|_| None).collect();
        for (k, block) in self.blocks.iter().enumerate() {
            let Some(m) = block else { continue };
            let mut right = m.apply(c)?;
            let link = real_times_complex(c.t(), right.view())?;
            ndarray::Zip::from(&mut right)
                .and(&sc)
                .for_each(|z, &s| z.re -= s);
            let inverse = DMatrix::from_fn(nocc, nocc, |i, j| link[[i, j]])
                .lu()
                .try_inverse()
                .ok_or_else(|| Error::Numerical("singular occupied Resta link".into()))?;
            let inverse = ComplexMatrix::from_shape_fn((nocc, nocc), |(i, j)| inverse[(i, j)]);
            let norm = |a: &ComplexMatrix| {
                a.rows()
                    .into_iter()
                    .map(|r| r.iter().map(|v| v.norm()).sum::<f64>())
                    .fold(0., f64::max)
            };
            if norm(&link) * norm(&inverse) * nocc as f64 * f64::EPSILON >= 1. {
                return Err(Error::Numerical(
                    "occupied Resta link is singular at working precision".into(),
                ));
            }
            let solved = complex_product(right.view(), inverse.view())?;
            let mut im = -imaginary_product(&solved, &right)?;
            for (i, row) in m.0.iter().enumerate() {
                for (j, values) in row {
                    for (v, z) in values.iter().enumerate() {
                        im[[i, j + v]] += z.im;
                    }
                }
            }
            for (f, w) in field.iter_mut().zip(self.weight[k]) {
                f.scaled_add(w, &im);
            }
            for (j, g) in self.images.iter().enumerate() {
                if let Some(g) = g.as_ref().filter(|g| g.source == k) {
                    let mapped = g.real(&im);
                    let sign = if g.conjugate { -1. } else { 1. };
                    for (f, w) in field.iter_mut().zip(self.weight[j]) {
                        f.scaled_add(w * sign, &mapped);
                    }
                }
            }
            if derivatives {
                factors[k] = Some(LinkFactor {
                    right,
                    solved,
                    inverse_columns: real_times_complex(c, inverse.view())?,
                });
            }
        }
        self.spin_links.push(factors);
        Ok(field)
    }

    /// Differentiate the electric operators at fixed AO densities.
    pub(super) fn derivatives<const N: usize>(
        mut self,
        structure: &Structure,
        basis: &BasisSet,
        moving: &crate::xtb::qvszp::MolecularBasisDerivatives,
        metric: &crate::xtb::qvszp::MetricTangents,
        spins: &[SpinOrbitals; N],
        weights: Option<&mut crate::xtb::gxtb::calculation::RamanWeights>,
        ionic: &[f64],
        overlap: &Matrix,
        fields: &Matrix,
        ranges: &[std::ops::Range<usize>],
    ) -> Result<(Matrix, Option<[[Matrix; N]; 6]>, [[[f64; 3]; 3]; 3])> {
        let n = structure.natoms;
        let m = basis.nao;
        let mut orbital: Option<[[Matrix; N]; 6]> = weights
            .as_ref()
            .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros((m, m)))));
        let mut panels: Vec<Vec<DerivativePanel>> = (0..6).map(|_| Vec::with_capacity(N)).collect();
        let mut triple = [[[0.; 3]; 3]; 3];
        for (s, spin) in spins.iter().enumerate() {
            for k in 0..6 {
                if let Some(g) = &self.images[k] {
                    let mapped = g.panel(&panels[g.source][s]);
                    panels[k].push(mapped);
                    continue;
                }
                let factor = self.spin_links[s][k].take().expect("representative link");
                let nocc = factor.solved.ncols();
                let c = spin.coefficients.slice(s![.., ..nocc]).to_owned();
                let mut w = Vec::new();
                if let (Some(weights), Some(orbital)) = (weights.as_deref(), orbital.as_mut()) {
                    let block = self.blocks[k]
                        .as_ref()
                        .expect("representative Fourier integrals");
                    for b in 0..3 {
                        let p = &weights.states[b].density[s];
                        let py = real_times_complex(p.view(), factor.solved.view())?;
                        let small = complex_product(factor.solved.t(), py.view())?;
                        let mut correction = real_times_complex(c.view(), small.view())?;
                        correction.mapv_inplace(|v| 0.5 * v);
                        w.push(py - correction);

                        // A field density has the exact decomposition C Xᵀ+X Cᵀ.
                        // Tile the active first MO indices, including finite-temperature diagonal terms.
                        let amplitudes = fields.slice(s![ranges[s].clone(), b]);
                        let density_mo = spin.response_density_mo(amplitudes);
                        let columns = spin.pairs.iter().map(|p| p.i + 1).max().unwrap_or(0);
                        let mut h = Matrix::zeros((m, m));
                        for begin in (0..columns).step_by(nocc.max(1)) {
                            let end = (begin + nocc.max(1)).min(columns);
                            let half = Matrix::from_shape_fn((m, end - begin), |(i, j)| {
                                let j = j + begin;
                                if i < j {
                                    0.
                                } else if i == j {
                                    0.5 * density_mo[[i, j]]
                                } else {
                                    density_mo[[i, j]]
                                }
                            });
                            let x =
                                algebra::blas::gemm_views(spin.coefficients.view(), half.view())
                                    .map_err(|e| Error::Linalg(e.to_string()))?;
                            let vc = factor.potential_columns(
                                block,
                                overlap,
                                spin.coefficients.slice(s![.., begin..end]),
                            )?;
                            let vx = factor.potential_columns(block, overlap, x.view())?;
                            let product = imaginary_product(&vc, &vx)?;
                            h.scaled_add(-1. / spin.capacity, &product);
                            h.scaled_add(-1. / spin.capacity, &product.t());
                        }
                        for (j, axes) in self.weight.iter().enumerate() {
                            let rotated;
                            let (target, direction) = if j == k {
                                (
                                    &h,
                                    nalgebra::Vector3::from_fn(|i, _| if i == b { 1. } else { 0. }),
                                )
                            } else if let Some(g) =
                                self.images[j].as_ref().filter(|g| g.source == k)
                            {
                                rotated = g.real(&h);
                                (
                                    &rotated,
                                    g.rotation.column(b).into_owned()
                                        * if g.conjugate { -1. } else { 1. },
                                )
                            } else {
                                continue;
                            };
                            for d in 0..3 {
                                let scale = direction[d];
                                if scale == 0. {
                                    continue;
                                }
                                for a in 0..=d {
                                    let v = ndarray::Zip::from(target)
                                        .and(&weights.states[a].density[s])
                                        .fold(0., |sum, &u, &v| sum + u * v);
                                    for c in 0..3 {
                                        triple[c][a][d] -= scale * axes[c] * v;
                                    }
                                }
                                for (lane, (a, c)) in
                                    field_pair::FIELD_PAIRS.into_iter().enumerate()
                                {
                                    if d == a {
                                        orbital[lane][s].scaled_add(scale * axes[c], target);
                                    }
                                    if d == c {
                                        orbital[lane][s].scaled_add(scale * axes[a], target);
                                    }
                                }
                            }
                        }
                    }
                }
                panels[k].push(DerivativePanel {
                    c,
                    b: factor.inverse_columns,
                    w,
                    capacity: spin.capacity,
                });
            }
        }
        drop(self.spin_links);
        drop(self.blocks);
        let components = if weights.is_some() { 4 } else { 1 };
        let element = |k: usize, i: usize, j: usize, a: usize| {
            let mut value = panels[k]
                .iter()
                .map(|panel| panel.element(i, j, a))
                .sum::<Complex<f64>>();
            if a != 0 {
                value.re += weights.as_deref().expect("Raman field densities").states[a - 1]
                    .density
                    .iter()
                    .map(|p| p[[i, j]])
                    .sum::<f64>();
            }
            value
        };
        let outgoing = |k: usize, component: [f64; 4]| -> [f64; 9] {
            let axes = self.weight[k];
            std::array::from_fn(|p| {
                if p < 3 {
                    axes[p] * component[0]
                } else {
                    let (a, b) = field_pair::FIELD_PAIRS[p - 3];
                    axes[a] * component[b + 1] + axes[b] * component[a + 1]
                }
            })
        };
        // Every link contains M-S. The normal overlap block supplies the -S derivative.
        let overlap = metric.contract_panel(|i, j| {
            let mut result = [0.; 9];
            for k in 0..6 {
                let mut metric = [0.; 4];
                for (a, v) in metric.iter_mut().enumerate().take(components) {
                    *v = -element(k, i, j, a).im;
                }
                let v = outgoing(k, metric);
                for (sum, x) in result.iter_mut().zip(v) {
                    *sum += x;
                }
            }
            result
        });
        let mut cart = Matrix::from_shape_fn((3 * n, 9), |(x, l)| overlap[l][x]);
        let mut descriptor = Matrix::zeros((n, 9));
        let dq = moving
            .shells
            .iter()
            .enumerate()
            .map(|(s, shell)| {
                FourierShell::new(&shell[1], structure.positions[basis.sh2at[s]].into())
            })
            .collect::<Result<Vec<_>>>()?;
        Self::shell_pairs(structure, basis, |si, sj, translation, a, b| {
            let (i, j) = (basis.sh2at[si], basis.sh2at[sj]);
            let jet = |left: &FourierShell, right: &FourierShell| {
                fourier_pair_geometry_jet(
                    &left.shell,
                    &right.shell,
                    translation,
                    &self.vectors,
                    false,
                    basis.intcut,
                )
                .map_err(Error::InvalidInput)
            };
            let base = jet(a, b)?;
            let qa = jet(&dq[si], b)?.remove(0);
            let qb = jet(a, &dq[sj])?.remove(0);
            let size = a.shell.n_cart() * b.shell.n_cart();
            let scale = if i == j { 1.0 } else { 2.0 };
            for (k, panel) in panels.iter().enumerate() {
                let block = k * size..(k + 1) * size;
                let mut parts = [[0.; 4]; 6];
                for u in 0..a.rows.len() {
                    for v in 0..b.rows.len() {
                        let location = [basis.iao_sh[si] + u, basis.iao_sh[sj] + v];
                        let values = [
                            a.value(b, &base[0][block.clone()], u, v),
                            a.value(b, &base[1][block.clone()], u, v),
                            a.value(b, &base[2][block.clone()], u, v),
                            a.value(b, &base[3][block.clone()], u, v),
                            a.value(b, &qa[block.clone()], u, v),
                            a.value(b, &qb[block.clone()], u, v),
                        ];
                        for p in 0..components {
                            let w = element(k, location[0], location[1], p) * scale;
                            // A common translation differentiates only the Fourier phase.
                            parts[0][p] += (values[0] * w).re;
                            for t in 1..6 {
                                parts[t][p] += (values[t] * w).im;
                            }
                        }
                    }
                }
                let values = parts.map(|v| outgoing(k, v));
                for lane in 0..9 {
                    for axis in 0..3 {
                        cart[[3 * i + axis, lane]] += values[axis + 1][lane];
                        cart[[3 * j + axis, lane]] -=
                            values[axis + 1][lane] + self.vectors[k][axis] * values[0][lane];
                    }
                    descriptor[[i, lane]] += values[4][lane];
                    descriptor[[j, lane]] += values[5][lane];
                }
            }
            Ok(())
        })?;
        cart += &moving.descriptors.first.t().dot(&descriptor);
        for (i, &z) in ionic.iter().enumerate() {
            for a in 0..3 {
                cart[[3 * i + a, a]] += z;
            }
        }
        if let Some(weights) = weights {
            weights.cartesian += &cart.slice(s![.., 3..]);
        }
        Ok((cart.slice(s![.., ..3]).to_owned(), orbital, triple))
    }
}

impl GxtbCalculation {
    pub(super) fn check_gamma_occupations(&self) -> Result<()> {
        if self.structure().total_charge != 0.0 {
            return Err(Error::UnsupportedProperty(
                "Gamma electric enthalpy requires a neutral cell".into(),
            ));
        }
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing Gamma reference".into()))?;
        for &f in state.focc.iter().flatten() {
            check_occupation(f)?;
        }
        Ok(())
    }

    /// Return the unit-cell electronic polarizability in Bohr³ for a Gamma insulator.
    pub fn periodic_polarizability(
        &mut self,
        options: &ScfOptions,
    ) -> Result<MolecularPolarizability> {
        if self.structure().periodic != PeriodicBoundary::Bulk {
            return Err(Error::UnsupportedProperty(
                "Gamma polarization requires a three-dimensional cell".into(),
            ));
        }
        self.converged_nuclear_energy(options)?;
        self.check_gamma_occupations()?;
        let mut links = Links::new(self.prepared_nuclear_structure())?;
        let group = symmetry::ResponseGroup::discover(self, |_, _| true)?;
        let overlap = self.overlap()?.clone();
        crate::diagnostics::with_trace_sink(options.trace_sink, || {
            group.with_reference(self, |c, group| {
                c.with_response_interactions(|calc, cache| {
                    let reference = calc.nuclear_reference(options, cache, &group)?;
                    let group = group.for_perturbations(
                        calc,
                        Some(&links),
                        calc.temperature(options.electronic_temperature)? > 0.,
                        None,
                        0.,
                    )?;
                    group.log(0, group.fields.0.len(), 0);
                    match reference {
                        NuclearReference::Restricted(mut kernel, [spin], _) => {
                            let response = Susceptibility::new([spin]);
                            let fields = links.operators(
                                &response.spins,
                                &overlap,
                                false,
                                &group,
                                calc.basis(),
                                calc.prepared_nuclear_structure(),
                            )?;
                            kernel
                                .with_interactions(cache, |op| {
                                    response
                                        .spin_field_response(op, calc, &group, |_, b| &fields[0][b])
                                })
                                .map(|(a, _)| a)
                        }
                        NuclearReference::Unrestricted(mut kernel, [up, down], _) => {
                            let response = Susceptibility::new([up, down]);
                            let fields = links.operators(
                                &response.spins,
                                &overlap,
                                false,
                                &group,
                                calc.basis(),
                                calc.prepared_nuclear_structure(),
                            )?;
                            kernel
                                .with_interactions(cache, |op| {
                                    response
                                        .spin_field_response(op, calc, &group, |s, b| &fields[s][b])
                                })
                                .map(|(a, _)| a)
                        }
                    }
                })
            })
        })
    }
}
