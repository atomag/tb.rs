use std::f64::consts::PI;
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};

use cubecl::client::ComputeClient;
use cubecl::ir::{features::TypeUsage, ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::server::Handle;
use mctc::io::Structure;
use nalgebra::Matrix3;
use ndarray::{s, Array1, Array2};

use crate::basis::BasisSet;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::error::Error;
use crate::wavefunction::Wavefunction;
use crate::wignerseitz::WignerSeitzCell;

const EWD_TOL: f64 = 1.490_116_119_384_765_6e-8;

#[cfg(all(
    feature = "cubecl-runtime-cpu",
    any(feature = "cubecl-runtime-cuda", feature = "cubecl-runtime-wgpu")
))]
compile_error!(
    "select exactly one CubeCL runtime feature for tblite: cubecl-runtime-cpu, cubecl-runtime-cuda, or cubecl-runtime-wgpu"
);
#[cfg(all(feature = "cubecl-runtime-cuda", feature = "cubecl-runtime-wgpu"))]
compile_error!(
    "select exactly one CubeCL runtime feature for tblite: cubecl-runtime-cpu, cubecl-runtime-cuda, or cubecl-runtime-wgpu"
);
#[cfg(not(any(
    feature = "cubecl-runtime-cpu",
    feature = "cubecl-runtime-cuda",
    feature = "cubecl-runtime-wgpu"
)))]
compile_error!(
    "tblite requires one CubeCL runtime feature: cubecl-runtime-cpu, cubecl-runtime-cuda, or cubecl-runtime-wgpu"
);

#[cfg(feature = "cubecl-runtime-cpu")]
type ActiveRuntime = cubecl_cpu::CpuRuntime;
#[cfg(feature = "cubecl-runtime-cpu")]
type ActiveDevice = cubecl_cpu::CpuDevice;
#[cfg(feature = "cubecl-runtime-cuda")]
type ActiveRuntime = cubecl_cuda::CudaRuntime;
#[cfg(feature = "cubecl-runtime-cuda")]
type ActiveDevice = cubecl_cuda::CudaDevice;
#[cfg(feature = "cubecl-runtime-wgpu")]
type ActiveRuntime = cubecl_wgpu::WgpuRuntime;
#[cfg(feature = "cubecl-runtime-wgpu")]
type ActiveDevice = cubecl_wgpu::WgpuDevice;

#[cube(launch_unchecked)]
fn shell_symv_kernel(
    matrix: &Array<f64>,
    vector: &Array<f64>,
    output: &mut Array<f64>,
    #[comptime] n: usize,
) {
    let row = UNIT_POS as usize;
    if row < n {
        let mut sum = 0.0;
        let row_offset = row * n;
        for col in 0..n {
            sum += matrix[row_offset + col] * vector[col];
        }
        output[row] = sum;
    }
}

struct ShellCubeRuntime {
    client: ComputeClient<ActiveRuntime>,
    matrix_handle: Handle,
    n: usize,
}

impl ShellCubeRuntime {
    fn new(amat: &Array2<f64>) -> crate::error::Result<Self> {
        let n = amat.nrows().min(amat.ncols());
        let matrix = amat.as_slice_memory_order().ok_or_else(|| {
            Error::Shape(ndarray::ShapeError::from_kind(
                ndarray::ErrorKind::IncompatibleShape,
            ))
        })?;
        let client = default_client()?;
        if !client
            .properties()
            .supports_type(ElemType::Float(FloatKind::F64))
            || !f64::supported_uses(&client).contains(TypeUsage::Arithmetic)
        {
            return Err(Error::External(
                "selected CubeCL runtime does not support f64 arithmetic for shell Coulomb"
                    .to_string(),
            ));
        }

        let matrix_handle = client.create_from_slice(f64::as_bytes(matrix));
        Ok(Self {
            client,
            matrix_handle,
            n,
        })
    }

    fn symv(&self, vector: &[f64]) -> crate::error::Result<Array1<f64>> {
        if vector.len() < self.n {
            return Err(Error::InvalidInput(format!(
                "shell charge length {} is smaller than shell matrix dimension {}",
                vector.len(),
                self.n
            )));
        }
        if self.n == 0 {
            return Ok(Array1::zeros(0));
        }

        let vec_handle = self
            .client
            .create_from_slice(f64::as_bytes(&vector[..self.n]));
        let out_handle = self.client.empty(self.n * size_of::<f64>());
        let cube_dim = CubeDim::new_1d(64);
        let cube_count = cubecl::calculate_cube_count_elemwise(&self.client, self.n, cube_dim);
        unsafe {
            shell_symv_kernel::launch_unchecked::<ActiveRuntime>(
                &self.client,
                cube_count,
                cube_dim,
                ArrayArg::from_raw_parts::<f64>(&self.matrix_handle, self.n * self.n, 1),
                ArrayArg::from_raw_parts::<f64>(&vec_handle, self.n, 1),
                ArrayArg::from_raw_parts::<f64>(&out_handle, self.n, 1),
                self.n,
            )
            .map_err(|err| Error::External(format!("CubeCL shell symv launch failed: {err:?}")))?;
        }
        let bytes = self.client.read_one(out_handle);
        let values = f64::from_bytes(&bytes);
        Ok(Array1::from_vec(values.to_vec()))
    }
}

fn default_client() -> crate::error::Result<ComputeClient<ActiveRuntime>> {
    let init = catch_unwind(AssertUnwindSafe(|| {
        let device = default_device();
        ActiveRuntime::client(&device)
    }));
    init.map_err(|_| {
        Error::External("failed to initialize CubeCL runtime for shell Coulomb".to_string())
    })
}

fn default_device() -> ActiveDevice {
    #[cfg(feature = "cubecl-runtime-cpu")]
    {
        ActiveDevice::default()
    }
    #[cfg(feature = "cubecl-runtime-cuda")]
    {
        ActiveDevice::new(0)
    }
    #[cfg(feature = "cubecl-runtime-wgpu")]
    {
        ActiveDevice::DefaultDevice
    }
}

/// Shared shell-resolved Coulomb cache for the SCF effective Coulomb path.
pub struct ShellCoulombCache {
    amat: Array2<f64>,
    runtime: ShellCubeRuntime,
    cached_qsh: Option<Vec<f64>>,
    cached_vsh: Option<Array1<f64>>,
}

impl ShellCoulombCache {
    pub fn new(
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
    ) -> crate::error::Result<Self> {
        let amat = build_shell_coulomb_matrix(model, structure, basis)?;
        let runtime = ShellCubeRuntime::new(&amat)?;
        Ok(Self {
            amat,
            runtime,
            cached_qsh: None,
            cached_vsh: None,
        })
    }

    pub fn dimension(&self) -> usize {
        self.amat.nrows().min(self.amat.ncols())
    }

    pub fn amat(&self) -> &Array2<f64> {
        &self.amat
    }

    pub fn potential(&mut self, qsh: &Array1<f64>) -> crate::error::Result<Array1<f64>> {
        let n = self.dimension().min(qsh.len());
        if n == 0 {
            return Ok(Array1::zeros(0));
        }
        if let (Some(cached_qsh), Some(cached_vsh)) = (&self.cached_qsh, &self.cached_vsh) {
            if cached_qsh.len() == n
                && cached_qsh
                    .iter()
                    .zip(qsh.iter().take(n))
                    .all(|(lhs, rhs)| lhs.to_bits() == rhs.to_bits())
            {
                return Ok(cached_vsh.clone());
            }
        }

        let vsh = self.runtime.symv(
            qsh.as_slice()
                .ok_or_else(|| Error::External("qsh array is not contiguous".to_string()))?,
        )?;
        self.cached_qsh = Some(qsh.iter().take(n).copied().collect());
        self.cached_vsh = Some(vsh.clone());
        Ok(vsh)
    }

    pub fn energy(&mut self, qsh: &Array1<f64>) -> crate::error::Result<f64> {
        let vsh = self.potential(qsh)?;
        let n = vsh.len().min(qsh.len());
        let mut energy = 0.0;
        for ish in 0..n {
            energy += 0.5 * qsh[ish] * vsh[ish];
        }
        Ok(energy)
    }

    pub fn clear_state_cache(&mut self) {
        self.cached_qsh = None;
        self.cached_vsh = None;
    }
}

pub fn shell_coulomb_cache(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
) -> crate::error::Result<ShellCoulombCache> {
    ShellCoulombCache::new(model, structure, basis)
}

pub fn shell_coulomb_potential(
    cache: &mut ShellCoulombCache,
    wfn: &Wavefunction,
) -> crate::error::Result<Array1<f64>> {
    if wfn.qsh.is_empty() {
        return Ok(Array1::zeros(cache.dimension()));
    }
    cache.potential(&wfn.qsh[0])
}

pub fn shell_coulomb_energy(
    cache: &mut ShellCoulombCache,
    wfn: &Wavefunction,
) -> crate::error::Result<f64> {
    if wfn.qsh.is_empty() {
        return Ok(0.0);
    }
    cache.energy(&wfn.qsh[0])
}

fn build_shell_coulomb_matrix(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
) -> crate::error::Result<Array2<f64>> {
    let hubbard = model.charge.hubbard.as_ref().ok_or_else(|| {
        Error::InvalidInput("effective Coulomb model has no Hubbard tensor".to_string())
    })?;

    let amat = if structure.periodic != mctc::io::PeriodicBoundary::None {
        if let Some(amat) = build_amat_3d(model, structure, basis, hubbard) {
            amat
        } else {
            build_amat_0d(structure, basis, hubbard, model.charge.gexp)
        }
    } else {
        build_amat_0d(structure, basis, hubbard, model.charge.gexp)
    };

    if std::env::var("CTB_DEBUG_SHELL_AMAT").is_ok() {
        let n = amat.nrows().min(amat.ncols());
        let norm = amat.iter().map(|v| v * v).sum::<f64>().sqrt();
        let a11 = if n > 0 { amat[[0, 0]] } else { 0.0 };
        let a21 = if n > 1 { amat[[1, 0]] } else { 0.0 };
        eprintln!(
            "DBG_SHELL_AMAT {:.12} {:.12} {:.12} nsh={}",
            norm, a11, a21, n
        );
    }

    Ok(amat)
}

fn build_amat_0d(
    structure: &Structure,
    basis: &BasisSet,
    hubbard: &ndarray::Array4<f64>,
    gexp: f64,
) -> Array2<f64> {
    let mut amat = Array2::zeros((basis.nsh, basis.nsh));

    for iat in 0..structure.natoms {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for jat in 0..=iat {
            if jat < iat {
                let jj = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let vec = structure.positions[jat] - structure.positions[iat];
                let r = vec.norm();
                if r < EWD_TOL {
                    continue;
                }

                let r_g = r.powf(gexp);
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let gam = shell_pair_hubbard(
                            hubbard, basis, structure, iat, jat, local_ish, local_jsh,
                        );
                        let val = 1.0 / (r_g + gam.powf(-gexp)).powf(1.0 / gexp);
                        amat[[jsh, ish]] += val;
                        amat[[ish, jsh]] += val;
                    }
                }
            } else {
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    for local_jsh in 0..local_ish {
                        let jsh = ii + local_jsh;
                        let gam = shell_pair_hubbard(
                            hubbard, basis, structure, iat, iat, local_ish, local_jsh,
                        );
                        amat[[jsh, ish]] += gam;
                        amat[[ish, jsh]] += gam;
                    }
                    amat[[ish, ish]] += shell_pair_hubbard(
                        hubbard, basis, structure, iat, iat, local_ish, local_ish,
                    );
                }
            }
        }
    }

    amat
}

fn build_amat_3d(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    hubbard: &ndarray::Array4<f64>,
) -> Option<Array2<f64>> {
    let lattice = structure.lattice.as_ref()?.vectors;
    let lattice_arr = matrix3_to_array2(&lattice);

    let volume = lattice.determinant().abs();
    if volume <= EWD_TOL {
        return None;
    }

    let alpha = model
        .ewald
        .as_ref()
        .map(|ewald| ewald.alpha)
        .or_else(|| search_alpha_3d(&lattice_arr, volume))
        .unwrap_or(0.25);
    let dir_cutoff = get_dir_cutoff(alpha, EWD_TOL);
    let rec_cutoff = get_rec_cutoff(alpha, volume, EWD_TOL);

    let periodic = [true, true, true];
    let dtrans =
        crate::cutoff::get_lattice_points_cutoff(&periodic, lattice_arr.view(), dir_cutoff).ok()?;

    let inv = lattice.try_inverse()?;
    let rec = (2.0 * PI) * inv.transpose();
    let rec_arr = matrix3_to_array2(&rec);
    let rtrans_full =
        crate::cutoff::get_lattice_points_cutoff(&periodic, rec_arr.view(), rec_cutoff).ok()?;
    let rtrans = if rtrans_full.ncols() > 1 {
        rtrans_full.slice(s![.., 1..]).to_owned()
    } else {
        Array2::zeros((3, 0))
    };

    let ws = model
        .wignerseitz
        .clone()
        .or_else(|| WignerSeitzCell::new(structure).ok())?;

    let mut amat = Array2::zeros((basis.nsh, basis.nsh));
    let sqrtpi = PI.sqrt();
    let gexp = model.charge.gexp;
    let rcut = model.charge.rcut;

    for iat in 0..structure.natoms {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for jat in 0..iat {
            let jj = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let nimg = ws.nimg[[iat, jat]];
            if nimg == 0 {
                continue;
            }
            let wsw = 1.0 / nimg as f64;

            for img in 0..nimg {
                let tr = ws.tridx[[img, iat, jat]];
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x - ws.trans[[0, tr]],
                    structure.positions[iat].y - structure.positions[jat].y - ws.trans[[1, tr]],
                    structure.positions[iat].z - structure.positions[jat].z - ws.trans[[2, tr]],
                ];

                let rtmp = amat_rec_3d(vec, volume, alpha, &rtrans);
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let gam = shell_pair_hubbard(
                            hubbard, basis, structure, iat, jat, local_ish, local_jsh,
                        );
                        let dtmp = amat_dir_3d(vec, gam, gexp, rcut, alpha, &dtrans);
                        let aval = (dtmp + rtmp) * wsw;
                        amat[[jsh, ish]] += aval;
                        amat[[ish, jsh]] += aval;
                    }
                }
            }
        }

        let nimg_ii = ws.nimg[[iat, iat]];
        if nimg_ii == 0 {
            continue;
        }
        let wsw = 1.0 / nimg_ii as f64;

        for img in 0..nimg_ii {
            let tr = ws.tridx[[img, iat, iat]];
            let vec = [ws.trans[[0, tr]], ws.trans[[1, tr]], ws.trans[[2, tr]]];
            let rtmp = amat_rec_3d(vec, volume, alpha, &rtrans) - 2.0 * alpha / sqrtpi;

            for local_ish in 0..nsh_i {
                let ish = ii + local_ish;

                for local_jsh in 0..local_ish {
                    let jsh = ii + local_jsh;
                    let gam = shell_pair_hubbard(
                        hubbard, basis, structure, iat, iat, local_ish, local_jsh,
                    );
                    let dtmp = amat_dir_3d(vec, gam, gexp, rcut, alpha, &dtrans);
                    let aval = (dtmp + rtmp + gam) * wsw;
                    amat[[jsh, ish]] += aval;
                    amat[[ish, jsh]] += aval;
                }

                let gam =
                    shell_pair_hubbard(hubbard, basis, structure, iat, iat, local_ish, local_ish);
                let dtmp = amat_dir_3d(vec, gam, gexp, rcut, alpha, &dtrans);
                let aval = (dtmp + rtmp + gam) * wsw;
                amat[[ish, ish]] += aval;
            }
        }
    }

    Some(amat)
}

fn shell_pair_hubbard(
    hubbard: &ndarray::Array4<f64>,
    _basis: &BasisSet,
    structure: &Structure,
    iat: usize,
    jat: usize,
    local_ish: usize,
    local_jsh: usize,
) -> f64 {
    let zi = structure.elements[iat].atomic_number() as usize;
    let zj = structure.elements[jat].atomic_number() as usize;
    let ish = local_ish.min(hubbard.shape()[1].saturating_sub(1));
    let jsh = local_jsh.min(hubbard.shape()[0].saturating_sub(1));
    let zi = zi.min(hubbard.shape()[3].saturating_sub(1));
    let zj = zj.min(hubbard.shape()[2].saturating_sub(1));
    let gam = hubbard[[jsh, ish, zj, zi]];
    gam.max(1.0e-12)
}

fn fsmooth(r: f64, rcut: f64) -> f64 {
    const OFFSET: f64 = 1.0;
    if r < rcut - OFFSET {
        1.0
    } else if r > rcut {
        0.0
    } else {
        let x = (r - (rcut - OFFSET)) / OFFSET;
        -6.0 * x.powi(5) + 15.0 * x.powi(4) - 10.0 * x.powi(3) + 1.0
    }
}

fn amat_dir_3d(
    rij: [f64; 3],
    gam: f64,
    gexp: f64,
    rcut: f64,
    alpha: f64,
    trans: &Array2<f64>,
) -> f64 {
    let mut value = 0.0;
    let gam_eff = gam.max(1.0e-12);

    for itr in 0..trans.ncols() {
        let vec = [
            rij[0] + trans[[0, itr]],
            rij[1] + trans[[1, itr]],
            rij[2] + trans[[2, itr]],
        ];
        let r = norm3(vec);
        if r < EWD_TOL {
            continue;
        }

        let fcut = fsmooth(r, rcut);
        let ko = 1.0 / (r.powf(gexp) + gam_eff.powf(-gexp)).powf(1.0 / gexp);
        let tmp = fcut * ko + (1.0 - fcut) / r - libm::erf(alpha * r) / r;
        value += tmp;
    }

    value
}

fn amat_rec_3d(rij: [f64; 3], volume: f64, alpha: f64, trans: &Array2<f64>) -> f64 {
    let mut value = 0.0;
    if volume <= EWD_TOL || alpha <= 0.0 {
        return value;
    }

    let fac = 4.0 * PI / volume;
    let alpha2 = alpha * alpha;

    for itr in 0..trans.ncols() {
        let g = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
        let g2 = dot3(g, g);
        if g2 < EWD_TOL {
            continue;
        }

        let gv = dot3(rij, g);
        let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
        value += gv.cos() * expk;
    }

    value
}

fn search_alpha_3d(lattice: &Array2<f64>, volume: f64) -> Option<f64> {
    if lattice.shape() != [3, 3] {
        return None;
    }
    let lat = Matrix3::new(
        lattice[[0, 0]],
        lattice[[0, 1]],
        lattice[[0, 2]],
        lattice[[1, 0]],
        lattice[[1, 1]],
        lattice[[1, 2]],
        lattice[[2, 0]],
        lattice[[2, 1]],
        lattice[[2, 2]],
    );
    let inv = lat.try_inverse()?;
    let rec = matrix3_to_array2(&((2.0 * PI) * inv.transpose()));

    let rlen = min_column_norm(&rec)?;
    let dlen = min_column_norm(lattice)?;

    let alpha0 = EWD_TOL;
    let mut alpha = alpha0;
    let mut diff = rec_dir_diff(alpha, rlen, dlen, volume);

    let mut stat = 0;
    while diff < -EWD_TOL && alpha <= f64::MAX / 2.0 {
        alpha *= 2.0;
        diff = rec_dir_diff(alpha, rlen, dlen, volume);
    }
    if alpha > f64::MAX / 2.0 {
        stat = 1;
    } else if (alpha - alpha0).abs() < f64::EPSILON {
        stat = 2;
    }

    let mut alpl = 0.5 * alpha;
    let mut alpr = alpha;

    if stat == 0 {
        while diff < EWD_TOL && alpha <= f64::MAX / 2.0 {
            alpha *= 2.0;
            diff = rec_dir_diff(alpha, rlen, dlen, volume);
        }
        if alpha > f64::MAX / 2.0 {
            stat = 3;
        } else {
            alpr = alpha;
        }
    }

    if stat == 0 {
        alpha = 0.5 * (alpl + alpr);
        diff = rec_dir_diff(alpha, rlen, dlen, volume);
        let mut it = 0;
        while diff.abs() > EWD_TOL && it <= 30 {
            if diff < 0.0 {
                alpl = alpha;
            } else {
                alpr = alpha;
            }
            alpha = 0.5 * (alpl + alpr);
            diff = rec_dir_diff(alpha, rlen, dlen, volume);
            it += 1;
        }
        if it > 30 {
            stat = 4;
        }
    }

    if stat == 0 {
        Some(alpha)
    } else {
        Some(0.25)
    }
}

fn get_dir_cutoff(alpha: f64, conv: f64) -> f64 {
    search_cutoff(alpha, 0.0, conv, |dist, alp, _| {
        libm::erfc(alp * dist) / dist
    })
}

fn get_rec_cutoff(alpha: f64, volume: f64, conv: f64) -> f64 {
    search_cutoff(alpha, volume, conv, |dist, alp, vol| {
        let g2 = dist * dist;
        4.0 * PI * (-0.25 * g2 / (alp * alp)).exp() / (vol * g2)
    })
}

fn search_cutoff<F>(alpha: f64, volume: f64, conv: f64, value_fn: F) -> f64
where
    F: Fn(f64, f64, f64) -> f64,
{
    let mut x = EWD_TOL;
    let mut y = value_fn(x, alpha, volume);
    while y > conv && x <= f64::MAX / 2.0 {
        x *= 2.0;
        y = value_fn(x, alpha, volume);
    }

    let mut xl = 0.5 * x;
    let mut yl = value_fn(xl, alpha, volume);
    let mut xr = x;
    let mut yr = y;

    for _ in 0..30 {
        if yl - yr <= conv {
            break;
        }
        x = 0.5 * (xl + xr);
        y = value_fn(x, alpha, volume);
        if y >= conv {
            xl = x;
            yl = y;
        } else {
            xr = x;
            yr = y;
        }
    }

    x
}

fn rec_dir_diff(alpha: f64, rlen: f64, dlen: f64, volume: f64) -> f64 {
    let rec = |dist: f64| {
        4.0 * PI * (-0.25 * dist * dist / (alpha * alpha)).exp() / (volume * dist * dist)
    };
    let dir = |dist: f64| libm::erfc(alpha * dist) / dist;
    (rec(4.0 * rlen) - rec(5.0 * rlen)) - (dir(2.0 * dlen) - dir(3.0 * dlen))
}

fn matrix3_to_array2(mat: &Matrix3<f64>) -> Array2<f64> {
    let mut arr = Array2::zeros((3, 3));
    for i in 0..3 {
        for j in 0..3 {
            arr[[i, j]] = mat[(i, j)];
        }
    }
    arr
}

fn min_column_norm(mat: &Array2<f64>) -> Option<f64> {
    if mat.shape() != [3, 3] {
        return None;
    }

    let mut min_norm2 = f64::MAX;
    for col in 0..3 {
        let n2 = mat[[0, col]] * mat[[0, col]]
            + mat[[1, col]] * mat[[1, col]]
            + mat[[2, col]] * mat[[2, col]];
        min_norm2 = min_norm2.min(n2);
    }

    if min_norm2 <= 0.0 {
        None
    } else {
        Some(min_norm2.sqrt())
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::shell_coulomb::{
        shell_coulomb_energy as legacy_shell_coulomb_energy,
        shell_coulomb_potential as legacy_shell_coulomb_potential,
    };
    use crate::xtb::calculator::XtbCalculator;
    use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_PARAMETER, GFN2_SHELL_HUBBARD_DELTA};
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_new_gfn2_coulomb_populates_hubbard_tensor() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let hubbard = calc.coulomb.charge.hubbard.as_ref().unwrap();

        let expected_h = GFN2_HUBBARD_PARAMETER[1] * (1.0 + GFN2_SHELL_HUBBARD_DELTA[1][0]);
        assert!((hubbard[[0, 0, 1, 1]] - expected_h).abs() < 1.0e-12);

        let carbon_p = GFN2_HUBBARD_PARAMETER[6] * (1.0 + GFN2_SHELL_HUBBARD_DELTA[6][1]);
        let oxygen_s = GFN2_HUBBARD_PARAMETER[8] * (1.0 + GFN2_SHELL_HUBBARD_DELTA[8][0]);
        let expected_co = 0.5 * (carbon_p + oxygen_s);
        assert!((hubbard[[0, 1, 8, 6]] - expected_co).abs() < 1.0e-12);
    }

    #[test]
    fn test_shell_coulomb_cache_matches_reference_contraction() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let basis = calc.basis.clone();
        let mut cache = ShellCoulombCache::new(&calc.coulomb, &structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.qsh[0][0] = 0.3;
        wfn.qsh[0][1] = -0.3;

        let vsh = cache.potential(&wfn.qsh[0]).unwrap();
        let reference = cache.amat().dot(&wfn.qsh[0]);
        for (lhs, rhs) in vsh.iter().zip(reference.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }

        let energy = cache.energy(&wfn.qsh[0]).unwrap();
        let reference_energy = 0.5 * wfn.qsh[0].dot(&reference);
        assert!((energy - reference_energy).abs() < 1.0e-12);
    }

    #[test]
    fn test_shell_coulomb_cache_matches_legacy_gfn2_path() {
        let structure = Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let basis = calc.basis.clone();
        let mut cache = ShellCoulombCache::new(&calc.coulomb, &structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        for (ish, q) in wfn.qsh[0].iter_mut().enumerate() {
            *q = match ish % 3 {
                0 => 0.35,
                1 => -0.18,
                _ => 0.09,
            };
        }

        let new_potential = shell_coulomb_potential(&mut cache, &wfn).unwrap();
        let legacy_potential = legacy_shell_coulomb_potential(&structure, &basis, &wfn);
        for (lhs, rhs) in new_potential.iter().zip(legacy_potential.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }

        let new_energy = shell_coulomb_energy(&mut cache, &wfn).unwrap();
        let legacy_energy = legacy_shell_coulomb_energy(&structure, &basis, &wfn);
        assert!((new_energy - legacy_energy).abs() < 1.0e-12);
    }
}
