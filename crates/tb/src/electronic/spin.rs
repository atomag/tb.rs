//! Spin representation conversion utilities.
//!
//! Reference: tblite/src/tblite/wavefunction/spin.f90

use ndarray::{Array1, Array2, Array3, Array4};

#[inline]
fn magnet_to_updown_pair(charge: f64, magnet: f64) -> (f64, f64) {
    (0.5 * (charge + magnet), 0.5 * (charge - magnet))
}

#[inline]
fn updown_to_magnet_pair(up: f64, down: f64) -> (f64, f64) {
    (up + down, up - down)
}

/// Convert `[charge, magnetization]` into `[up, down]`.
pub fn magnet_to_updown_1(x: &mut Array1<f64>) {
    if x.len() == 2 {
        let (up, down) = magnet_to_updown_pair(x[0], x[1]);
        x[0] = up;
        x[1] = down;
    }
}

/// Convert `[:, [charge, magnetization]]` into `[:, [up, down]]`.
pub fn magnet_to_updown_2(x: &mut Array2<f64>) {
    if x.ncols() == 2 {
        for i in 0..x.nrows() {
            let (up, down) = magnet_to_updown_pair(x[[i, 0]], x[[i, 1]]);
            x[[i, 0]] = up;
            x[[i, 1]] = down;
        }
    }
}

/// Convert `[:,:, [charge, magnetization]]` into `[:,:, [up, down]]`.
pub fn magnet_to_updown_3(x: &mut Array3<f64>) {
    if x.shape()[2] == 2 {
        let (n0, n1) = (x.shape()[0], x.shape()[1]);
        for i in 0..n0 {
            for j in 0..n1 {
                let (up, down) = magnet_to_updown_pair(x[[i, j, 0]], x[[i, j, 1]]);
                x[[i, j, 0]] = up;
                x[[i, j, 1]] = down;
            }
        }
    }
}

/// Convert `[:,:,:, [charge, magnetization]]` into `[:,:,:, [up, down]]`.
pub fn magnet_to_updown_4(x: &mut Array4<f64>) {
    if x.shape()[3] == 2 {
        let (n0, n1, n2) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        for i in 0..n0 {
            for j in 0..n1 {
                for k in 0..n2 {
                    let (up, down) = magnet_to_updown_pair(x[[i, j, k, 0]], x[[i, j, k, 1]]);
                    x[[i, j, k, 0]] = up;
                    x[[i, j, k, 1]] = down;
                }
            }
        }
    }
}

/// Convert `[up, down]` into `[charge, magnetization]`.
pub fn updown_to_magnet_1(x: &mut Array1<f64>) {
    if x.len() == 2 {
        let (charge, magnet) = updown_to_magnet_pair(x[0], x[1]);
        x[0] = charge;
        x[1] = magnet;
    }
}

/// Convert `[:, [up, down]]` into `[:, [charge, magnetization]]`.
pub fn updown_to_magnet_2(x: &mut Array2<f64>) {
    if x.ncols() == 2 {
        for i in 0..x.nrows() {
            let (charge, magnet) = updown_to_magnet_pair(x[[i, 0]], x[[i, 1]]);
            x[[i, 0]] = charge;
            x[[i, 1]] = magnet;
        }
    }
}

/// Convert `[:,:, [up, down]]` into `[:,:, [charge, magnetization]]`.
pub fn updown_to_magnet_3(x: &mut Array3<f64>) {
    if x.shape()[2] == 2 {
        let (n0, n1) = (x.shape()[0], x.shape()[1]);
        for i in 0..n0 {
            for j in 0..n1 {
                let (charge, magnet) = updown_to_magnet_pair(x[[i, j, 0]], x[[i, j, 1]]);
                x[[i, j, 0]] = charge;
                x[[i, j, 1]] = magnet;
            }
        }
    }
}

/// Convert `[:,:,:, [up, down]]` into `[:,:,:, [charge, magnetization]]`.
pub fn updown_to_magnet_4(x: &mut Array4<f64>) {
    if x.shape()[3] == 2 {
        let (n0, n1, n2) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        for i in 0..n0 {
            for j in 0..n1 {
                for k in 0..n2 {
                    let (charge, magnet) = updown_to_magnet_pair(x[[i, j, k, 0]], x[[i, j, k, 1]]);
                    x[[i, j, k, 0]] = charge;
                    x[[i, j, k, 1]] = magnet;
                }
            }
        }
    }
}

pub use atomio::spin::{
    yamaguchi_exchange_coupling, yamaguchi_projected_energy, SpinContamination,
};

