//! Reference: tblite/src/tblite/io/numpy.f90
//!
//! Implementation of npy input and output routines.

pub mod constants;
pub mod crc32;
pub mod load;
pub mod loadz;
pub mod save;
pub mod savez;
pub mod utils;
pub mod zip;

pub use constants::*;
pub use crc32::{crc32_hash, crc32_hash_str};
pub use load::{load_npy_i4, load_npy_rdp, load_npy_rdp_2d, load_npy_rdp_3d};
pub use loadz::{load_npz_buffers, load_npz_i4, load_npz_rdp, load_npz_rdp_2d, load_npz_rdp_3d};
pub use save::{save_npy_i4, save_npy_rdp, save_npy_rdp_2d, save_npy_rdp_3d};
pub use savez::{
    save_npz_archive, save_npz_i4, save_npz_rdp_1d, save_npz_rdp_2d, save_npz_rdp_3d, NpzArray,
};
