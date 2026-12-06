#![forbid(unsafe_code)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

mod dataset;
mod ffi;
mod linear;
mod permutation;
pub use permutation::{atom_permutation, atom_permutation_between, RESPONSE_SYMPREC_ANGSTROM};

pub use dataset::{CellInput, Dataset, Error, Result};

/// Expand a fractional site using the operations of a Hall setting.
pub fn database_site_orbit(hall_number: i32, position: [f64; 3]) -> Result<Vec<[f64; 3]>> {
    let symmetry = src::spg_database::spgdb_get_spacegroup_operations(hall_number)
        .ok_or(Error::SearchFailed)?;
    let mut orbit: Vec<[f64; 3]> = Vec::new();
    for (rotation, translation) in symmetry.rot().iter().zip(symmetry.trans()) {
        let point = permutation::rotated_fractional(&position, rotation, translation);
        if !orbit.iter().any(|site| site.iter().zip(point).all(|(a, b)| {
            let delta = a - b;
            (delta - delta.round()).abs() < 1.0e-10
        })) {
            orbit.push(point);
        }
    }
    Ok(orbit)
}

pub fn niggli_reduce(lattice: [[f64; 3]; 3], symprec: f64) -> Result<[[f64; 3]; 3]> {
    src::spglib::spg_niggli_reduce_owned(lattice, symprec).ok_or(Error::SearchFailed)
}

#[cfg(feature = "dump_dbs")]
pub fn dump_databases(output_dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(output_dir)?;
    src::spg_database::dump_all(output_dir)?;
    src::msg_database::dump_all(output_dir)?;
    src::sitesym_database::dump_all(output_dir)?;
    src::hall_symbol::dump_all(output_dir)?;
    Ok(())
}

mod src {
    use crate::ffi::*;

    pub(crate) const fn c_chars<const N: usize>(bytes: [u8; N]) -> [c_char; N] {
        let mut out = [0 as c_char; N];
        let mut i = 0;
        while i < N {
            out[i] = bytes[i] as c_char;
            i += 1;
        }
        out
    }

    pub mod cell;
    pub mod db;
    pub mod delaunay;
    pub mod determination;
    pub mod hall_symbol;
    pub mod mathfunc;
    #[cfg(feature = "dump_dbs")]
    pub mod msg_database;
    pub mod niggli;
    pub mod overlap;
    pub mod pointgroup;
    pub mod primitive;
    pub mod refinement;
    pub mod site_symmetry;
    pub mod sitesym_database;
    pub mod spacegroup;
    pub mod spg_database;
    pub mod spglib;
    pub mod symmetry;
    pub mod types;
} // mod src
