#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_double, c_int, c_uint};

#[derive(Clone)]
pub struct Cell {
    pub size: c_int,
    pub aperiodic_axis: c_int,
    pub lattice: Vec<[c_double; 3]>,
    pub types: Vec<c_int>,
    pub position: Vec<[c_double; 3]>,
    pub tensor_rank: SiteTensorType,
    pub tensors: Vec<c_double>,
}

impl Cell {
    pub fn new(size: c_int, tensor_rank: SiteTensorType) -> Option<Box<Self>> {
        if size < 1 {
            return None;
        }
        let lattice = vec![[0.0f64; 3]; 3];
        let types = vec![0; size as usize];
        let position = vec![[0.0f64; 3]; size as usize];
        let tensors = if tensor_rank == COLLINEAR {
            vec![0.0; size as usize]
        } else if tensor_rank == NONCOLLINEAR {
            let tensor_len = size.checked_mul(3)?;
            vec![0.0; tensor_len as usize]
        } else {
            Vec::new()
        };
        if tensor_rank != NOSPIN && tensors.is_empty() {
            return None;
        }
        Some(Box::new(Cell {
            size,
            aperiodic_axis: -1,
            lattice,
            types,
            position,
            tensor_rank,
            tensors,
        }))
    }

    pub fn lattice(&self) -> &[[c_double; 3]] {
        &self.lattice
    }
    pub fn lattice_mut(&mut self) -> &mut [[c_double; 3]] {
        &mut self.lattice
    }
    pub fn positions(&self) -> &[[c_double; 3]] {
        &self.position
    }

    pub fn types(&self) -> &[c_int] {
        &self.types
    }

    pub fn tensors(&self) -> &[c_double] {
        &self.tensors
    }
}

pub struct Symmetry {
    pub size: c_int,
    pub rot: Vec<[[c_int; 3]; 3]>,
    pub trans: Vec<[c_double; 3]>,
}

impl Symmetry {
    pub fn new(size: c_int) -> Option<Box<Self>> {
        if size < 1 {
            return None;
        }
        Some(Box::new(Symmetry {
            size,
            rot: vec![[[0; 3]; 3]; size as usize],
            trans: vec![[0.0; 3]; size as usize],
        }))
    }

    pub fn rot(&self) -> &[[[c_int; 3]; 3]] {
        &self.rot
    }
    pub fn rot_mut(&mut self) -> &mut [[[c_int; 3]; 3]] {
        &mut self.rot
    }
    pub fn trans(&self) -> &[[c_double; 3]] {
        &self.trans
    }
    pub fn trans_mut(&mut self) -> &mut [[c_double; 3]] {
        &mut self.trans
    }
}

#[derive(Copy, Clone)]
#[repr(C)]
pub struct PointSymmetry {
    pub rot: [[[c_int; 3]; 3]; 48],
    pub size: c_int,
}

pub struct OverlapChecker {
    pub size: c_int,
    pub pos_temp_1: Vec<[c_double; 3]>,
    pub pos_temp_2: Vec<[c_double; 3]>,
    pub distance_temp: Vec<c_double>,
    pub perm_temp: Vec<c_int>,
    pub lattice: Vec<[c_double; 3]>,
    pub pos_sorted: Vec<[c_double; 3]>,
    pub types_sorted: Vec<c_int>,
    pub periodic_axes: Vec<c_int>,
}

impl OverlapChecker {
    pub fn periodic_axes(&self) -> &[c_int] {
        &self.periodic_axes
    }
}

pub struct Primitive {
    pub cell: Option<Box<Cell>>,
    pub mapping_table: Vec<c_int>,
    pub tolerance: c_double,
    pub angle_tolerance: c_double,
    pub orig_lattice: Vec<[c_double; 3]>,
}

impl Primitive {
    pub fn cell_ref(&self) -> Option<&Cell> {
        self.cell.as_deref()
    }

    pub fn set_cell(&mut self, cell: Option<Box<Cell>>) {
        self.cell = cell;
    }

    pub fn mapping_table(&self) -> &[c_int] {
        &self.mapping_table
    }
    pub fn mapping_table_mut(&mut self) -> &mut [c_int] {
        &mut self.mapping_table
    }
    pub fn orig_lattice(&self) -> &[[c_double; 3]] {
        &self.orig_lattice
    }
    pub fn orig_lattice_mut(&mut self) -> &mut [[c_double; 3]] {
        &mut self.orig_lattice
    }
}

#[derive(Copy, Clone)]
#[repr(C)]
pub struct Spacegroup {
    pub number: c_int,
    pub hall_number: c_int,
    pub pointgroup_number: c_int,
    pub schoenflies: [c_char; 7],
    pub hall_symbol: [c_char; 17],
    pub international: [c_char; 32],
    pub international_long: [c_char; 20],
    pub international_short: [c_char; 11],
    pub choice: [c_char; 6],
    pub bravais_lattice: [[c_double; 3]; 3],
    pub origin_shift: [c_double; 3],
}

#[repr(C)]
pub struct ExactStructure {
    pub bravais: Option<Box<Cell>>,
    pub symmetry: Option<Box<Symmetry>>,
    pub wyckoffs: Vec<c_int>,
    pub site_symmetry_symbols: Vec<[c_char; 7]>,
    pub equivalent_atoms: Vec<c_int>,
    pub crystallographic_orbits: Vec<c_int>,
    pub std_mapping_to_primitive: Vec<c_int>,
    pub rotation: [[c_double; 3]; 3],
    pub num_atoms: c_int,
    pub std_mapping_to_primitive_size: c_int,
}

impl ExactStructure {}

pub type Centering = c_uint;
pub const CENTERING_ERROR: Centering = 0;
pub const PRIMITIVE: Centering = 1;
pub const BODY: Centering = 2;
pub const FACE: Centering = 3;
pub const A_FACE: Centering = 4;
pub const B_FACE: Centering = 5;
pub const C_FACE: Centering = 6;
pub const R_CENTER: Centering = 8;

pub struct MatINT {
    pub mat: Vec<[[i32; 3]; 3]>,
}

impl MatINT {
    pub fn mat(&self, i: usize) -> &[[i32; 3]; 3] {
        &self.mat[i]
    }
    pub fn mat_mut(&mut self, i: usize) -> &mut [[i32; 3]; 3] {
        &mut self.mat[i]
    }
}

pub struct VecDBL {
    pub size: c_int,
    pub vec: Vec<[f64; 3]>,
}

impl VecDBL {
    pub fn vec(&self, i: usize) -> &[f64; 3] {
        &self.vec[i]
    }
    pub fn vec_mut(&mut self, i: usize) -> &mut [f64; 3] {
        &mut self.vec[i]
    }
}

pub type SiteTensorType = c_int;
pub const NONCOLLINEAR: SiteTensorType = 1;
pub const COLLINEAR: SiteTensorType = 0;
pub const NOSPIN: SiteTensorType = -1;

pub type Holohedry = c_uint;
pub const CUBIC: Holohedry = 7;
pub const HEXA: Holohedry = 6;
pub const TRIGO: Holohedry = 5;
pub const TETRA: Holohedry = 4;
pub const ORTHO: Holohedry = 3;
pub const MONOCLI: Holohedry = 2;
pub const TRICLI: Holohedry = 1;
pub const HOLOHEDRY_NONE: Holohedry = 0;

pub type Laue = c_uint;
pub const LAUEM3M: Laue = 11;
pub const LAUEM3: Laue = 10;
pub const LAUE6MMM: Laue = 9;
pub const LAUE6M: Laue = 8;
pub const LAUE3M: Laue = 7;
pub const LAUE3: Laue = 6;
pub const LAUE4MMM: Laue = 5;
pub const LAUE4M: Laue = 4;
pub const LAUEMMM: Laue = 3;
pub const LAUE2M: Laue = 2;
pub const LAUE1: Laue = 1;
pub const LAUE_NONE: Laue = 0;

#[derive(Copy, Clone)]
#[repr(C)]
pub struct Pointgroup {
    pub number: c_int,
    pub symbol: [c_char; 6],
    pub schoenflies: [c_char; 4],
    pub holohedry: Holohedry,
    pub laue: Laue,
}

#[derive(Copy, Clone, bytemuck::AnyBitPattern)]
#[repr(C)]
pub struct SpacegroupType {
    pub number: c_int,
    pub schoenflies: [c_char; 7],
    pub hall_symbol: [c_char; 17],
    pub international: [c_char; 32],
    pub international_full: [c_char; 20],
    pub international_short: [c_char; 11],
    pub choice: [c_char; 6],
    pub centering: Centering,
    pub pointgroup_number: c_int,
}

#[cfg(feature = "dump_dbs")]
#[derive(Copy, Clone, bytemuck::AnyBitPattern, bytemuck::NoUninit)]
#[repr(C)]
pub struct MagneticSpacegroupType {
    pub uni_number: c_int,
    pub litvin_number: c_int,
    pub bns_number: [c_char; 8],
    pub og_number: [c_char; 12],
    pub number: c_int,
    pub type_0: c_int,
}

#[repr(C)]
pub struct DataContainer {
    pub primitive: Option<Box<Primitive>>,
    pub spacegroup: Option<Box<Spacegroup>>,
    pub exact_structure: Option<Box<ExactStructure>>,
}

impl DataContainer {
    pub fn take_primitive(&mut self) -> Option<Box<Primitive>> {
        self.primitive.take()
    }
    pub fn take_spacegroup(&mut self) -> Option<Box<Spacegroup>> {
        self.spacegroup.take()
    }
}
