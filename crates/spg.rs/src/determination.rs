use crate::src::types::{Cell, DataContainer};
use crate::src::{
    primitive::prm_get_primitive,
    refinement::{ref_free_exact_structure, ref_get_exact_structure_and_symmetry},
    spacegroup::spa_search_spacegroup,
};
pub const REDUCE_RATE_OUTER: ::core::ffi::c_double = 0.9f64;
pub const NUM_ATTEMPT_OUTER: ::core::ffi::c_int = 10 as ::core::ffi::c_int;
pub const REDUCE_RATE: ::core::ffi::c_double = 0.95f64;
pub const ANGLE_REDUCE_RATE: ::core::ffi::c_double = 0.95f64;
pub const NUM_ATTEMPT: ::core::ffi::c_int = 20 as ::core::ffi::c_int;
pub(crate) fn det_determine_all(
    cell: &Cell,
    hall_number: ::core::ffi::c_int,
    symprec: ::core::ffi::c_double,
    angle_symprec: ::core::ffi::c_double,
) -> Option<Box<DataContainer>> {
    let mut attempt: ::core::ffi::c_int;
    let mut tolerance: ::core::ffi::c_double;
    if hall_number > 530 as ::core::ffi::c_int {
        return None;
    }
    tolerance = symprec;
    attempt = 0 as ::core::ffi::c_int;
    while attempt < NUM_ATTEMPT_OUTER {
        let container = get_spacegroup_and_primitive(cell, hall_number, tolerance, angle_symprec);
        if let Some(mut cont) = container {
            let prim = cont.primitive.as_deref().unwrap();
            let prim_cell = prim.cell_ref().unwrap();
            let sg = cont.spacegroup.as_deref_mut().unwrap();
            let exstr = ref_get_exact_structure_and_symmetry(
                sg,
                prim_cell,
                cell,
                prim.mapping_table(),
                prim.tolerance,
            );
            if let Some(exstr) = exstr {
                cont.exact_structure = Some(exstr);
                return Some(cont);
            }
        }
        tolerance *= REDUCE_RATE_OUTER;
        attempt += 1;
    }
    None
}
pub(crate) fn det_free_container(container: Option<Box<DataContainer>>) {
    if let Some(mut container) = container {
        drop(container.take_spacegroup());
        drop(container.take_primitive());
        ref_free_exact_structure(container.exact_structure.take());
    }
}
fn get_spacegroup_and_primitive(
    cell: &Cell,
    hall_number: ::core::ffi::c_int,
    symprec: ::core::ffi::c_double,
    angle_symprec: ::core::ffi::c_double,
) -> Option<Box<DataContainer>> {
    let mut attempt: ::core::ffi::c_int;
    let mut tolerance: ::core::ffi::c_double;
    let mut angle_tolerance: ::core::ffi::c_double;

    let mut container = Box::new(DataContainer {
        primitive: None,
        spacegroup: None,
        exact_structure: None,
    });

    tolerance = symprec;
    angle_tolerance = angle_symprec;
    attempt = 0 as ::core::ffi::c_int;
    while attempt < NUM_ATTEMPT {
        let prim = prm_get_primitive(cell, tolerance, angle_tolerance);
        if let Some(prim) = prim {
            container.primitive = Some(prim);
            let prim = container.primitive.as_deref().unwrap();
            let sg = spa_search_spacegroup(prim, hall_number, prim.tolerance, prim.angle_tolerance);
            if let Some(sg) = sg {
                container.spacegroup = Some(sg);
                return Some(container);
            }
            drop(container.take_primitive());
        }

        tolerance *= REDUCE_RATE;
        if angle_tolerance > 0 as ::core::ffi::c_int as ::core::ffi::c_double {
            angle_tolerance *= ANGLE_REDUCE_RATE;
        }
        attempt += 1;
    }
    None
}
