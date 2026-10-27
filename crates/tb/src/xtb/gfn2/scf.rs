//! GFN2-specific prepared SCF data and construction.

use super::charge::third_order_interaction;
use crate::basis::BasisSet;
use crate::coulomb::multipole::Multipole;
use crate::coulomb::thirdorder::ThirdOrderInteraction;
use crate::error::Result;
use crate::scf::geometry::build_scf_geometry_cache;
use crate::scf::problem::ScfProblem;
use crate::scf::runtime::ScfGeometryCache;
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;

pub(crate) struct Runtime {
    pub(crate) geometry: ScfGeometryCache,
    pub(crate) multipole: Multipole,
    pub(crate) third_order: ThirdOrderInteraction,
}

impl Runtime {
    pub(crate) fn third_order(&self) -> &ThirdOrderInteraction {
        &self.third_order
    }

    pub(crate) fn multipole(&self) -> &Multipole {
        &self.multipole
    }

    pub(crate) fn geometry(&self) -> ScfProblem<'_> {
        self.geometry.as_problem()
    }
}

pub(crate) fn prepare_runtime(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    cn: Option<&[f64]>,
) -> Result<Runtime> {
    debug_assert!(hamiltonian.is_gfn2());
    Ok(Runtime {
        geometry: build_scf_geometry_cache(hamiltonian, basis, structure, cn, None, None)?,
        multipole: Multipole::from_gfn2(structure, cn)?,
        third_order: third_order_interaction(structure, basis, hamiltonian.mshell)?,
    })
}
