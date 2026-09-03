//! GFN2-xTB SCF runtime ownership.

use super::ScfGeometryCache;
use crate::basis::BasisSet;
use crate::coulomb::{
    shell_coulomb_cache, EffectiveCoulomb, Multipole, ShellCoulombCache, ThirdOrderInteraction,
};
use crate::error::Result;
use crate::xtb::gfn2::adapters::build_gfn2_third_order_interaction;
use crate::xtb::h0::CoreHamiltonian;
use mctc::env::Real;
use mctc::io::Structure;

pub(crate) struct PreparedGfn2ScfRuntime {
    pub(crate) geometry: ScfGeometryCache,
    pub(crate) multipole: Multipole,
    pub(crate) third_order: ThirdOrderInteraction,
}

impl PreparedGfn2ScfRuntime {
    pub(crate) fn third_order(&self) -> &ThirdOrderInteraction {
        &self.third_order
    }

    pub(crate) fn multipole(&self) -> &Multipole {
        &self.multipole
    }

    pub(crate) fn geometry(&self) -> &ScfGeometryCache {
        &self.geometry
    }
}

pub(crate) struct Gfn2SinglepointScfRuntime {
    pub(crate) shell_cache: ShellCoulombCache,
    pub(crate) multipole: Multipole,
    pub(crate) third_order: ThirdOrderInteraction,
}

impl Gfn2SinglepointScfRuntime {
    pub(crate) fn prepare(
        previous: Option<Self>,
        coulomb: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
        hamiltonian: &CoreHamiltonian,
        coordination_numbers: Option<&[Real]>,
    ) -> Result<Self> {
        match previous {
            Some(mut runtime) => {
                runtime
                    .shell_cache
                    .rebuild_in_place(coulomb, structure, basis)?;
                runtime.multipole = Multipole::from_gfn2(structure, coordination_numbers)?;
                Ok(runtime)
            }
            None => Ok(Self {
                shell_cache: shell_coulomb_cache(coulomb, structure, basis)?,
                multipole: Multipole::from_gfn2(structure, coordination_numbers)?,
                third_order: build_gfn2_third_order_interaction(
                    structure,
                    basis,
                    hamiltonian.mshell,
                )?,
            }),
        }
    }
}
