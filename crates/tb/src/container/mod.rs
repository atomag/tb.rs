//! Container types for storing interactions.
//!
//! This module provides the generic list/cache helpers plus the calculator-owned
//! interaction lifecycle used by the xTB runtime.

mod cache;
mod interaction;
mod list;

use std::iter::IntoIterator;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::context::Context;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;

// Re-export from submodules
pub use cache::{ContainerCache, InteractionCacheList, InteractionResults};
pub use interaction::{FixedChargeCurvature, InteractionRole, InteractionType};
pub use list::{ContainerList, ContainerNode};

fn include_for_scf(interaction: &dyn InteractionType, include_stabilizers: bool) -> bool {
    include_stabilizers || interaction.role() != InteractionRole::ScfStabilizer
}

/// Container type for storing interaction data
#[derive(Debug, Clone)]
pub struct Container<T> {
    items: Vec<T>,
}

impl<T> Container<T> {
    /// Create a new empty container
    pub fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// Create a container with initial capacity
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            items: Vec::with_capacity(capacity),
        }
    }

    /// Add an item to the container
    pub fn push(&mut self, item: T) {
        self.items.push(item);
    }

    /// Get a reference to an item at the given index
    pub fn get(&self, index: usize) -> Option<&T> {
        self.items.get(index)
    }

    /// Get a mutable reference to an item at the given index
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.items.get_mut(index)
    }

    /// Remove and return the last item from the container
    pub fn pop(&mut self) -> Option<T> {
        self.items.pop()
    }

    /// Get the number of items in the container
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Check if the container is empty
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Clear all items from the container
    pub fn clear(&mut self) {
        self.items.clear();
    }
}

impl<T> Default for Container<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> IntoIterator for Container<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a Container<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut Container<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.iter_mut()
    }
}

impl<T> From<Vec<T>> for Container<T> {
    fn from(items: Vec<T>) -> Self {
        Self { items }
    }
}

impl<T> From<Container<T>> for Vec<T> {
    fn from(container: Container<T>) -> Self {
        container.items
    }
}

/// List of interaction containers (alias for `Container<Box<dyn InteractionType>>`).
pub type InteractionList = Container<Box<dyn InteractionType>>;

/// Scalar callback selected by recovered binary SCF post-trace objects.
///
/// The same two vtable slots are used by the direct interaction container and
/// by the classified dynamic `next_scf.A` objects. Keeping one enum avoids the
/// previous duplicate hook vocabulary in `container` and `scf::energy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfContainerScalarHook {
    /// Direct scalar callback (`%get_energy`, vtable slot +0x18).
    DirectEnergy,
    /// Overlap-aware scalar callback (`%get_energy_w_overlap`, vtable slot +0x20).
    EnergyWithOverlap,
}

impl ScfContainerScalarHook {
    pub const fn label(self) -> &'static str {
        match self {
            Self::DirectEnergy => "direct-energy",
            Self::EnergyWithOverlap => "energy-with-overlap",
        }
    }
}

impl InteractionList {
    /// Binary-recovered hook used by `tblite_scf_iterator_mp_next_scf_` for the
    /// printed electronic subtotal. The overlap-aware hook exists in the closed
    /// binary, but the `next_scf` path calls the direct energy hook after the
    /// new density and Mulliken source state have been accepted.
    pub(crate) const fn printed_electronic_subtotal_scalar_hook() -> ScfContainerScalarHook {
        ScfContainerScalarHook::DirectEnergy
    }

    fn require_cache_list<'a>(
        &self,
        cache: &'a mut ContainerCache,
    ) -> Result<&'a mut InteractionCacheList> {
        if cache.raw.is_none() {
            cache.raw = Some(Box::new(InteractionCacheList::default()));
        }

        let list = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<InteractionCacheList>())
            .ok_or_else(|| Error::InvalidInput("interaction cache payload type mismatch".into()))?;

        if list.list.len() != self.len() {
            list.list = (0..self.len()).map(|_| ContainerCache::new()).collect();
        }

        Ok(list)
    }

    pub fn variable_info(&self) -> PotentialInfo {
        let mut info = PotentialInfo::default();
        for interaction in self {
            info = info.max(interaction.variable_info());
        }
        info
    }

    /// Whether all physical interactions admit an exact atomic-charge quadratic.
    pub fn supports_quadratic_charge(&self) -> bool {
        self.supports_quadratic_charge_for_scf(false)
    }

    /// Quadratic support for the interaction set active in this SCF stage.
    pub fn supports_quadratic_charge_for_scf(&self, include_stabilizers: bool) -> bool {
        self.into_iter().filter(|term| include_for_scf(term.as_ref(), include_stabilizers))
            .all(|term| term.supports_quadratic_charge())
    }

    /// Sum of physical interaction charge kernels at the prepared geometry.
    pub fn quadratic_charge_kernel(
        &self, structure: &Structure, cache: &mut ContainerCache,
    ) -> Result<Option<Array2<Real>>> {
        self.quadratic_charge_kernel_for_scf(structure, cache, false)
    }

    /// Sum charge kernels for the interaction set active in this SCF stage.
    pub fn quadratic_charge_kernel_for_scf(
        &self, structure: &Structure, cache: &mut ContainerCache, include_stabilizers: bool,
    ) -> Result<Option<Array2<Real>>> {
        if !self.supports_quadratic_charge_for_scf(include_stabilizers) {
            return Ok(None);
        }
        let cache_list = self.require_cache_list(cache)?;
        let n = structure.natoms;
        let mut total = Array2::zeros((n, n));
        for (term, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            if !include_for_scf(term.as_ref(), include_stabilizers) { continue; }
            let Some(kernel) = term.quadratic_charge_kernel(structure, child_cache)? else {
                return Err(Error::InvalidInput(format!(
                    "{} declares quadratic charge support without a response matrix", term.label(),
                )));
            };
            if kernel.dim() != (n, n) || kernel.iter().any(|x| !x.is_finite()) {
                return Err(Error::InvalidInput(
                    "interaction charge kernel must be finite with shape (natoms, natoms)".into(),
                ));
            }
            for i in 0..n {
                for j in 0..i {
                    let scale = kernel[[i,j]].abs().max(kernel[[j,i]].abs()).max(1.0);
                    if (kernel[[i,j]]-kernel[[j,i]]).abs() > 1.0e-12*scale {
                        return Err(Error::InvalidInput("interaction charge kernel must be symmetric".into()));
                    }
                }
            }
            total += &kernel;
        }
        Ok(Some(total))
    }

    /// Sum fixed-charge geometry derivatives of the physical interaction potentials.
    /// Rows are atom-major Cartesian coordinates and columns are atomic charges.
    pub fn quadratic_charge_geometry_response(
        &self, structure: &Structure, cache: &mut ContainerCache, wavefunction: &ElectronicState,
    ) -> Result<Option<Array2<Real>>> {
        if !self.supports_quadratic_charge() { return Ok(None); }
        let cache_list = self.require_cache_list(cache)?;
        let n = structure.natoms;
        let mut total = Array2::zeros((3*n, n));
        for (term, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            if !include_for_scf(term.as_ref(), false) { continue; }
            let Some(response) = term.quadratic_charge_geometry_response(
                structure, child_cache, wavefunction,
            )? else { return Ok(None); };
            if response.dim() != (3*n, n) || response.iter().any(|x| !x.is_finite()) {
                return Err(Error::InvalidInput(
                    "interaction geometry-charge response must have finite shape (3*natoms, natoms)".into(),
                ));
            }
            total += &response;
        }
        Ok(Some(total))
    }

    pub(crate) fn supports_fixed_charge_curvature(&self) -> bool {
        self.into_iter().filter(|term| include_for_scf(term.as_ref(), false)).all(|term| {
            term.supports_quadratic_charge() && term.supports_fixed_charge_curvature()
        })
    }

    pub(crate) fn fixed_charge_curvature(
        &self, structure: &Structure, cache: &mut ContainerCache, wavefunction: &ElectronicState,
    ) -> Result<FixedChargeCurvature> {
        let dof = 3 * structure.natoms;
        let mut total = FixedChargeCurvature {
            energy: 0.0, gradient: Array1::zeros(dof), hessian: Array2::zeros((dof, dof)),
            mixed: Array2::zeros((dof, structure.natoms)),
        };
        let cache_list = self.require_cache_list(cache)?;
        for (term, child_cache) in self.into_iter().zip(&mut cache_list.list) {
            if !include_for_scf(term.as_ref(), false) { continue; }
            let value = term.fixed_charge_curvature(structure, child_cache, wavefunction)?;
            if value.gradient.len() != dof || value.hessian.dim() != (dof, dof)
                || value.mixed.dim() != (dof, structure.natoms) || !value.energy.is_finite()
                || value.gradient.iter().chain(value.hessian.iter()).chain(value.mixed.iter()).any(|v| !v.is_finite())
            {
                return Err(Error::InvalidInput(format!(
                    "{} returned invalid fixed-charge curvature", term.label()
                )));
            }
            total.energy += value.energy;
            total.gradient += &value.gradient;
            total.hessian += &value.hessian;
            total.mixed += &value.mixed;
        }
        Ok(total)
    }

    pub fn update(&self, structure: &Structure, cache: &mut ContainerCache) -> Result<()> {
        let cache_list = self.require_cache_list(cache)?;
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            child_cache.label = Some(interaction.label().to_string());
            interaction.update(structure, child_cache)?;
        }
        Ok(())
    }

    pub fn get_engrad_nonsc(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        mut gradient: Option<&mut Array2<Real>>,
        mut sigma: Option<&mut Array2<Real>>,
    ) -> Result<Real> {
        let cache_list = self.require_cache_list(cache)?;
        let mut energy = 0.0;
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            energy += interaction.get_engrad_nonsc(
                ctx,
                structure,
                child_cache,
                gradient.as_mut().map(|value| &mut **value),
                sigma.as_mut().map(|value| &mut **value),
            )?;
        }
        Ok(energy)
    }

    pub fn get_energy(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Real> {
        self.get_energy_for_scf(ctx, structure, cache, wavefunction, true)
    }

    /// Add container scalars to the printed SCF electronic subtotal.
    ///
    /// The released binary also contains overlap-aware container callbacks, but
    /// `next_scf` dispatches the direct `get_energy` hook here.  The wavefunction
    /// supplied by the SCF driver is the post-diagonalization, post-Mulliken
    /// accepted source state for the macrocycle.
    pub fn get_energy_for_scf(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        include_stabilizers: bool,
    ) -> Result<Real> {
        let cache_list = self.require_cache_list(cache)?;
        let mut energy = 0.0;
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            if !include_for_scf(interaction.as_ref(), include_stabilizers) {
                continue;
            }
            energy += interaction.get_energy(ctx, structure, child_cache, wavefunction)?;
        }
        Ok(energy)
    }

    pub fn get_engrad_nonsc_energies(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Array1<Real>> {
        let cache_list = self.require_cache_list(cache)?;
        let mut energies = Array1::zeros(structure.natoms);
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            energies += &interaction.get_engrad_nonsc_energies(ctx, structure, child_cache)?;
        }
        Ok(energies)
    }

    pub fn get_energy_energies(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Array1<Real>> {
        self.get_energy_energies_for_scf(ctx, structure, cache, wavefunction, true)
    }

    pub fn get_energy_energies_for_scf(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        include_stabilizers: bool,
    ) -> Result<Array1<Real>> {
        let cache_list = self.require_cache_list(cache)?;
        let mut energies = Array1::zeros(structure.natoms);
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            if !include_for_scf(interaction.as_ref(), include_stabilizers) {
                continue;
            }
            energies +=
                &interaction.get_energy_energies(ctx, structure, child_cache, wavefunction)?;
        }
        Ok(energies)
    }

    pub fn get_potential(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        self.get_potential_for_scf(ctx, structure, cache, wavefunction, potential, true)
    }

    pub fn get_potential_for_scf(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        potential: &mut ScfPotentialScratch,
        include_stabilizers: bool,
    ) -> Result<()> {
        let cache_list = self.require_cache_list(cache)?;
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            if !include_for_scf(interaction.as_ref(), include_stabilizers) {
                continue;
            }
            interaction.get_potential(ctx, structure, child_cache, wavefunction, potential)?;
        }
        Ok(())
    }

    pub fn get_gradient(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        self.get_gradient_for_scf(ctx, structure, cache, wavefunction, gradient, sigma, true)
    }

    pub fn get_gradient_for_scf(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        include_stabilizers: bool,
    ) -> Result<()> {
        let cache_list = self.require_cache_list(cache)?;
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            if !include_for_scf(interaction.as_ref(), include_stabilizers) {
                continue;
            }
            interaction.get_gradient(ctx, structure, child_cache, wavefunction, gradient, sigma)?;
        }
        Ok(())
    }

    pub fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Vec<InteractionResults>> {
        let cache_list = self.require_cache_list(cache)?;
        let mut results = Vec::with_capacity(self.len());
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            results.push(interaction.get_results(ctx, structure, child_cache, wavefunction)?);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::Point3;

    #[derive(Debug)]
    struct DummyInteraction {
        label: &'static str,
        potential: Real,
        energy: Real,
        role: InteractionRole,
    }

    impl InteractionType for DummyInteraction {
        fn label(&self) -> &'static str {
            self.label
        }

        fn role(&self) -> InteractionRole {
            self.role
        }

        fn variable_info(&self) -> PotentialInfo {
            PotentialInfo::atom_resolved()
        }

        fn get_engrad_nonsc(
            &self,
            _ctx: &Context,
            _structure: &Structure,
            _cache: &mut ContainerCache,
            _gradient: Option<&mut Array2<Real>>,
            _sigma: Option<&mut Array2<Real>>,
        ) -> Result<Real> {
            Ok(self.energy)
        }

        fn get_potential(
            &self,
            _ctx: &Context,
            structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &ElectronicState,
            potential: &mut ScfPotentialScratch,
        ) -> Result<()> {
            for atom in 0..structure.natoms {
                potential.vat[[atom, 0]] += self.potential;
            }
            Ok(())
        }

        fn get_energy(
            &self,
            _ctx: &Context,
            _structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &ElectronicState,
        ) -> Result<Real> {
            Ok(self.energy)
        }

        fn get_gradient(
            &self,
            _ctx: &Context,
            structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &ElectronicState,
            gradient: &mut Array2<Real>,
            _sigma: &mut Array2<Real>,
        ) -> Result<()> {
            for atom in 0..structure.natoms {
                gradient[[atom, 0]] += self.potential;
            }
            Ok(())
        }

        fn get_results(
            &self,
            _ctx: &Context,
            _structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &ElectronicState,
        ) -> Result<InteractionResults> {
            Ok(InteractionResults {
                label: Some(self.label.to_string()),
                energy: Some(self.energy),
                ..InteractionResults::default()
            })
        }
    }

    fn test_structure() -> Structure {
        Structure {
            natoms: 1,
            elements: vec![Element::Hydrogen],
            positions: vec![Point3::new(0.0, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        }
    }

    #[test]
    fn test_container_basic() {
        let mut container = Container::new();
        assert!(container.is_empty());
        assert_eq!(container.len(), 0);

        container.push(1);
        container.push(2);
        container.push(3);

        assert!(!container.is_empty());
        assert_eq!(container.len(), 3);

        assert_eq!(container.get(0), Some(&1));
        assert_eq!(container.get(1), Some(&2));
        assert_eq!(container.get(2), Some(&3));
        assert_eq!(container.get(3), None);
    }

    #[test]
    fn test_container_iteration() {
        let container = Container::from(vec![1, 2, 3, 4]);

        let mut sum = 0;
        for item in &container {
            sum += item;
        }
        assert_eq!(sum, 10);

        let mut items = Vec::new();
        for item in container {
            items.push(item);
        }
        assert_eq!(items, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_container_mutability() {
        let mut container = Container::from(vec![1, 2, 3]);

        if let Some(item) = container.get_mut(1) {
            *item = 5;
        }

        assert_eq!(container.get(1), Some(&5));
    }

    #[test]
    fn test_container_pop() {
        let mut container = Container::from(vec![1, 2, 3]);

        assert_eq!(container.pop(), Some(3));
        assert_eq!(container.len(), 2);
        assert_eq!(container.pop(), Some(2));
        assert_eq!(container.len(), 1);
        assert_eq!(container.pop(), Some(1));
        assert_eq!(container.len(), 0);
        assert_eq!(container.pop(), None);
    }

    #[test]
    fn test_interaction_list_reuses_child_caches() {
        let structure = test_structure();
        let basis = crate::basis::BasisSet::new_gfn2(&structure).unwrap();
        let wavefunction = ElectronicState::new(&basis, &structure).unwrap();
        let ctx = Context::default();

        let mut interactions = InteractionList::new();
        interactions.push(Box::new(DummyInteraction {
            label: "a",
            potential: 1.0,
            energy: 2.0,
            role: InteractionRole::Hamiltonian,
        }));
        interactions.push(Box::new(DummyInteraction {
            label: "b",
            potential: 3.0,
            energy: 4.0,
            role: InteractionRole::Hamiltonian,
        }));
        let mut cache = ContainerCache::new();

        interactions.update(&structure, &mut cache).unwrap();
        let energy = interactions
            .get_engrad_nonsc(&ctx, &structure, &mut cache, None, None)
            .unwrap();
        assert_eq!(energy, 6.0);

        let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
        interactions
            .get_potential(&ctx, &structure, &mut cache, &wavefunction, &mut potential)
            .unwrap();
        assert_eq!(potential.vat[[0, 0]], 4.0);

        let results = interactions
            .get_results(&ctx, &structure, &mut cache, &wavefunction)
            .unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].label.as_deref(), Some("a"));
        assert_eq!(results[1].label.as_deref(), Some("b"));
    }

    #[test]
    fn scf_printed_subtotal_uses_direct_container_energy_hook() {
        assert_eq!(
            InteractionList::printed_electronic_subtotal_scalar_hook(),
            ScfContainerScalarHook::DirectEnergy
        );

        let structure = test_structure();
        let basis = crate::basis::BasisSet::new_gfn2(&structure).unwrap();
        let wavefunction = ElectronicState::new(&basis, &structure).unwrap();
        let ctx = Context::default();
        let mut cache = ContainerCache::new();
        let mut interactions = InteractionList::new();
        interactions.push(Box::new(DummyInteraction {
            label: "printed-subtotal",
            potential: 0.0,
            energy: 7.5,
            role: InteractionRole::Hamiltonian,
        }));

        let energy = interactions
            .get_energy_for_scf(&ctx, &structure, &mut cache, &wavefunction, false)
            .unwrap();
        assert_eq!(energy, 7.5);
    }

    #[test]
    fn scf_interaction_filter_skips_stabilizers_when_disabled() {
        let structure = test_structure();
        let basis = crate::basis::BasisSet::new_gfn2(&structure).unwrap();
        let wavefunction = ElectronicState::new(&basis, &structure).unwrap();
        let ctx = Context::default();

        let mut interactions = InteractionList::new();
        interactions.push(Box::new(DummyInteraction {
            label: "hamiltonian",
            potential: 1.0,
            energy: 2.0,
            role: InteractionRole::Hamiltonian,
        }));
        interactions.push(Box::new(DummyInteraction {
            label: "stabilizer",
            potential: 10.0,
            energy: 20.0,
            role: InteractionRole::ScfStabilizer,
        }));

        let mut cache = ContainerCache::new();
        let hamiltonian_energy = interactions
            .get_energy_for_scf(&ctx, &structure, &mut cache, &wavefunction, false)
            .unwrap();
        assert_eq!(hamiltonian_energy, 2.0);

        let full_energy = interactions
            .get_energy_for_scf(&ctx, &structure, &mut cache, &wavefunction, true)
            .unwrap();
        assert_eq!(full_energy, 22.0);

        let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
        interactions
            .get_potential_for_scf(
                &ctx,
                &structure,
                &mut cache,
                &wavefunction,
                &mut potential,
                false,
            )
            .unwrap();
        assert_eq!(potential.vat[[0, 0]], 1.0);

        let mut full_potential = ScfPotentialScratch::new(&structure, &basis, 1);
        interactions
            .get_potential_for_scf(
                &ctx,
                &structure,
                &mut cache,
                &wavefunction,
                &mut full_potential,
                true,
            )
            .unwrap();
        assert_eq!(full_potential.vat[[0, 0]], 11.0);

        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        interactions
            .get_gradient_for_scf(
                &ctx,
                &structure,
                &mut cache,
                &wavefunction,
                &mut gradient,
                &mut sigma,
                false,
            )
            .unwrap();
        assert_eq!(gradient[[0, 0]], 1.0);
    }
}
