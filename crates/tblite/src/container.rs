//! Container types for storing interactions.
//!
//! This module provides the generic list/cache helpers plus the calculator-owned
//! interaction lifecycle used by the xTB runtime.

use std::iter::IntoIterator;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

use crate::context::Context;
use crate::error::{Error, Result};
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;

/// Restart data cache for interaction containers
#[derive(Debug, Default)]
pub struct ContainerCache {
    /// Label identifying this contribution
    pub label: Option<String>,
    /// Actual restart data (opaque)
    pub raw: Option<Box<dyn std::any::Any>>,
}

impl Clone for ContainerCache {
    fn clone(&self) -> Self {
        Self {
            label: self.label.clone(),
            raw: None, // We can't clone dyn Any, so reset to None
        }
    }
}

impl ContainerCache {
    /// Create a new empty container cache
    pub fn new() -> Self {
        Self::default()
    }
}

/// Aggregated result metadata exposed by calculator-owned interactions.
#[derive(Debug, Clone, Default)]
pub struct InteractionResults {
    pub label: Option<String>,
    pub energy: Option<Real>,
    pub solvation_model: Option<String>,
    pub solvation_energy: Option<Real>,
    pub solvation_energy_elec: Option<Real>,
    pub solvation_energy_cds: Option<Real>,
    pub solvation_energy_cm5: Option<Real>,
    pub solvation_energy_shift: Option<Real>,
}

/// Child-cache payload stored inside a top-level interaction cache.
#[derive(Debug, Clone, Default)]
pub struct InteractionCacheList {
    pub list: Vec<ContainerCache>,
}

/// Calculator-owned interaction contract mirroring the upstream container
/// lifecycle used inside xTB.
pub trait InteractionType {
    fn label(&self) -> &'static str {
        "interaction"
    }

    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::default()
    }

    fn update(&self, _structure: &Structure, _cache: &mut ContainerCache) -> Result<()> {
        Ok(())
    }

    fn get_engrad_nonsc(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _gradient: Option<&mut Array2<Real>>,
        _sigma: Option<&mut Array2<Real>>,
    ) -> Result<Real> {
        Ok(0.0)
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<Real> {
        Ok(0.0)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
        _potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        Ok(())
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
        _gradient: &mut Array2<Real>,
        _sigma: &mut Array2<Real>,
    ) -> Result<()> {
        Ok(())
    }

    fn get_results(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<InteractionResults> {
        let mut results = InteractionResults::default();
        results.label = Some(self.label().to_string());
        Ok(results)
    }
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

pub type InteractionList = Container<Box<dyn InteractionType>>;

impl InteractionList {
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
        wavefunction: &Wavefunction,
    ) -> Result<Real> {
        let cache_list = self.require_cache_list(cache)?;
        let mut energy = 0.0;
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            energy += interaction.get_energy(ctx, structure, child_cache, wavefunction)?;
        }
        Ok(energy)
    }

    pub fn get_potential(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        let cache_list = self.require_cache_list(cache)?;
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            interaction.get_potential(ctx, structure, child_cache, wavefunction, potential)?;
        }
        Ok(())
    }

    pub fn get_gradient(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        let cache_list = self.require_cache_list(cache)?;
        for (interaction, child_cache) in self.into_iter().zip(cache_list.list.iter_mut()) {
            interaction.get_gradient(ctx, structure, child_cache, wavefunction, gradient, sigma)?;
        }
        Ok(())
    }

    pub fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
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
    }

    impl InteractionType for DummyInteraction {
        fn label(&self) -> &'static str {
            self.label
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
            _wavefunction: &Wavefunction,
            potential: &mut ScfPotentialScratch,
        ) -> Result<()> {
            for atom in 0..structure.natoms {
                potential.vat[[atom, 0]] += self.potential;
            }
            Ok(())
        }

        fn get_results(
            &self,
            _ctx: &Context,
            _structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &Wavefunction,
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
        let wavefunction = Wavefunction::new(&basis, &structure).unwrap();
        let ctx = Context::default();
        let mut interactions = InteractionList::new();
        interactions.push(Box::new(DummyInteraction {
            label: "a",
            potential: 1.0,
            energy: 2.0,
        }));
        interactions.push(Box::new(DummyInteraction {
            label: "b",
            potential: 3.0,
            energy: 4.0,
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
}
