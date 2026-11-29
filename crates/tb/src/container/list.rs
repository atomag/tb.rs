//! List container types for managing multiple interactions.

use std::fmt::Debug;
use std::mem;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

use crate::context::Context;
use crate::electronic::ElectronicState;
use crate::error::Result;
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;

use super::cache::{ContainerCache, InteractionCacheList, InteractionResults};
use super::interaction::InteractionType;

/// Wrapped container type for creation of lists
pub struct ContainerNode {
    /// Actual interaction container
    pub raw: Box<dyn InteractionType>,
}

impl ContainerNode {
    /// Create a new container node wrapping the given interaction
    pub fn new(raw: Box<dyn InteractionType>) -> Self {
        Self { raw }
    }
}

impl Debug for ContainerNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContainerNode")
            .field("label", &self.raw.label())
            .finish()
    }
}

/// List of interaction containers, implementing InteractionType for recursive composition
#[derive(Default)]
pub struct ContainerList {
    /// Number of stored containers
    nc: usize,
    /// Raw list of interaction containers
    list: Vec<ContainerNode>,
}

impl Debug for ContainerList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContainerList")
            .field("nc", &self.nc)
            .field("list", &self.list)
            .finish()
    }
}

impl ContainerList {
    /// Create a new empty container list
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a container list with initial capacity
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nc: 0,
            list: Vec::with_capacity(capacity),
        }
    }

    /// Add a container to the list
    pub fn push_back(&mut self, cont: Box<dyn InteractionType>) {
        if self.list.len() <= self.nc {
            resize_node(&mut self.list, None);
        }
        self.list[self.nc] = ContainerNode { raw: cont };
        self.nc += 1;
    }

    /// Remove a container from the list
    pub fn pop(&mut self) -> Option<Box<dyn InteractionType>> {
        if self.nc == 0 {
            return None;
        }
        self.nc -= 1;
        Some(mem::replace(
            &mut self.list[self.nc].raw,
            Box::new(EmptyInteraction),
        ))
    }

    /// Remove a container at a specific index
    pub fn pop_at(&mut self, idx: usize) -> Option<Box<dyn InteractionType>> {
        if self.nc == 0 || idx >= self.nc {
            return None;
        }
        let pos = idx.min(self.nc - 1);
        let cont = mem::replace(&mut self.list[pos].raw, Box::new(EmptyInteraction));
        // Shift elements
        for i in pos..self.nc - 1 {
            self.list[i].raw = mem::replace(&mut self.list[i + 1].raw, Box::new(EmptyInteraction));
        }
        self.nc -= 1;
        Some(cont)
    }

    /// Get the number of stored containers
    pub fn len(&self) -> usize {
        self.nc
    }

    /// Check if the container list is empty
    pub fn is_empty(&self) -> bool {
        self.nc == 0
    }

    /// Get a reference to a container at the given index
    pub fn get(&self, index: usize) -> Option<&dyn InteractionType> {
        if index >= self.nc {
            return None;
        }
        Some(&*self.list[index].raw)
    }

    /// Get a mutable reference to a container at the given index
    pub fn get_mut(&mut self, index: usize) -> Option<&mut dyn InteractionType> {
        if index >= self.nc {
            return None;
        }
        Some(&mut *self.list[index].raw)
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
            .ok_or_else(|| {
                crate::error::Error::InvalidInput("interaction cache payload type mismatch".into())
            })?;

        if list.list.len() != self.nc {
            list.list = (0..self.nc).map(|_| ContainerCache::new()).collect();
        }

        Ok(list)
    }
}

impl InteractionType for ContainerList {
    fn label(&self) -> &'static str {
        "container_list"
    }

    fn variable_info(&self) -> PotentialInfo {
        let mut info = PotentialInfo::default();
        for i in 0..self.nc {
            info = info.max(self.list[i].raw.variable_info());
        }
        info
    }

    fn supports_quadratic_charge(&self) -> bool {
        (0..self.nc).all(|i| self.list[i].raw.supports_quadratic_charge())
    }

    fn quadratic_charge_kernel(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Option<Array2<Real>>> {
        if !self.supports_quadratic_charge() {
            return Ok(None);
        }
        let cache_list = self.require_cache_list(cache)?;
        let n = structure.natoms;
        let mut total = Array2::zeros((n, n));
        for i in 0..self.nc {
            let Some(kernel) = self.list[i].raw.quadratic_charge_kernel(
                structure, &mut cache_list.list[i],
            )? else {
                return Err(crate::error::Error::InvalidInput(format!(
                    "{} declares quadratic charge support without a response matrix",
                    self.list[i].raw.label(),
                )));
            };
            if kernel.dim() != (n, n) || kernel.iter().any(|x| !x.is_finite()) {
                return Err(crate::error::Error::InvalidInput(
                    "interaction charge kernel must be finite with shape (natoms, natoms)".into(),
                ));
            }
            total += &kernel;
        }
        Ok(Some(total))
    }

    fn quadratic_charge_geometry_response(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Option<Array2<Real>>> {
        if !self.supports_quadratic_charge() {
            return Ok(None);
        }
        let cache_list = self.require_cache_list(cache)?;
        let n = structure.natoms;
        let mut total = Array2::zeros((3*n, n));
        for i in 0..self.nc {
            let Some(response) = self.list[i].raw.quadratic_charge_geometry_response(
                structure, &mut cache_list.list[i], wavefunction,
            )? else {
                return Ok(None);
            };
            if response.dim() != (3*n, n) || response.iter().any(|x| !x.is_finite()) {
                return Err(crate::error::Error::InvalidInput(
                    "interaction geometry-charge response must have finite shape (3*natoms, natoms)".into(),
                ));
            }
            total += &response;
        }
        Ok(Some(total))
    }

    fn update(&self, structure: &Structure, cache: &mut ContainerCache) -> Result<()> {
        let cache_list = self.require_cache_list(cache)?;
        for i in 0..self.nc {
            self.list[i]
                .raw
                .update(structure, &mut cache_list.list[i])?;
        }
        Ok(())
    }

    fn get_engrad_nonsc(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        mut gradient: Option<&mut Array2<Real>>,
        mut sigma: Option<&mut Array2<Real>>,
    ) -> Result<Real> {
        let cache_list = self.require_cache_list(cache)?;
        let mut energy = 0.0;
        for i in 0..self.nc {
            energy += self.list[i].raw.get_engrad_nonsc(
                ctx,
                structure,
                &mut cache_list.list[i],
                gradient.as_mut().map(|v| &mut **v),
                sigma.as_mut().map(|v| &mut **v),
            )?;
        }
        Ok(energy)
    }

    fn get_energy(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Real> {
        let cache_list = self.require_cache_list(cache)?;
        let mut energy = 0.0;
        for i in 0..self.nc {
            energy += self.list[i].raw.get_energy(
                ctx,
                structure,
                &mut cache_list.list[i],
                wavefunction,
            )?;
        }
        Ok(energy)
    }

    fn get_potential(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        let cache_list = self.require_cache_list(cache)?;
        for i in 0..self.nc {
            self.list[i].raw.get_potential(
                ctx,
                structure,
                &mut cache_list.list[i],
                wavefunction,
                potential,
            )?;
        }
        Ok(())
    }

    fn get_gradient(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        let cache_list = self.require_cache_list(cache)?;
        for i in 0..self.nc {
            self.list[i].raw.get_gradient(
                ctx,
                structure,
                &mut cache_list.list[i],
                wavefunction,
                gradient,
                sigma,
            )?;
        }
        Ok(())
    }

    fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<InteractionResults> {
        let cache_list = self.require_cache_list(cache)?;
        let results = InteractionResults {
            label: Some(self.label().to_string()),
            ..InteractionResults::default()
        };
        for i in 0..self.nc {
            let _ = self.list[i].raw.get_results(
                ctx,
                structure,
                &mut cache_list.list[i],
                wavefunction,
            )?;
        }
        Ok(results)
    }
}

/// Reallocate list of container nodes
fn resize_node(list: &mut Vec<ContainerNode>, n: Option<usize>) {
    let this_size = list.len();
    let new_size = n.unwrap_or(if this_size == 0 {
        20
    } else {
        this_size + this_size / 2 + 1
    });
    // Manually grow the vector, adding placeholder nodes for new slots
    while list.len() < new_size {
        list.push(ContainerNode {
            raw: Box::new(EmptyInteraction),
        });
    }
}

/// Empty interaction for padding in resize operations
struct EmptyInteraction;

impl InteractionType for EmptyInteraction {
    fn label(&self) -> &'static str {
        "empty"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct DummyInteraction {
        label: &'static str,
    }

    impl InteractionType for DummyInteraction {
        fn label(&self) -> &'static str {
            self.label
        }
    }

    #[test]
    fn test_container_list_basic() {
        let mut list = ContainerList::new();
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);

        list.push_back(Box::new(DummyInteraction { label: "a" }));
        list.push_back(Box::new(DummyInteraction { label: "b" }));
        list.push_back(Box::new(DummyInteraction { label: "c" }));

        assert!(!list.is_empty());
        assert_eq!(list.len(), 3);
        assert_eq!(list.get(0).map(|i| i.label()), Some("a"));
        assert_eq!(list.get(1).map(|i| i.label()), Some("b"));
        assert_eq!(list.get(2).map(|i| i.label()), Some("c"));
        assert_eq!(list.get(3).map(|i| i.label()), None);
    }

    #[test]
    fn test_container_list_pop() {
        let mut list = ContainerList::new();
        list.push_back(Box::new(DummyInteraction { label: "a" }));
        list.push_back(Box::new(DummyInteraction { label: "b" }));

        let item = list.pop();
        assert!(item.is_some());
        assert_eq!(item.unwrap().label(), "b");
        assert_eq!(list.len(), 1);

        let item = list.pop();
        assert!(item.is_some());
        assert_eq!(item.unwrap().label(), "a");
        assert_eq!(list.len(), 0);

        let item = list.pop();
        assert!(item.is_none());
    }

    #[test]
    fn test_container_node() {
        let node = ContainerNode::new(Box::new(DummyInteraction { label: "test" }));
        assert_eq!(node.raw.label(), "test");
    }

    #[test]
    fn test_resize_node() {
        let mut list: Vec<ContainerNode> = Vec::new();
        resize_node(&mut list, None);
        assert_eq!(list.len(), 20);

        let mut list2: Vec<ContainerNode> = Vec::new();
        resize_node(&mut list2, Some(5));
        assert_eq!(list2.len(), 5);
    }
}
