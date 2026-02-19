//! Container types for storing interactions
//!
//! Provides list/vector container for storing interactions and iteration support.
//! Also provides a cache type for restart data.

use std::iter::IntoIterator;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
