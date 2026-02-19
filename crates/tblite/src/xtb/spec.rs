//! Hamiltonian specification
//!
//! Reference: tblite/src/tblite/xtb/spec.f90
//!
//! This module defines the abstract interface for different tight-binding
//! Hamiltonian specifications (GFN1, GFN2, IPEA1, etc.)

use mctc::io::Element;

/// Bond type for diatomic scaling
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondType {
    Sigma,
    Pi,
    Delta,
}

/// Hamiltonian specification trait
///
/// This trait defines the interface for different tight-binding
/// Hamiltonian specifications (GFN1, GFN2, IPEA1, etc.)
pub trait HamiltonianSpec {
    /// Get self-energy for element and shell
    fn get_selfenergy(&self, element: Element, shell: usize) -> f64;

    /// Get coordination number shift
    fn get_cnshift(&self, cn: f64, element: Element, shell: usize) -> f64;

    /// Get coordination number energy shift (EN-weighted)
    fn get_cnenshift(&self, cn: f64, en: f64, element: Element, shell: usize) -> f64;

    /// Get first-order charge shift
    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64;

    /// Get second-order charge shift
    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64;

    /// Get Hamiltonian scaling factor
    fn get_hscale(
        &self,
        element_i: Element,
        element_j: Element,
        shell_i: usize,
        shell_j: usize,
    ) -> f64;

    /// Get shell polynomial (distance scaling)
    fn get_shpoly(&self, element: Element, shell: usize) -> f64;

    /// Get reference occupation
    fn get_reference_occ(&self, element: Element, shell: usize) -> f64;

    /// Get diatomic frame scaling (sigma/pi/delta)
    fn get_diat_scale(&self, element_i: Element, element_j: Element, bond_type: BondType) -> f64;
}
