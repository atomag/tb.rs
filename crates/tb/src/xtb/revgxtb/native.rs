//! Independent finite-molecule native research method with a conservative product sector.
use super::ProductTable;
use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error,Result};
use crate::multicharge::EeqbcFragmentSpec;
use crate::xtb::{EnergyResult,Gxtb,ScfOptions};
use crate::xtb::gxtb::{GxtbCalculation,CpuDensityRequest,GxtbCpuDensityEvaluation,LocalResponseTable};
use mctc::io::{PeriodicBoundary,Structure};
use ndarray::Array2;
use std::sync::Arc;

/// Native experimental Hamiltonian: legacy g-xTB plus an explicitly selected
/// paired Coulomb/exchange product operator. Complete WB97M-V parity is unproved.
/// The baseline parameters and SCF defaults are unchanged. Nuclear derivatives
/// and periodic calculation are intentionally absent from this entry.
#[derive(Clone,Debug)]
pub struct NativeProductModel {
    table: Arc<ProductTable>,
    fragment: Option<EeqbcFragmentSpec>,
}
impl NativeProductModel {
    /// Construct a native model from validated immutable atom-only tables.
    pub fn new(table:Arc<ProductTable>)->Self {Self{table,fragment:None}}
    /// Select the same explicit fragment preprocessing as a paired baseline.
    pub fn with_fragment(mut self,spec:EeqbcFragmentSpec)->Self {self.fragment=Some(spec);self}
    /// Exact method identifier, distinct from the full-target research solver.
    pub fn name(&self)->&'static str {"revgxtb-native-product-r2"}
    /// Build the geometry-dependent operator and a fresh SCF session.
    /// No saved molecular density, fitted molecular energy or target DFT call is used.
    pub fn prepare(&self,structure:Structure)->Result<NativeProductCalculation> {
        if structure.periodic!=PeriodicBoundary::None {return Err(Error::InvalidInput(
            "revgxtb native product currently requires a finite molecule".into()));}
        let mut method=Gxtb::default().with_local_response(LocalResponseTable::product_completion(Arc::clone(&self.table))?);
        if let Some(spec)=&self.fragment {method=method.with_eeqbc_fragment(spec.clone());}
        Ok(NativeProductCalculation{inner:method.prepare(structure)?})
    }
}
/// An energy-only native research session. Its private baseline owner prevents
/// accidental access to unimplemented product-sector nuclear derivatives.
pub struct NativeProductCalculation {inner:GxtbCalculation}
impl NativeProductCalculation {
    /// Run the complete self-consistent density-dependent model.
    /// Inspect the returned convergence status before accepting its energy.
    pub fn energy(&mut self,options:&ScfOptions)->Result<EnergyResult> {self.inner.energy(options)}
    /// Prepared native valence basis, without any parent DFT basis expansion.
    pub fn basis(&self)->&BasisSet {self.inner.basis()}
    /// Accepted electronic state for explicit diagnostics after a solve.
    pub fn state(&self)->Result<Option<&ElectronicState>> {self.inner.state()}
    /// Overlap in the same native basis used by the solve.
    pub fn overlap(&self)->Result<&Array2<f64>> {self.inner.overlap()}
    /// Evaluate the complete model energy and optional Fock at a supplied density.
    /// This is an electronic fixed-geometry API with no nuclear-response claim.
    pub fn evaluate_density(&self,p:&[Array2<f64>],options:&ScfOptions,request:CpuDensityRequest)->Result<GxtbCpuDensityEvaluation> {
        self.inner.evaluate_cpu_density(p,options,request)
    }
}
