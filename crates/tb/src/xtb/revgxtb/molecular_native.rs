//! Single-SCF native molecular tensor method, without reference-engine calls.
use super::MolecularTensorTable;
use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error,Result};
use crate::multicharge::EeqbcFragmentSpec;
use crate::xtb::{EnergyResult,Gxtb,ScfOptions,StateReuse};
use crate::xtb::gxtb::{GxtbCalculation,CpuDensityRequest,GxtbCpuDensityEvaluation,LocalResponseTable};
use mctc::io::{PeriodicBoundary,Structure};
use ndarray::Array2;
use std::sync::Arc;
/// Independent R5 molecular electronic residual. Its coefficients participate
/// from the first native SCF iteration. Chemical transferability depends on the
/// declared training domain and independent validation of the coefficient set.
#[derive(Clone,Debug)]
pub struct NativeMolecularTensorModel {table:Arc<MolecularTensorTable>,fragment:Option<EeqbcFragmentSpec>}
impl NativeMolecularTensorModel {
    /// Construct the native method with an immutable, validated molecular table.
    pub fn new(table:Arc<MolecularTensorTable>)->Self{Self{table,fragment:None}}
    /// Explicit fragment preprocessing, shared with the corresponding baseline.
    pub fn with_fragment(mut self,spec:EeqbcFragmentSpec)->Self{self.fragment=Some(spec);self}
    /// Name distinct from legacy g-xTB and previous experimental models.
    pub fn name(&self)->&'static str{"revgxtb-native-molecular-tensor-r5"}
    /// Prepare the sole native SCF session for a finite geometry.
    pub fn prepare(&self,s:Structure)->Result<NativeMolecularTensorCalculation>{
        if s.periodic!=PeriodicBoundary::None{return Err(Error::InvalidInput("molecular tensor requires finite geometry".into()));}
        let correction=LocalResponseTable::molecular_tensor(Arc::clone(&self.table))?;
        let mut method=Gxtb::default().with_local_response(correction);
        if let Some(spec)=&self.fragment{method=method.with_eeqbc_fragment(spec.clone());}
        Ok(NativeMolecularTensorCalculation{inner:method.prepare(s)?})
    }
}
/// Energy-only molecular tensor session. Nuclear gradients require additional
/// geometric derivatives and are intentionally absent from this research API.
pub struct NativeMolecularTensorCalculation{inner:GxtbCalculation}
impl NativeMolecularTensorCalculation{
    /// Run one native SCF with all corrections active. Check returned convergence.
    pub fn energy(&mut self,o:&ScfOptions)->Result<EnergyResult>{self.inner.energy(o)}
    /// Native AO basis used by the corrected SCF.
    pub fn basis(&self)->&BasisSet{self.inner.basis()}
    /// Current state; convergence is returned by `energy`.
    pub fn state(&self)->Result<Option<&ElectronicState>>{self.inner.state()}
    /// Native AO overlap.
    pub fn overlap(&self)->Result<&Array2<f64>>{self.inner.overlap()}
    /// Evaluate the same corrected functional without an extra SCF.
    pub fn evaluate_density(&self,p:&[Array2<f64>],o:&ScfOptions,r:CpuDensityRequest)->Result<GxtbCpuDensityEvaluation>{self.inner.evaluate_cpu_density(p,o,r)}
    /// Rebuild geometry-owned operators under the established restart policy.
    pub fn replace_structure(&mut self,s:Structure,reuse:StateReuse)->Result<()>{
        if s.periodic!=PeriodicBoundary::None{return Err(Error::InvalidInput("molecular tensor requires finite geometry".into()));}
        self.inner.replace_structure(s,reuse)
    }
}
