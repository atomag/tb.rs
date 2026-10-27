//! A single native SCF with a nonlinear tensor electronic-energy correction.
use super::{TensorLocalTable,ProductTable};
use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error,Result};
use crate::multicharge::EeqbcFragmentSpec;
use crate::xtb::{EnergyResult,Gxtb,ScfOptions,StateReuse};
use crate::xtb::gxtb::{GxtbCalculation,CpuDensityRequest,GxtbCpuDensityEvaluation,LocalResponseTable};
use mctc::io::{PeriodicBoundary,Structure};
use ndarray::Array2;
use std::sync::Arc;

/// Explicit tensor-corrected native model. The correction participates in every
/// native energy and Fock evaluation. One SCF starts from the native initial guess.
/// Dataset chemical accuracy is a separate gate from the variational implementation.
#[derive(Clone,Debug)]
pub struct NativeTensorModel {
    table:Arc<TensorLocalTable>, product:Option<Arc<ProductTable>>, fragment:Option<EeqbcFragmentSpec>,
}
impl NativeTensorModel {
    /// Use a validated, immutable electronic tensor table.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tb::xtb::revgxtb::{TensorCore,TensorTrain,TensorLocalTable,NativeTensorModel};
    /// use mctc::io::{Element,Structure};
    /// use nalgebra::Point3;
    /// let tensor=TensorTrain::new(vec![TensorCore::new(1,1,1,vec![0.]).unwrap(),
    ///     TensorCore::new(1,1,1,vec![1.]).unwrap()],vec![0.5;2],vec![0.5;2]).unwrap();
    /// let table=Arc::new(TensorLocalTable::new(vec![(1,tensor)]).unwrap());
    /// let model=NativeTensorModel::new(table);
    /// let hydrogen=Structure::new(vec![Element::H,Element::H],
    ///     vec![Point3::origin(),Point3::new(0.,0.,1.4)]).unwrap();
    /// let result=model.prepare(hydrogen).unwrap().energy(&Default::default()).unwrap();
    /// assert!(result.convergence.converged);
    /// ```
    pub fn new(table:Arc<TensorLocalTable>)->Self {Self{table,product:None,fragment:None}}
    /// Select the same explicit fragment preprocessing as the comparison baseline.
    pub fn with_fragment(mut self,spec:EeqbcFragmentSpec)->Self {self.fragment=Some(spec);self}
    /// Explicitly combine the independently validated paired-product operator.
    /// Its adequacy as a physical residual requires a separate chemical test.
    pub fn with_product(mut self,table:Arc<ProductTable>)->Self {self.product=Some(table);self}
    /// Identifier distinct from the full-target research driver and legacy g-xTB.
    pub fn name(&self)->&'static str {"revgxtb-native-tensor-r4"}
    /// Prepare one finite native SCF session; there is no preliminary baseline solve.
    pub fn prepare(&self,s:Structure)->Result<NativeTensorCalculation> {
        if s.periodic!=PeriodicBoundary::None {return Err(Error::InvalidInput("native tensor model is finite-only".into()));}
        let correction=LocalResponseTable::tensor_native(Arc::clone(&self.table),self.product.clone())?;
        let mut method=Gxtb::default().with_local_response(correction);
        if let Some(spec)=&self.fragment {method=method.with_eeqbc_fragment(spec.clone());}
        Ok(NativeTensorCalculation{inner:method.prepare(s)?})
    }
}
/// Single-owner corrected electronic calculation. Unsupported nuclear derivatives
/// are absent from the interface and rejected by the underlying correction hook.
pub struct NativeTensorCalculation {inner:GxtbCalculation}
impl NativeTensorCalculation {
    /// Solve once with the tensor correction present from the first Fock evaluation.
    pub fn energy(&mut self,o:&ScfOptions)->Result<EnergyResult> {self.inner.energy(o)}
    /// Basis in the same native representation as the SCF state.
    pub fn basis(&self)->&BasisSet {self.inner.basis()}
    /// Current logical electronic state; convergence is reported by `energy`.
    pub fn state(&self)->Result<Option<&ElectronicState>> {self.inner.state()}
    /// Fixed-geometry native overlap.
    pub fn overlap(&self)->Result<&Array2<f64>> {self.inner.overlap()}
    /// Full corrected objective at a supplied density, without running another SCF.
    pub fn evaluate_density(&self,p:&[Array2<f64>],o:&ScfOptions,r:CpuDensityRequest)->Result<GxtbCpuDensityEvaluation> {
        self.inner.evaluate_cpu_density(p,o,r)
    }
    /// Rebuild geometry-owned tensors and overlap data using the standard reuse policy.
    pub fn replace_structure(&mut self,s:Structure,reuse:StateReuse)->Result<()> {
        if s.periodic!=PeriodicBoundary::None {return Err(Error::InvalidInput("native tensor model is finite-only".into()));}
        self.inner.replace_structure(s,reuse)
    }
}
