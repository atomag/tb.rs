//! Local nonlinear electronic tensor energies in a positive Lowdin density metric.
//! D=S^(1/2) P S^(1/2); shell populations are linear maps of P at fixed geometry.
//! The exact adjoint is F=S^(1/2) V S^(1/2). One immutable metric owner prevents
//! stale geometry reuse. Atomic coordinate ordering: s_alpha,p_alpha/3,s_beta,p_beta/3.
use super::TensorTrain;
use crate::basis::BasisSet;
use crate::error::{Error,Result};
use nalgebra::DMatrix;
use ndarray::Array2;
use std::sync::{Arc,OnceLock};

/// Explicit element-resolved tensor energies. Their physical source and target
/// accuracy remain the responsibility of the separately validated dataset.
#[derive(Clone,Debug,PartialEq)]
pub struct TensorLocalTable { entries: Arc<[(usize,TensorTrain)]>, angular: Arc<[(usize,[f64;4])]> }
impl TensorLocalTable {
    /// Construct an exhaustive table for the selected element set.
    /// Each tensor has two (s-only) or four (s+p) spin-resolved coordinates.
    pub fn new(mut entries:Vec<(usize,TensorTrain)>)->Result<Self> {
        entries.sort_unstable_by_key(|e|e.0);
        if entries.is_empty() || entries.iter().any(|(z,t)|*z==0 || *z>103 || !matches!(t.dimensions(),2|4))
            || entries.windows(2).any(|e|e[0].0==e[1].0) {
            return Err(invalid("invalid element table"));
        }
        Ok(Self{entries:entries.into(),angular:Arc::from([])})
    }
    /// Add independently matched local dipole/quadrupole charge/spin curvatures.
    /// Order is [dipole charge, quadrupole charge, dipole spin, quadrupole spin].
    /// Their zero spherical value avoids overlap with the population tensor.
    pub fn with_angular_coefficients(mut self,mut entries:Vec<(usize,[f64;4])>)->Result<Self> {
        entries.sort_unstable_by_key(|e|e.0);
        if entries.len()!=self.entries.len() || entries.iter().zip(self.entries.iter()).any(|(a,b)|
            a.0!=b.0 || a.1.iter().any(|v|!v.is_finite()) || (b.1.dimensions()==2 && a.1.iter().any(|v|*v!=0.))) {
            return Err(invalid("angular curvatures require the exact finite element set"));
        }
        self.angular=entries.into();Ok(self)
    }
    fn angular(&self,z:usize)->[f64;4] {
        self.angular.binary_search_by_key(&z,|e|e.0).ok().map(|i|self.angular[i].1).unwrap_or([0.;4])
    }
    pub(crate) fn elements(&self)->impl Iterator<Item=usize>+'_ {self.entries.iter().map(|e|e.0)}
    fn model(&self,z:usize)->Result<&TensorTrain> {
        self.entries.binary_search_by_key(&z,|e|e.0).map(|i|&self.entries[i].1)
            .map_err(|_|invalid("missing element tensor"))
    }
}
fn invalid(s:&str)->Error {Error::InvalidInput(format!("revgxtb tensor onsite: {s}"))}
#[derive(Clone,Debug)]
struct Atom {z:usize,ids:[usize;4],n:usize,curvature:[f64;4]}
#[derive(Clone,Debug)]
struct Metric {original:Vec<f64>,root:Vec<f64>}
/// Geometry-owned local tensor correction. Its energy and Fock are evaluated
/// inside the caller's SCF. No reference solver, subprocess or post-SCF update runs.
#[derive(Clone,Debug)]
pub struct TensorOnsite {
    table:Arc<TensorLocalTable>,atoms:Vec<Atom>,nao:usize,
    metric:OnceLock<std::result::Result<Metric,String>>,
}
impl TensorOnsite {
    /// Prepare the native AO topology. The fixed overlap metric is initialized
    /// on the first energy/Fock request and checked on every subsequent request.
    pub fn prepare(table:Arc<TensorLocalTable>,basis:&BasisSet)->Result<Self> {
        let mut atoms=Vec::with_capacity(basis.nsh_at.len());
        for a in 0..basis.nsh_at.len() {
            let z=basis.atomic_numbers[a] as usize;let model=table.model(z)?;
            let mut ids=[0;4];let mut seen=[false;2];
            for sh in basis.ish_at[a]..basis.ish_at[a]+basis.nsh_at[a] {
                let l=basis.shell_cgto(sh)?.angular;
                if l>1 || seen[l] {return Err(invalid("requires one s and at most one p shell"));}
                seen[l]=true;
                let rows:Vec<_>=(0..basis.nao()).filter(|&i|basis.ao2sh[i]==sh).collect();
                match(l,rows.as_slice()) {
                    (0,[i])=>ids[0]=*i,(1,[i,j,k])=>{ids[1]=*i;ids[2]=*j;ids[3]=*k;},
                    _=>return Err(invalid("invalid AO mapping")),
                }
            }
            let n=if seen[1]{4}else{1};
            if !seen[0] || model.dimensions()!=if n==1{2}else{4} {return Err(invalid("tensor coordinate count differs from basis"));}
            atoms.push(Atom{z,ids,n,curvature:table.angular(z)});
        }
        Ok(Self{table,atoms,nao:basis.nao(),metric:OnceLock::new()})
    }
    fn metric(&self,s:&Array2<f64>)->Result<&Metric> {
        let n=self.nao;
        if s.dim()!=(n,n) || s.iter().any(|v|!v.is_finite()) {return Err(invalid("overlap shape or finiteness"));}
        let result=self.metric.get_or_init(||{
            let a=DMatrix::from_fn(n,n,|i,j|s[[i,j]]);
            if (0..n).any(|i|(0..i).any(|j|(s[[i,j]]-s[[j,i]]).abs()>1e-12)) {
                return Err("asymmetric overlap".into());
            }
            let eig=a.symmetric_eigen();
            if eig.eigenvalues.iter().any(|v|!v.is_finite() || *v<=1e-11) {return Err("unresolved overlap eigenvalue".into());}
            let root=&eig.eigenvectors*DMatrix::from_diagonal(&eig.eigenvalues.map(f64::sqrt))*eig.eigenvectors.transpose();
            Ok(Metric{original:s.iter().copied().collect(),root:(0..n*n).map(|k|root[(k/n,k%n)]).collect()})
        });
        let m=result.as_ref().map_err(|s|invalid(s))?;
        if !s.iter().zip(&m.original).all(|(a,b)|a.to_bits()==b.to_bits()) {return Err(invalid("overlap changed without rebuilding tensor owner"));}
        Ok(m)
    }
    fn evaluate(&self,s:&Array2<f64>,p:&[Array2<f64>],mut output:Option<&mut [Array2<f64>]>)->Result<f64> {
        let n=self.nao;
        if !matches!(p.len(),1|2) || p.iter().any(|d|d.dim()!=(n,n) || d.iter().any(|v|!v.is_finite())) {
            return Err(invalid("density shape or finiteness"));
        }
        for d in p {for i in 0..n {for j in 0..i {
            if (d[[i,j]]-d[[j,i]]).abs()>1e-10*(1.+d[[i,j]].abs().max(d[[j,i]].abs())) {return Err(invalid("non-Hermitian density"));}
        }}}
        if let Some(f)=output.as_ref() {
            if f.len()!=p.len() || f.iter().any(|d|d.dim()!=(n,n)) {return Err(invalid("Fock shape"));}
        }
        let metric=self.metric(s)?;let mut energy=0.;let mut work=[0.;320];
        for atom in &self.atoms {
            let model=self.table.model(atom.z)?;let channels=if atom.n==1{1}else{2};let dim=2*channels;
            if model.workspace_len()>work.len() {return Err(invalid("tensor scratch bound"));}
            let mut x=[0.;4];let mut local=[[[0.;4];4];2];
            let angular=atom.curvature.iter().any(|v|*v!=0.);
            for spin in 0..2 {
                let density=&p[if p.len()==1{0}else{spin}];let factor=if p.len()==1{0.5}else{1.};
                for j in 0..atom.n {
                    let rj=&metric.root[atom.ids[j]*n..(atom.ids[j]+1)*n];
                    for k in 0..=j {
                        if k!=j && !angular {continue;}
                        let rk=&metric.root[atom.ids[k]*n..(atom.ids[k]+1)*n];let mut value=0.;
                        for i in 0..n {value+=rj[i]*density.row(i).iter().zip(rk).map(|(a,b)|a*b).sum::<f64>();}
                        local[spin][j][k]=factor*value;local[spin][k][j]=factor*value;
                    }
                    x[spin*channels+usize::from(j>0)]+=local[spin][j][j]/if j>0{3.}else{1.};
                }
            }
            // Explicit spin symmetrization preserves alpha/beta interchange even
            // when offline tensor rounding leaves a small asymmetric remainder.
            let mut g=[0.;4];let mut h=[0.;4];let mut swapped=[0.;4];let mut gs=[0.;4];
            for i in 0..dim {swapped[i]=x[(i+channels)%dim];}
            let e1=model.evaluate_into(&x[..dim],&[0.;4][..dim],&mut work,&mut g[..dim],&mut h[..dim])?;
            let e2=model.evaluate_into(&swapped[..dim],&[0.;4][..dim],&mut work,&mut gs[..dim],&mut h[..dim])?;
            energy+=0.5*(e1+e2);
            for i in 0..dim {g[i]=0.5*(g[i]+gs[(i+channels)%dim]);}
            let mut potential=[[[0.;4];4];2];
            for spin in 0..2 {for j in 0..atom.n {
                potential[spin][j][j]=g[spin*channels+usize::from(j>0)]/if j>0{3.}else{1.};
            }}
            if angular {
                for sector in 0..2 {
                    let sign=if sector==0{1.}else{-1.};let kd=atom.curvature[2*sector];let kq=atom.curvature[2*sector+1];
                    let mut v=[[0.;4];4];let trace=(1..4).map(|i|local[0][i][i]+sign*local[1][i][i]).sum::<f64>()/3.;
                    for i in 1..4 {
                        let d=local[0][0][i]+sign*local[1][0][i];energy+=kd*d*d;
                        v[0][i]=kd*d;v[i][0]=kd*d;
                        for j in 1..4 {
                            let q=local[0][i][j]+sign*local[1][i][j]-if i==j{trace}else{0.};
                            energy+=0.5*kq*q*q;v[i][j]=kq*q;
                        }
                    }
                    for i in 0..4 {for j in 0..4 {potential[0][i][j]+=v[i][j];potential[1][i][j]+=sign*v[i][j];}}
                }
            }
            if let Some(out)=output.as_deref_mut() {
                for (spin,f) in out.iter_mut().enumerate() {for j in 0..atom.n {for k in 0..atom.n {
                    if j!=k && !angular {continue;}
                    let v=if p.len()==1{0.5*(potential[0][j][k]+potential[1][j][k])}else{potential[spin][j][k]};
                    let rj=&metric.root[atom.ids[j]*n..(atom.ids[j]+1)*n];
                    let rk=&metric.root[atom.ids[k]*n..(atom.ids[k]+1)*n];
                    for i in 0..n {let a=v*rj[i];for (out,b) in f.row_mut(i).iter_mut().zip(rk) {*out+=a*b;}}
                }}}
            }
        }
        if !energy.is_finite() {return Err(Error::Numerical("tensor onsite energy overflow".into()));}
        Ok(energy)
    }
    /// Electronic correction at the supplied current SCF density, in Hartree.
    pub fn energy(&self,s:&Array2<f64>,p:&[Array2<f64>])->Result<f64> {self.evaluate(s,p,None)}
    /// Add the exact derivative of this scalar energy to caller-owned Fock matrices.
    pub fn add_fock(&self,s:&Array2<f64>,p:&[Array2<f64>],out:&mut [Array2<f64>])->Result<()> {self.evaluate(s,p,Some(out)).map(|_|())}
}
