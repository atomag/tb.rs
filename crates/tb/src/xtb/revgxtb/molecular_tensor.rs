//! Environment-dependent separable molecular electronic energy.
//!
//! E = sum_A e_Z(D_A) + sum_AB sum_k [b(r)^T L R]_k phi_k(D_A,D_B,D_AB).
//! D=S^(1/2) P S^(1/2). The two factor cores separate geometry and electronic
//! invariants; cubic terms give a density-dependent response. All Focks are the
//! analytic derivative of the same scalar. Dataset accuracy is a separate gate.
use crate::basis::BasisSet;
use crate::error::{Error,Result};
use mctc::io::{Structure,PeriodicBoundary};
use nalgebra::DMatrix;
use ndarray::Array2;
use std::sync::{Arc,OnceLock};
const Z:[usize;4]=[1,3,6,8];
const PAIRS:[(usize,usize);6]=[(1,1),(1,3),(1,6),(1,8),(3,6),(6,6)];
const NS:usize=17;
const NP:usize=41;
const NR:usize=12;
fn invalid(s:&str)->Error {Error::InvalidInput(format!("revgxtb molecular tensor: {s}"))}
fn valence(z:usize)->f64 {match z {1|3=>1.,6=>4.,8=>6.,_=>0.}}
/// Two factor cores for radial and electronic invariant modes.
#[derive(Clone,Debug,PartialEq)]
pub struct MolecularPairCore {rank:usize,left:Vec<f64>,right:Vec<f64>}
impl MolecularPairCore {
    /// Construct row-major cores of shapes (12,rank) and (rank,41).
    /// The accepted coefficient order is fixed by the documented R5 feature schema.
    pub fn new(rank:usize,left:Vec<f64>,right:Vec<f64>)->Result<Self> {
        if rank==0 || rank>NR || left.len()!=NR*rank || right.len()!=rank*NP
            || left.iter().chain(&right).any(|x|!x.is_finite()) {return Err(invalid("invalid factor core"));}
        Ok(Self{rank,left,right})
    }
}
/// Molecular electronic coefficients. Element order is H,Li,C,O. Pair order is
/// H-H,H-Li,H-C,H-O,Li-C,C-C. Coefficients are immutable and independently sourced.
#[derive(Clone,Debug,PartialEq)]
pub struct MolecularTensorTable {atomic:[[f64;NS];4],pairs:Vec<MolecularPairCore>}
impl MolecularTensorTable {
    /// Construct 4*17 local coefficients and the six radial/electronic core pairs.
    pub fn new(atomic:Vec<f64>,pairs:Vec<MolecularPairCore>)->Result<Self> {
        if atomic.len()!=4*NS || pairs.len()!=PAIRS.len() || atomic.iter().any(|v|!v.is_finite()) {
            return Err(invalid("invalid molecular coefficient table"));
        }
        let mut a=[[0.;NS];4];for (out,row) in a.iter_mut().zip(atomic.chunks_exact(NS)){out.copy_from_slice(row);}
        Ok(Self{atomic:a,pairs})
    }
    /// Construct the same model with full-rank factor cores from a flat reference
    /// expansion. Intended for fitting/replay; compressed production cores can be
    /// constructed through `new` without changing the scalar definition.
    pub fn from_coefficients(coefficients:Vec<f64>)->Result<Self> {
        if coefficients.len()!=4*NS+6*NR*NP || coefficients.iter().any(|v|!v.is_finite()) {
            return Err(invalid("invalid dense reference coefficients"));
        }
        let mut pairs=Vec::new();
        for row in coefficients[4*NS..].chunks_exact(NR*NP) {
            let mut id=vec![0.;NR*NR];for i in 0..NR{id[i*NR+i]=1.;}
            pairs.push(MolecularPairCore::new(NR,id,row.to_vec())?);
        }
        Self::new(coefficients[..4*NS].to_vec(),pairs)
    }
    /// Decode the R5MT0001 little-endian format: 68 atomic f64 coefficients,
    /// followed by six records (u32 rank, 12*rank f64 left, rank*41 f64 right).
    /// Nonfinite values, truncated arrays and trailing bytes are rejected.
    pub fn from_bytes(bytes:&[u8])->Result<Self> {
        if bytes.get(..8)!=Some(b"R5MT0001".as_slice()){return Err(invalid("unsupported binary schema"));}
        let mut offset=8;
        fn take<'a>(b:&'a [u8],o:&mut usize,n:usize)->Result<&'a [u8]>{
            let end=o.checked_add(n).ok_or_else(||invalid("byte count overflow"))?;
            let v=b.get(*o..end).ok_or_else(||invalid("truncated table"))?;*o=end;Ok(v)
        }
        fn values(b:&[u8],o:&mut usize,n:usize)->Result<Vec<f64>>{
            let p=take(b,o,n*8)?;Ok(p.chunks_exact(8).map(|v|f64::from_le_bytes(v.try_into().expect("fixed-size chunk"))).collect())
        }
        let atomic=values(bytes,&mut offset,4*NS)?;let mut pairs=Vec::new();
        for _ in 0..6{
            let rank=u32::from_le_bytes(take(bytes,&mut offset,4)?.try_into().expect("four-byte rank")) as usize;
            if rank==0 || rank>NR{return Err(invalid("invalid binary rank"));}
            let left=values(bytes,&mut offset,NR*rank)?;let right=values(bytes,&mut offset,rank*NP)?;
            pairs.push(MolecularPairCore::new(rank,left,right)?);
        }
        if offset!=bytes.len(){return Err(invalid("trailing parameter bytes"));}Self::new(atomic,pairs)
    }
    pub(crate) fn elements(&self)->impl Iterator<Item=usize> {Z.into_iter()}
}
#[derive(Clone,Debug)]
struct Atom {z:usize,n:usize,ids:[usize;4]}
#[derive(Clone,Debug)]
struct Pair {a:usize,b:usize,u:[f64;3],coeff:[f64;NP],symmetric:bool}
#[derive(Clone,Debug)]
struct Metric {original:Array2<f64>,root:Array2<f64>}
/// Geometry-owned molecular electronic correction. It is evaluated inside the
/// existing native SCF; no target solver, stored molecular state or second SCF is used.
#[derive(Clone,Debug)]
pub struct MolecularTensorCorrection {
    table:Arc<MolecularTensorTable>,atoms:Vec<Atom>,pairs:Vec<Pair>,nao:usize,
    metric:OnceLock<std::result::Result<Metric,String>>,
}
fn radial(r:f64)->Result<[f64;NR]> {
    if !r.is_finite() || r<0.5{return Err(invalid("distance below 0.5 bohr"));}
    let mut b=[0.;NR];if r>=15.{return Ok(b);}
    let t=((r-13.)/2.).max(0.);let envelope=1.-10.*t.powi(3)+15.*t.powi(4)-6.*t.powi(5);
    for (i,v) in b.iter_mut().enumerate(){*v=envelope*(-0.5*(r-(1.5+i as f64)).powi(2)).exp();}
    Ok(b)
}
fn polynomial(x:&[f64;16])->([f64;NP],[[f64;16];NP]) {
    let mut f=[0.;NP];let mut g=[[0.;16];NP];f[0]=1.;
    for j in 0..9 {f[1+j]=x[j];g[1+j][j]=1.;f[10+j]=0.5*x[j]*x[j];g[10+j][j]=x[j];}
    for (k,(a,b)) in [(0,2),(1,3),(0,3),(1,2),(14,15)].into_iter().enumerate(){
        f[19+k]=x[a]*x[b];g[19+k][a]+=x[b];g[19+k][b]+=x[a];
    }
    for (k,a) in [(24,14),(25,15)] {f[k]=0.5*x[a]*x[a];g[k][a]=x[a];}
    for j in 0..5 {
        f[26+j]=0.5*x[9+j]*x[9+j];g[26+j][9+j]=x[9+j];
        for (k,a) in [(31+j,0),(36+j,2)] {
            f[k]=0.5*x[a]*x[4+j]*x[4+j];g[k][a]=0.5*x[4+j]*x[4+j];g[k][4+j]=x[a]*x[4+j];
        }
    }
    (f,g)
}
impl MolecularTensorCorrection {
    /// Prepare fixed geometry coefficients and native s/p AO maps.
    pub fn prepare(table:Arc<MolecularTensorTable>,s:&Structure,b:&BasisSet)->Result<Self> {
        if s.periodic!=PeriodicBoundary::None || s.natoms!=s.positions.len() || s.natoms!=b.nsh_at.len()
            || s.natoms!=s.elements.len() || s.positions.iter().any(|p|p.iter().any(|x|!x.is_finite())) {
            return Err(invalid("finite geometry and matching native basis required"));
        }
        let mut atoms=Vec::new();
        for a in 0..s.natoms {
            let z=s.elements[a].atomic_number() as usize;
            if !Z.contains(&z) || b.atomic_numbers.get(a).map(|v|*v as usize)!=Some(z) {return Err(invalid("unsupported element or mapping"));}
            let mut atom=Atom{z,n:0,ids:[0;4]};let mut seen=[false;2];
            for sh in b.ish_at[a]..b.ish_at[a]+b.nsh_at[a] {
                let l=b.shell_cgto(sh)?.angular;
                if l>1 || seen[l]{return Err(invalid("requires one s and at most one p shell"));}seen[l]=true;
                let ids:Vec<_>=(0..b.nao()).filter(|&i|b.ao2sh[i]==sh).collect();
                match(l,ids.as_slice()) {(0,[i])=>atom.ids[0]=*i,(1,[y,z,x])=>{atom.ids[1]=*x;atom.ids[2]=*y;atom.ids[3]=*z;},_=>return Err(invalid("AO layout"))}
            }
            if !seen[0]{return Err(invalid("missing s shell"));}atom.n=if seen[1]{4}else{1};atoms.push(atom);
        }
        let mut pairs=Vec::new();
        for i in 0..s.natoms {for j in i+1..s.natoms {
            let (a,b)=if atoms[i].z<=atoms[j].z{(i,j)}else{(j,i)};
            let d=s.positions[b]-s.positions[a];let r=d.norm();let w=radial(r)?;
            if r>=15.{continue;}
            let key=(atoms[a].z,atoms[b].z);let k=PAIRS.iter().position(|p|*p==key).ok_or_else(||invalid("unsupported close element pair"))?;
            let core=&table.pairs[k];let mut left=[0.;NR];let mut coeff=[0.;NP];
            for (i,row) in core.left.chunks_exact(core.rank).enumerate(){for (v,c) in left.iter_mut().zip(row){*v+=w[i]*c;}}
            for (v,row) in left.iter().zip(core.right.chunks_exact(NP)){for (out,c) in coeff.iter_mut().zip(row){*out+=v*c;}}
            pairs.push(Pair{a,b,u:[d.x/r,d.y/r,d.z/r],coeff,symmetric:key.0==key.1});
        }}
        Ok(Self{table,atoms,pairs,nao:b.nao(),metric:OnceLock::new()})
    }
    fn metric(&self,s:&Array2<f64>)->Result<&Metric> {
        let n=self.nao;if s.dim()!=(n,n) || s.iter().any(|v|!v.is_finite()){return Err(invalid("overlap shape"));}
        let result=self.metric.get_or_init(||{
            if (0..n).any(|i|(0..i).any(|j|(s[[i,j]]-s[[j,i]]).abs()>1e-12)){return Err("asymmetric overlap".into());}
            let e=DMatrix::from_fn(n,n,|i,j|s[[i,j]]).symmetric_eigen();
            if e.eigenvalues.iter().any(|v|!v.is_finite() || *v<=1e-11){return Err("unresolved overlap".into());}
            let root=&e.eigenvectors*DMatrix::from_diagonal(&e.eigenvalues.map(f64::sqrt))*e.eigenvectors.transpose();
            Ok(Metric{original:s.clone(),root:Array2::from_shape_fn((n,n),|(i,j)|root[(i,j)])})
        });
        let m=result.as_ref().map_err(|v|invalid(v))?;
        if !s.iter().zip(&m.original).all(|(a,b)|a.to_bits()==b.to_bits()){return Err(invalid("geometry metric changed without preparation"));}Ok(m)
    }
    fn evaluate(&self,s:&Array2<f64>,p:&[Array2<f64>],mut output:Option<&mut [Array2<f64>]>)->Result<f64> {
        let n=self.nao;
        if !matches!(p.len(),1|2) || p.iter().any(|d|d.dim()!=(n,n) || d.iter().any(|v|!v.is_finite())) {return Err(invalid("density shape or finiteness"));}
        for d in p {for i in 0..n {for j in 0..i {if (d[[i,j]]-d[[j,i]]).abs()>1e-10*(1.+d[[i,j]].abs().max(d[[j,i]].abs())){return Err(invalid("asymmetric density"));}}}}
        if let Some(out)=output.as_ref(){if out.len()!=p.len() || out.iter().any(|v|v.dim()!=(n,n)){return Err(invalid("Fock shape"));}}
        let metric=self.metric(s)?;let root=&metric.root;
        let d:Vec<_>=(0..2).map(|sp|root.dot(&p[if p.len()==1{0}else{sp}]).dot(root)*if p.len()==1{0.5}else{1.}).collect();
        let mut v=vec![Array2::<f64>::zeros((n,n));2];let mut energy=0.;
        let mut values=Vec::with_capacity(self.atoms.len());
        for a in &self.atoms {
            let mut x=[valence(a.z),0.,0.,0.];
            for sp in 0..2 {let sign=if sp==0{1.}else{-1.};for &i in &a.ids[..a.n]{x[0]-=d[sp][[i,i]];x[2]+=sign*d[sp][[i,i]];}x[1]+=d[sp][[a.ids[0],a.ids[0]]];x[3]+=sign*d[sp][[a.ids[0],a.ids[0]]];}
            values.push(x);let c=&self.table.atomic[Z.iter().position(|z|*z==a.z).expect("validated element")];let mut f=[0.;NS];let mut g=[[0.;4];NS];
            f[0]=1.;f[1]=x[0];g[1][0]=1.;f[2]=x[1];g[2][1]=1.;
            for (k,aa,b) in [(3,0,0),(4,1,1),(5,0,1),(6,2,2),(7,3,3),(8,2,3)] {let scale=if aa==b{0.5}else{1.};f[k]=scale*x[aa]*x[b];g[k][aa]+=scale*x[b];g[k][b]+=scale*x[aa];}
            f[13]=x[0].powi(3)/3.;g[13][0]=x[0]*x[0];f[14]=x[1].powi(3)/3.;g[14][1]=x[1]*x[1];
            f[15]=0.5*x[0]*x[0]*x[1];g[15][0]=x[0]*x[1];g[15][1]=0.5*x[0]*x[0];
            f[16]=0.5*x[0]*x[1]*x[1];g[16][0]=0.5*x[1]*x[1];g[16][1]=x[0]*x[1];
            let mut grad=[0.;4];for k in 0..NS{energy+=c[k]*f[k];for (v,g) in grad.iter_mut().zip(&g[k]){*v+=c[k]*g;}}
            for sp in 0..2 {let sign=if sp==0{1.}else{-1.};for &i in &a.ids[..a.n]{v[sp][[i,i]]+=-grad[0]+sign*grad[2];}v[sp][[a.ids[0],a.ids[0]]]+=grad[1]+sign*grad[3];}
            if a.n==4 {for sector in 0..2 {
                let sign=if sector==0{1.}else{-1.};let kd=c[9+sector*2];let kq=c[10+sector*2];
                let trace=(1..4).map(|i|d[0][[a.ids[i],a.ids[i]]]+sign*d[1][[a.ids[i],a.ids[i]]]).sum::<f64>()/3.;
                for i in 1..4 {let dip=d[0][[a.ids[0],a.ids[i]]]+sign*d[1][[a.ids[0],a.ids[i]]];energy+=kd*dip*dip;
                    for sp in 0..2 {let factor=if sp==0{1.}else{sign};v[sp][[a.ids[0],a.ids[i]]]+=factor*kd*dip;v[sp][[a.ids[i],a.ids[0]]]+=factor*kd*dip;}
                    for j in 1..4 {let q=d[0][[a.ids[i],a.ids[j]]]+sign*d[1][[a.ids[i],a.ids[j]]]-if i==j{trace}else{0.};energy+=0.5*kq*q*q;
                        for sp in 0..2 {v[sp][[a.ids[i],a.ids[j]]]+=if sp==0{kq*q}else{sign*kq*q};}
                    }
                }
            }}
        }
        for pair in &self.pairs {
            let a=&self.atoms[pair.a];let b=&self.atoms[pair.b];let mut x=[0.;16];
            x[..4].copy_from_slice(&[values[pair.a][0],values[pair.a][1],values[pair.b][0],values[pair.b][1]]);
            x[14]=values[pair.a][2];x[15]=values[pair.b][2];
            let mut maps=[[[0.;4];4];5];maps[0][0][0]=1.;
            for i in 0..3 {maps[1][0][i+1]=pair.u[i];maps[2][i+1][0]=pair.u[i];for j in 0..3{maps[3][i+1][j+1]=pair.u[i]*pair.u[j];maps[4][i+1][j+1]=0.5*((if i==j{1.}else{0.})-pair.u[i]*pair.u[j]);}}
            for k in 0..5 {for i in 0..a.n {for j in 0..b.n {let aa=d[0][[a.ids[i],b.ids[j]]];let bb=d[1][[a.ids[i],b.ids[j]]];x[4+k]+=maps[k][i][j]*(aa+bb);x[9+k]+=maps[k][i][j]*(aa-bb);}}}
            let (mut f,mut g)=polynomial(&x);
            if pair.symmetric {let swap=[2,3,0,1,4,6,5,7,8,9,11,10,12,13,15,14];let mut xx=[0.;16];let sign=|i|if matches!(i,5|6|10|11){-1.}else{1.};
                for i in 0..16{xx[i]=x[swap[i]]*sign(i);}let (ff,gg)=polynomial(&xx);
                for k in 0..NP{f[k]=0.5*(f[k]+ff[k]);for val in &mut g[k]{*val*=0.5;}for i in 0..16{g[k][swap[i]]+=0.5*gg[k][i]*sign(i);}}
            }
            let mut grad=[0.;16];for k in 0..NP {energy+=pair.coeff[k]*f[k];for (out,g) in grad.iter_mut().zip(&g[k]){*out+=pair.coeff[k]*g;}}
            for (k,atom,mag) in [(0,a,14),(2,b,15)] {for sp in 0..2 {let sign=if sp==0{1.}else{-1.};for &i in &atom.ids[..atom.n]{v[sp][[i,i]]+=-grad[k]+sign*grad[mag];}v[sp][[atom.ids[0],atom.ids[0]]]+=grad[k+1];}}
            for k in 0..5 {for i in 0..a.n {for j in 0..b.n {for sp in 0..2 {let sign=if sp==0{1.}else{-1.};let value=0.5*(grad[4+k]+sign*grad[9+k])*maps[k][i][j];v[sp][[a.ids[i],b.ids[j]]]+=value;v[sp][[b.ids[j],a.ids[i]]]+=value;}}}}
        }
        if !energy.is_finite() || v.iter().any(|m|m.iter().any(|x|!x.is_finite())) {return Err(Error::Numerical("molecular tensor overflow".into()));}
        if let Some(out)=output.as_deref_mut(){for (sp,out) in out.iter_mut().enumerate(){let potential=if p.len()==1{(&v[0]+&v[1])*0.5}else{v[sp].clone()};*out+=&root.dot(&potential).dot(root);}}
        Ok(energy)
    }
    /// Electronic correction evaluated at the current native SCF density.
    pub fn energy(&self,s:&Array2<f64>,p:&[Array2<f64>])->Result<f64>{self.evaluate(s,p,None)}
    /// Add the exact fixed-geometry density derivative to the native Fock.
    pub fn add_fock(&self,s:&Array2<f64>,p:&[Array2<f64>],out:&mut [Array2<f64>])->Result<()> {self.evaluate(s,p,Some(out)).map(|_|())}
}
