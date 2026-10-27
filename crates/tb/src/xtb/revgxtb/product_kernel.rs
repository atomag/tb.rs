//! Conservative paired Coulomb/exchange completion of zero-overlap products.
//!
//! E_J = 2 X.M.X; E_K = -sum_spin M_ij,kl (A_ik B_jl + X_il X_kj).
//! A, B and X are the two onsite blocks and their interatomic density block.
//! For a restricted total density the exchange term carries a factor of 1/2.
//! The Fock and its linear response below differentiate this exact scalar.
use super::ProductTable;
use crate::basis::BasisSet;
use crate::error::{Error,Result};
use crate::xtb::qvszp::gxtb_qvszp_basis_table;
use mctc::io::{PeriodicBoundary,Structure};
use ndarray::Array2;

#[derive(Clone,Debug)]
struct Atom { ids:[usize;4], n:usize, z:usize }
#[derive(Clone,Debug)]
struct Pair { a:Atom,b:Atom,m:[f64;256] }
/// Prepared finite-geometry product operator in the native valence AO space.
/// This is an explicit selected two-electron sector, with no target DFT calls.
/// Geometry derivatives and periodic image products are outside this interface.
#[derive(Clone,Debug)]
pub struct ProductCompletion { nao:usize,pairs:Vec<Pair> }
fn invalid(s:&str)->Error {Error::InvalidInput(format!("revgxtb product kernel: {s}"))}
fn dot(a:[f64;3],b:[f64;3])->f64 {a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}
fn cross(a:[f64;3],b:[f64;3])->[f64;3] {[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
fn tensor(gram:[[f64;4];4],quad:f64,u:[f64;3])->[f64;256] {
    let axis=(0..3).min_by(|&i,&j|u[i].abs().total_cmp(&u[j].abs())).unwrap_or(0);
    let mut seed=[0.;3];seed[axis]=1.;
    let mut x=cross(u,seed);let norm=dot(x,x).sqrt();for v in &mut x {*v/=norm;}
    let y=cross(u,x);let mut factors=[[[0.;16];4];2];let mut q=[[0.;16];2];
    for (plane,v) in [x,y].into_iter().enumerate() {
        for i in 0..3 {
            factors[plane][0][i+1]=v[i];
            factors[plane][1][(i+1)*4]=v[i];
            for j in 0..3 {
                factors[plane][2][(i+1)*4+j+1]=v[i]*u[j];
                factors[plane][3][(i+1)*4+j+1]=u[i]*v[j];
            }
        }
    }
    for i in 0..3 {for j in 0..3 {
        q[0][(i+1)*4+j+1]=x[i]*x[j]-y[i]*y[j];
        q[1][(i+1)*4+j+1]=x[i]*y[j]+y[i]*x[j];
    }}
    let mut m=[0.;256];
    for i in 0..16 {for j in 0..=i {
        let mut value=quad*(q[0][i]*q[0][j]+q[1][i]*q[1][j]);
        for f in &factors {for a in 0..4 {for b in 0..4 {value+=f[a][i]*gram[a][b]*f[b][j];}}}
        m[i*16+j]=value;m[j*16+i]=value;
    }}
    m
}
impl ProductCompletion {
    /// Prepare geometry-dependent small pair tensors from the immutable radial data.
    /// The basis and effective charges must come from the same native preparation.
    pub fn prepare(table:&ProductTable,s:&Structure,b:&BasisSet,qeff:&[f64])->Result<Self> {
        if s.periodic!=PeriodicBoundary::None || qeff.len()!=s.natoms
            || s.elements.len()!=s.natoms || s.positions.len()!=s.natoms
            || b.nsh_at.len()!=s.natoms || b.ish_at.len()!=s.natoms
            || b.atomic_numbers.len()!=s.natoms
            || qeff.iter().any(|x|!x.is_finite())
            || s.positions.iter().any(|r|r.iter().any(|x|!x.is_finite())) {
            return Err(invalid("requires finite geometry and matching basis descriptors"));
        }
        let source=gxtb_qvszp_basis_table();let mut atoms=Vec::with_capacity(s.natoms);
        for a in 0..s.natoms {
            let z=s.elements[a].atomic_number() as usize;
            if b.atomic_numbers[a] as usize!=z {return Err(invalid("basis atom mapping changed"));}
            table.weights(z,qeff[a])?;
            let desc=source.gxtb_element_shell_descriptors(z)?;
            if desc.len()!=b.nsh_at[a] {return Err(invalid("unsupported shell layout"));}
            let mut atom=Atom{ids:[0;4],n:0,z};let mut present=[false;2];
            for (local,d) in desc.iter().enumerate() {
                let sh=b.ish_at[a]+local;let cg=b.shell_cgto(sh)?;
                if d.angular>1 || cg.angular!=d.angular || present[d.angular] {return Err(invalid("requires one s and at most one p shell"));}
                present[d.angular]=true;
                let expected=d.materialized_coefficients(d.normalization_state(qeff[a])?)?;
                if cg.exponents.len()!=d.primitives.len() || cg.coefficients.len()!=expected.len()
                    || cg.exponents.iter().zip(&d.primitives).any(|(a,b)|a.to_bits()!=b.exponent.to_bits())
                    || cg.coefficients.iter().zip(&expected).any(|(a,b)|(a-b).abs()>1e-10*(1.+b.abs())) {
                    return Err(invalid("basis differs from the retained native descriptor"));
                }
                let ids:Vec<_>=(0..b.nao()).filter(|&i|b.ao2sh[i]==sh).collect();
                match (d.angular,ids.as_slice()) {
                    (0,[i])=>atom.ids[0]=*i,
                    (1,[py,pz,px])=>{atom.ids[1]=*px;atom.ids[2]=*py;atom.ids[3]=*pz;},
                    _=>return Err(invalid("unsupported AO ordering")),
                }
            }
            if !present[0] {return Err(invalid("missing s shell"));}
            atom.n=if present[1]{4}else{1};atoms.push(atom);
        }
        let mut pairs=Vec::new();
        for i in 0..s.natoms {for j in i+1..s.natoms {
            let (ai,bi)=if atoms[i].z<=atoms[j].z {(i,j)}else{(j,i)};
            let a=&atoms[ai];let b=&atoms[bi];
            let d=s.positions[bi]-s.positions[ai];let r=d.norm();
            if !r.is_finite() || r<=0. {return Err(invalid("coincident atoms"));}
            let (gram,quad)=table.angular_gram(a.z,b.z,qeff[ai],qeff[bi],r)?;
            if quad==0. && gram.iter().flatten().all(|v|*v==0.) {continue;}
            pairs.push(Pair{a:a.clone(),b:b.clone(),m:tensor(gram,quad,[d.x/r,d.y/r,d.z/r])});
        }}
        Ok(Self{nao:b.nao(),pairs})
    }
    /// Number of retained atom pairs; all their products are recomputed after geometry changes.
    pub fn pair_count(&self)->usize {self.pairs.len()}
    fn validate(&self,p:&[Array2<f64>])->Result<()> {
        if !matches!(p.len(),1|2) || p.iter().any(|d|d.dim()!=(self.nao,self.nao)) {return Err(invalid("density shape"));}
        for d in p {
            if d.iter().any(|v|!v.is_finite()) {return Err(invalid("nonfinite density"));}
            for i in 0..self.nao {for j in 0..i {
                if (d[[i,j]]-d[[j,i]]).abs()>1e-10*(1.+d[[i,j]].abs().max(d[[j,i]].abs())) {
                    return Err(invalid("non-Hermitian density"));
                }
            }}
        }
        Ok(())
    }
    fn evaluate(&self,p:&[Array2<f64>],mut output:Option<&mut [Array2<f64>]>)->Result<f64> {
        self.validate(p)?;
        if let Some(out)=output.as_ref() {
            if out.len()!=p.len() || out.iter().any(|d|d.dim()!=(self.nao,self.nao)) {return Err(invalid("Fock shape"));}
        }
        let exchange=if p.len()==1 {0.5}else{1.};let mut energy=0.;
        for pair in &self.pairs {
            let a=&pair.a;let b=&pair.b;let mut density=[[[0.;16];3];2];let mut f=[[[0.;16];3];2];
            for (spin,p) in p.iter().enumerate() {
                for i in 0..a.n {for k in 0..a.n {density[spin][0][i*4+k]=p[[a.ids[i],a.ids[k]]];}}
                for j in 0..b.n {for l in 0..b.n {density[spin][1][j*4+l]=p[[b.ids[j],b.ids[l]]];}}
                for i in 0..a.n {for j in 0..b.n {density[spin][2][i*4+j]=p[[a.ids[i],b.ids[j]]];}}
            }
            for i in 0..a.n {for j in 0..b.n {for k in 0..a.n {for l in 0..b.n {
                let v=pair.m[(i*4+j)*16+k*4+l];
                let total=density[0][2][k*4+l]+density[1][2][k*4+l];
                for spin in 0..p.len() {
                    f[spin][2][i*4+j]+=2.*v*total;
                    f[spin][0][i*4+k]-=exchange*v*density[spin][1][j*4+l];
                    f[spin][1][j*4+l]-=exchange*v*density[spin][0][i*4+k];
                    f[spin][2][i*4+l]-=exchange*v*density[spin][2][k*4+j];
                }
            }}}}
            for spin in 0..p.len() {
                for block in 0..3 {
                    let factor=if block==2 {1.}else{0.5};
                    energy+=factor*density[spin][block].iter().zip(&f[spin][block]).map(|(a,b)|a*b).sum::<f64>();
                }
            }
            if let Some(out)=output.as_deref_mut() {
                for (spin,out) in out.iter_mut().enumerate() {
                    for i in 0..a.n {for k in 0..a.n {out[[a.ids[i],a.ids[k]]]+=f[spin][0][i*4+k];}}
                    for j in 0..b.n {for l in 0..b.n {out[[b.ids[j],b.ids[l]]]+=f[spin][1][j*4+l];}}
                    for i in 0..a.n {for j in 0..b.n {
                        let v=f[spin][2][i*4+j];out[[a.ids[i],b.ids[j]]]+=v;out[[b.ids[j],a.ids[i]]]+=v;
                    }}
                }
            }
        }
        if !energy.is_finite() {return Err(Error::Numerical("revgxtb product contraction overflow".into()));}
        Ok(energy)
    }
    /// Evaluate the selected electronic energy in Hartree, without allocation.
    pub fn energy(&self,p:&[Array2<f64>])->Result<f64> {self.evaluate(p,None)}
    /// Add the exact density derivative of this energy to caller-owned matrices.
    pub fn add_fock(&self,p:&[Array2<f64>],out:&mut [Array2<f64>])->Result<()> {self.evaluate(p,Some(out)).map(|_|())}
    /// Add the exact linear Fock response to a Hermitian density perturbation.
    /// Coefficients are geometry-owned; the density dependence is evaluated here.
    pub fn add_response(&self,dp:&[Array2<f64>],out:&mut [Array2<f64>])->Result<()> {self.add_fock(dp,out)}
}
