//! Local angular residual response in the existing q-vSZP density space.
//!
//! For D=(PS+SP)/2, let d be its s-p block and Q its traceless p-p block.
//! E=kc_d*|d_charge|^2+kc_Q/2*Tr(Q_charge^2), plus the spin analog.
//! Four scalar curvatures per element describe rank-three/rank-five channels.
//! An explicit optional trace-free scalar channel completes the real s+p
//! trace-free space: h=Tr(T D), T=diag(sqrt(3)/2,-1/sqrt(12),...). Its
//! energy is kh_c*(h_charge-h_ref)^2/2+kh_s*h_spin^2/2. This is a
//! fixed-reference Hessian extension, separate from accuracy acceptance.
//! Constants are teacher-minus-baseline kernel residuals, never binding fits.
//! Fixed coefficients have only overlap-mediated geometry response:
//! F=(SV+VS)/2 and dE/dS=(PV+VP)/2, V=dE/dD. All use the same blocks.
use crate::basis::BasisSet;
use crate::error::{Error, Result};
use ndarray::Array2;
use std::sync::Arc;
#[path = "local_response_polynomial.rs"]
mod polynomial;

/// Four atomic angular-kernel residuals, in Hartree per squared electron.
/// Order: dipole charge, quadrupole charge, dipole spin, quadrupole spin.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalResponseTable {
    entries: Arc<[(usize, [f64; 4])]>,
    hybrid_entries: Arc<[(usize, [f64; 3])]>,
    hybrid_linear: Arc<[(usize, f64)]>,
    polynomial_entries: Arc<[(usize, [f64;40])]>,
    transverse: bool,
    transverse_direct: bool,
    product_table: Option<Arc<crate::xtb::revgxtb::ProductTable>>,
    tensor_table: Option<Arc<crate::xtb::revgxtb::TensorLocalTable>>,
    molecular_table: Option<Arc<crate::xtb::revgxtb::MolecularTensorTable>>,

}
impl LocalResponseTable {
    pub(crate) fn molecular_tensor(table: Arc<crate::xtb::revgxtb::MolecularTensorTable>) -> Result<Self> {
        let mut result=Self::new(table.elements().map(|z|(z,[0.;4])).collect())?;
        result.molecular_table=Some(table);Ok(result)
    }
    pub(crate) fn tensor_native(table: Arc<crate::xtb::revgxtb::TensorLocalTable>, product: Option<Arc<crate::xtb::revgxtb::ProductTable>>) -> Result<Self> {
        let mut result = Self::new(table.elements().map(|z|(z,[0.0;4])).collect())?;
        result.tensor_table = Some(table);
        result.product_table = product;
        Ok(result)
    }
    pub(crate) fn product_completion(table: Arc<crate::xtb::revgxtb::ProductTable>) -> Result<Self> {
        let mut result = Self::new(table.elements().map(|z|(z,[0.0;4])).collect())?;
        result.product_table = Some(table);
        Ok(result)
    }
    /// Atom-only angular kernel matching to original omegaB97X/def2-TZVPPD.
    /// Frozen spherical HF 1s core; spin-averaged q-vSZP reference populations.
    /// This changes only a local residual of g-xTB, not its full functional.
    /// Provenance: benchmarks/gxtb-local-response-20261013/atomic-tables.json.
    pub fn atomic_wb97x_2026() -> Self {
        Self::new(vec![
            (1, [0.0; 4]),
            (3, [-0.04003186170484274, 0.023183762333003538, -0.08073938486265973, 0.03678140000248786]),
            (6, [0.016974493836134183, -0.01939030472739657, -0.17601936010633262, -0.05836914775194764]),
            (7, [0.06849073475134644, -0.01923668835477549, -0.18570194645199342, -0.07940000901519817]),
            (8, [0.09601430789560048, -0.03895055219036277, -0.19660500302153278, -0.10894297983189354]),
        ]).expect("finite unique atomic angular table")
    }
    /// Independent angular residual matching to omegaB97M-V/def2-TZVPPD.
    /// The same frozen core, basis mapping and reference populations are used.
    pub fn atomic_wb97mv_2026() -> Self {
        Self::new(vec![
            (1, [0.0; 4]),
            (3, [-0.007231941134717224, 0.06745158570183757, -0.04870423205135481, 0.07984441202990829]),
            (6, [0.025249138609782788, -0.013556772764565142, -0.1567997529759095, -0.04520660948986359]),
            (7, [0.06975811565428891, -0.020165608071452873, -0.17073088908450945, -0.07035567492858472]),
            (8, [0.09249448911722524, -0.043465970668368895, -0.18511522328078336, -0.10313608692166788]),
        ]).expect("finite unique atomic angular table")
    }

    /// Construct a complete explicit element table. Missing elements are errors.
    /// Hydrogen may have a zero entry because its current s-only basis has no
    /// angular response channel. No value is silently fitted or substituted.
    pub fn new(mut entries: Vec<(usize, [f64; 4])>) -> Result<Self> {
        if entries.is_empty() || entries.iter().any(|(z,k)|*z==0 || *z>103 || k.iter().any(|x|!x.is_finite())) {
            return Err(Error::InvalidInput("local response requires finite explicit element coefficients".into()));
        }
        entries.sort_unstable_by_key(|e|e.0);
        if entries.windows(2).any(|p|p[0].0==p[1].0) {
            return Err(Error::InvalidInput("duplicate local-response element".into()));
        }
        Ok(Self { entries: entries.into(), hybrid_entries: Arc::from([]), hybrid_linear: Arc::from([]), polynomial_entries: Arc::from([]), transverse:false, transverse_direct:false, product_table:None, tensor_table:None, molecular_table:None })
    }
    /// Select the parameter-free transverse p-s product-space completion.
    /// Existing q-vSZP primitives and range constants define every coefficient.
    /// Element/basis compatibility is checked during preparation. No atomic
    /// polynomial or legacy angular residual is combined with this prototype.
    pub fn transverse_product_2026() -> Self {
        let mut table=Self::new((1..=103).map(|z|(z,[0.0;4])).collect()).expect("explicit zero table");
        table.transverse=true;table
    }
    /// Pair the transverse product exchange with the direct contraction of
    /// the same range-separated kernel. This avoids adding one-electron
    /// self-interaction in that kernel subspace. Transferability and base
    /// double-counting remain independent acceptance tests.
    pub fn transverse_coulomb_exchange_2026()->Self {
        let mut table=Self::transverse_product_2026();
        table.transverse_direct=true;table
    }
    pub(crate) fn transverse_enabled(&self)->bool {self.transverse}
    pub(crate) fn transverse_direct_enabled(&self)->bool {self.transverse_direct}
    /// Add two trace-free scalar s/p curvature residuals and their charge
    /// reference coordinate: [charge_curvature, spin_curvature, h_reference].
    /// Every element of this table must be present, including explicit zeros
    /// for s-only atoms. Negative residuals are allowed; physical stability
    /// requires a separate full-model test. No scalar extension is the default.
    pub fn with_hybrid_channels(mut self, mut entries: Vec<(usize, [f64;3])>) -> Result<Self> {
        entries.sort_unstable_by_key(|e| e.0);
        if self.transverse || entries.len() != self.entries.len() || !self.polynomial_entries.is_empty()
            || entries.iter().zip(self.entries.iter()).any(|(a,b)| a.0 != b.0 || a.1.iter().any(|v| !v.is_finite())) {
            return Err(Error::InvalidInput("scalar response requires one finite entry per selected element".into()));
        }
        self.hybrid_entries = entries.into();
        Ok(self)
    }
    /// Add the scalar first derivative of the residual energy at its reference.
    /// Values are in Hartree per electron. The scalar quadratic channels and
    /// reference must be provided first. This preserves their matched Hessian;
    /// finite-density and molecular accuracy require independent validation.
    pub fn with_hybrid_linear_terms(mut self, mut entries: Vec<(usize, f64)>) -> Result<Self> {
        entries.sort_unstable_by_key(|e|e.0);
        if self.transverse || self.hybrid_entries.is_empty() || !self.polynomial_entries.is_empty() || entries.len()!=self.entries.len()
            || entries.iter().zip(self.entries.iter()).any(|(a,b)|a.0!=b.0||!a.1.is_finite()) {
            return Err(Error::InvalidInput("scalar linear response requires complete finite entries and explicit scalar references".into()));
        }
        self.hybrid_linear=entries.into();Ok(self)
    }
    /// Select a finite-density residual polynomial. Its 40 entries use the
    /// invariant ordering documented in local_response_polynomial.rs. The
    /// legacy curvature table must be zero to prevent accidental double use.
    /// Every selected element requires an explicit finite coefficient array.
    pub fn with_density_polynomials(mut self, mut entries:Vec<(usize,[f64;40])>)->Result<Self> {
        entries.sort_unstable_by_key(|e|e.0);
        if self.transverse || entries.len()!=self.entries.len() || !self.hybrid_entries.is_empty()
            || self.entries.iter().any(|(_,k)|k.iter().any(|v|*v!=0.0))
            || entries.iter().zip(self.entries.iter()).any(|(a,b)|a.0!=b.0 || a.1.iter().any(|x|!x.is_finite())) {
            return Err(Error::InvalidInput("density polynomials require explicit finite entries and a zero legacy kernel".into()));
        }
        self.polynomial_entries=entries.into();Ok(self)
    }
    fn hybrid_coefficients(&self, atomic_number:usize) -> [f64;4] {
        if self.hybrid_entries.is_empty() { return [0.0;4]; }
        let i=self.hybrid_entries.binary_search_by_key(&atomic_number,|e|e.0)
            .expect("validated equal element sets");
        let [kc,ks,h]=self.hybrid_entries[i].1;
        [kc,ks,h,if self.hybrid_linear.is_empty(){0.0}else{self.hybrid_linear[i].1}]
    }
    /// Read the coefficient vector for an explicitly provided element.
    pub fn coefficients(&self, atomic_number: usize) -> Option<[f64;4]> {
        self.entries.binary_search_by_key(&atomic_number,|e|e.0).ok().map(|i|self.entries[i].1)
    }
}

#[derive(Clone, Debug)]
struct AtomBlock { indices: [usize;4], dimension:usize, curvature: [f64;4], hybrid: [f64;4], polynomial:Option<[f64;40]> }
/// Prepared topology for the atomic angular response. Small matrices remain
/// stack allocated; application requires O(N_AO^2) work and no new eigenvectors.
#[derive(Clone, Debug)]
pub(crate) struct LocalResponse {
    nao: usize,
    atoms: Vec<AtomBlock>,
    pub(crate) transverse: Option<Arc<super::transverse_exchange::TransverseExchange>>,
    product: Option<Arc<crate::xtb::revgxtb::ProductCompletion>>,
    tensor: Option<Arc<crate::xtb::revgxtb::TensorOnsite>>,
    molecular: Option<Arc<crate::xtb::revgxtb::MolecularTensorCorrection>>,
}
type Block = [[f64;4];4];

impl LocalResponse {
    pub(crate) fn new(table:&LocalResponseTable,basis:&BasisSet,structure:&mctc::io::Structure,qeff:&[f64]) -> Result<Self> {
        let mut atoms=Vec::new();
        for atom in 0..basis.nsh_at.len() {
            let z=basis.atomic_numbers[atom] as usize;
            let curvature=table.coefficients(z).ok_or_else(||Error::InvalidInput(
                format!("local-response table has no entry for atomic number {z}")))?;
            let hybrid=table.hybrid_coefficients(z);
            let polynomial=table.polynomial_entries.binary_search_by_key(&z,|e|e.0).ok()
                .map(|i|table.polynomial_entries[i].1).filter(|k|k.iter().any(|x|*x!=0.0));
            let active=polynomial.is_some() || curvature.iter().any(|x|*x!=0.0) || hybrid[..2].iter().any(|x|*x!=0.0) || hybrid[3]!=0.0;
            let start=basis.ish_at[atom]; let end=start+basis.nsh_at[atom];
            let mut s=None; let mut p=None;
            for sh in start..end {
                let cg=basis.shell_cgto(sh)?;
                let ids:Vec<_>=(0..basis.nao()).filter(|&i|basis.ao2sh[i]==sh).collect();
                match (cg.angular,ids.as_slice()) {
                    (0,[i]) if s.is_none()=>s=Some(*i),
                    (1,[a,b,c]) if p.is_none()=>p=Some([*a,*b,*c]),
                    _=>return Err(Error::InvalidInput("local response currently requires one s and at most one p shell per atom".into())),
                }
            }
            let si=s.ok_or_else(||Error::InvalidInput("local response requires an s shell".into()))?;
            if let Some([a,b,c])=p {
                if active { atoms.push(AtomBlock {indices:[si,a,b,c],dimension:4,curvature,hybrid,polynomial}); }
            } else if active {
                if polynomial.is_none() {
                    return Err(Error::InvalidInput("s-only local-response entry requires a scalar density polynomial".into()));
                }
                atoms.push(AtomBlock{indices:[si,0,0,0],dimension:1,curvature,hybrid,polynomial});
            }
        }
        let transverse=if table.transverse {
            Some(super::transverse_exchange::TransverseExchange::shared(
                structure,basis,qeff,table.transverse_direct)?)
        }else{None};
        let product = table.product_table.as_ref().map(|table|
            crate::xtb::revgxtb::ProductCompletion::prepare(table,structure,basis,qeff).map(Arc::new)).transpose()?;
        let tensor = table.tensor_table.as_ref().map(|table|
            crate::xtb::revgxtb::TensorOnsite::prepare(Arc::clone(table),basis).map(Arc::new)).transpose()?;
        let molecular=table.molecular_table.as_ref().map(|table|
            crate::xtb::revgxtb::MolecularTensorCorrection::prepare(Arc::clone(table),structure,basis).map(Arc::new)).transpose()?;
        Ok(Self {nao:basis.nao(),atoms,transverse,product,tensor,molecular})
    }
    fn validate(&self,s:&Array2<f64>,p:&[Array2<f64>]) -> Result<()> {
        if !matches!(p.len(),1|2) || s.dim()!=(self.nao,self.nao) || p.iter().any(|x|x.dim()!=s.dim()) {
            return Err(Error::InvalidInput("local-response density/metric dimensions differ".into()));
        }
        Ok(())
    }
    fn blocks(&self,a:&AtomBlock,s:&Array2<f64>,p:&[Array2<f64>]) -> ([Block;2],f64) {
        let mut charge=[[0.;4];4];let mut spin=[[0.;4];4];
        for (ispin,mat) in p.iter().enumerate() {
            let sign=if ispin==0 {1.0} else {-1.0};
            for i in 0..a.dimension {for j in 0..=i {
                let pi=mat.row(a.indices[i]);let pj=mat.row(a.indices[j]);
                let si=s.row(a.indices[i]);let sj=s.row(a.indices[j]);
                let d=0.5*(pi.iter().zip(sj.iter()).map(|(x,y)|x*y).sum::<f64>()
                    +pj.iter().zip(si.iter()).map(|(x,y)|x*y).sum::<f64>());
                charge[i][j]+=d;if i!=j {charge[j][i]+=d;}
                if p.len()==2 {spin[i][j]+=sign*d;if i!=j {spin[j][i]+=sign*d;}}
            }}
        }
        let (vc,vs,energy)=if let Some(k)=&a.polynomial {
            let (v,e)=polynomial::evaluate(&charge,&spin,k);(v[0],v[1],e)
        } else {
            let (vc,ec)=potential(&charge,a.curvature[0],a.curvature[1],a.hybrid[0],a.hybrid[2],a.hybrid[3]);
            let (vs,es)=potential(&spin,a.curvature[2],a.curvature[3],a.hybrid[1],0.0,0.0);(vc,vs,ec+es)
        };
        let mut v=[vc,vc];
        if p.len()==2 {for i in 0..4 {for j in 0..4 {v[0][i][j]+=vs[i][j];v[1][i][j]-=vs[i][j];}}}
        (v,energy)
    }
    pub(crate) fn energy(&self,s:&Array2<f64>,p:&[Array2<f64>])->Result<f64> {
        self.validate(s,p)?;
        let mut e=self.atoms.iter().map(|a|self.blocks(a,s,p).1).sum::<f64>();
        if let Some(term)=&self.transverse {e+=term.energy(p)?;}
        if let Some(term)=&self.product {e+=term.energy(p)?;}
        if let Some(term)=&self.tensor {e+=term.energy(s,p)?;}
        if let Some(term)=&self.molecular {e+=term.energy(s,p)?;}
        if !e.is_finite() {return Err(Error::Numerical("nonfinite local-response energy".into()));} Ok(e)
    }
    pub(crate) fn add_fock(&self,s:&Array2<f64>,p:&[Array2<f64>],out:&mut [Array2<f64>])->Result<()> {
        self.validate(s,p)?;
        if out.len()!=p.len() || out.iter().any(|x|x.dim()!=s.dim()) {return Err(Error::InvalidInput("local-response Fock dimensions differ".into()));}
        for a in &self.atoms {
            let (v,_)=self.blocks(a,s,p);
            for ispin in 0..p.len() {lower(a,&v[ispin],s,&mut out[ispin]);}
        }
        if let Some(term)=&self.transverse {term.add_fock(p,out)?;}
        if let Some(term)=&self.product {term.add_fock(p,out)?;}
        if let Some(term)=&self.tensor {term.add_fock(s,p,out)?;}
        if let Some(term)=&self.molecular {term.add_fock(s,p,out)?;}
        Ok(())
    }
    /// Positive dE/dS adjoint. The released weighted-density handoff uses
    /// its negative; the caller owns this sign convention explicitly.
    pub(crate) fn add_overlap_adjoint(&self,s:&Array2<f64>,p:&[Array2<f64>],out:&mut Array2<f64>,scale:f64)->Result<()> {
        if self.product.is_some() || self.tensor.is_some() || self.molecular.is_some() {
            return Err(Error::InvalidInput("revgxtb product/tensor nuclear response is unavailable; energy-only research path".into()));
        }
        self.validate(s,p)?;
        if out.dim()!=s.dim() {return Err(Error::InvalidInput("local-response overlap adjoint dimensions differ".into()));}
        for a in &self.atoms {
            let (mut v,_)=self.blocks(a,s,p);
            for ispin in 0..p.len() {
                for row in &mut v[ispin] {for x in row {*x*=scale;}}
                lower(a,&v[ispin],&p[ispin],out);
            }
        }
        Ok(())
    }
}

fn potential(d:&Block,kd:f64,kq:f64,kh:f64,href:f64,linear:f64)->(Block,f64) {
    let mut v=[[0.;4];4];let trace=(d[1][1]+d[2][2]+d[3][3])/3.;let mut e=0.;
    for i in 1..4 {
        v[0][i]=kd*d[0][i];v[i][0]=v[0][i];e+=kd*d[0][i]*d[0][i];
        for j in 1..4 {let q=d[i][j]-if i==j {trace}else{0.};v[i][j]=kq*q;e+=0.5*kq*q*q;}
    }
    if kh != 0.0 || linear != 0.0 {
        let ts=3.0_f64.sqrt()/2.0;let tp=-1.0/12.0_f64.sqrt();
        let h=ts*d[0][0]+tp*(d[1][1]+d[2][2]+d[3][3])-href;
        e+=linear*h+0.5*kh*h*h;v[0][0]+=(linear+kh*h)*ts;
        for i in 1..4 {v[i][i]+=(linear+kh*h)*tp;}
    }
    (v,e)
}
fn lower(a:&AtomBlock,v:&Block,m:&Array2<f64>,out:&mut Array2<f64>) {
    let n=m.nrows();
    for i in 0..a.dimension {
        let ii=a.indices[i];
        for j in 0..n {
            let mut value=0.;
            for k in 0..a.dimension {value+=0.5*v[i][k]*m[[a.indices[k],j]];}
            out[[ii,j]]+=value;out[[j,ii]]+=value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample()->(LocalResponse,Array2<f64>,Vec<Array2<f64>>) {
        let r=LocalResponse{nao:8,transverse:None,product:None,tensor:None,molecular:None,atoms:vec![AtomBlock{indices:[0,1,2,3],dimension:4,curvature:[0.2,0.1,-0.03,-0.04],hybrid:[0.17,-0.04,0.13,0.03],polynomial:None},
            AtomBlock{indices:[4,5,6,7],dimension:4,curvature:[0.15,0.12,-0.02,-0.05],hybrid:[0.07,-0.03,0.12,-0.01],polynomial:None}]};
        let s=Array2::from_shape_fn((8,8),|(i,j)|if i==j {1.0}else{0.02*((i+j+1) as f64).sin()});
        let p=(0..2).map(|sp|Array2::from_shape_fn((8,8),|(i,j)|0.05*((i+j+2+sp) as f64).cos()+if i==j {0.4}else{0.})).collect();
        (r,s,p)
    }
    #[test]
    fn local_energy_fock_overlap_and_hessian_match() {
        let (r,s,p)=sample();let h=1e-4;
        let d=Array2::from_shape_fn((8,8),|(i,j)|0.1*((i*j+2) as f64).cos());
        let mut f=vec![Array2::zeros((8,8));2];r.add_fock(&s,&p,&mut f).unwrap();
        let mut sp=s.clone();sp+=&(&d*h);let mut sm=s.clone();sm-=&(&d*h);
        let mut adj=Array2::zeros((8,8));r.add_overlap_adjoint(&s,&p,&mut adj,1.).unwrap();
        let fd=(r.energy(&sp,&p).unwrap()-r.energy(&sm,&p).unwrap())/(2.*h);
        assert!((fd-adj.iter().zip(&d).map(|(a,b)|a*b).sum::<f64>()).abs()<1e-9);
        for spin in 0..2 {
            let mut pp=p.clone();let mut pm=p.clone();pp[spin]+=&(&d*h);pm[spin]-=&(&d*h);
            let ep=r.energy(&s,&pp).unwrap();let em=r.energy(&s,&pm).unwrap();
            let analytic=f[spin].iter().zip(&d).map(|(a,b)|a*b).sum::<f64>();
            assert!(((ep-em)/(2.*h)-analytic).abs()<1e-9);
            let mut fp=vec![Array2::zeros((8,8));2];let mut fm=fp.clone();
            r.add_fock(&s,&pp,&mut fp).unwrap();r.add_fock(&s,&pm,&mut fm).unwrap();
            let curvature=fp[spin].iter().zip(&fm[spin]).zip(&d).map(|((a,b),d)|(a-b)*d/(2.*h)).sum::<f64>();
            assert!(((ep+em-2.*r.energy(&s,&p).unwrap())/(h*h)-curvature).abs()<1e-7);
        }
    }
    #[test]
    fn rotation_separation_and_spin_resolution_are_consistent() {
        let (r,s,p)=sample();let mut u=Array2::<f64>::eye(8);
        let (sn,cs)=0.37_f64.sin_cos();
        for base in [0,4] {u[[base+1,base+1]]=cs;u[[base+2,base+2]]=cs;
            u[[base+1,base+2]]=-sn;u[[base+2,base+1]]=sn;}
        let sr=u.t().dot(&s).dot(&u);let pr:Vec<_>=p.iter().map(|p|u.t().dot(p).dot(&u)).collect();
        assert!((r.energy(&s,&p).unwrap()-r.energy(&sr,&pr).unwrap()).abs()<1e-13);
        let mut separate_s=s.clone();let mut separate_p=p.clone();
        for i in 0..8 {for j in 0..8 {if i/4!=j/4 {separate_s[[i,j]]=0.0;for p in &mut separate_p {p[[i,j]]=0.0;}}}}
        let mut isolated=0.0;
        for atom in 0..2 {
            let small=LocalResponse{nao:4,transverse:None,product:None,tensor:None,molecular:None,atoms:vec![AtomBlock{indices:[0,1,2,3],dimension:4,curvature:r.atoms[atom].curvature,hybrid:r.atoms[atom].hybrid,polynomial:None}]};
            let ss=Array2::from_shape_fn((4,4),|(i,j)|s[[i+atom*4,j+atom*4]]);
            let pp:Vec<_>=p.iter().map(|p|Array2::from_shape_fn((4,4),|(i,j)|p[[i+atom*4,j+atom*4]])).collect();
            isolated+=small.energy(&ss,&pp).unwrap();
        }
        assert!((r.energy(&separate_s,&separate_p).unwrap()-isolated).abs()<1e-13);
        let rho=&p[0]+&p[1];let restricted=vec![rho.clone()];let unrestricted=vec![&rho*0.5,&rho*0.5];
        assert!((r.energy(&s,&restricted).unwrap()-r.energy(&s,&unrestricted).unwrap()).abs()<1e-13);
        let mut fr=vec![Array2::zeros((8,8))];let mut fu=vec![Array2::zeros((8,8));2];
        r.add_fock(&s,&restricted,&mut fr).unwrap();r.add_fock(&s,&unrestricted,&mut fu).unwrap();
        for f in fu {assert!(f.iter().zip(&fr[0]).all(|(a,b)|(a-b).abs()<1e-13));}
    }
    #[test]
    fn invalid_tables_and_dimensions_are_errors() {
        assert!(LocalResponseTable::new(vec![]).is_err());
        assert!(LocalResponseTable::new(vec![(6,[0.;4]),(6,[0.;4])]).is_err());
        assert!(LocalResponseTable::new(vec![(6,[f64::NAN;4])]).is_err());
        let table=LocalResponseTable::new(vec![(1,[0.0;4]),(3,[0.0;4])]).unwrap();
        assert!(table.clone().with_hybrid_linear_terms(vec![(1,0.0),(3,0.0)]).is_err());
        assert!(table.clone().with_hybrid_channels(vec![(1,[0.0;3])]).is_err());
        assert!(table.clone().with_hybrid_channels(vec![(1,[0.0;3]),(1,[0.0;3])]).is_err());
        assert!(table.with_hybrid_channels(vec![(1,[0.0;3]),(3,[f64::INFINITY;3])]).is_err());
        let (r,s,_)=sample();assert!(r.energy(&s,&[]).is_err());
    }
}
