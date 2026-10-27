//! Optional transverse p-s transition-product completion in the existing AO basis.
//!
//! For u=R/|R| and T=I-u*u^T, S(p_perp(A),s(B))=0 although the product
//! density is nonzero. With J=(p_perp s|p_perp s) for the existing range kernel,
//! E=-sum_spin J*(Pss Tr(T Ppp)+Pps^T T Pps). All Fock and geometry terms below
//! differentiate this scalar. No fitted energy or element-pair constants enter.
//!
//! Independent Gaussian oracle and derivation:
//! benchmarks/gxtb-anchored-density-20261013/transverse_audit.py.
//! This is a restricted product-space completion, not exact exchange or an
//! accuracy certificate. Optional paired completion adds the direct term
//! E_J=2 sum_pair (P_alpha_ps+P_beta_ps)^T M (P_alpha_ps+P_beta_ps),
//! M=J*(I-u*u^T). It uses the SAME retained two-electron kernel in J and K.
//! The correction then cancels for every one-electron rank-one spin density.
//! This is a consistency condition on the added kernel, not a statement that
//! the empirical base functional has no self-interaction or double counting.
//! Bulk uses the explicit Gamma pair-image sum; mixed
//! products involving different images are outside this model.
use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::xtb::qvszp::{gxtb_qvszp_basis_table,qvszp_primitive_gaussian_normalization};
use mctc::io::{Structure,PeriodicBoundary};
use nalgebra::{DMatrix,Vector3};
use ndarray::{Array1,Array2};
use std::f64::consts::PI;
use std::collections::HashMap;
use std::cell::RefCell;
use std::sync::Arc;

const ALPHA:f64=0.15;
const OMEGA:f64=0.2;
const PAIR_TAIL:f64=1e-15;
#[cfg(test)]
#[path="transverse_exchange_tests.rs"]
mod tests;
#[derive(Debug,Clone)]
struct Shell { ids:Vec<usize>,a:Vec<f64>,c:Vec<f64>,dc:Vec<f64>,bound:Vec<f64> }
#[derive(Debug,Clone)]
struct Product { p:f64,t:f64,mu:f64,c:f64,ca:f64,cb:f64,bound:f64 }
#[derive(Debug,Clone)]
struct Pair {
    a:usize,b:usize,pi:[usize;3],si:usize,r:[f64;3],u:[f64;3],distance:f64,
    j:f64,jr:f64,ja:f64,jb:f64,
}
#[derive(Debug,Clone)]
struct PairGroup { pi:[usize;3],si:usize,m:[[f64;3];3] }
#[derive(Debug,Clone)]
pub(crate) struct TransverseExchange { nao:usize,nat:usize,pairs:Vec<Pair>,groups:Vec<PairGroup>,direct_completion:bool }

struct PreparedCacheEntry { key:Vec<u64>,kernel:Arc<TransverseExchange> }
thread_local! {
    // One bounded, immutable preparation per thread. Live calculations retain
    // their own Arc when another geometry replaces this cache entry.
    static PREPARED_KERNEL:RefCell<Option<PreparedCacheEntry>>=const{RefCell::new(None)};
}
fn preparation_key(s:&Structure,b:&BasisSet,q:&[f64],direct:bool)->Result<Vec<u64>> {
    let periodic=match s.periodic {
        PeriodicBoundary::None=>0,
        PeriodicBoundary::Bulk=>1,
        _=>return Err(Error::InvalidInput("unsupported transverse periodic boundary".into())),
    };
    if q.len()!=s.natoms || s.positions.len()!=s.natoms || s.elements.len()!=s.natoms
        || q.iter().any(|v|!v.is_finite()) {
        return Err(Error::InvalidInput("invalid transverse preparation source".into()));
    }
    let mut key=Vec::with_capacity(64+64*s.natoms);
    key.extend([u64::from(direct),periodic,s.natoms as u64]);
    for element in &s.elements {key.push(element.atomic_number() as u64);}
    for r in &s.positions {key.extend([r.x.to_bits(),r.y.to_bits(),r.z.to_bits()]);}
    if let Some(cell)=&s.lattice {
        key.push(1);key.extend(cell.vectors.iter().map(|v|v.to_bits()));
    }else{key.push(0);}
    key.extend(q.iter().map(|v|v.to_bits()));
    // Include the complete basis representation, with explicit vector lengths.
    // Equality compares every bit; no fingerprint collision or geometry/charge
    // rounding can cause a stale preparation to be reused.
    key.extend([b.maxl as u64,b.nsh as u64,b.nao as u64,b.intcut.to_bits(),b.min_alpha.to_bits()]);
    for values in [&b.nsh_id,&b.nsh_at,&b.nao_sh,&b.iao_sh,&b.ish_at,
        &b.atomic_numbers,&b.atom_types,&b.sh2type,&b.ao2at,&b.ao2sh,&b.sh2at] {
        key.push(values.len() as u64);key.extend(values.iter().map(|v|*v as u64));
    }
    key.push(b.cgtos.len() as u64);
    for row in &b.cgtos {
        key.push(row.len() as u64);
        for cg in row {
            key.extend([cg.angular as u64,cg.nprim as u64,cg.gamma.to_bits()]);
            key.push(cg.exponents.len() as u64);key.extend(cg.exponents.iter().map(|v|v.to_bits()));
            key.push(cg.coefficients.len() as u64);key.extend(cg.coefficients.iter().map(|v|v.to_bits()));
        }
    }
    Ok(key)
}

fn boys12(x:f64)->(f64,f64) {
    if x<0.25 {
        let mut a=1.;let mut f1=1./3.;let mut f2=1./5.;
        for k in 1..24 {a*= -x/(k as f64);f1+=a/((2*k+3)as f64);f2+=a/((2*k+5)as f64);}
        (f1,f2)
    } else {
        let root=x.sqrt();let ex=(-x).exp();let f0=0.5*PI.sqrt()*libm::erf(root)/root;
        let f1=(f0-ex)/(2.*x);(f1,(3.*f1-ex)/(2.*x))
    }
}
fn products(p:&Shell,s:&Shell)->Vec<Product> {
    let mut out=Vec::with_capacity(p.a.len()*s.a.len());
    for i in 0..p.a.len() {for j in 0..s.a.len() {
        let sum=p.a[i]+s.a[j];out.push(Product{p:sum,t:s.a[j]/sum,mu:p.a[i]*s.a[j]/sum,
            c:p.c[i]*s.c[j],ca:p.dc[i]*s.c[j],cb:p.c[i]*s.dc[j],bound:p.bound[i]*s.bound[j]});
    }}out
}
fn cutoff(prod:&[Product])->f64 {
    // Every normalized contraction has coefficient norm <= lambda_min(S)^-1/2.
    // The Schwarz bound below therefore depends only on fixed exponents, not
    // q_eff. The cutoff derivative never hides a charge-dependent boundary.
    let b=prod.iter().map(|x|x.bound*(PI.powf(2.5)/(x.p*x.p*(2.*x.p).powf(1.5)*3.)).sqrt()).sum::<f64>();
    let mu=prod.iter().map(|x|x.mu).fold(f64::INFINITY,f64::min);
    ((b*b/PAIR_TAIL).ln().max(0.)/(2.*mu)).sqrt().max(1.)
}
fn radial(prod:&[Product],r:f64,start:f64)->[f64;4] {
    let mut values=[0.;4];let weights:Vec<_>=prod.iter().map(|p|{
        let e=(-p.mu*r*r).exp();[p.c*e,p.ca*e,p.cb*e]
    }).collect();
    for i in 0..prod.len() {let a=&prod[i];for j in 0..=i {let b=&prod[j];
        let sum=a.p+b.p;let rho=a.p*b.p/sum;let delta=a.t-b.t;let x=rho*delta*delta*r*r;
        let theta=OMEGA*OMEGA/(OMEGA*OMEGA+rho);let (f1,f2)=boys12(x);let (g1,g2)=boys12(theta*x);
        let pref=PI.powf(2.5)/(a.p*b.p*sum.powf(1.5))*if i==j {1.}else{2.};
        let v=pref*(ALPHA*f1+(1.-ALPHA)*theta.powf(1.5)*g1);
        let vr= -2.*r*(a.mu+b.mu)*v-2.*r*rho*delta*delta*pref*(ALPHA*f2+(1.-ALPHA)*theta.powf(2.5)*g2);
        let w=weights[i][0]*weights[j][0];values[0]+=w*v;values[1]+=w*vr;
        values[2]+=(weights[i][1]*weights[j][0]+weights[i][0]*weights[j][1])*v;
        values[3]+=(weights[i][2]*weights[j][0]+weights[i][0]*weights[j][2])*v;
    }}
    if r>start {
        let t=(r-start)/2.;let switch=1.-10.*t.powi(3)+15.*t.powi(4)-6.*t.powi(5);
        let ds=(-30.*t*t+60.*t.powi(3)-30.*t.powi(4))/2.;
        values[1]=values[1]*switch+values[0]*ds;
        values[0]*=switch;values[2]*=switch;values[3]*=switch;
    }values
}

impl TransverseExchange {
    /// Reuse immutable geometry/basis work across SCF, scalar replay and
    /// q-vSZP adjoint preparation. Density and orbitals are never cached here.
    pub(crate) fn shared(s:&Structure,b:&BasisSet,q:&[f64],direct:bool)->Result<Arc<Self>> {
        let key=preparation_key(s,b,q,direct)?;
        let hit=PREPARED_KERNEL.with(|slot|{
            slot.borrow().as_ref().filter(|entry|entry.key==key)
                .map(|entry|Arc::clone(&entry.kernel))
        });
        if let Some(kernel)=hit {
            if std::env::var_os("GXTB_TRANSVERSE_PREP_CACHE_AUDIT").is_some() {
                eprintln!("TRANSVERSE_PREP_CACHE hit atoms={} images={}",s.natoms,kernel.pairs.len());
            }
            return Ok(kernel);
        }
        // Build outside the RefCell borrow. A failed build cannot replace the
        // previous valid entry or return an unrelated fallback kernel.
        let kernel=Arc::new(Self::new(s,b,q)?.with_direct_completion(direct));
        if std::env::var_os("GXTB_TRANSVERSE_PREP_CACHE_AUDIT").is_some() {
            eprintln!("TRANSVERSE_PREP_CACHE miss atoms={} images={}",s.natoms,kernel.pairs.len());
        }
        PREPARED_KERNEL.with(|slot|*slot.borrow_mut()=Some(PreparedCacheEntry{key,kernel:Arc::clone(&kernel)}));
        Ok(kernel)
    }
    /// Select a paired direct/exchange completion of the same retained
    /// range-separated transition-density product kernel. This opt-in
    /// candidate leaves the legacy exchange-only constructor unchanged.
    pub(crate) fn with_direct_completion(mut self, enabled:bool)->Self {
        self.direct_completion=enabled;self
    }
    pub(crate) fn new(structure:&Structure,basis:&BasisSet,qeff:&[f64])->Result<Self> {
        if !matches!(structure.periodic,PeriodicBoundary::None|PeriodicBoundary::Bulk)
            || qeff.len()!=structure.natoms || qeff.iter().any(|x|!x.is_finite()) {
            return Err(Error::InvalidInput("transverse exchange requires finite or bulk geometry and its exact q-vSZP source".into()));
        }
        let table=gxtb_qvszp_basis_table();let mut shells:Vec<Vec<Shell>>=Vec::with_capacity(structure.natoms);
        for atom in 0..structure.natoms {
            let z=basis.atomic_numbers[atom] as usize;let descriptors=table.gxtb_element_shell_descriptors(z)?;
            let mut local=Vec::new();
            for sh in basis.ish_at[atom]..basis.ish_at[atom]+basis.nsh_at[atom] {
                let cg=basis.shell_cgto(sh)?;
                if cg.angular>1 {return Err(Error::InvalidInput("transverse closure currently supports one s and at most one p shell".into()));}
                let desc=&descriptors[sh-basis.ish_at[atom]];let state=desc.normalization_state(qeff[atom])?;
                let expected=desc.materialized_coefficients(state)?;let derivative=desc.materialized_coefficient_derivatives(state)?;
                if expected.len()!=cg.coefficients.len() || expected.iter().zip(&cg.coefficients).any(|(a,b)|(a-b).abs()>1e-10) {
                    return Err(Error::Numerical("transverse basis differs from retained q-vSZP descriptor".into()));
                }
                let n=cg.exponents.len();let gram=DMatrix::from_fn(n,n,|i,j|
                    (2.*(cg.exponents[i]*cg.exponents[j]).sqrt()/(cg.exponents[i]+cg.exponents[j])).powf(cg.angular as f64+1.5));
                let eig=gram.symmetric_eigen().eigenvalues;let min=eig.iter().copied().fold(f64::INFINITY,f64::min);
                if min<=1e-12 {return Err(Error::Numerical("transverse primitive metric cannot certify a finite tail".into()));}
                let mut c=Vec::new();let mut dc=Vec::new();let mut bound=Vec::new();
                for (i,&a) in cg.exponents.iter().enumerate() {
                    let norm=(2.*a/PI).powf(0.75)*if cg.angular==1 {2.*a.sqrt()}else{1.};
                    let ratio=norm/qvszp_primitive_gaussian_normalization(cg.angular,a)?;
                    c.push(cg.coefficients[i]*ratio);dc.push(derivative[i]*ratio);bound.push(norm/min.sqrt());
                }
                let ids=(0..basis.nao()).filter(|&i|basis.ao2sh[i]==sh).collect();
                local.push(Shell{ids,a:cg.exponents.clone(),c,dc,bound});
            }
            if local.is_empty() || local[0].ids.len()!=1 || local.len()>2 || (local.len()==2&&local[1].ids.len()!=3) {
                return Err(Error::InvalidInput("invalid s/p topology in transverse closure".into()));
            }
            shells.push(local);
        }
        let lattice=structure.lattice.as_ref().map(|l|l.vectors);
        let inverse=if structure.periodic==PeriodicBoundary::Bulk {
            Some(lattice.ok_or_else(||Error::InvalidInput("missing transverse bulk cell".into()))?.try_inverse()
                .ok_or_else(||Error::InvalidInput("singular transverse bulk cell".into()))?)
        }else{None};
        // Cache radials only for exactly identical q-vSZP charge descriptors
        // and equivalent geometric radii. Crystal symmetry creates many such
        // shells. Reusing J and dJ/dr with a first-order correction for the
        // residual floating-coordinate difference preserves the scalar and
        // its derivative to O((delta r)^2), with |delta r| <= 1e-11 Bohr.
        // No tabulated or fitted radial values are introduced.
        let mut radial_cache:HashMap<(usize,usize,u64,u64,i64),(f64,[f64;4])>=HashMap::new();
        let mut cache_hits=0usize;
        let mut cache_misses=0usize;
        let mut pairs=Vec::new();
        for a in 0..structure.natoms {
            if shells[a].len()!=2 {continue;}
            let p=&shells[a][1];let pi=[p.ids[0],p.ids[1],p.ids[2]];
            for b in 0..structure.natoms {
                let s=&shells[b][0];let prod=products(p,s);let start=cutoff(&prod);let end=start+2.;
                let raw=structure.positions[b]-structure.positions[a];
                let (lo,hi)=if let Some(inv)=inverse {
                    let f=inv*raw;let n=inv.row(0).norm();let m=inv.row(1).norm();let l=inv.row(2).norm();
                    let width=[end*n,end*m,end*l];
                    (std::array::from_fn(|i|(-f[i]-width[i]).ceil() as i32),
                     std::array::from_fn(|i|(-f[i]+width[i]).floor() as i32))
                }else{([0;3],[0;3])};
                for ix in lo[0]..=hi[0] {for iy in lo[1]..=hi[1] {for iz in lo[2]..=hi[2] {
                    if a==b&&ix==0&&iy==0&&iz==0 {continue;}
                    let r=raw+if let Some(l)=lattice {l*Vector3::new(ix as f64,iy as f64,iz as f64)}else{Vector3::zeros()};
                    let distance=r.norm();if distance>=end {continue;}
                    if distance<1e-8 {return Err(Error::InvalidInput("coincident transverse pair centers".into()));}
                    let u=[r.y/distance,r.z/distance,r.x/distance];
                    let bucket=(distance*1.0e11).round() as i64;
                    let key=(basis.atomic_numbers[a],basis.atomic_numbers[b],
                        qeff[a].to_bits(),qeff[b].to_bits(),bucket);
                    let value=match radial_cache.get(&key) {
                        Some((cached_distance,cached)) if (distance-*cached_distance).abs()<=1.0e-11=>{
                            cache_hits+=1;
                            let dr=distance-*cached_distance;
                            [cached[0]+cached[1]*dr,cached[1],cached[2],cached[3]]
                        },
                        _=>{
                            cache_misses+=1;
                            let value=radial(&prod,distance,start);
                            radial_cache.insert(key,(distance,value));
                            value
                        },
                    };
                    if value.iter().any(|x|!x.is_finite()) {return Err(Error::Numerical("nonfinite transverse radial integral".into()));}
                    pairs.push(Pair{a,b,pi,si:s.ids[0],r:[r.x,r.y,r.z],u,distance,j:value[0],jr:value[1],ja:value[2],jb:value[3]});
                }}}
            }
        }
        if std::env::var_os("GXTB_TRANSVERSE_CACHE_AUDIT").is_some() {
            eprintln!("TRANSVERSE_CACHE_AUDIT atoms={} images={} unique_radials={} hits={} misses={}",
                structure.natoms,pairs.len(),radial_cache.len(),cache_hits,cache_misses);
        }
        // The density enters linearly through a single 3x3 projector for
        // each ordered atom pair. Sum translated-image J*T exactly once at
        // preparation, rather than repeating every image in each SCF cycle.
        // Preserve individual images for the explicit geometry/cell/qeff
        // derivatives; this changes neither the functional nor its gradients.
        let mut groups:Vec<PairGroup>=Vec::new();
        let mut previous:Option<(usize,usize)>=None;
        for pair in &pairs {
            if previous!=Some((pair.a,pair.b)) {
                groups.push(PairGroup{pi:pair.pi,si:pair.si,m:[[0.;3];3]});
                previous=Some((pair.a,pair.b));
            }
            let last=groups.last_mut().expect("nonempty pair group");
            for i in 0..3 {for j in 0..3 {
                last.m[i][j]+=pair.j*((if i==j {1.}else{0.})-pair.u[i]*pair.u[j]);
            }}
        }
        Ok(Self{nao:basis.nao(),nat:structure.natoms,pairs,groups,direct_completion:false})
    }
    fn validate(&self,p:&[Array2<f64>])->Result<()> {
        if !matches!(p.len(),1|2) || p.iter().any(|x|
            x.dim()!=(self.nao,self.nao) || x.iter().any(|v|!v.is_finite())) {
            return Err(Error::InvalidInput("transverse exchange requires finite densities of matching spin and AO dimensions".into()));
        }Ok(())
    }
    pub(crate) fn energy(&self,p:&[Array2<f64>])->Result<f64> {
        self.validate(p)?;let scale=if p.len()==1 {0.5}else{1.};let mut e=0.;
        for pair in &self.groups {for d in p {
            let v=pair.pi.map(|i|d[[i,pair.si]]);
            let mut weight=0.0;
            for i in 0..3 {for j in 0..3 {
                weight+=pair.m[i][j]*(d[[pair.si,pair.si]]*d[[pair.pi[i],pair.pi[j]]]+v[i]*v[j]);
            }}
            e-=scale*weight;
        }}
        if self.direct_completion {
            for pair in &self.groups {
                let v=std::array::from_fn::<_,3,_>(|i|p.iter().map(|d|d[[pair.pi[i],pair.si]]).sum::<f64>());
                for i in 0..3 {for k in 0..3 {e+=2.0*v[i]*pair.m[i][k]*v[k];}}
            }
        }
        if !e.is_finite(){return Err(Error::Numerical("nonfinite transverse energy".into()));}Ok(e)
    }
    pub(crate) fn add_fock(&self,p:&[Array2<f64>],f:&mut[Array2<f64>])->Result<()> {
        self.validate(p)?;if f.len()!=p.len()||f.iter().any(|x|x.dim()!=(self.nao,self.nao)){return Err(Error::InvalidInput("transverse Fock shape".into()));}
        let scale=if p.len()==1 {0.5}else{1.};
        for pair in &self.groups {for (d,f) in p.iter().zip(f.iter_mut()) {
            let si=pair.si;let mut trace=0.;let v=pair.pi.map(|i|d[[i,si]]);
            for i in 0..3 {
                let ii=pair.pi[i];
                let mut mv=0.0;
                for k in 0..3 {
                    let kk=pair.pi[k];
                    let m=pair.m[i][k];
                    trace+=m*d[[ii,kk]];
                    f[[ii,kk]]-=scale*d[[si,si]]*m;
                    mv+=m*v[k];
                }
                let contribution=-scale*mv;
                f[[ii,si]]+=contribution;f[[si,ii]]+=contribution;
            }
            f[[si,si]]-=scale*trace;
        }}
        if self.direct_completion {
            for pair in &self.groups {
                let v=std::array::from_fn::<_,3,_>(|i|p.iter().map(|d|d[[pair.pi[i],pair.si]]).sum::<f64>());
                for i in 0..3 {
                    let value=2.0*(0..3).map(|k|pair.m[i][k]*v[k]).sum::<f64>();
                    for channel in f.iter_mut() {
                        channel[[pair.pi[i],pair.si]]+=value;
                        channel[[pair.si,pair.pi[i]]]+=value;
                    }
                }
            }
        }
        Ok(())
    }
    /// Explicit Cartesian/cell and q_eff adjoints; basis chain is owned upstream.
    pub(crate) fn derivatives(&self,p:&[Array2<f64>])->Result<(Array2<f64>,Array2<f64>,Array1<f64>)> {
        self.validate(p)?;let scale=if p.len()==1 {0.5}else{1.};
        let mut grad=Array2::zeros((self.nat,3));let mut sigma=Array2::zeros((3,3));let mut q=Array1::zeros(self.nat);
        for pair in &self.pairs {for d in p {
            let (weight,bu)=pair.density_weight(d);let ub=(0..3).map(|i|pair.u[i]*bu[i]).sum::<f64>();
            let gp=std::array::from_fn::<_,3,_>(|i|scale*(-pair.jr*weight*pair.u[i]+2.*pair.j/pair.distance*(bu[i]-ub*pair.u[i])));
            let g=[gp[2],gp[0],gp[1]];
            for i in 0..3 {grad[[pair.a,i]]-=g[i];grad[[pair.b,i]]+=g[i];
                for j in 0..3 {sigma[[i,j]]+=g[i]*pair.r[j];}}
            q[pair.a]-=scale*pair.ja*weight;q[pair.b]-=scale*pair.jb*weight;
        }}
        if self.direct_completion {
            for pair in &self.pairs {
                let v=std::array::from_fn::<_,3,_>(|i|p.iter().map(|d|d[[pair.pi[i],pair.si]]).sum::<f64>());
                let uv=(0..3).map(|i|pair.u[i]*v[i]).sum::<f64>();
                let h=(0..3).map(|i|v[i]*v[i]).sum::<f64>()-uv*uv;
                let gp=std::array::from_fn::<_,3,_>(|i|
                    2.0*pair.jr*h*pair.u[i]-4.0*pair.j/pair.distance*uv*(v[i]-uv*pair.u[i]));
                let g=[gp[2],gp[0],gp[1]];
                for i in 0..3 {
                    grad[[pair.a,i]]-=g[i];grad[[pair.b,i]]+=g[i];
                    for k in 0..3 {sigma[[i,k]]+=g[i]*pair.r[k];}
                }
                q[pair.a]+=2.0*pair.ja*h;q[pair.b]+=2.0*pair.jb*h;
            }
        }
        Ok((grad,sigma,q))
    }
}
impl Pair {
    fn density_weight(&self,p:&Array2<f64>)->(f64,[f64;3]) {
        let v=self.pi.map(|i|p[[i,self.si]]);let uv=(0..3).map(|i|self.u[i]*v[i]).sum::<f64>();
        let mut trace=0.;let bu=std::array::from_fn(|i|{
            let mut pu=0.;for k in 0..3 {pu+=p[[self.pi[i],self.pi[k]]]*self.u[k];}
            p[[self.si,self.si]]*pu+v[i]*uv
        });
        for i in 0..3 {trace+=p[[self.si,self.si]]*p[[self.pi[i],self.pi[i]]]+v[i]*v[i];}
        (trace-(0..3).map(|i|self.u[i]*bu[i]).sum::<f64>(),bu)
    }
}
