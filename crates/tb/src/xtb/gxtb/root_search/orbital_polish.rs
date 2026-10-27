//! Matrix-free trust-region Newton corrections for explicit root polishing.
//! Steihaug (1983), SIAM J. Numer. Anal. 20, 626, doi:10.1137/0720042.
//! This module supplies a trial rotation; the caller owns energy and root checks.
use crate::error::{Error, Result};

fn dot(a:&[f64],b:&[f64])->f64 {a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn norm(a:&[f64])->f64 {dot(a,a).sqrt()}
fn boundary_step(x:&[f64],p:&[f64],radius:f64)->Result<f64> {
    let pp=dot(p,p);let xp=dot(x,p);let slack=(radius*radius-dot(x,x)).max(0.0);
    if pp<=0.0 || !pp.is_finite() {return Err(Error::Numerical("invalid trust-region direction".into()));}
    let root=(xp*xp+pp*slack).sqrt();
    let tau=if xp>0.0 {slack/(root+xp)}else{(root-xp)/pp};
    if !tau.is_finite() || tau<0.0 {return Err(Error::Numerical("nonfinite trust-region boundary".into()));}
    Ok(tau)
}

pub(super) struct NewtonStep {
    pub rotation:Vec<f64>,
    pub products:usize,
    pub residual:f64,
    pub boundary:bool,
    pub negative_curvature:bool,
}

pub(super) fn truncated_newton(
    gradient:&[f64],diagonal:&[f64],radius:f64,tolerance:f64,max_products:usize,
    apply:&mut impl FnMut(&[f64])->Result<Vec<f64>>,
)->Result<NewtonStep> {
    let n=gradient.len();
    if n==0 || diagonal.len()!=n || gradient.iter().chain(diagonal).any(|v|!v.is_finite())
        || !radius.is_finite() || radius<=0.0 || !tolerance.is_finite() || tolerance<=0.0 || max_products==0 {
        return Err(Error::InvalidInput("invalid explicit orbital Newton controls".into()));
    }
    let mut x=vec![0.0;n];
    let mut r=gradient.to_vec();
    let mut z:Vec<_>=r.iter().zip(diagonal).map(|(r,d)|r/d.abs().max(1e-3)).collect();
    let mut p:Vec<_>=z.iter().map(|v|-v).collect();
    let mut rz=dot(&r,&z);
    let mut error=norm(&r);
    if error<=tolerance {return Ok(NewtonStep{rotation:x,products:0,residual:error,boundary:false,negative_curvature:false});}
    for iteration in 1..=max_products {
        // Normalized probes keep finite-difference signal independent of the
        // shrinking Newton residual. The callback returns H times this unit vector.
        let pn=norm(&p);
        if pn<=0.0 || !pn.is_finite() {return Err(Error::Numerical("invalid Newton search direction".into()));}
        let unit:Vec<_>=p.iter().map(|v|v/pn).collect();
        let mut hp=apply(&unit)?;
        if hp.len()!=n || hp.iter().any(|v|!v.is_finite()) {return Err(Error::Numerical("invalid Newton Hessian action".into()));}
        for v in &mut hp {*v*=pn;}
        let curvature=dot(&p,&hp);
        let alpha=if curvature>0.0 {rz/curvature}else{f64::INFINITY};
        let trial_norm_sq: f64=x.iter().zip(&p).map(|(x,p)|(x+alpha*p).powi(2)).sum();
        if curvature<=0.0 || !alpha.is_finite() || trial_norm_sq>=radius*radius {
            let tau=boundary_step(&x,&p,radius)?;
            for (x,p) in x.iter_mut().zip(&p) {*x+=tau*p;}
            return Ok(NewtonStep{rotation:x,products:iteration,residual:error,boundary:true,negative_curvature:curvature<=0.0});
        }
        for ((x,r),(p,hp)) in x.iter_mut().zip(&mut r).zip(p.iter().zip(&hp)) {*x+=alpha*p;*r+=alpha*hp;}
        error=norm(&r);
        if !error.is_finite() {return Err(Error::Numerical("nonfinite Newton residual".into()));}
        if error<=tolerance {return Ok(NewtonStep{rotation:x,products:iteration,residual:error,boundary:false,negative_curvature:false});}
        for ((z,r),d) in z.iter_mut().zip(&r).zip(diagonal) {*z=r/d.abs().max(1e-3);}
        let next=dot(&r,&z);let beta=next/rz;
        if !beta.is_finite() || next<0.0 {return Err(Error::Numerical("invalid preconditioned Newton residual".into()));}
        for (p,z) in p.iter_mut().zip(&z) {*p= -z+beta * *p;}
        rz=next;
    }
    Ok(NewtonStep{rotation:x,products:max_products,residual:error,boundary:false,negative_curvature:false})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiny_gradient_newton_uses_normalized_actions() {
        let g=[2e-9,-6e-9];let d=[2.0,3.0];
        let r=truncated_newton(&g,&d,0.1,1e-14,8,&mut |v| {
            assert!((norm(v)-1.0).abs()<1e-14);
            Ok(vec![2.0*v[0],3.0*v[1]])
        }).unwrap();
        assert!((r.rotation[0]+1e-9).abs()<1e-18);
        assert!((r.rotation[1]-2e-9).abs()<1e-18);
        assert!(!r.boundary);assert_eq!(r.products,1);
    }
    #[test]
    fn negative_curvature_and_spd_large_step_stop_at_boundary() {
        for h in [-2.0,0.01] {
            let r=truncated_newton(&[1.0],&[1.0],0.05,1e-12,4,&mut |v|Ok(vec![h*v[0]])).unwrap();
            assert!((norm(&r.rotation)-0.05).abs()<1e-14);
            assert!(r.rotation[0]<0.0);assert!(r.boundary);
            assert_eq!(r.negative_curvature,h<0.0);
        }
    }
    #[test]
    fn newton_rejects_invalid_operator_and_honors_budget() {
        assert!(truncated_newton(&[1.0],&[1.0],0.1,1e-12,3,&mut |_|Ok(vec![f64::NAN])).is_err());
        let r=truncated_newton(&[1.0,2.0],&[1.0,1.0],100.0,1e-14,1,&mut |v|Ok(vec![2.0*v[0]+v[1],v[0]+4.0*v[1]])).unwrap();
        assert_eq!(r.products,1);assert!(r.residual>1e-6);
    }
}
