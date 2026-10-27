//! Explicit reference-crystal translation checks, outside the prepared SCF path.
//! A matched chemical cell can be larger than the intended crystal cell. Full
//! AO density covariance, including spin and offsite bond order, is checked
//! against the declared reference generators. No density is symmetrized.
use super::*;
use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::xtb::gxtb::CpuRealStabilityStatus;

/// Translation evidence relative to a caller-declared crystallographic cell.
/// Preserved translations do not prove magnetic identity or electronic stability.
#[derive(Clone, Debug, PartialEq)]
pub struct GxtbPhaseTranslationCheck {
    /// Number of atoms in the reference crystallographic cell.
    pub reference_atoms: usize,
    /// Maximum overlap error for each reference lattice generator.
    pub overlap_errors: [f64; 3],
    /// Maximum density errors per spin and reference lattice generator.
    pub density_errors: Vec<[f64; 3]>,
    /// Requested raw AO covariance tolerance.
    pub tolerance: f64,
    /// Whether all declared reference translations preserve S and every spin P.
    pub preserved: bool,
}

impl GxtbPeriodicSampling {
    /// Check the original reference crystal, independently of the sampling input.
    /// The check validates geometric correspondence and all full AO density
    /// channels. It changes no state, occupations, populations or SCF controls.
    pub fn check_reference_translations(&self, search: &GxtbCpuRootSearch,
        reference: &Structure, tolerance: f64) -> Result<GxtbPhaseTranslationCheck> {
        let calc=search.calculation();let actual=calc.structure();
        if search.certificate().is_none() || actual.natoms!=self.supercell.natoms
            || actual.elements!=self.supercell.elements || actual.positions!=self.supercell.positions
            || actual.total_charge!=self.supercell.total_charge
            || actual.lattice.as_ref().map(|x|x.vectors)!=self.supercell.lattice.as_ref().map(|x|x.vectors) {
            return Err(Error::InvalidInput("reference-phase check requires this sampler's qualified root".into()));
        }
        check(reference,actual,calc.basis(),calc.state()?.ok_or_else(||Error::Numerical("missing phase density".into()))?,
            calc.overlap()?,tolerance)
    }

    /// Reduce a root only when it preserves the declared original crystal.
    /// Known orbital saddles are rejected. Unassessed or inconclusive stability
    /// remains explicit in the returned certificate, so this is no battery or
    /// global-ground-state acceptance gate. Broken phases remain in `search`.
    pub fn finish_for_reference_phase(&self, search: &mut GxtbCpuRootSearch,
        reference: &Structure, polishing_cycles: usize, tolerance: f64)
        -> Result<(GxtbSampledResult,GxtbPhaseTranslationCheck)> {
        if search.certificate().is_some_and(|c|c.real_stability==CpuRealStabilityStatus::NegativeModeConfirmed) {
            return Err(Error::Numerical("reference phase has a confirmed negative orbital mode".into()));
        }
        let before=self.check_reference_translations(search,reference,tolerance)?;
        if !before.preserved {
            return Err(Error::Numerical("root breaks declared reference-crystal translations; retain as a separate electronic phase".into()));
        }
        let result=self.finish(search,polishing_cycles,tolerance)?;
        let after=self.check_reference_translations(search,reference,tolerance)?;
        if !after.preserved {
            return Err(Error::Numerical("derivative polishing changed the reference-crystal phase".into()));
        }
        Ok((result,after))
    }
}

fn check(reference:&Structure,actual:&Structure,basis:&BasisSet,state:&ElectronicState,
    overlap:&Array2<f64>,tolerance:f64) -> Result<GxtbPhaseTranslationCheck> {
    let invalid=||Error::InvalidInput("invalid or noncommensurate reference-crystal geometry".into());
    if !tolerance.is_finite() || tolerance<=0.0 {return Err(invalid());}
    for s in [reference,actual] {
        if s.periodic!=PeriodicBoundary::Bulk || s.natoms==0 || s.positions.len()!=s.natoms
            || s.elements.len()!=s.natoms || !s.total_charge.is_finite()
            || s.positions.iter().any(|p|p.iter().any(|x|!x.is_finite())) {return Err(invalid());}
    }
    if actual.natoms%reference.natoms!=0 {return Err(invalid());}
    let copies=actual.natoms/reference.natoms;
    let rl=reference.lattice.as_ref().ok_or_else(invalid)?.vectors;
    let al=actual.lattice.as_ref().ok_or_else(invalid)?.vectors;
    if rl.iter().chain(al.iter()).any(|x|!x.is_finite()) {return Err(invalid());}
    let ri=rl.try_inverse().ok_or_else(invalid)?;let ai=al.try_inverse().ok_or_else(invalid)?;
    let relation=ri*al;
    if relation.iter().any(|x|!x.is_finite() || (*x-x.round()).abs()>1e-8)
        || (relation.determinant().abs()-copies as f64).abs()>1e-8*copies as f64
        || (actual.total_charge-reference.total_charge*copies as f64).abs()>1e-8 {return Err(invalid());}
    // Every actual atom must map to exactly one same-element reference site.
    let mut multiplicity=vec![0usize;reference.natoms];
    for (i,position) in actual.positions.iter().enumerate() {
        let mut matched=None;
        for j in 0..reference.natoms {
            if actual.elements[i]!=reference.elements[j] {continue;}
            let mut f=ri*(position-reference.positions[j]);f.apply(|x|*x-=x.round());
            if (rl*f).norm()<1e-7 {
                if matched.is_some() {return Err(invalid());}matched=Some(j);
            }
        }
        multiplicity[matched.ok_or_else(invalid)?]+=1;
    }
    if multiplicity.iter().any(|n|*n!=copies) {return Err(invalid());}
    let n=basis.nao;let nat=actual.natoms;
    if n==0 || overlap.dim()!=(n,n) || basis.nsh_at.len()!=nat
        || !matches!(state.nspin,1|2) || state.density.len()!=state.nspin {
        return Err(Error::InvalidInput("invalid reference-phase AO/spin layout".into()));
    }
    let mut atom_aos=vec![Vec::new();nat];
    for i in 0..n {atom_aos[basis.sh2at[basis.ao2sh[i]]].push(i);}
    let mut overlap_errors=[0.0;3];let mut density_errors=vec![[0.0;3];state.nspin];
    for axis in 0..3 {
        let mut map=vec![0usize;n];let mut seen=vec![false;nat];
        for i in 0..nat {
            let mut matched=None;
            for j in 0..nat {
                if actual.elements[i]!=actual.elements[j] {continue;}
                let mut f=ai*(actual.positions[i]-actual.positions[j]+rl.column(axis));
                f.apply(|x|*x-=x.round());
                if (al*f).norm()<1e-7 {
                    if matched.is_some() {return Err(invalid());}matched=Some(j);
                }
            }
            let j=matched.ok_or_else(invalid)?;
            if seen[j] || atom_aos[i].len()!=atom_aos[j].len() {return Err(invalid());}
            seen[j]=true;
            for (&a,&b) in atom_aos[i].iter().zip(&atom_aos[j]) {map[a]=b;}
        }
        let error=|matrix:&Array2<f64>|->Result<f64> {
            if matrix.dim()!=(n,n) || matrix.iter().any(|v|!v.is_finite()) {
                return Err(Error::Numerical("nonfinite or invalid phase density/overlap".into()));
            }
            let mut max=0.0_f64;
            for i in 0..n {for j in 0..n {max=max.max((matrix[[i,j]]-matrix[[map[i],map[j]]]).abs());}}
            Ok(max)
        };
        overlap_errors[axis]=error(overlap)?;
        for (spin,p) in state.density.iter().enumerate() {density_errors[spin][axis]=error(p)?;}
    }
    let preserved=overlap_errors.iter().chain(density_errors.iter().flatten()).all(|x|*x<=tolerance);
    Ok(GxtbPhaseTranslationCheck{reference_atoms:reference.natoms,overlap_errors,density_errors,tolerance,preserved})
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::{Matrix3,Point3};
    fn fixture()->(Structure,Structure,BasisSet,ElectronicState) {
        let reference=Structure::new(vec![Element::H],vec![Point3::origin()]).unwrap()
            .with_lattice(Lattice::new(Matrix3::identity()*8.0),PeriodicBoundary::Bulk);
        let actual=GxtbPeriodicSampling::new(&reference,[3,1,1],1,3).unwrap().supercell;
        let basis=BasisSet::new_gfn2(&actual).unwrap();assert_eq!(basis.nao,3);
        let mut state=ElectronicState::default();state.nspin=1;state.density=vec![Array2::eye(3)];
        (reference,actual,basis,state)
    }
    #[test]
    fn original_reference_detects_hidden_charge_spin_and_bond_order() {
        let (r,a,b,mut state)=fixture();let s=Array2::eye(3);
        assert!(check(&r,&a,&b,&state,&s,1e-7).unwrap().preserved);
        state.density[0][[0,0]]+=0.1;state.density[0][[1,1]]-=0.1;
        assert!(!check(&r,&a,&b,&state,&s,1e-7).unwrap().preserved);
        assert!(check(&a,&a,&b,&state,&s,1e-7).unwrap().preserved);
        state.density=vec![Array2::eye(3)];state.density[0][[0,1]]=0.1;state.density[0][[1,0]]=0.1;
        assert!(!check(&r,&a,&b,&state,&s,1e-7).unwrap().preserved);
        let mut alpha=Array2::eye(3)*0.5;alpha[[0,0]]+=0.1;alpha[[1,1]]-=0.1;
        state.nspin=2;state.density=vec![alpha.clone(),Array2::eye(3)-alpha];
        assert!(!check(&r,&a,&b,&state,&s,1e-7).unwrap().preserved);
    }
    #[test]
    fn invalid_reference_and_nonfinite_matrices_are_rejected() {
        let (r,a,b,state)=fixture();let s=Array2::eye(3);
        let mut wrong=r.clone();wrong.positions[0].x+=0.01;
        assert!(check(&wrong,&a,&b,&state,&s,1e-7).is_err());
        wrong=r.clone();wrong.elements[0]=Element::Lithium;
        assert!(check(&wrong,&a,&b,&state,&s,1e-7).is_err());
        let mut broken=state;broken.density[0][[0,0]]=f64::NAN;
        assert!(check(&r,&a,&b,&broken,&s,1e-7).is_err());
        assert!(check(&r,&a,&b,&broken,&s,f64::INFINITY).is_err());
    }
}
