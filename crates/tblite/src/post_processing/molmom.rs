//! Molecular moments post-processing
//!
//! Reference: tblite/src/tblite/post_processing/molmom.f90

use mctc::env::Real;
use mctc::io::Structure;

use crate::api::double_dictionary::DoubleDictionary;
use crate::context::Context;
use crate::param::molmom::MolmomRecord;
use crate::post_processing::r#type::{PostProcessingTimer, PostProcessingType};
use crate::wavefunction::Wavefunction;

/// Label for molecular multipole moments post-processing
const LABEL: &str = "Molecular Multipole Moments";

/// Molecular moments post-processing type
#[derive(Debug, Clone)]
pub struct MolecularMoments {
    /// Label for this post-processing
    label: String,
    /// Compute molecular dipole
    pub comp_dipm: bool,
    /// Compute molecular quadrupole
    pub comp_qm: bool,
    /// Timer for this post-processing
    timer: PostProcessingTimer,
}

impl Default for MolecularMoments {
    fn default() -> Self {
        Self {
            label: LABEL.to_string(),
            comp_dipm: true,
            comp_qm: true,
            timer: PostProcessingTimer::new(),
        }
    }
}

impl MolecularMoments {
    /// Create new molecular moments post-processing from parameters
    pub fn new(param: &MolmomRecord) -> Self {
        Self {
            label: LABEL.to_string(),
            comp_dipm: param.moldipm,
            comp_qm: param.molqp,
            timer: PostProcessingTimer::new(),
        }
    }
}

impl PostProcessingType for MolecularMoments {
    fn label(&self) -> &str {
        &self.label
    }

    fn compute(
        &mut self,
        mol: &Structure,
        wfn: &Wavefunction,
        _cache_list: &mut [crate::container::ContainerCache],
        _ctx: &mut Context,
        _prlevel: i32,
        dict: &mut DoubleDictionary,
    ) -> crate::error::Result<()> {
        self.timer.push("total");

        if self.comp_dipm {
            self.timer.push("dipole");
            let dipm = get_molecular_dipole_moment(mol, wfn);
            // Store dipole as multiple values (x, y, z)
            dict.insert("molecular-dipole", dipm[0]);
            dict.insert("molecular-dipole-y", dipm[1]);
            dict.insert("molecular-dipole-z", dipm[2]);
            self.timer.pop();
        }

        if self.comp_qm {
            self.timer.push("quadrupole");
            let qp = get_molecular_quadrupole_moment(mol, wfn);
            // Store quadrupole components
            dict.insert("molecular-quadrupole-xx", qp[0]);
            dict.insert("molecular-quadrupole-xy", qp[1]);
            dict.insert("molecular-quadrupole-yy", qp[2]);
            dict.insert("molecular-quadrupole-xz", qp[3]);
            dict.insert("molecular-quadrupole-yz", qp[4]);
            dict.insert("molecular-quadrupole-zz", qp[5]);
            self.timer.pop();
        }

        self.timer.pop();
        Ok(())
    }

    fn print_timer(&mut self, prlevel: i32, ctx: &mut Context) {
        if prlevel > 2 {
            let _ = ctx.warn(format!("{} timing details:", self.label));
            let ttime = self.timer.get("total");
            let _ = ctx.warn(format!("  total:{:>16}{:.3}", "", ttime));

            let dip_time = self.timer.get("dipole");
            if dip_time > f64::EPSILON {
                let pct = (dip_time / ttime * 100.0) as i32;
                let _ = ctx.warn(format!("  - dipole{:>13}{:.3} ({}%)", "", dip_time, pct));
            }

            let qp_time = self.timer.get("quadrupole");
            if qp_time > f64::EPSILON {
                let pct = (qp_time / ttime * 100.0) as i32;
                let _ = ctx.warn(format!("  - quadrupole{:>10}{:.3} ({}%)", "", qp_time, pct));
            }

            let _ = ctx.warn(String::new());
        }
    }
}

/// Get molecular dipole moment from wavefunction
///
/// dpmom = sum_iat (xyz(:, iat) * qat(iat) + dpat(:, iat))
fn get_molecular_dipole_moment(mol: &Structure, wfn: &Wavefunction) -> [Real; 3] {
    let nat = mol.natoms;
    let mut dpmom = [0.0; 3];

    // Access wavefunction data directly
    let n0at_spin = wfn.n0at.clone();
    let qat_spin = wfn.qat.get(0);
    let dpat_spin = wfn.dpat.get(0);

    for iat in 0..nat {
        // Total charge for this atom
        let mut total_q = if let Some(ref q) = qat_spin {
            if iat < q.len() {
                q[iat]
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Add reference charge
        if iat < n0at_spin.len() {
            total_q += n0at_spin[iat];
        }

        // Add contribution from atomic charge: positions * total_q
        dpmom[0] += mol.positions[iat][0] * total_q;
        dpmom[1] += mol.positions[iat][1] * total_q;
        dpmom[2] += mol.positions[iat][2] * total_q;

        // Add contribution from atomic dipole moment
        if let Some(ref dp) = dpat_spin {
            dpmom[0] += dp[[0, iat]];
            dpmom[1] += dp[[1, iat]];
            dpmom[2] += dp[[2, iat]];
        }
    }

    dpmom
}

/// Get molecular quadrupole moment from wavefunction
fn get_molecular_quadrupole_moment(mol: &Structure, wfn: &Wavefunction) -> [Real; 6] {
    let nat = mol.natoms;
    let mut qpmom = [0.0; 6];

    // Access wavefunction data directly
    let n0at_spin = wfn.n0at.clone();
    let qat_spin = wfn.qat.get(0);
    let dpat_spin = wfn.dpat.get(0);
    let qpat_spin = wfn.qpat.get(0);

    for iat in 0..nat {
        // Total charge for this atom
        let mut total_q = if let Some(ref q) = qat_spin {
            if iat < q.len() {
                q[iat]
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Add reference charge
        if iat < n0at_spin.len() {
            total_q += n0at_spin[iat];
        }

        // Position weighted by charge
        let vec0 = mol.positions[iat][0] * total_q;
        let vec1 = mol.positions[iat][1] * total_q;
        let vec2 = mol.positions[iat][2] * total_q;

        // Get dipole contributions
        let (dp0, dp1, dp2) = if let Some(ref dp) = dpat_spin {
            (dp[[0, iat]], dp[[1, iat]], dp[[2, iat]])
        } else {
            (0.0, 0.0, 0.0)
        };

        // Cartesian quadrupole components (before traceless conversion)
        let mut cart = [0.0; 6];

        // xx, yy, zz
        cart[0] = mol.positions[iat][0] * (vec0 + 2.0 * dp0); // xx
        cart[2] = mol.positions[iat][1] * (vec1 + 2.0 * dp1); // yy
        cart[5] = mol.positions[iat][2] * (vec2 + 2.0 * dp2); // zz

        // xy, xz, yz
        cart[1] = mol.positions[iat][0] * (vec1 + dp1) + dp0 * mol.positions[iat][1];
        cart[3] = mol.positions[iat][0] * (vec2 + dp2) + dp0 * mol.positions[iat][2];
        cart[4] = mol.positions[iat][1] * (vec2 + dp2) + dp1 * mol.positions[iat][2];

        // Convert to traceless form
        let tr = 0.5 * (cart[0] + cart[2] + cart[5]);
        cart[0] = 1.5 * cart[0] - tr; // xx
        cart[1] = 3.0 * cart[1]; // xy
        cart[2] = 1.5 * cart[2] - tr; // yy
        cart[3] = 3.0 * cart[3]; // xz
        cart[4] = 3.0 * cart[4]; // yz
        cart[5] = 1.5 * cart[5] - tr; // zz

        // Add atomic quadrupole contribution
        if let Some(ref qp) = qpat_spin {
            qpmom[0] += qp[[0, iat]]; // xx
            qpmom[1] += qp[[1, iat]]; // xy
            qpmom[2] += qp[[2, iat]]; // yy
            qpmom[3] += qp[[3, iat]]; // xz
            qpmom[4] += qp[[4, iat]]; // yz
            qpmom[5] += qp[[5, iat]]; // zz
        }

        // Add cartesian contribution
        qpmom[0] += cart[0];
        qpmom[1] += cart[1];
        qpmom[2] += cart[2];
        qpmom[3] += cart[3];
        qpmom[4] += cart[4];
        qpmom[5] += cart[5];
    }

    qpmom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_molecular_moments_default() {
        let mm = MolecularMoments::default();
        assert_eq!(mm.label, "Molecular Multipole Moments");
        assert!(mm.comp_dipm);
        assert!(mm.comp_qm);
    }

    #[test]
    fn test_molecular_moments_from_record() {
        let param = MolmomRecord {
            moldipm: true,
            molqp: false,
        };
        let mm = MolecularMoments::new(&param);
        assert!(mm.comp_dipm);
        assert!(!mm.comp_qm);
    }

    #[test]
    fn test_molecular_moments_label() {
        let mm = MolecularMoments::default();
        assert_eq!(mm.label(), "Molecular Multipole Moments");
    }
}
