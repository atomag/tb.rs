//! Spin-polarization interaction for spin-polarized xTB calculations.
//!
//! Reference: `tblite/src/tblite/spin.f90` and `tblite/src/tblite/data/spin.f90`.

use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

/// On-site spin-polarization interaction translated from upstream `tblite_spin`.
#[derive(Debug, Clone)]
pub struct SpinPolarization {
    nsh_at: Vec<usize>,
    ish_at: Vec<usize>,
    atom_types: Vec<usize>,
    wll_by_type: Vec<Array2<Real>>,
}

impl SpinPolarization {
    // The finite q-vSZP layout has one shell per angular momentum in order.
    // Its device coefficients need not be visible to the host spin selector.
    #[cfg(feature = "webgpu")]
    pub(crate) fn molecular_gxtb(basis: &BasisSet) -> Self {
        let mut species = [usize::MAX; crate::xtb::gxtb_xtb_param_data::MAX_ELEM];
        let mut atom_types = Vec::with_capacity(basis.nsh_at.len());
        let mut wll_by_type = Vec::new();
        for (&z, &nsh) in basis.atomic_numbers.iter().zip(&basis.nsh_at) {
            if species[z - 1] == usize::MAX {
                species[z - 1] = wll_by_type.len();
                wll_by_type.push(Array2::from_shape_fn((nsh, nsh), |(j, i)| get_spin_constant(j, i, z)));
            }
            atom_types.push(species[z - 1]);
        }
        Self {
            nsh_at: basis.nsh_at.clone(),
            ish_at: basis.ish_at.clone(),
            atom_types,
            wll_by_type,
        }
    }

    /// Return the active SCF channels used by the spin-polarization model.
    pub fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::shell_resolved()
    }

    /// Build the spin-polarization interaction from the structure and basis.
    pub fn new(structure: &Structure, basis: &BasisSet) -> Self {
        Self::with_scale(structure, basis, 1.0)
    }

    /// Build the spin-polarization interaction with an explicit scale.
    pub fn with_scale(structure: &Structure, basis: &BasisSet, scale: Real) -> Self {
        let ntypes = basis.nsh_id.len();
        let mut atomic_numbers_by_type = vec![0usize; ntypes];
        for (iat, &type_idx) in basis.atom_types.iter().enumerate().take(structure.natoms) {
            if type_idx < atomic_numbers_by_type.len() && atomic_numbers_by_type[type_idx] == 0 {
                atomic_numbers_by_type[type_idx] = structure.elements[iat].atomic_number() as usize;
            }
        }

        let mut wll_by_type = Vec::with_capacity(ntypes);
        for type_idx in 0..ntypes {
            let nsh = basis.nsh_id[type_idx];
            let z = atomic_numbers_by_type[type_idx];
            let mut wll = Array2::zeros((nsh, nsh));
            for ish in 0..nsh {
                let iang = basis
                    .cgtos
                    .get(flat_cgto_index(ish, type_idx, ntypes))
                    .and_then(|shells| shells.first())
                    .map(|cgto| cgto.angular)
                    .unwrap_or(0);
                for jsh in 0..nsh {
                    let jang = basis
                        .cgtos
                        .get(flat_cgto_index(jsh, type_idx, ntypes))
                        .and_then(|shells| shells.first())
                        .map(|cgto| cgto.angular)
                        .unwrap_or(0);
                    wll[[jsh, ish]] = scale * get_spin_constant(jang, iang, z);
                }
            }
            wll_by_type.push(wll);
        }

        Self {
            nsh_at: basis.nsh_at.clone(),
            ish_at: basis.ish_at.clone(),
            atom_types: basis.atom_types.clone(),
            wll_by_type,
        }
    }

    /// Accumulate the spin-polarization energy.
    pub fn get_energy(&self, structure: &Structure, wfn: &ElectronicState) -> Real {
        if wfn.nspin < 2 || wfn.qsh.len() < 2 {
            return 0.0;
        }

        let mut energy = 0.0;
        let Some(qsh_mag) = wfn.qsh.get(1) else {
            return 0.0;
        };

        for iat in 0..structure
            .natoms
            .min(self.nsh_at.len())
            .min(self.ish_at.len())
            .min(self.atom_types.len())
        {
            let type_idx = self.atom_types[iat];
            let Some(wll) = self.wll_by_type.get(type_idx) else {
                continue;
            };
            let base = self.ish_at[iat];
            let nsh = self.nsh_at[iat]
                .min(wll.nrows())
                .min(wll.ncols())
                .min(qsh_mag.len().saturating_sub(base));
            for ish in 0..nsh {
                let qi = qsh_mag[base + ish];
                for jsh in 0..nsh {
                    energy += 0.5 * qi * qsh_mag[base + jsh] * wll[[jsh, ish]];
                }
            }
        }

        energy
    }

    /// Accumulate atom-resolved spin-polarization energy.
    pub fn get_energy_atomwise(&self, structure: &Structure, wfn: &ElectronicState) -> Vec<Real> {
        let mut energies = vec![0.0; structure.natoms];
        if wfn.nspin < 2 || wfn.qsh.len() < 2 {
            return energies;
        }

        let Some(qsh_mag) = wfn.qsh.get(1) else {
            return energies;
        };

        for iat in 0..structure
            .natoms
            .min(self.nsh_at.len())
            .min(self.ish_at.len())
            .min(self.atom_types.len())
        {
            let type_idx = self.atom_types[iat];
            let Some(wll) = self.wll_by_type.get(type_idx) else {
                continue;
            };
            let base = self.ish_at[iat];
            let nsh = self.nsh_at[iat]
                .min(wll.nrows())
                .min(wll.ncols())
                .min(qsh_mag.len().saturating_sub(base));
            for ish in 0..nsh {
                let qi = qsh_mag[base + ish];
                for jsh in 0..nsh {
                    energies[iat] += 0.5 * qi * qsh_mag[base + jsh] * wll[[jsh, ish]];
                }
            }
        }

        energies
    }

    /// Add the shell-resolved spin-polarization potential into the magnetization channel.
    pub fn add_potential(
        &self,
        structure: &Structure,
        wfn: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) {
        if wfn.nspin < 2 || potential.nspin < 2 || wfn.qsh.len() < 2 {
            return;
        }
        let Some(qsh_mag) = wfn.qsh.get(1) else {
            return;
        };

        for iat in 0..structure
            .natoms
            .min(self.nsh_at.len())
            .min(self.ish_at.len())
            .min(self.atom_types.len())
        {
            let type_idx = self.atom_types[iat];
            let Some(wll) = self.wll_by_type.get(type_idx) else {
                continue;
            };
            let base = self.ish_at[iat];
            let nsh = self.nsh_at[iat]
                .min(wll.nrows())
                .min(wll.ncols())
                .min(qsh_mag.len().saturating_sub(base))
                .min(potential.vsh.nrows().saturating_sub(base));
            for ish in 0..nsh {
                let mut shift = 0.0;
                for jsh in 0..nsh {
                    shift += qsh_mag[base + jsh] * wll[[jsh, ish]];
                }
                potential.vsh[[base + ish, 1]] += shift;
            }
        }
    }
}

fn flat_cgto_index(local_shell: usize, type_idx: usize, ntypes: usize) -> usize {
    local_shell
        .checked_mul(ntypes)
        .and_then(|v| v.checked_add(type_idx))
        .unwrap_or(0)
}

/// Get the upstream spin constant for a shell pair and atomic number.
pub fn get_spin_constant(jang: usize, iang: usize, atomic_number: usize) -> Real {
    if atomic_number == 0 || atomic_number >= SPIN_CONSTANTS.len() {
        return -1.0;
    }

    let index = match (jang, iang) {
        (0, 0) => 0,
        (0, 1) | (1, 0) => 1,
        (1, 1) => 2,
        (0, 2) | (2, 0) => 3,
        (1, 2) | (2, 1) => 4,
        (2, 2) => 5,
        _ => return 0.0,
    };
    SPIN_CONSTANTS[atomic_number][index]
}

pub const SPIN_CONSTANTS: [[f64; 6]; 87] = [
    [0.0; 6],
    [
        -0.0716250000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0865500000,
        -0.0386630000,
        -0.0674250000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0178000000,
        -0.0139500000,
        -0.0180500000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0229750000,
        -0.0186250000,
        -0.0175750000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0272500000,
        -0.0219370000,
        -0.0195750000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0305000000,
        -0.0250250000,
        -0.0226750000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0330750000,
        -0.0275000000,
        -0.0254500000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0350750000,
        -0.0295380000,
        -0.0278500000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0369000000,
        -0.0311870000,
        -0.0299250000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0383000000,
        -0.0326250000,
        -0.0317250000,
        -0.0141250000,
        -0.0152500000,
        -0.0413500000,
    ],
    [
        -0.0150750000,
        -0.0133370000,
        -0.0229250000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0165000000,
        -0.0130750000,
        -0.0175000000,
        -0.0093750000,
        -0.0179630000,
        -0.0223500000,
    ],
    [
        -0.0182500000,
        -0.0138380000,
        -0.0139750000,
        -0.0082250000,
        -0.0117000000,
        -0.0129000000,
    ],
    [
        -0.0195250000,
        -0.0150000000,
        -0.0143750000,
        -0.0084500000,
        -0.0116120000,
        -0.0140000000,
    ],
    [
        -0.0205750000,
        -0.0161250000,
        -0.0149000000,
        -0.0093000000,
        -0.0119870000,
        -0.0148250000,
    ],
    [
        -0.0213250000,
        -0.0170130000,
        -0.0155000000,
        -0.0100370000,
        -0.0121750000,
        -0.0149500000,
    ],
    [
        -0.0217500000,
        -0.0177130000,
        -0.0160500000,
        -0.0109750000,
        -0.0126620000,
        -0.0150750000,
    ],
    [
        -0.0221500000,
        -0.0183630000,
        -0.0165500000,
        -0.0118870000,
        -0.0131130000,
        -0.0153000000,
    ],
    [
        -0.0106500000,
        -0.0109000000,
        -0.0164750000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0118000000,
        -0.0104500000,
        -0.0134500000,
        -0.0055000000,
        -0.0035130000,
        -0.0101750000,
    ],
    [
        -0.0127250000,
        -0.0108620000,
        -0.0138500000,
        -0.0047880000,
        -0.0024130000,
        -0.0125250000,
    ],
    [
        -0.0134250000,
        -0.0112380000,
        -0.0146500000,
        -0.0043380000,
        -0.0019750000,
        -0.0138750000,
    ],
    [
        -0.0140750000,
        -0.0114630000,
        -0.0152750000,
        -0.0040500000,
        -0.0017250000,
        -0.0149250000,
    ],
    [
        -0.0144750000,
        -0.0116120000,
        -0.0160000000,
        -0.0037250000,
        -0.0014630000,
        -0.0157750000,
    ],
    [
        -0.0149000000,
        -0.0118000000,
        -0.0167250000,
        -0.0034870000,
        -0.0013120000,
        -0.0165000000,
    ],
    [
        -0.0154000000,
        -0.0120250000,
        -0.0177500000,
        -0.0032880000,
        -0.0011630000,
        -0.0171250000,
    ],
    [
        -0.0157000000,
        -0.0120250000,
        -0.0187000000,
        -0.0031500000,
        -0.0010250000,
        -0.0177500000,
    ],
    [
        -0.0161500000,
        -0.0122000000,
        -0.0197000000,
        -0.0030370000,
        -0.0009130000,
        -0.0183000000,
    ],
    [
        -0.0166500000,
        -0.0123500000,
        -0.0203000000,
        -0.0028250000,
        -0.0008620000,
        -0.0188250000,
    ],
    [
        -0.0168500000,
        -0.0123250000,
        -0.0214500000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0172250000,
        -0.0128120000,
        -0.0134000000,
        -0.0085250000,
        -0.0130000000,
        -0.0157750000,
    ],
    [
        -0.0174500000,
        -0.0133500000,
        -0.0135500000,
        -0.0081120000,
        -0.0128130000,
        -0.0175250000,
    ],
    [
        -0.0178750000,
        -0.0137630000,
        -0.0135750000,
        -0.0080500000,
        -0.0123250000,
        -0.0176500000,
    ],
    [
        -0.0180000000,
        -0.0141250000,
        -0.0136250000,
        -0.0081500000,
        -0.0120130000,
        -0.0172000000,
    ],
    [
        -0.0181000000,
        -0.0143750000,
        -0.0136750000,
        -0.0082750000,
        -0.0117500000,
        -0.0167750000,
    ],
    [
        -0.0181250000,
        -0.0145500000,
        -0.0137000000,
        -0.0086880000,
        -0.0118000000,
        -0.0164250000,
    ],
    [
        -0.0095500000,
        -0.0096000000,
        -0.0167250000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0105750000,
        -0.0092870000,
        -0.0125500000,
        -0.0074000000,
        -0.0059000000,
        -0.0079500000,
    ],
    [
        -0.0115000000,
        -0.0098250000,
        -0.0136000000,
        -0.0072880000,
        -0.0046250000,
        -0.0090000000,
    ],
    [
        -0.0121500000,
        -0.0099880000,
        -0.0162250000,
        -0.0066250000,
        -0.0036250000,
        -0.0098750000,
    ],
    [
        -0.0125750000,
        -0.0102620000,
        -0.0191750000,
        -0.0060630000,
        -0.0029250000,
        -0.0104750000,
    ],
    [
        -0.0129000000,
        -0.0105000000,
        -0.0222250000,
        -0.0055750000,
        -0.0024250000,
        -0.0109000000,
    ],
    [
        -0.0131250000,
        -0.0106250000,
        -0.0247250000,
        -0.0051250000,
        -0.0020120000,
        -0.0113000000,
    ],
    [
        -0.0133500000,
        -0.0107620000,
        -0.0276000000,
        -0.0047370000,
        -0.0016750000,
        -0.0116000000,
    ],
    [
        -0.0135500000,
        -0.0108380000,
        -0.0320500000,
        -0.0043750000,
        -0.0014250000,
        -0.0118750000,
    ],
    [
        -0.0136500000,
        -0.0109440000,
        -0.0287000000,
        -0.0041250000,
        -0.0012880000,
        -0.0121250000,
    ],
    [
        -0.0139250000,
        -0.0110500000,
        -0.0241750000,
        -0.0038870000,
        -0.0009630000,
        -0.0124000000,
    ],
    [
        -0.0138500000,
        -0.0105000000,
        -0.0196500000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0142250000,
        -0.0105500000,
        -0.0115750000,
        -0.0050370000,
        -0.0093750000,
        -0.0100000000,
    ],
    [
        -0.0143000000,
        -0.0108750000,
        -0.0116750000,
        -0.0046880000,
        -0.0090750000,
        -0.0118750000,
    ],
    [
        -0.0145250000,
        -0.0111250000,
        -0.0116250000,
        -0.0043750000,
        -0.0087130000,
        -0.0124250000,
    ],
    [
        -0.0145250000,
        -0.0112500000,
        -0.0115750000,
        -0.0041870000,
        -0.0081750000,
        -0.0121750000,
    ],
    [
        -0.0146500000,
        -0.0113870000,
        -0.0114750000,
        -0.0044620000,
        -0.0083620000,
        -0.0128250000,
    ],
    [
        -0.0146500000,
        -0.0114250000,
        -0.0114500000,
        -0.0048750000,
        -0.0085750000,
        -0.0132000000,
    ],
    [
        -0.0082000000,
        -0.0085880000,
        -0.0153000000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0092500000,
        -0.0083000000,
        -0.0113750000,
        -0.0063870000,
        -0.0042250000,
        -0.0079250000,
    ],
    [
        -0.0099000000,
        -0.0084250000,
        -0.0114000000,
        -0.0059370000,
        -0.0033750000,
        -0.0090250000,
    ],
    [
        -0.0881750000,
        -0.0066380000,
        -0.0019250000,
        -0.0017000000,
        -0.0017000000,
        -0.0234250000,
    ],
    [
        -0.0890750000,
        -0.0065000000,
        -0.0009500000,
        -0.0015370000,
        -0.0017370000,
        -0.0237000000,
    ],
    [
        -0.0901000000,
        -0.0063750000,
        -0.0000750000,
        -0.0014630000,
        -0.0016250000,
        -0.0230250000,
    ],
    [
        -0.0908000000,
        -0.0064880000,
        0.0004500000,
        -0.0013000000,
        -0.0016500000,
        -0.0226250000,
    ],
    [
        -0.0918250000,
        -0.0065380000,
        0.0014000000,
        -0.0012750000,
        -0.0017250000,
        -0.0222250000,
    ],
    [
        -0.0922250000,
        -0.0065380000,
        0.0017250000,
        -0.0012000000,
        -0.0018000000,
        -0.0218250000,
    ],
    [
        -0.0928812000,
        -0.0065798000,
        0.0024101000,
        -0.0011021000,
        -0.0016846000,
        -0.0209135000,
    ],
    [
        -0.0936096000,
        -0.0066189000,
        0.0030779000,
        -0.0010125000,
        -0.0016808000,
        -0.0201625000,
    ],
    [
        -0.0943380000,
        -0.0066581000,
        0.0037457000,
        -0.0009229000,
        -0.0016769000,
        -0.0194115000,
    ],
    [
        -0.0951750000,
        -0.0067500000,
        0.0042250000,
        -0.0008380000,
        -0.0016250000,
        -0.0190000000,
    ],
    [
        -0.0956500000,
        -0.0067250000,
        0.0040000000,
        -0.0007370000,
        -0.0007630000,
        -0.0176000000,
    ],
    [
        -0.0963500000,
        -0.0067370000,
        0.0044000000,
        -0.0006750000,
        -0.0007065000,
        -0.0160000000,
    ],
    [
        -0.0958500000,
        -0.0066500000,
        0.0024000000,
        -0.0007500000,
        -0.0008000000,
        -0.0175500000,
    ],
    [
        -0.1086250000,
        -0.0079000000,
        0.0063250000,
        -0.0047000000,
        -0.0007120000,
        -0.0269000000,
    ],
    [
        -0.0121750000,
        -0.0096750000,
        -0.0126250000,
        -0.0076250000,
        -0.0041130000,
        -0.0104250000,
    ],
    [
        -0.0123000000,
        -0.0095750000,
        -0.0134000000,
        -0.0071380000,
        -0.0034630000,
        -0.0109250000,
    ],
    [
        -0.0125000000,
        -0.0094620000,
        -0.0144500000,
        -0.0066880000,
        -0.0029130000,
        -0.0112500000,
    ],
    [
        -0.0126000000,
        -0.0093310000,
        -0.0148000000,
        -0.0063000000,
        -0.0026130000,
        -0.0114500000,
    ],
    [
        -0.0127000000,
        -0.0092000000,
        -0.0205750000,
        -0.0059380000,
        -0.0021120000,
        -0.0115500000,
    ],
    [
        -0.0127500000,
        -0.0092750000,
        -0.0209250000,
        -0.0056880000,
        -0.0019120000,
        -0.0116000000,
    ],
    [
        -0.0127500000,
        -0.0092250000,
        -0.0222500000,
        -0.0054370000,
        -0.0017870000,
        -0.0117000000,
    ],
    [
        -0.0129000000,
        -0.0089380000,
        -0.0257625000,
        -0.0052500000,
        -0.0015000000,
        -0.0117750000,
    ],
    [
        -0.0129250000,
        -0.0091870000,
        -0.0292750000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0133500000,
        -0.0091120000,
        -0.0107250000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0135750000,
        -0.0094250000,
        -0.0110000000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0136750000,
        -0.0095380000,
        -0.0109500000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0137500000,
        -0.0096380000,
        -0.0108500000,
        0.0000000000,
        0.0000000000,
        0.0000000000,
    ],
    [
        -0.0137750000,
        -0.0096750000,
        -0.0107250000,
        -0.0026000000,
        -0.0073630000,
        -0.0119000000,
    ],
    [
        -0.0139000000,
        -0.0097380000,
        -0.0106500000,
        -0.0028750000,
        -0.0078120000,
        -0.0130000000,
    ],
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::electronic::ElectronicState;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_spin_polarization_constants_energy_and_potential_match_upstream() {
        assert!((get_spin_constant(0, 0, 8) + 0.035075).abs() < 1.0e-12);
        assert!((get_spin_constant(1, 1, 8) + 0.027850).abs() < 1.0e-12);
        assert!((get_spin_constant(2, 2, 26) + 0.017125).abs() < 1.0e-12);

        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let interaction = SpinPolarization::new(&structure, &basis);
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(structure.nelectrons(), 2);
        wfn.qsh[1][0] = 0.2;

        let energy = interaction.get_energy(&structure, &wfn);
        assert!((energy + 0.0014325).abs() < 1.0e-12);

        let mut potential = ScfPotentialScratch::new(&structure, &basis, 2);
        interaction.add_potential(&structure, &wfn, &mut potential);
        assert!((potential.vsh[[0, 1]] + 0.014325).abs() < 1.0e-12);
        assert_eq!(potential.vsh[[0, 0]], 0.0);
    }
}
