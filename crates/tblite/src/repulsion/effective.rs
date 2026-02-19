use mctc_structure::Structure;
use ndarray::{Array1, Array2};
use mctc_io::element::Element;

use super::type::RepulsionType;
use crate::xtb::gfn2::Gfn2Parameters;

pub struct EffectiveRepulsion {
    /// Element types for each unique element
    elements: Vec<Element>,
    /// Repulsion exponent (kexp)
    kexp: f64,
    /// Repulsion length exponent (rexp)
    rexp: f64,
    /// Repulsion exponent for light elements
    kexp_light: f64,
    /// Effective nuclear charges (zeff) per element (indexed by atomic number)
    zeff: Vec<f64>,
    /// Repulsion alpha parameters per element (indexed by atomic number)
    alpha: Vec<f64>,
}

impl EffectiveRepulsion {
    /// Create from GFN2 parameters
    pub fn from_gfn2_params(params: &Gfn2Parameters, elements: &[Element]) -> Self {
        Self {
            elements: elements.to_vec(),
            kexp: params.rep_kexp as f64,
            rexp: params.rep_rexp as f64,
            kexp_light: params.rep_kexp_light as f64,
            zeff: params.rep_zeff.iter().map(|&x| x as f64).collect(),
            alpha: params.rep_alpha.iter().map(|&x| x as f64).collect(),
        }
    }

    /// Compute repulsion energy between two atoms
    fn atom_pair_repulsion(
        &self,
        element_i: Element,
        element_j: Element,
        distance: f64,
    ) -> f64 {
        let ai = element_i.atomic_number() as usize;
        let aj = element_j.atomic_number() as usize;

        let zeff_i = self.zeff[ai];
        let zeff_j = self.zeff[aj];
        let alpha_i = self.alpha[ai];
        let alpha_j = self.alpha[aj];

        // Compute effective repulsion alpha
        let alpha = (alpha_i * alpha_j).sqrt();

        // Determine which exponent to use
        let kexp = if ai <= 2 || aj <= 2 {
            self.kexp_light
        } else {
            self.kexp
        };

        // GFN2 repulsion formula
        zeff_i * zeff_j * (-alpha * distance.powf(self.rexp)).exp() * distance.powf(kexp)
    }
}

impl RepulsionType for EffectiveRepulsion {
    fn get_energy(&self, structure: &Structure) -> f64 {
        let mut energy = 0.0;

        for i in 0..structure.natoms {
            for j in (i + 1)..structure.natoms {
                let r_ij = (structure.positions[i] - structure.positions[j]).norm();

                let elem_i = structure.elements[i];
                let elem_j = structure.elements[j];

                energy += self.atom_pair_repulsion(elem_i, elem_j, r_ij);
            }
        }

        energy
    }

    fn get_engrad(&self, structure: &Structure) -> (f64, Array2<f64>) {
        let energy = self.get_energy(structure);

        // Compute gradient by finite differences or analytic derivatives
        let mut gradient = Array2::zeros((structure.natoms, 3));

        let h = 1e-5;
        for i in 0..structure.natoms {
            for dim in 0..3 {
                let mut pos_plus = structure.clone();
                let mut pos_minus = structure.clone();

                pos_plus.positions[i][dim] += h;
                pos_minus.positions[i][dim] -= h;

                let e_plus = self.get_energy(&pos_plus);
                let e_minus = self.get_energy(&pos_minus);

                gradient[[i, dim]] = (e_plus - e_minus) / (2.0 * h);
            }
        }

        (energy, gradient)
    }

    fn get_potential(&self, structure: &Structure) -> Array1<f64> {
        // Return potential for SCF (usually zero for simple repulsion)
        Array1::zeros(structure.natoms)
    }
}
