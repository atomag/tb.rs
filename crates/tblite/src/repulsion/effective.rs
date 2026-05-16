// This file is part of ctb.rs.
// SPDX-Identifier: LGPL-3.0-or-later
//
// ctb.rs is free software: you can redistribute it and/or modify it under
// the terms of the GNU Lesser General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// ctb.rs is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with ctb.rs.  If not, see <https://www.gnu.org/licenses/>.

//! Effective repulsion potential for GFN2-xTB
//!
//! This module implements the classical repulsion interaction used with the xTB Hamiltonian.
//! The repulsion energy is calculated as:
//!
//! V_rep = Z_eff(i) * Z_eff(j) * exp(-alpha(i,j) * r^kexp(i,j)) / r^rexp(i,j)
//!
//! where:
//! - Z_eff are effective nuclear charges
//! - alpha is the repulsion exponent (geometric mean of element parameters)
//! - kexp is the distance exponent scaling
//! - rexp is the polynomial exponent

use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use ndarray::{Array1, Array2, ArrayView2};

use crate::repulsion::r#type::RepulsionType;
use crate::xtb::gfn1::Gfn1Parameters;
use crate::xtb::gfn2::Gfn2Parameters;
use crate::xtb::ipea1::Ipea1Parameters;

/// GFN2-xTB repulsion alpha parameters for elements 1-86 (H-Rn)
/// These are the element-specific repulsion exponents.
const GFN2_REP_ALPHA: [Real; 86] = [
    // H - Ne (1-10)
    2.213717, 3.604670, 0.475307, 0.939696, 1.373856, 1.247655, 1.682689, 2.165712, 2.421394,
    3.318479, // Na - Ar (11-18)
    0.572728, 0.917975, 0.876623, 1.187323, 1.143343, 1.214553, 1.577144, 0.896198,
    // K - Kr (19-36)
    0.482206, 0.683051, 0.574299, 0.723104, 0.928532, 0.966993, 1.071100, 1.113422, 1.241717,
    1.077516, 0.998768, 1.160262, 1.122923, 1.222349, 1.249372, 1.230284, 1.296174, 0.908074,
    // Rb - Xe (37-54)
    0.574054, 0.697345, 0.706172, 0.681106, 0.865552, 1.034519, 1.019565, 1.031669, 1.094599,
    1.092745, 0.678344, 0.936236, 1.024007, 1.139959, 1.122937, 1.000712, 1.017946, 1.012036,
    // Cs - Rn (55-86)
    0.585257, 0.716259, 0.737643, 0.729950, 0.734624, 0.739299, 0.743973, 0.748648, 0.753322,
    0.757996, 0.762671, 0.767345, 0.772020, 0.776694, 0.781368, 0.786043, 0.790717, 0.852852,
    0.990234, 1.018805, 1.170412, 1.221937, 1.197148, 1.204081, 0.919210, 1.137360, 1.399312,
    1.179922, 1.130860, 0.957939, 0.963878, 0.965577,
];

/// GFN2-xTB effective nuclear charge parameters for elements 1-86 (H-Rn)
const GFN2_REP_ZEFF: [Real; 86] = [
    // H - Ne (1-10)
    1.105388, 1.094283, 1.289367, 4.221216, 7.192431, 4.231078, 5.242592, 5.784415, 7.021486,
    11.041068, // Na - Ar (11-18)
    5.244917, 18.083164, 17.867328, 40.001111, 19.683502, 14.995090, 17.353134, 7.266606,
    // K - Kr (19-36)
    10.439482, 14.786701, 8.004267, 12.036336, 15.677873, 19.517914, 18.760605, 20.360089,
    27.127744, 10.533269, 9.913846, 22.099503, 31.146750, 42.100144, 39.147587, 27.426779,
    32.845361, 17.363803, // Rb - Xe (37-54)
    44.338211, 34.365525, 17.326237, 24.263093, 30.562732, 48.312796, 44.779882, 28.070247,
    38.035941, 28.674700, 6.493286, 26.226628, 63.854240, 80.053438, 77.057560, 48.614745,
    63.319176, 51.188398, // Cs - Rn (55-86)
    67.249039, 46.984607, 50.927529, 48.676714, 47.669448, 46.662183, 45.654917, 44.647651,
    43.640385, 42.633120, 41.625854, 40.618588, 39.611322, 38.604057, 37.596791, 36.589525,
    35.582259, 40.186772, 54.666156, 55.899801, 80.410086, 62.809871, 56.045639, 53.881425,
    14.711475, 51.577544, 58.801614, 102.368258, 132.896832, 52.301232, 81.771063, 128.133580,
];

/// Default exponent for repulsion distance scaling
pub const DEFAULT_KEXP: Real = 1.5;
/// Default exponent for light atom pairs (H, He)
pub const DEFAULT_KEXP_LIGHT: Real = 1.0;
/// Default polynomial exponent for repulsion
pub const DEFAULT_REXP: Real = 1.0;
/// Default real-space cutoff for repulsion interactions (Bohr)
pub const DEFAULT_CUTOFF: Real = 25.0;

fn get_atomic_numbers(elements: &[Element]) -> Vec<usize> {
    elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect()
}

fn unique_elements(elements: &[usize]) -> Vec<usize> {
    let mut unique = Vec::new();
    for &element in elements {
        if !unique.contains(&element) {
            unique.push(element);
        }
    }
    unique
}

fn element_indices(elements: &[usize], unique_elements: &[usize]) -> Vec<usize> {
    elements
        .iter()
        .map(|&element| {
            unique_elements
                .iter()
                .position(|value| *value == element)
                .unwrap_or(0)
        })
        .collect()
}

fn lattice_translations(
    lattice: &Lattice,
    periodic: PeriodicBoundary,
    cutoff: Real,
) -> Array2<Real> {
    let a = [
        lattice.vectors[(0, 0)],
        lattice.vectors[(1, 0)],
        lattice.vectors[(2, 0)],
    ];
    let b = [
        lattice.vectors[(0, 1)],
        lattice.vectors[(1, 1)],
        lattice.vectors[(2, 1)],
    ];
    let c = [
        lattice.vectors[(0, 2)],
        lattice.vectors[(1, 2)],
        lattice.vectors[(2, 2)],
    ];

    let a_len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let b_len = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    let c_len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();

    let max_cells = |length: Real| -> usize {
        if length > 0.0 {
            (cutoff / length).floor() as usize
        } else {
            0
        }
    };

    let (na, nb, nc) = match periodic {
        PeriodicBoundary::None => (0usize, 0usize, 0usize),
        PeriodicBoundary::Chain => (max_cells(a_len), 0usize, 0usize),
        PeriodicBoundary::Slab => (max_cells(a_len), max_cells(b_len), 0usize),
        PeriodicBoundary::Bulk => (max_cells(a_len), max_cells(b_len), max_cells(c_len)),
    };

    let mut translations = Vec::with_capacity((2 * na + 1) * (2 * nb + 1) * (2 * nc + 1));

    for ia in (-(na as isize))..=(na as isize) {
        for ib in (-(nb as isize))..=(nb as isize) {
            for ic in (-(nc as isize))..=(nc as isize) {
                let trans = [
                    ia as Real * a[0] + ib as Real * b[0] + ic as Real * c[0],
                    ia as Real * a[1] + ib as Real * b[1] + ic as Real * c[1],
                    ia as Real * a[2] + ib as Real * b[2] + ic as Real * c[2],
                ];
                translations.push(trans);
            }
        }
    }

    let mut lattice_trans = Array2::zeros((translations.len(), 3));
    for (itr, translation) in translations.iter().enumerate() {
        lattice_trans[[itr, 0]] = translation[0];
        lattice_trans[[itr, 1]] = translation[1];
        lattice_trans[[itr, 2]] = translation[2];
    }
    lattice_trans
}

fn structure_data(
    structure: &Structure,
    cutoff: Real,
) -> (Array2<Real>, Vec<usize>, Vec<usize>, Array2<Real>) {
    let mut positions = Array2::zeros((structure.natoms, 3));
    for (iat, position) in structure.positions.iter().enumerate() {
        positions[[iat, 0]] = position.x;
        positions[[iat, 1]] = position.y;
        positions[[iat, 2]] = position.z;
    }

    let atomic_numbers = get_atomic_numbers(&structure.elements);
    let unique = unique_elements(&atomic_numbers);
    let element_ids = element_indices(&atomic_numbers, &unique);

    let trans = structure
        .lattice
        .as_ref()
        .filter(|_| structure.periodic != PeriodicBoundary::None)
        .map_or_else(
            || Array2::zeros((1, 3)),
            |lattice| lattice_translations(lattice, structure.periodic, cutoff),
        );

    (positions, unique, element_ids, trans)
}

/// Parameters for the effective repulsion potential
///
/// This struct holds the element-pair specific parameters for the repulsion
/// interaction used in the GFN2-xTB Hamiltonian.
#[derive(Debug, Clone)]
pub struct RepulsionParameters {
    /// Element-pair repulsion exponents (geometric mean)
    pub alpha: Array2<Real>,
    /// Element-pair effective nuclear charges (product)
    pub zeff: Array2<Real>,
    /// Distance exponent scaling for each element pair
    pub kexp: Array2<Real>,
    /// Polynomial exponent for each element pair
    pub rexp: Array2<Real>,
    /// Real-space cutoff for interactions
    pub cutoff: Real,
}

/// Get GFN2-xTB repulsion alpha parameters for elements 1-86
pub fn gfn2_rep_alpha() -> &'static [Real; 86] {
    &GFN2_REP_ALPHA
}

/// Get GFN2-xTB repulsion zeff parameters for elements 1-86
pub fn gfn2_rep_zeff() -> &'static [Real; 86] {
    &GFN2_REP_ZEFF
}

/// Create element-pair repulsion parameters from element-specific data
///
/// # Arguments
///
/// * `alpha` - Element-specific repulsion exponents
/// * `zeff` - Element-specific effective nuclear charges
/// * `elements` - Element atomic numbers for each unique element
/// * `kexp` - Default exponent scaling (for non-light atoms)
/// * `kexp_light` - Exponent scaling for light atom pairs (H, He)
/// * `rexp` - Polynomial exponent
/// * `cutoff` - Real-space cutoff
///
/// # Returns
///
/// A new `RepulsionParameters` instance with element-pair parameters
pub fn create_repulsion_parameters(
    alpha: &[Real],
    zeff: &[Real],
    elements: &[usize],
    kexp: Real,
    kexp_light: Real,
    rexp: Real,
    cutoff: Real,
) -> RepulsionParameters {
    let n_unique = elements.len();

    // Create element-pair alpha matrix (geometric mean)
    let mut alpha_mat = Array2::zeros((n_unique, n_unique));
    for i in 0..n_unique {
        for j in 0..n_unique {
            alpha_mat[[j, i]] = (alpha[i] * alpha[j]).sqrt();
        }
    }

    // Create element-pair zeff matrix (product)
    let mut zeff_mat = Array2::zeros((n_unique, n_unique));
    for i in 0..n_unique {
        for j in 0..n_unique {
            zeff_mat[[j, i]] = zeff[i] * zeff[j];
        }
    }

    // Create kexp matrix (light atoms use kexp_light)
    let mut kexp_mat = Array2::zeros((n_unique, n_unique));
    for i in 0..n_unique {
        for j in 0..n_unique {
            // Light exponents are used only for light-light pairs (H/He)
            let is_light = elements[i] <= 2 && elements[j] <= 2;
            kexp_mat[[j, i]] = if is_light { kexp_light } else { kexp };
        }
    }

    // Create rexp matrix (uniform value)
    let rexp_mat = Array2::from_elem((n_unique, n_unique), rexp);

    RepulsionParameters {
        alpha: alpha_mat,
        zeff: zeff_mat,
        kexp: kexp_mat,
        rexp: rexp_mat,
        cutoff,
    }
}

/// Create GFN2-xTB repulsion parameters
///
/// # Arguments
///
/// * `elements` - Element atomic numbers for each unique element
/// * `cutoff` - Optional real-space cutoff
///
/// # Returns
///
/// GFN2-xTB repulsion parameters
pub fn gfn2_repulsion_parameters(elements: &[usize], cutoff: Option<Real>) -> RepulsionParameters {
    let n_unique = elements.len();
    let mut alpha = vec![0.0; n_unique];
    let mut zeff = vec![0.0; n_unique];

    for (i, &elem) in elements.iter().enumerate() {
        let idx = elem.saturating_sub(1).min(85);
        alpha[i] = GFN2_REP_ALPHA[idx];
        zeff[i] = GFN2_REP_ZEFF[idx];
    }

    create_repulsion_parameters(
        &alpha,
        &zeff,
        elements,
        DEFAULT_KEXP,
        DEFAULT_KEXP_LIGHT,
        DEFAULT_REXP,
        cutoff.unwrap_or(DEFAULT_CUTOFF),
    )
}

fn gfn_repulsion_parameters(
    elements: &[usize],
    cutoff: Option<Real>,
    rep_alpha: &[Real],
    rep_zeff: &[Real],
    kexp: Real,
    kexp_light: Real,
    rexp: Real,
) -> RepulsionParameters {
    let n_unique = elements.len();
    let mut alpha = vec![0.0; n_unique];
    let mut zeff = vec![0.0; n_unique];

    let max_alpha_index = rep_alpha.len().saturating_sub(1).max(0);
    let max_zeff_index = rep_zeff.len().saturating_sub(1).max(0);

    for (i, &elem) in elements.iter().enumerate() {
        alpha[i] = rep_alpha[elem.saturating_sub(1).min(max_alpha_index)];
        zeff[i] = rep_zeff[elem.saturating_sub(1).min(max_zeff_index)];
    }

    create_repulsion_parameters(
        &alpha,
        &zeff,
        elements,
        kexp,
        kexp_light,
        rexp,
        cutoff.unwrap_or(DEFAULT_CUTOFF),
    )
}

/// Create GFN1-xTB repulsion parameters from parameter values and structure elements
pub fn gfn1_repulsion_parameters(
    elements: &[usize],
    cutoff: Option<Real>,
    params: &Gfn1Parameters,
) -> RepulsionParameters {
    gfn_repulsion_parameters(
        elements,
        cutoff,
        &params.rep_alpha,
        &params.rep_zeff,
        params.rep_kexp,
        params.rep_kexp_light,
        params.rep_rexp,
    )
}

/// Create IPEA1-xTB repulsion parameters from parameter values and structure elements
pub fn ipea1_repulsion_parameters(
    elements: &[usize],
    cutoff: Option<Real>,
    params: &Ipea1Parameters,
) -> RepulsionParameters {
    gfn_repulsion_parameters(
        elements,
        cutoff,
        &params.rep_alpha,
        &params.rep_zeff,
        params.rep_kexp,
        params.rep_kexp_light,
        params.rep_rexp,
    )
}

/// Effective repulsion calculator for xTB Hamiltonian
///
/// This struct provides methods to calculate repulsion energy, potential,
/// and gradients for the screened Coulomb repulsion used in xTB methods.
#[derive(Debug, Clone)]
pub struct EffectiveRepulsion {
    /// Repulsion parameters for element pairs
    pub params: RepulsionParameters,
}

impl EffectiveRepulsion {
    /// Create from GFN1-xTB parameters and full structure
    pub fn from_gfn1_structure(params: &Gfn1Parameters, structure: &Structure) -> Self {
        let elements = get_atomic_numbers(&structure.elements);
        let unique_elements = unique_elements(&elements);
        Self::from_gfn1(&unique_elements, params)
    }

    /// Create from IPEA1-xTB parameters and full structure
    pub fn from_ipea1_structure(params: &Ipea1Parameters, structure: &Structure) -> Self {
        let elements = get_atomic_numbers(&structure.elements);
        let unique_elements = unique_elements(&elements);
        Self::from_ipea1(&unique_elements, params)
    }

    /// Create from GFN2-xTB parameters and full structure
    pub fn from_gfn2_structure(params: &Gfn2Parameters, structure: &Structure) -> Self {
        Self::from_gfn2_params(params, &structure.elements)
    }

    /// Create from default GFN2-xTB parameters and full structure
    pub fn from_gfn2(structure: &Structure) -> Self {
        let params = Gfn2Parameters::default();
        Self::from_gfn2_structure(&params, structure)
    }

    /// Create from GFN2-xTB parameter set and structure elements
    pub fn from_gfn2_params(params: &Gfn2Parameters, elements: &[Element]) -> Self {
        let unique_elements = unique_elements(&get_atomic_numbers(elements));
        let max_param_index = params.rep_alpha.len().saturating_sub(1).max(0);

        let alpha: Vec<Real> = unique_elements
            .iter()
            .map(|&z| params.rep_alpha[z.saturating_sub(1).min(max_param_index)])
            .collect();
        let zeff: Vec<Real> = unique_elements
            .iter()
            .map(|&z| params.rep_zeff[z.saturating_sub(1).min(max_param_index)])
            .collect();

        let repulsion_parameters = create_repulsion_parameters(
            &alpha,
            &zeff,
            &unique_elements,
            params.rep_kexp,
            params.rep_kexp_light,
            params.rep_rexp,
            DEFAULT_CUTOFF,
        );
        Self::new(repulsion_parameters)
    }

    /// Create from GFN1-xTB parameters and pre-reduced unique element list
    pub fn from_gfn1(unique_elements: &[usize], params: &Gfn1Parameters) -> Self {
        let repulsion_parameters =
            gfn1_repulsion_parameters(unique_elements, Some(DEFAULT_CUTOFF), params);
        Self::new(repulsion_parameters)
    }

    /// Create from IPEA1-xTB parameters and pre-reduced unique element list
    pub fn from_ipea1(unique_elements: &[usize], params: &Ipea1Parameters) -> Self {
        let repulsion_parameters =
            ipea1_repulsion_parameters(unique_elements, Some(DEFAULT_CUTOFF), params);
        Self::new(repulsion_parameters)
    }

    /// Create a new effective repulsion calculator
    ///
    /// # Arguments
    ///
    /// * `params` - Repulsion parameters for element pairs
    ///
    /// # Returns
    ///
    /// A new `EffectiveRepulsion` instance
    pub fn new(params: RepulsionParameters) -> Self {
        Self { params }
    }

    /// Create GFN2-xTB repulsion calculator
    ///
    /// # Arguments
    ///
    /// * `elements` - Element atomic numbers for each unique element
    /// * `cutoff` - Optional real-space cutoff
    ///
    /// # Returns
    ///
    /// GFN2-xTB effective repulsion calculator
    pub fn gfn2(elements: &[usize], cutoff: Option<Real>) -> Self {
        let params = gfn2_repulsion_parameters(elements, cutoff);
        Self::new(params)
    }

    /// Calculate total repulsion energy
    ///
    /// # Arguments
    ///
    /// * `positions` - Atomic positions (n_atoms x 3)
    /// * `element_ids` - Element type index for each atom
    /// * `trans` - Lattice translation vectors for periodic systems
    ///
    /// # Returns
    ///
    /// Repulsion energy per atom
    pub fn energy(
        &self,
        positions: ArrayView2<Real>,
        element_ids: &[usize],
        trans: ArrayView2<Real>,
    ) -> Array1<Real> {
        let mut energies = Array1::zeros(positions.nrows());
        repulsion_energy(
            positions,
            element_ids,
            trans,
            self.params.cutoff,
            self.params.alpha.view(),
            self.params.zeff.view(),
            self.params.kexp.view(),
            self.params.rexp.view(),
            &mut energies,
        );
        energies
    }

    /// Calculate repulsion energy and gradients
    ///
    /// # Arguments
    ///
    /// * `positions` - Atomic positions (n_atoms x 3)
    /// * `element_ids` - Element type index for each atom
    /// * `trans` - Lattice translation vectors for periodic systems
    ///
    /// # Returns
    ///
    /// Tuple of (energy per atom, gradient, sigma tensor)
    pub fn gradient(
        &self,
        positions: ArrayView2<Real>,
        element_ids: &[usize],
        trans: ArrayView2<Real>,
    ) -> (Array1<Real>, Array2<Real>, Array2<Real>) {
        let mut energies = Array1::zeros(positions.nrows());
        let mut gradient = Array2::zeros((3, positions.nrows()));
        let mut sigma = Array2::zeros((3, 3));

        repulsion_gradient(
            positions,
            element_ids,
            trans,
            self.params.cutoff,
            self.params.alpha.view(),
            self.params.zeff.view(),
            self.params.kexp.view(),
            self.params.rexp.view(),
            &mut energies,
            &mut gradient,
            &mut sigma,
        );

        (energies, gradient, sigma)
    }

    /// Compute repulsion energy, Cartesian gradient and stress tensor
    /// directly from a structure.
    pub fn get_engrad_sigma(&self, structure: &Structure) -> (Real, Array2<Real>, Array2<Real>) {
        let (positions, _, element_ids, trans) = structure_data(structure, self.params.cutoff);
        let (energies, gradient, sigma) =
            self.gradient(positions.view(), &element_ids, trans.view());
        (energies.sum(), gradient.t().to_owned(), sigma)
    }

    /// Compute atom-resolved repulsion energy, Cartesian gradient and stress tensor
    /// directly from a structure.
    pub fn get_engrad_sigma_atomwise(
        &self,
        structure: &Structure,
    ) -> (Array1<Real>, Array2<Real>, Array2<Real>) {
        let (positions, _, element_ids, trans) = structure_data(structure, self.params.cutoff);
        let (energies, gradient, sigma) =
            self.gradient(positions.view(), &element_ids, trans.view());
        (energies, gradient.t().to_owned(), sigma)
    }
}

impl RepulsionType for EffectiveRepulsion {
    fn get_energy(&self, structure: &Structure) -> f64 {
        let (positions, _, element_ids, trans) = structure_data(structure, self.params.cutoff);
        self.energy(positions.view(), &element_ids, trans.view())
            .sum()
    }

    fn get_engrad(&self, structure: &Structure) -> (f64, Array2<f64>) {
        let (positions, _, element_ids, trans) = structure_data(structure, self.params.cutoff);
        let (energies, gradient, _) = self.gradient(positions.view(), &element_ids, trans.view());
        (energies.sum(), gradient.t().to_owned())
    }

    fn get_potential(&self, structure: &Structure) -> Array1<f64> {
        let (positions, _, element_ids, trans) = structure_data(structure, self.params.cutoff);
        self.energy(positions.view(), &element_ids, trans.view())
    }
}

/// Calculate repulsion energy for a molecular system
///
/// This function implements the core repulsion energy calculation
/// following the xTB screened Coulomb repulsion model.
///
/// # Arguments
///
/// * `positions` - Atomic positions (n_atoms x 3)
/// * `element_ids` - Element type index for each atom
/// * `trans` - Lattice translation vectors
/// * `cutoff` - Real-space cutoff
/// * `alpha` - Repulsion exponents for element pairs
/// * `zeff` - Effective nuclear charges for element pairs
/// * `kexp` - Distance exponent scaling
/// * `rexp` - Polynomial exponent
/// * `energies` - Output array for per-atom energies
#[allow(clippy::too_many_arguments)]
pub fn repulsion_energy(
    positions: ArrayView2<Real>,
    element_ids: &[usize],
    trans: ArrayView2<Real>,
    cutoff: Real,
    alpha: ArrayView2<Real>,
    zeff: ArrayView2<Real>,
    kexp: ArrayView2<Real>,
    rexp: ArrayView2<Real>,
    energies: &mut Array1<Real>,
) {
    let cutoff2 = cutoff * cutoff;
    let n_atoms = positions.nrows();
    let n_trans = trans.nrows();
    const EPSILON: Real = 1.0e-12;

    for iat in 0..n_atoms {
        let izp = element_ids[iat];
        for jat in 0..=iat {
            let jzp = element_ids[jat];
            for itr in 0..n_trans {
                let rij_0 = positions[[iat, 0]] - positions[[jat, 0]] - trans[[itr, 0]];
                let rij_1 = positions[[iat, 1]] - positions[[jat, 1]] - trans[[itr, 1]];
                let rij_2 = positions[[iat, 2]] - positions[[jat, 2]] - trans[[itr, 2]];

                let r2 = rij_0 * rij_0 + rij_1 * rij_1 + rij_2 * rij_2;
                if r2 > cutoff2 || r2 < EPSILON {
                    continue;
                }
                let r1 = r2.sqrt();

                let kexp_ij = kexp[[jzp, izp]];
                let alpha_ij = alpha[[jzp, izp]];
                let rexp_ij = rexp[[jzp, izp]];
                let zeff_ij = zeff[[jzp, izp]];

                // GFN2 repulsion formula:
                // E = zeff_ij * exp(-alpha_ij * r^kexp) / r^rexp
                let r_kexp = r1.powf(kexp_ij);
                let exp_term = (-alpha_ij * r_kexp).exp();
                let r_rexp = r1.powf(rexp_ij);
                let d_e = zeff_ij * exp_term / r_rexp;

                energies[iat] += 0.5 * d_e;
                if iat != jat {
                    energies[jat] += 0.5 * d_e;
                }
            }
        }
    }
}

/// Calculate repulsion energy and gradients for a molecular system
///
/// This function computes both the repulsion energy and its derivatives
/// (gradient and sigma tensor) for the xTB screened Coulomb repulsion model.
///
/// # Arguments
///
/// * `positions` - Atomic positions (n_atoms x 3)
/// * `element_ids` - Element type index for each atom
/// * `trans` - Lattice translation vectors
/// * `cutoff` - Real-space cutoff
/// * `alpha` - Repulsion exponents for element pairs
/// * `zeff` - Effective nuclear charges for element pairs
/// * `kexp` - Distance exponent scaling
/// * `rexp` - Polynomial exponent
/// * `energies` - Output array for per-atom energies
/// * `gradient` - Output array for molecular gradient (3 x n_atoms)
/// * `sigma` - Output array for strain derivatives (3 x 3)
#[allow(clippy::too_many_arguments)]
pub fn repulsion_gradient(
    positions: ArrayView2<Real>,
    element_ids: &[usize],
    trans: ArrayView2<Real>,
    cutoff: Real,
    alpha: ArrayView2<Real>,
    zeff: ArrayView2<Real>,
    kexp: ArrayView2<Real>,
    rexp: ArrayView2<Real>,
    energies: &mut Array1<Real>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) {
    let cutoff2 = cutoff * cutoff;
    let n_atoms = positions.nrows();
    let n_trans = trans.nrows();
    const EPSILON: Real = 1.0e-12;

    for iat in 0..n_atoms {
        let izp = element_ids[iat];
        for jat in 0..=iat {
            let jzp = element_ids[jat];
            for itr in 0..n_trans {
                let rij_0 = positions[[iat, 0]] - positions[[jat, 0]] - trans[[itr, 0]];
                let rij_1 = positions[[iat, 1]] - positions[[jat, 1]] - trans[[itr, 1]];
                let rij_2 = positions[[iat, 2]] - positions[[jat, 2]] - trans[[itr, 2]];

                let r2 = rij_0 * rij_0 + rij_1 * rij_1 + rij_2 * rij_2;
                if r2 > cutoff2 || r2 < EPSILON {
                    continue;
                }
                let r1 = r2.sqrt();

                let kexp_ij = kexp[[jzp, izp]];
                let alpha_ij = alpha[[jzp, izp]];
                let rexp_ij = rexp[[jzp, izp]];
                let zeff_ij = zeff[[jzp, izp]];

                // GFN2 repulsion formula:
                // E = zeff_ij * exp(-alpha_ij * r^kexp) / r^rexp
                let r_kexp = r1.powf(kexp_ij);
                let exp_term = (-alpha_ij * r_kexp).exp();
                let r_rexp = r1.powf(rexp_ij);
                let d_e = zeff_ij * exp_term / r_rexp;

                // Gradient calculation:
                // dE/dr = E * (-alpha * kexp * r^(kexp-1) - rexp / r)
                //       = E * (-alpha * kexp * r^kexp / r - rexp / r)
                //       = -E/r * (alpha * kexp * r^kexp + rexp)
                let d_g_factor = -(alpha_ij * kexp_ij * r_kexp + rexp_ij) * d_e / r2;
                let d_g_0 = d_g_factor * rij_0;
                let d_g_1 = d_g_factor * rij_1;
                let d_g_2 = d_g_factor * rij_2;

                // Sigma tensor components (strain derivatives)
                let d_s_00 = d_g_0 * rij_0;
                let d_s_01 = d_g_0 * rij_1;
                let d_s_02 = d_g_0 * rij_2;
                let d_s_10 = d_g_1 * rij_0;
                let d_s_11 = d_g_1 * rij_1;
                let d_s_12 = d_g_1 * rij_2;
                let d_s_20 = d_g_2 * rij_0;
                let d_s_21 = d_g_2 * rij_1;
                let d_s_22 = d_g_2 * rij_2;

                energies[iat] += 0.5 * d_e;
                if iat != jat {
                    energies[jat] += 0.5 * d_e;
                    gradient[[0, iat]] += d_g_0;
                    gradient[[1, iat]] += d_g_1;
                    gradient[[2, iat]] += d_g_2;
                    gradient[[0, jat]] -= d_g_0;
                    gradient[[1, jat]] -= d_g_1;
                    gradient[[2, jat]] -= d_g_2;
                    sigma[[0, 0]] += d_s_00;
                    sigma[[0, 1]] += d_s_01;
                    sigma[[0, 2]] += d_s_02;
                    sigma[[1, 0]] += d_s_10;
                    sigma[[1, 1]] += d_s_11;
                    sigma[[1, 2]] += d_s_12;
                    sigma[[2, 0]] += d_s_20;
                    sigma[[2, 1]] += d_s_21;
                    sigma[[2, 2]] += d_s_22;
                } else {
                    sigma[[0, 0]] += 0.5 * d_s_00;
                    sigma[[0, 1]] += 0.5 * d_s_01;
                    sigma[[0, 2]] += 0.5 * d_s_02;
                    sigma[[1, 0]] += 0.5 * d_s_10;
                    sigma[[1, 1]] += 0.5 * d_s_11;
                    sigma[[1, 2]] += 0.5 * d_s_12;
                    sigma[[2, 0]] += 0.5 * d_s_20;
                    sigma[[2, 1]] += 0.5 * d_s_21;
                    sigma[[2, 2]] += 0.5 * d_s_22;
                }
            }
        }
    }
}

/// Calculate repulsion energy between two specific element types
///
/// This helper function computes the repulsion energy for a given distance
/// between two atoms of specific element types.
///
/// # Arguments
///
/// * `r` - Distance between atoms
/// * `alpha` - Repulsion exponent for the element pair
/// * `zeff` - Effective nuclear charge product for the element pair
/// * `kexp` - Distance exponent scaling
/// * `rexp` - Polynomial exponent
///
/// # Returns
///
/// The repulsion energy
pub fn element_repulsion(r: Real, alpha: Real, zeff: Real, kexp: Real, rexp: Real) -> Real {
    let r_kexp = r.powf(kexp);
    let exp_term = (-alpha * r_kexp).exp();
    let r_rexp = r.powf(rexp);
    zeff * exp_term / r_rexp
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::{Matrix3, Point3};
    use ndarray::array;

    /// Create a simple H2 structure for testing
    fn h2_positions() -> Array2<Real> {
        // H-H distance of ~0.74 Angstrom = ~1.4 Bohr
        array![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0],]
    }

    /// Create H2O structure for testing
    fn h2o_positions() -> Array2<Real> {
        // Water molecule in Bohr (approximate)
        array![
            [0.0, 0.0, 0.0],    // O
            [1.81, 0.0, 0.0],   // H
            [-0.45, 1.75, 0.0], // H
        ]
    }

    #[test]
    fn test_h2_repulsion() {
        let positions = h2_positions();
        let element_ids = vec![0, 0]; // Both H (element type 0)
        let elements = vec![1, 1]; // Both H (atomic number 1)

        let params = gfn2_repulsion_parameters(&elements, None);
        let rep = EffectiveRepulsion::new(params);

        // No lattice translations for non-periodic system
        let trans: Array2<Real> = Array2::zeros((1, 3));
        let energies = rep.energy(positions.view(), &element_ids, trans.view());

        // Energy should be positive (repulsive)
        let total_energy: Real = energies.sum();
        assert!(total_energy > 0.0, "Repulsion energy should be positive");

        // Both H atoms should have same energy
        assert!((energies[0] - energies[1]).abs() < 1e-10);
    }

    #[test]
    fn test_gfn2_parameters() {
        let elements = vec![1, 8]; // H and O
        let params = gfn2_repulsion_parameters(&elements, None);

        // Check dimensions
        assert_eq!(params.alpha.nrows(), 2);
        assert_eq!(params.alpha.ncols(), 2);

        // Check alpha value for H-H (geometric mean)
        let expected_alpha_hh = (GFN2_REP_ALPHA[0] * GFN2_REP_ALPHA[0]).sqrt();
        assert!((params.alpha[[0, 0]] - expected_alpha_hh).abs() < 1e-10);

        // Check zeff value for H-H (product)
        let expected_zeff_hh = GFN2_REP_ZEFF[0] * GFN2_REP_ZEFF[0];
        assert!((params.zeff[[0, 0]] - expected_zeff_hh).abs() < 1e-10);

        // H-H pair is light, so should use kexp_light
        assert!((params.kexp[[0, 0]] - DEFAULT_KEXP_LIGHT).abs() < 1e-10);

        // O-O should use kexp (not light)
        assert!((params.kexp[[1, 1]] - DEFAULT_KEXP).abs() < 1e-10);
    }

    #[test]
    fn test_element_repulsion() {
        // Test repulsion between two H atoms at 1.0 Bohr
        let r = 1.0;
        let alpha = GFN2_REP_ALPHA[0];
        let zeff = GFN2_REP_ZEFF[0] * GFN2_REP_ZEFF[0];
        let kexp = DEFAULT_KEXP_LIGHT;
        let rexp = DEFAULT_REXP;

        let energy = element_repulsion(r, alpha, zeff, kexp, rexp);

        // Energy should be positive
        assert!(energy > 0.0);

        // Check the calculation
        let r_kexp = r.powf(kexp);
        let exp_term = (-alpha * r_kexp).exp();
        let r_rexp = r.powf(rexp);
        let expected = zeff * exp_term / r_rexp;

        assert!((energy - expected).abs() < 1e-10);
    }

    #[test]
    fn test_gradient_finite_difference() {
        let positions = h2_positions();
        let element_ids = vec![0, 0];
        let elements = vec![1, 1];

        let params = gfn2_repulsion_parameters(&elements, None);
        let rep = EffectiveRepulsion::new(params);

        // Calculate gradient
        let trans: Array2<Real> = Array2::zeros((1, 3));
        let (_, gradient, _) = rep.gradient(positions.view(), &element_ids, trans.view());

        // Check force direction: H atoms should repel each other
        // So the force on H1 should be in +x direction
        assert!(
            gradient[[0, 0]] > 0.0,
            "Force on H1 should be repulsive (+x)"
        );
        assert!(
            gradient[[0, 1]] < 0.0,
            "Force on H2 should be repulsive (-x)"
        );

        // Check that forces are equal and opposite
        assert!((gradient[[0, 0]] + gradient[[0, 1]]).abs() < 1e-10);
    }

    #[test]
    fn test_repulsion_symmetry() {
        // Test that repulsion is symmetric (energy doesn't depend on atom ordering)
        let positions = h2_positions();
        let element_ids = vec![0, 0];
        let elements = vec![1, 1];

        let params = gfn2_repulsion_parameters(&elements, None);
        let rep = EffectiveRepulsion::new(params);

        // Swap atoms
        let mut swapped_positions = positions.clone();
        let first = swapped_positions.row(0).to_owned();
        let second = swapped_positions.row(1).to_owned();
        swapped_positions.row_mut(0).assign(&second);
        swapped_positions.row_mut(1).assign(&first);

        let trans: Array2<Real> = Array2::zeros((1, 3));
        let energies1 = rep.energy(positions.view(), &element_ids, trans.view());
        let energies2 = rep.energy(swapped_positions.view(), &element_ids, trans.view());

        // Total energy should be the same
        assert!((energies1.sum() - energies2.sum()).abs() < 1e-10);
    }

    #[test]
    fn test_repulsion_translations_for_periodic_structure() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];

        let no_lattice_structure = Structure::new(elements.clone(), positions.clone())
            .expect("valid non-periodic structure");
        let periodic_structure = no_lattice_structure.clone().with_lattice(
            Lattice::new(Matrix3::new(
                6.0, 0.0, 0.0, //
                0.0, 10.0, 0.0, //
                0.0, 0.0, 10.0,
            )),
            PeriodicBoundary::Chain,
        );

        let rep_no_lattice = EffectiveRepulsion::from_gfn2(&no_lattice_structure);
        let rep_with_lattice = EffectiveRepulsion::from_gfn2(&periodic_structure);

        let nonperiodic_energy = rep_no_lattice.get_energy(&no_lattice_structure);
        let periodic_energy = rep_with_lattice.get_energy(&periodic_structure);

        assert!(periodic_energy > nonperiodic_energy);
        assert!(periodic_energy > 0.0);
    }

    #[test]
    fn test_h2o_repulsion() {
        let positions = h2o_positions();
        let element_ids = vec![0, 1, 1]; // O=0, H=1
        let elements = vec![8, 1, 1]; // O=8, H=1

        let params = gfn2_repulsion_parameters(&elements, None);
        let rep = EffectiveRepulsion::new(params);

        let trans: Array2<Real> = Array2::zeros((1, 3));
        let energies = rep.energy(positions.view(), &element_ids, trans.view());

        // Should have 3 atoms
        assert_eq!(energies.len(), 3);

        // Total energy should be positive
        assert!(energies.sum() > 0.0);

        // O should have higher repulsion energy than H atoms
        assert!(energies[0] > energies[1]);
        assert!(energies[0] > energies[2]);
    }

    #[test]
    fn test_repulsion_distance_dependence() {
        // Test that repulsion decreases with distance
        let element_ids = vec![0, 0];
        let elements = vec![1, 1];

        let params = gfn2_repulsion_parameters(&elements, None);
        let rep = EffectiveRepulsion::new(params);

        let trans: Array2<Real> = Array2::zeros((1, 3));

        // Test at different distances
        let distances = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut prev_energy = f64::MAX;

        for &dist in &distances {
            let positions = array![[0.0, 0.0, 0.0], [dist, 0.0, 0.0],];

            let energies = rep.energy(positions.view(), &element_ids, trans.view());
            let total_energy = energies.sum();

            // Energy should decrease with distance (but stay positive)
            assert!(
                total_energy > 0.0,
                "Energy should be positive at distance {}",
                dist
            );
            assert!(
                total_energy < prev_energy,
                "Energy should decrease with distance"
            );

            prev_energy = total_energy;
        }
    }
}
