// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! EEQBC2025 model boundary for g-xTB.
//!
//! The finite-system implementation follows `ref/multicharge`:
//! mctc-style erf coordination numbers, EN-weighted local charges, full
//! Maxwell capacitance matrix `C`, constrained Coulomb-like matrix `A`, and
//! `xvec = C * xtmp` before solving the `(N + 1)` charge system.
//!
//! `multicharge_2025` preserves public `ref/multicharge` parity. The separate
//! `gxtb_2025` parameter set uses the closed g-xTB EEQBC2025 scalar helper
//! tables recovered from the binary; it keeps the same matrix equations but
//! changes the fitted table, `kcnrad`, `kbc`, and the vdW-radius scaling.

use crate::error::{Error, Result};
use crate::lapack;
use mctc::data::{pauling_en, vdw_pair_radius};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{s, Array1, Array2, Array3, ArrayView1, ArrayView2};

const SELF_DISTANCE_EPS2: Real = 1.0e-12;
const EEQBC_EPS: Real = 1.490_116_119_384_765_6e-8;
const WIGNER_SEITZ_TOL: Real = 0.01;

/// Geometry input required by the legacy EEQBC2025 preprocessing path.
#[derive(Debug, Clone, Copy)]
pub struct Eeqbc2025Input<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub coordination_numbers: &'a [Real],
    pub total_charge: Real,
}

/// Geometry input for building EEQBC2025 CN and local-charge state.
#[derive(Debug, Clone, Copy)]
pub struct Eeqbc2025StateInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub total_charge: Real,
}

/// Geometry and local-state input for EEQBC2025 matrix assembly.
#[derive(Debug, Clone, Copy)]
pub struct Eeqbc2025AssemblyInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub coordination_numbers: &'a [Real],
    pub local_charges: &'a [Real],
    pub external_potential: Option<&'a [Real]>,
    pub total_charge: Real,
}

/// Geometry input for the full EEQBC2025 charge solve.
#[derive(Debug, Clone, Copy)]
pub struct Eeqbc2025SolveInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub external_potential: Option<&'a [Real]>,
    pub total_charge: Real,
}

/// Periodic geometry input for the full EEQBC2025 charge solve.
#[derive(Debug, Clone, Copy)]
pub struct Eeqbc2025PeriodicSolveInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub lattice: ArrayView2<'a, Real>,
    pub periodic: [bool; 3],
    pub external_potential: Option<&'a [Real]>,
    pub total_charge: Real,
}

/// EEQBC2025 coordination state generated before matrix assembly.
#[derive(Debug, Clone, PartialEq)]
pub struct Eeqbc2025State {
    pub coordination_numbers: Array1<Real>,
    pub local_charges: Array1<Real>,
}

/// Analytic finite-system EEQBC2025 charge response.
///
/// The derivative layout follows the gradient infrastructure used by the CN
/// producers: `dqdr[cart, moved_atom, charge_atom]` stores
/// `d q_charge_atom / d R_moved_atom_cart`, and `dqd_l[row, col, atom]` stores
/// the affine strain derivative.
#[derive(Debug, Clone, PartialEq)]
pub struct Eeqbc2025ChargeDerivatives {
    pub charges: Array1<Real>,
    pub dqdr: Array3<Real>,
    pub dqd_l: Array3<Real>,
}

/// Element-wise EEQBC2025 parameters from `ref/multicharge`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eeqbc2025ElementParameters {
    pub hardness: Real,
    pub hardness_charge: Real,
    pub radius: Real,
    pub average_coordination_number: Real,
    pub electronegativity: Real,
    pub electronegativity_cn: Real,
    pub electronegativity_charge: Real,
    pub capacitance: Real,
    pub covalent_radius: Real,
    pub vdw_radius_scale: Real,
}

/// Global EEQBC2025 parameters from `new_eeqbc2025_model`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eeqbc2025GlobalParameters {
    pub radius_cn_scale: Real,
    pub bond_capacity_decay: Real,
    pub coordination_cutoff: Real,
    pub coordination_steepness: Real,
    pub coordination_norm_exp: Real,
}

/// EEQBC2025 parameter table indexed by atomic number minus one.
#[derive(Debug, Clone, PartialEq)]
pub struct Eeqbc2025Parameters {
    pub elements: Vec<Eeqbc2025ElementParameters>,
    pub global: Eeqbc2025GlobalParameters,
}

impl Eeqbc2025Parameters {
    pub fn multicharge_2025() -> Self {
        super::eeqbc2025_param::multicharge_2025_parameters()
    }

    pub fn gxtb_2025() -> Self {
        super::eeqbc2025_gxtb_param::gxtb_2025_parameters()
    }

    pub fn element(&self, atomic_number: usize) -> Result<Eeqbc2025ElementParameters> {
        self.elements
            .get(atomic_number.saturating_sub(1))
            .copied()
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "EEQBC2025 missing parameters for element {atomic_number}"
                ))
            })
    }
}

/// Work arrays named by the decompiled EEQBC implementation.
#[derive(Debug, Clone, PartialEq)]
pub struct Eeqbc2025Cache {
    pub xvec: Array1<Real>,
    pub amat: Array2<Real>,
    pub cmat: Array2<Real>,
    pub charges: Array1<Real>,
    pub potential: Array1<Real>,
    pub coordination_numbers: Array1<Real>,
    pub local_charges: Array1<Real>,
    pub total_charge: Real,
}

impl Eeqbc2025Cache {
    pub fn new(natoms: usize) -> Self {
        Self {
            xvec: Array1::zeros(natoms + 1),
            amat: Array2::zeros((natoms + 1, natoms + 1)),
            cmat: Array2::zeros((natoms + 1, natoms + 1)),
            charges: Array1::zeros(natoms),
            potential: Array1::zeros(natoms),
            coordination_numbers: Array1::zeros(natoms),
            local_charges: Array1::zeros(natoms),
            total_charge: 0.0,
        }
    }

    pub fn resize(&mut self, natoms: usize) {
        if self.xvec.len() != natoms + 1 {
            self.xvec = Array1::zeros(natoms + 1);
        } else {
            self.xvec.fill(0.0);
        }

        if self.amat.dim() != (natoms + 1, natoms + 1) {
            self.amat = Array2::zeros((natoms + 1, natoms + 1));
            self.cmat = Array2::zeros((natoms + 1, natoms + 1));
        } else {
            self.amat.fill(0.0);
            self.cmat.fill(0.0);
        }

        resize_or_zero(&mut self.charges, natoms);
        resize_or_zero(&mut self.potential, natoms);
        resize_or_zero(&mut self.coordination_numbers, natoms);
        resize_or_zero(&mut self.local_charges, natoms);
        self.total_charge = 0.0;
    }
}

/// EEQBC2025 model shell for a fixed element sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Eeqbc2025Model {
    atomic_numbers: Vec<usize>,
}

impl Eeqbc2025Model {
    pub fn from_structure(structure: &Structure) -> Result<Self> {
        if structure.natoms != structure.elements.len() {
            return Err(Error::InvalidInput(
                "EEQBC2025 structure atom count does not match element count".to_string(),
            ));
        }

        let mut atomic_numbers = Vec::with_capacity(structure.elements.len());
        for (iat, element) in structure.elements.iter().enumerate() {
            let atomic_number = element.atomic_number() as usize;
            if atomic_number == 0 {
                return Err(Error::InvalidInput(format!(
                    "EEQBC2025 atom {iat} has invalid atomic number 0"
                )));
            }
            atomic_numbers.push(atomic_number);
        }

        Ok(Self { atomic_numbers })
    }

    pub fn natoms(&self) -> usize {
        self.atomic_numbers.len()
    }

    pub fn atomic_numbers(&self) -> &[usize] {
        &self.atomic_numbers
    }

    pub fn new_cache(&self) -> Eeqbc2025Cache {
        Eeqbc2025Cache::new(self.natoms())
    }

    /// Validate and cache geometry-sized EEQBC preprocessing state.
    ///
    /// This preserves the early g-xTB boundary behavior for callers that still
    /// provide CNs explicitly. Use [`Self::solve_charges`] for the real
    /// multicharge-backed path.
    pub fn preprocess(&self, input: Eeqbc2025Input<'_>, cache: &mut Eeqbc2025Cache) -> Result<()> {
        self.validate_input(&input)?;
        cache.resize(self.natoms());
        copy_slice_to_array(&mut cache.coordination_numbers, input.coordination_numbers);
        cache.total_charge = input.total_charge;
        Ok(())
    }

    /// Build mctc-style erf CN and EN-weighted local charges for EEQBC2025.
    pub fn coordination_state(
        &self,
        input: Eeqbc2025StateInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<Eeqbc2025State> {
        self.validate_state_input(&input, parameters)?;

        let coordination_numbers =
            self.accumulate_coordination(input.positions, input.translations, parameters, false)?;
        let mut local_charges =
            self.accumulate_coordination(input.positions, input.translations, parameters, true)?;
        let charge_per_atom = input.total_charge / self.natoms() as Real;
        local_charges
            .iter_mut()
            .for_each(|charge| *charge += charge_per_atom);

        Ok(Eeqbc2025State {
            coordination_numbers,
            local_charges,
        })
    }

    /// Assemble the finite EEQBC2025 capacitance matrix, screened matrix, and RHS.
    ///
    /// This mirrors `get_cmat_0d`, `get_amat_0d`, and `get_xvec` from
    /// `ref/multicharge/src/multicharge/model/eeqbc.f90`.
    pub fn assemble(
        &self,
        input: Eeqbc2025AssemblyInput<'_>,
        parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<()> {
        self.validate_assembly_input(&input, parameters)?;
        self.assemble_validated(
            input.positions,
            input.coordination_numbers,
            input.local_charges,
            input.external_potential,
            input.total_charge,
            parameters,
            cache,
        )
    }

    fn assemble_validated(
        &self,
        positions: ArrayView2<'_, Real>,
        coordination_numbers: &[Real],
        local_charges: &[Real],
        external_potential: Option<&[Real]>,
        total_charge: Real,
        parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<()> {
        let natoms = self.natoms();
        cache.resize(natoms);
        copy_slice_to_array(&mut cache.coordination_numbers, coordination_numbers);
        copy_slice_to_array(&mut cache.local_charges, local_charges);
        cache.total_charge = total_charge;

        let mut atom_parameters = Vec::with_capacity(natoms);
        let mut radii = Vec::with_capacity(natoms);
        let mut hardness = Vec::with_capacity(natoms);
        let mut xtmp = Array1::zeros(natoms + 1);

        for iat in 0..natoms {
            let params = parameters.element(self.atomic_numbers[iat])?;
            let cn = coordination_numbers[iat];
            let qloc = local_charges[iat];
            let radius = eeqbc_effective_radius(params, parameters.global, cn, iat)?;
            let eta = params.hardness + params.hardness_charge * qloc;
            let psi = external_potential
                .map(|potential| potential[iat])
                .unwrap_or(0.0);
            let chi = -params.electronegativity
                + params.electronegativity_cn * cn
                + params.electronegativity_charge * qloc
                + psi;

            atom_parameters.push(params);
            radii.push(radius);
            hardness.push(eta);
            xtmp[iat] = chi;
            cache.potential[iat] = chi;
        }
        xtmp[natoms] = total_charge;

        for iat in 0..natoms {
            for jat in 0..iat {
                let distance = finite_pair_distance(positions, iat, jat)?;
                let rvdw = eeqbc_pair_vdw_radius(
                    self.atomic_numbers[iat],
                    self.atomic_numbers[jat],
                    atom_parameters[iat],
                    atom_parameters[jat],
                )?;
                let capacity = eeqbc_bond_capacity(
                    atom_parameters[iat],
                    atom_parameters[jat],
                    parameters.global,
                    distance,
                    rvdw,
                );
                cache.cmat[[jat, iat]] = -capacity;
                cache.cmat[[iat, jat]] = -capacity;
                cache.cmat[[iat, iat]] += capacity;
                cache.cmat[[jat, jat]] += capacity;
            }
        }
        cache.cmat[[natoms, natoms]] = 1.0;

        for iat in 0..natoms {
            for jat in 0..iat {
                let distance = finite_pair_distance(positions, iat, jat)?;
                let gam2 = 1.0 / (radii[iat] * radii[iat] + radii[jat] * radii[jat]);
                let coulomb = libm::erf((distance * distance * gam2).sqrt()) / distance;
                let aij = cache.cmat[[jat, iat]] * coulomb;
                cache.amat[[jat, iat]] = aij;
                cache.amat[[iat, jat]] = aij;
            }

            let diag = hardness[iat] + (2.0 / std::f64::consts::PI).sqrt() / radii[iat];
            cache.amat[[iat, iat]] = 1.0 + cache.cmat[[iat, iat]] * diag;
        }

        for iat in 0..=natoms {
            cache.amat[[natoms, iat]] = 1.0;
            cache.amat[[iat, natoms]] = 1.0;
        }
        cache.amat[[natoms, natoms]] = 0.0;

        for iat in 0..=natoms {
            let mut value = 0.0;
            for jat in 0..=natoms {
                value += cache.cmat[[iat, jat]] * xtmp[jat];
            }
            cache.xvec[iat] = value;
        }

        Ok(())
    }

    /// Solve the finite EEQBC2025 constrained charge system.
    pub fn solve_charges(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<()> {
        self.validate_solve_input(&input, parameters)?;
        let state = self.coordination_state(
            Eeqbc2025StateInput {
                positions: input.positions,
                translations: input.translations,
                total_charge: input.total_charge,
            },
            parameters,
        )?;

        self.assemble_validated(
            input.positions,
            state.coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("EEQBC2025 coordination state is not contiguous".to_string())
            })?,
            state.local_charges.as_slice().ok_or_else(|| {
                Error::InvalidInput("EEQBC2025 local charge state is not contiguous".to_string())
            })?,
            input.external_potential,
            input.total_charge,
            parameters,
            cache,
        )?;

        let solution = lapack::solve_linear(&cache.amat, &cache.xvec)?;
        for iat in 0..self.natoms() {
            cache.charges[iat] = solution[iat];
        }
        Ok(())
    }

    /// Solve the finite EEQBC2025 constrained charge system and its analytic
    /// coordinate/strain response.
    ///
    /// For a fixed total charge, the linear system is `A y = x`, with the
    /// atomic charges in the first `N` entries of `y`. Differentiating the
    /// solved system gives
    ///
    /// `dy = A^{-1} (dx - dA y)`.
    ///
    /// This is the EEQBC side of the q-vSZP relaxed basis response in g-xTB:
    /// the q-vSZP effective charge depends on the pre-SCF EEQBC charge, so the
    /// basis descriptor gradient needs `dq_EEQBC / dR` rather than a frozen
    /// descriptor replay.
    pub fn solve_charges_with_derivatives(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<Eeqbc2025ChargeDerivatives> {
        self.validate_solve_input(&input, parameters)?;
        let state = self.coordination_state(
            Eeqbc2025StateInput {
                positions: input.positions,
                translations: input.translations,
                total_charge: input.total_charge,
            },
            parameters,
        )?;

        self.assemble_validated(
            input.positions,
            state.coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("EEQBC2025 coordination state is not contiguous".to_string())
            })?,
            state.local_charges.as_slice().ok_or_else(|| {
                Error::InvalidInput("EEQBC2025 local charge state is not contiguous".to_string())
            })?,
            input.external_potential,
            input.total_charge,
            parameters,
            cache,
        )?;

        let solution = lapack::solve_linear(&cache.amat, &cache.xvec)?;
        for iat in 0..self.natoms() {
            cache.charges[iat] = solution[iat];
        }

        let (dcndr, dqlocdr, dcnd_l, dqlocd_l) =
            self.coordination_state_derivatives(input.positions, input.translations, parameters)?;

        let natoms = self.natoms();
        let mut dqdr = Array3::<Real>::zeros((3, natoms, natoms));
        let mut dqd_l = Array3::<Real>::zeros((3, 3, natoms));

        let solution_slice = solution.as_slice().ok_or_else(|| {
            Error::InvalidInput("EEQBC2025 charge-response solution is not contiguous".to_string())
        })?;

        for moved_atom in 0..natoms {
            for cart in 0..3 {
                let dcn = dcndr.slice(s![cart, moved_atom, ..]);
                let dqloc = dqlocdr.slice(s![cart, moved_atom, ..]);
                let response = self.solve_charge_response_direction(
                    input.positions,
                    parameters,
                    cache,
                    solution_slice,
                    dcn,
                    dqloc,
                    EeqbcDerivativeDirection::Cartesian {
                        atom: moved_atom,
                        cart,
                    },
                )?;
                for iat in 0..natoms {
                    dqdr[[cart, moved_atom, iat]] = response[iat];
                }
            }
        }

        for row in 0..3 {
            for col in 0..3 {
                let dcn = dcnd_l.slice(s![row, col, ..]);
                let dqloc = dqlocd_l.slice(s![row, col, ..]);
                let response = self.solve_charge_response_direction(
                    input.positions,
                    parameters,
                    cache,
                    solution_slice,
                    dcn,
                    dqloc,
                    EeqbcDerivativeDirection::Strain { row, col },
                )?;
                for iat in 0..natoms {
                    dqd_l[[row, col, iat]] = response[iat];
                }
            }
        }

        Ok(Eeqbc2025ChargeDerivatives {
            charges: cache.charges.clone(),
            dqdr,
            dqd_l,
        })
    }

    /// Solve the periodic EEQBC2025 constrained charge system.
    ///
    /// This mirrors the `any(mol%periodic)` path in `ref/multicharge`, using
    /// mctc lattice-point generation for CN/local charge and the EEQBC
    /// Wigner-Seitz image weighting for `cmat`, `amat`, and `xvec`.
    pub fn solve_charges_periodic(
        &self,
        input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<()> {
        self.validate_periodic_solve_input(&input, parameters)?;

        let cn_translations = lattice_points_for_cutoff(
            input.periodic,
            input.lattice,
            parameters.global.coordination_cutoff,
        )?;
        let cn_translation_array = translations_to_array2(&cn_translations);
        let coordination_numbers = self.accumulate_coordination(
            input.positions,
            cn_translation_array.view(),
            parameters,
            false,
        )?;
        let mut local_charges = self.accumulate_coordination(
            input.positions,
            cn_translation_array.view(),
            parameters,
            true,
        )?;
        let charge_per_atom = input.total_charge / self.natoms() as Real;
        local_charges
            .iter_mut()
            .for_each(|charge| *charge += charge_per_atom);

        let wigner_seitz = WignerSeitzCell::new(input.positions, input.lattice, input.periodic)?;
        self.assemble_periodic_validated(
            input.positions,
            input.lattice,
            coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("EEQBC2025 coordination state is not contiguous".to_string())
            })?,
            local_charges.as_slice().ok_or_else(|| {
                Error::InvalidInput("EEQBC2025 local charge state is not contiguous".to_string())
            })?,
            input.external_potential,
            input.total_charge,
            parameters,
            &wigner_seitz,
            cache,
        )?;

        let solution = lapack::solve_linear(&cache.amat, &cache.xvec)?;
        for iat in 0..self.natoms() {
            cache.charges[iat] = solution[iat];
        }
        Ok(())
    }

    fn assemble_periodic_validated(
        &self,
        positions: ArrayView2<'_, Real>,
        lattice: ArrayView2<'_, Real>,
        coordination_numbers: &[Real],
        local_charges: &[Real],
        external_potential: Option<&[Real]>,
        total_charge: Real,
        parameters: &Eeqbc2025Parameters,
        wigner_seitz: &WignerSeitzCell,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<()> {
        let natoms = self.natoms();
        cache.resize(natoms);
        copy_slice_to_array(&mut cache.coordination_numbers, coordination_numbers);
        copy_slice_to_array(&mut cache.local_charges, local_charges);
        cache.total_charge = total_charge;

        let dtrans = direction_lattice_points(lattice)?;
        let mut atom_parameters = Vec::with_capacity(natoms);
        let mut radii = Vec::with_capacity(natoms);
        let mut hardness = Vec::with_capacity(natoms);
        let mut xtmp = Array1::zeros(natoms + 1);

        for iat in 0..natoms {
            let params = parameters.element(self.atomic_numbers[iat])?;
            let cn = coordination_numbers[iat];
            let qloc = local_charges[iat];
            let radius = eeqbc_effective_radius(params, parameters.global, cn, iat)?;
            let eta = params.hardness + params.hardness_charge * qloc;
            let psi = external_potential
                .map(|potential| potential[iat])
                .unwrap_or(0.0);
            let chi = -params.electronegativity
                + params.electronegativity_cn * cn
                + params.electronegativity_charge * qloc
                + psi;

            atom_parameters.push(params);
            radii.push(radius);
            hardness.push(eta);
            xtmp[iat] = chi;
            cache.potential[iat] = chi;
        }
        xtmp[natoms] = total_charge;

        for iat in 0..natoms {
            let capi = atom_parameters[iat].capacitance;
            for jat in 0..iat {
                let capj = atom_parameters[jat].capacitance;
                let rvdw = eeqbc_pair_vdw_radius(
                    self.atomic_numbers[iat],
                    self.atomic_numbers[jat],
                    atom_parameters[iat],
                    atom_parameters[jat],
                )?;
                let image_indices = wigner_seitz.indices(jat, iat)?;
                let image_weight = 1.0 / image_indices.len() as Real;

                for &image_index in image_indices {
                    let image = wigner_seitz.translation(image_index)?;
                    let vec = sub_vec(position_difference(positions, iat, jat), image);
                    let capacity = eeqbc_bond_capacity_dir(
                        parameters.global.bond_capacity_decay,
                        vec,
                        &dtrans,
                        rvdw,
                        capi,
                        capj,
                    );
                    let weighted = capacity * image_weight;
                    cache.cmat[[jat, iat]] -= weighted;
                    cache.cmat[[iat, jat]] -= weighted;
                    cache.cmat[[iat, iat]] += weighted;
                    cache.cmat[[jat, jat]] += weighted;
                }
            }

            let rvdw = eeqbc_pair_vdw_radius(
                self.atomic_numbers[iat],
                self.atomic_numbers[iat],
                atom_parameters[iat],
                atom_parameters[iat],
            )?;
            let image_indices = wigner_seitz.indices(iat, iat)?;
            let image_weight = 1.0 / image_indices.len() as Real;
            for &image_index in image_indices {
                let vec = wigner_seitz.translation(image_index)?;
                let capacity = eeqbc_bond_capacity_dir(
                    parameters.global.bond_capacity_decay,
                    vec,
                    &dtrans,
                    rvdw,
                    capi,
                    capi,
                );
                cache.cmat[[iat, iat]] += capacity * image_weight;
            }
        }
        cache.cmat[[natoms, natoms]] = 1.0;

        for iat in 0..natoms {
            let capi = atom_parameters[iat].capacitance;
            for jat in 0..iat {
                let capj = atom_parameters[jat].capacitance;
                let rvdw = eeqbc_pair_vdw_radius(
                    self.atomic_numbers[iat],
                    self.atomic_numbers[jat],
                    atom_parameters[iat],
                    atom_parameters[jat],
                )?;
                let gam = 1.0 / (radii[iat] * radii[iat] + radii[jat] * radii[jat]).sqrt();
                let image_indices = wigner_seitz.indices(jat, iat)?;
                let image_weight = 1.0 / image_indices.len() as Real;

                for &image_index in image_indices {
                    let image = wigner_seitz.translation(image_index)?;
                    let vec = add_vec(position_difference(positions, jat, iat), image);
                    let amat = eeqbc_amat_dir_3d(
                        vec,
                        gam,
                        &dtrans,
                        parameters.global.bond_capacity_decay,
                        rvdw,
                        capi,
                        capj,
                    );
                    let weighted = amat * image_weight;
                    cache.amat[[jat, iat]] += weighted;
                    cache.amat[[iat, jat]] += weighted;
                }
            }

            let gam = 1.0 / (2.0 * radii[iat] * radii[iat]).sqrt();
            let rvdw = eeqbc_pair_vdw_radius(
                self.atomic_numbers[iat],
                self.atomic_numbers[iat],
                atom_parameters[iat],
                atom_parameters[iat],
            )?;
            let image_indices = wigner_seitz.indices(iat, iat)?;
            let image_weight = 1.0 / image_indices.len() as Real;
            for &image_index in image_indices {
                let vec = wigner_seitz.translation(image_index)?;
                let amat = eeqbc_amat_dir_3d(
                    vec,
                    gam,
                    &dtrans,
                    parameters.global.bond_capacity_decay,
                    rvdw,
                    capi,
                    capi,
                );
                cache.amat[[iat, iat]] += amat * image_weight;
            }

            let diag = hardness[iat] + (2.0 / std::f64::consts::PI).sqrt() / radii[iat];
            cache.amat[[iat, iat]] += cache.cmat[[iat, iat]] * diag + 1.0;
        }

        for iat in 0..=natoms {
            cache.amat[[natoms, iat]] = 1.0;
            cache.amat[[iat, natoms]] = 1.0;
        }
        cache.amat[[natoms, natoms]] = 0.0;

        for iat in 0..=natoms {
            let mut value = 0.0;
            for jat in 0..=natoms {
                value += cache.cmat[[iat, jat]] * xtmp[jat];
            }
            cache.xvec[iat] = value;
        }

        for iat in 0..natoms {
            let capi = atom_parameters[iat].capacitance;
            let rvdw = eeqbc_pair_vdw_radius(
                self.atomic_numbers[iat],
                self.atomic_numbers[iat],
                atom_parameters[iat],
                atom_parameters[iat],
            )?;
            let image_indices = wigner_seitz.indices(iat, iat)?;
            let image_weight = 1.0 / image_indices.len() as Real;
            for &image_index in image_indices {
                let vec = wigner_seitz.translation(image_index)?;
                let capacity = eeqbc_bond_capacity_dir(
                    parameters.global.bond_capacity_decay,
                    vec,
                    &dtrans,
                    rvdw,
                    capi,
                    capi,
                );
                cache.xvec[iat] -= image_weight * capacity * xtmp[iat];
            }
        }

        Ok(())
    }

    fn accumulate_coordination(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
        electronegativity_weighted: bool,
    ) -> Result<Array1<Real>> {
        let natoms = self.natoms();
        let mut coordination_numbers = Array1::zeros(natoms);
        let cutoff2 = parameters.global.coordination_cutoff * parameters.global.coordination_cutoff;

        for iat in 0..natoms {
            let izp = self.atomic_numbers[iat];
            let ipar = parameters.element(izp)?;
            for jat in 0..=iat {
                let jzp = self.atomic_numbers[jat];
                let jpar = parameters.element(jzp)?;
                let den = if electronegativity_weighted {
                    eeqbc_normalized_pauling(jzp) - eeqbc_normalized_pauling(izp)
                } else {
                    1.0
                };

                for translation in translation_iter(translations) {
                    let r2 = translated_distance2(positions, iat, jat, translation);
                    if r2 > cutoff2 || r2 < SELF_DISTANCE_EPS2 {
                        continue;
                    }
                    let count = den
                        * eeqbc_erf_count(
                            r2.sqrt(),
                            ipar.covalent_radius + jpar.covalent_radius,
                            parameters.global,
                        );
                    coordination_numbers[iat] += count;
                    if iat != jat {
                        let directed_factor = if electronegativity_weighted {
                            -1.0
                        } else {
                            1.0
                        };
                        coordination_numbers[jat] += count * directed_factor;
                    }
                }
            }
        }

        Ok(coordination_numbers)
    }

    fn coordination_state_derivatives(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<(Array3<Real>, Array3<Real>, Array3<Real>, Array3<Real>)> {
        let (dcndr, dcnd_l) =
            self.accumulate_coordination_derivatives(positions, translations, parameters, false)?;
        let (dqlocdr, dqlocd_l) =
            self.accumulate_coordination_derivatives(positions, translations, parameters, true)?;
        Ok((dcndr, dqlocdr, dcnd_l, dqlocd_l))
    }

    fn accumulate_coordination_derivatives(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
        electronegativity_weighted: bool,
    ) -> Result<(Array3<Real>, Array3<Real>)> {
        let natoms = self.natoms();
        let mut derivatives = Array3::<Real>::zeros((3, natoms, natoms));
        let mut strain_derivatives = Array3::<Real>::zeros((3, 3, natoms));
        let cutoff2 = parameters.global.coordination_cutoff * parameters.global.coordination_cutoff;
        let sqrt_pi = std::f64::consts::PI.sqrt();

        for iat in 0..natoms {
            let izp = self.atomic_numbers[iat];
            let ipar = parameters.element(izp)?;
            for jat in 0..=iat {
                let jzp = self.atomic_numbers[jat];
                let jpar = parameters.element(jzp)?;
                let den = if electronegativity_weighted {
                    eeqbc_normalized_pauling(jzp) - eeqbc_normalized_pauling(izp)
                } else {
                    1.0
                };
                let directed_factor = if electronegativity_weighted {
                    -1.0
                } else {
                    1.0
                };
                let covalent_radius = ipar.covalent_radius + jpar.covalent_radius;
                let covalent_scale = covalent_radius.powf(parameters.global.coordination_norm_exp);

                for translation in translation_iter(translations) {
                    let vector = [
                        positions[[iat, 0]] - positions[[jat, 0]] - translation[0],
                        positions[[iat, 1]] - positions[[jat, 1]] - translation[1],
                        positions[[iat, 2]] - positions[[jat, 2]] - translation[2],
                    ];
                    let r2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                    if r2 > cutoff2 || r2 < SELF_DISTANCE_EPS2 {
                        continue;
                    }
                    let distance = r2.sqrt();
                    let argument = -parameters.global.coordination_steepness
                        * (distance - covalent_radius)
                        / covalent_scale;
                    let radial = den * (-parameters.global.coordination_steepness)
                        / (sqrt_pi * covalent_scale)
                        * (-(argument * argument)).exp();

                    let mut cartesian = [0.0; 3];
                    for cart in 0..3 {
                        cartesian[cart] = radial * vector[cart] / distance;
                        derivatives[[cart, iat, iat]] += cartesian[cart];
                        derivatives[[cart, jat, iat]] -= cartesian[cart];
                        if iat != jat {
                            let value = directed_factor * cartesian[cart];
                            derivatives[[cart, iat, jat]] += value;
                            derivatives[[cart, jat, jat]] -= value;
                        }
                    }

                    for row in 0..3 {
                        for col in 0..3 {
                            let contribution = cartesian[row] * vector[col];
                            strain_derivatives[[row, col, iat]] += contribution;
                            if iat != jat {
                                strain_derivatives[[row, col, jat]] +=
                                    directed_factor * contribution;
                            }
                        }
                    }
                }
            }
        }

        Ok((derivatives, strain_derivatives))
    }

    fn solve_charge_response_direction(
        &self,
        positions: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
        cache: &Eeqbc2025Cache,
        solution: &[Real],
        dcn: ArrayView1<'_, Real>,
        dqloc: ArrayView1<'_, Real>,
        direction: EeqbcDerivativeDirection,
    ) -> Result<Array1<Real>> {
        let natoms = self.natoms();
        let mut atom_parameters = Vec::with_capacity(natoms);
        let mut radii = Vec::with_capacity(natoms);
        let mut dradii = Vec::with_capacity(natoms);
        let mut hardness = Vec::with_capacity(natoms);
        let mut dhardness = Vec::with_capacity(natoms);
        let mut xtmp = Array1::<Real>::zeros(natoms + 1);
        let mut dxtmp = Array1::<Real>::zeros(natoms + 1);

        for iat in 0..natoms {
            let params = parameters.element(self.atomic_numbers[iat])?;
            let cn = cache.coordination_numbers[iat];
            let qloc = cache.local_charges[iat];
            let radius = eeqbc_effective_radius(params, parameters.global, cn, iat)?;
            let dradius = -params.radius * parameters.global.radius_cn_scale
                / params
                    .average_coordination_number
                    .powf(parameters.global.coordination_norm_exp)
                * dcn[iat];
            let eta = params.hardness + params.hardness_charge * qloc;
            let deta = params.hardness_charge * dqloc[iat];
            let chi = cache.potential[iat];
            let dchi = params.electronegativity_cn * dcn[iat]
                + params.electronegativity_charge * dqloc[iat];

            atom_parameters.push(params);
            radii.push(radius);
            dradii.push(dradius);
            hardness.push(eta);
            dhardness.push(deta);
            xtmp[iat] = chi;
            dxtmp[iat] = dchi;
        }
        xtmp[natoms] = cache.total_charge;

        let mut dcmat = Array2::<Real>::zeros((natoms + 1, natoms + 1));
        for iat in 0..natoms {
            for jat in 0..iat {
                let distance_derivative =
                    finite_pair_distance_derivative(positions, iat, jat, direction)?;
                if distance_derivative == 0.0 {
                    continue;
                }
                let distance = finite_pair_distance(positions, iat, jat)?;
                let rvdw = eeqbc_pair_vdw_radius(
                    self.atomic_numbers[iat],
                    self.atomic_numbers[jat],
                    atom_parameters[iat],
                    atom_parameters[jat],
                )?;
                let dcapacity = eeqbc_bond_capacity_radial_derivative(
                    atom_parameters[iat],
                    atom_parameters[jat],
                    parameters.global,
                    distance,
                    rvdw,
                ) * distance_derivative;
                dcmat[[jat, iat]] -= dcapacity;
                dcmat[[iat, jat]] -= dcapacity;
                dcmat[[iat, iat]] += dcapacity;
                dcmat[[jat, jat]] += dcapacity;
            }
        }

        let mut damat = Array2::<Real>::zeros((natoms + 1, natoms + 1));
        for iat in 0..natoms {
            for jat in 0..iat {
                let distance = finite_pair_distance(positions, iat, jat)?;
                let distance_derivative =
                    finite_pair_distance_derivative(positions, iat, jat, direction)?;
                let gam2 = 1.0 / (radii[iat] * radii[iat] + radii[jat] * radii[jat]);
                let beta = gam2.sqrt();
                let argument = beta * distance;
                let exp_argument = (-(argument * argument)).exp();
                let coulomb = libm::erf(argument) / distance;
                let dcoulomb_dr = 2.0 / std::f64::consts::PI.sqrt() * exp_argument * beta
                    / distance
                    - libm::erf(argument) / (distance * distance);
                let dcoulomb_dri =
                    2.0 / std::f64::consts::PI.sqrt() * exp_argument * (-radii[iat] * beta.powi(3));
                let dcoulomb_drj =
                    2.0 / std::f64::consts::PI.sqrt() * exp_argument * (-radii[jat] * beta.powi(3));
                let dcoulomb = dcoulomb_dr * distance_derivative
                    + dcoulomb_dri * dradii[iat]
                    + dcoulomb_drj * dradii[jat];
                let daij = dcmat[[jat, iat]] * coulomb + cache.cmat[[jat, iat]] * dcoulomb;
                damat[[jat, iat]] = daij;
                damat[[iat, jat]] = daij;
            }

            let diag = hardness[iat] + (2.0 / std::f64::consts::PI).sqrt() / radii[iat];
            let ddiag = dhardness[iat]
                - (2.0 / std::f64::consts::PI).sqrt() * dradii[iat] / (radii[iat] * radii[iat]);
            damat[[iat, iat]] = dcmat[[iat, iat]] * diag + cache.cmat[[iat, iat]] * ddiag;
        }

        let mut dxvec = Array1::<Real>::zeros(natoms + 1);
        for iat in 0..=natoms {
            let mut value = 0.0;
            for jat in 0..=natoms {
                value += dcmat[[iat, jat]] * xtmp[jat] + cache.cmat[[iat, jat]] * dxtmp[jat];
            }
            dxvec[iat] = value;
        }

        let mut rhs = dxvec;
        for iat in 0..=natoms {
            for jat in 0..=natoms {
                rhs[iat] -= damat[[iat, jat]] * solution[jat];
            }
        }

        lapack::solve_linear(&cache.amat, &rhs)
    }

    fn validate_input(&self, input: &Eeqbc2025Input<'_>) -> Result<()> {
        self.validate_geometry(
            input.positions,
            input.translations,
            input.coordination_numbers,
            input.total_charge,
        )
    }

    fn validate_state_input(
        &self,
        input: &Eeqbc2025StateInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<()> {
        self.validate_positions_translations(input.positions, input.translations)?;
        validate_total_charge(input.total_charge)?;
        self.validate_parameters(parameters)
    }

    fn validate_solve_input(
        &self,
        input: &Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<()> {
        self.validate_positions_translations(input.positions, input.translations)?;
        validate_total_charge(input.total_charge)?;
        if let Some(potential) = input.external_potential {
            self.validate_external_potential(potential)?;
        }
        self.validate_parameters(parameters)
    }

    fn validate_periodic_solve_input(
        &self,
        input: &Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<()> {
        self.validate_positions(input.positions)?;
        validate_lattice(input.lattice)?;
        if !input.periodic.iter().any(|&is_periodic| is_periodic) {
            return Err(Error::InvalidInput(
                "EEQBC2025 periodic solve needs at least one periodic direction".to_string(),
            ));
        }
        validate_total_charge(input.total_charge)?;
        if let Some(potential) = input.external_potential {
            self.validate_external_potential(potential)?;
        }
        self.validate_parameters(parameters)
    }

    fn validate_assembly_input(
        &self,
        input: &Eeqbc2025AssemblyInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<()> {
        self.validate_geometry(
            input.positions,
            input.translations,
            input.coordination_numbers,
            input.total_charge,
        )?;
        let natoms = self.natoms();
        if input.local_charges.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "EEQBC2025 needs {natoms} local charges, got {}",
                input.local_charges.len()
            )));
        }
        if !input.local_charges.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "EEQBC2025 local charges contain non-finite values".to_string(),
            ));
        }
        if let Some(potential) = input.external_potential {
            self.validate_external_potential(potential)?;
        }
        self.validate_parameters(parameters)
    }

    fn validate_geometry(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        coordination_numbers: &[Real],
        total_charge: Real,
    ) -> Result<()> {
        self.validate_positions_translations(positions, translations)?;
        let natoms = self.natoms();
        if coordination_numbers.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "EEQBC2025 needs {natoms} coordination numbers, got {}",
                coordination_numbers.len()
            )));
        }
        if !coordination_numbers.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "EEQBC2025 coordination numbers contain non-finite values".to_string(),
            ));
        }
        validate_total_charge(total_charge)
    }

    fn validate_positions_translations(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
    ) -> Result<()> {
        self.validate_positions(positions)?;
        if translations.ncols() != 3 {
            return Err(Error::InvalidInput(format!(
                "EEQBC2025 translations must have 3 columns, got {}",
                translations.ncols()
            )));
        }
        if !translations.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "EEQBC2025 translations contain non-finite values".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_positions(&self, positions: ArrayView2<'_, Real>) -> Result<()> {
        let natoms = self.natoms();
        if positions.nrows() != natoms || positions.ncols() != 3 {
            return Err(Error::InvalidInput(format!(
                "EEQBC2025 positions must be {natoms}x3, got {}x{}",
                positions.nrows(),
                positions.ncols()
            )));
        }
        if !positions.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "EEQBC2025 positions contain non-finite values".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_external_potential(&self, potential: &[Real]) -> Result<()> {
        let natoms = self.natoms();
        if potential.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "EEQBC2025 needs {natoms} external-potential values, got {}",
                potential.len()
            )));
        }
        if !potential.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "EEQBC2025 external potential contains non-finite values".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_parameters(&self, parameters: &Eeqbc2025Parameters) -> Result<()> {
        validate_global_parameters(parameters.global)?;
        for &atomic_number in &self.atomic_numbers {
            let params = parameters.element(atomic_number)?;
            validate_element_parameters(atomic_number, params)?;
            if vdw_pair_radius(atomic_number, atomic_number).is_none() {
                return Err(Error::InvalidInput(format!(
                    "EEQBC2025 missing pair vdW radius for element {atomic_number}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum EeqbcDerivativeDirection {
    Cartesian { atom: usize, cart: usize },
    Strain { row: usize, col: usize },
}

fn finite_pair_distance_derivative(
    positions: ArrayView2<'_, Real>,
    iat: usize,
    jat: usize,
    direction: EeqbcDerivativeDirection,
) -> Result<Real> {
    let vector = position_difference(positions, iat, jat);
    let distance = norm(vector);
    if distance <= 0.0 || !distance.is_finite() {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 derivative encountered invalid finite pair distance for atoms {iat}-{jat}"
        )));
    }

    Ok(match direction {
        EeqbcDerivativeDirection::Cartesian { atom, cart } => {
            if atom == iat {
                vector[cart] / distance
            } else if atom == jat {
                -vector[cart] / distance
            } else {
                0.0
            }
        }
        EeqbcDerivativeDirection::Strain { row, col } => vector[row] * vector[col] / distance,
    })
}

fn eeqbc_bond_capacity_radial_derivative(
    lhs: Eeqbc2025ElementParameters,
    rhs: Eeqbc2025ElementParameters,
    global: Eeqbc2025GlobalParameters,
    distance: Real,
    vdw_radius: Real,
) -> Real {
    let argument = -global.bond_capacity_decay * (distance - vdw_radius) / vdw_radius;
    (lhs.capacitance * rhs.capacitance).sqrt() / std::f64::consts::PI.sqrt()
        * (-(argument * argument)).exp()
        * (-global.bond_capacity_decay / vdw_radius)
}

fn validate_total_charge(total_charge: Real) -> Result<()> {
    if total_charge.is_finite() {
        Ok(())
    } else {
        Err(Error::InvalidInput(
            "EEQBC2025 total charge is non-finite".to_string(),
        ))
    }
}

fn validate_global_parameters(global: Eeqbc2025GlobalParameters) -> Result<()> {
    let values = [
        global.radius_cn_scale,
        global.bond_capacity_decay,
        global.coordination_cutoff,
        global.coordination_steepness,
        global.coordination_norm_exp,
    ];
    if !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "EEQBC2025 global parameters contain non-finite values".to_string(),
        ));
    }
    if global.bond_capacity_decay <= 0.0 {
        return Err(Error::InvalidInput(
            "EEQBC2025 bond-capacity decay must be positive".to_string(),
        ));
    }
    if global.coordination_cutoff <= 0.0 {
        return Err(Error::InvalidInput(
            "EEQBC2025 coordination cutoff must be positive".to_string(),
        ));
    }
    if global.coordination_steepness <= 0.0 {
        return Err(Error::InvalidInput(
            "EEQBC2025 coordination steepness must be positive".to_string(),
        ));
    }
    if global.coordination_norm_exp <= 0.0 {
        return Err(Error::InvalidInput(
            "EEQBC2025 coordination normalization exponent must be positive".to_string(),
        ));
    }
    Ok(())
}

fn validate_element_parameters(
    atomic_number: usize,
    params: Eeqbc2025ElementParameters,
) -> Result<()> {
    let values = [
        params.hardness,
        params.hardness_charge,
        params.radius,
        params.average_coordination_number,
        params.electronegativity,
        params.electronegativity_cn,
        params.electronegativity_charge,
        params.capacitance,
        params.covalent_radius,
        params.vdw_radius_scale,
    ];
    if !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 element {atomic_number} parameters contain non-finite values"
        )));
    }
    if params.radius <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 element {atomic_number} radius must be positive"
        )));
    }
    if params.average_coordination_number <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 element {atomic_number} average CN must be positive"
        )));
    }
    if params.capacitance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 element {atomic_number} capacitance must be non-negative"
        )));
    }
    if params.covalent_radius <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 element {atomic_number} covalent radius must be positive"
        )));
    }
    if params.vdw_radius_scale <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 element {atomic_number} vdW radius scale must be positive"
        )));
    }
    Ok(())
}

fn eeqbc_effective_radius(
    params: Eeqbc2025ElementParameters,
    global: Eeqbc2025GlobalParameters,
    coordination_number: Real,
    atom_index: usize,
) -> Result<Real> {
    let norm_cn = coordination_number
        / params
            .average_coordination_number
            .powf(global.coordination_norm_exp);
    let radius = params.radius * (1.0 - global.radius_cn_scale * norm_cn);
    if !radius.is_finite() || radius <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 atom {atom_index} effective radius must be positive"
        )));
    }
    Ok(radius)
}

fn eeqbc_bond_capacity(
    lhs: Eeqbc2025ElementParameters,
    rhs: Eeqbc2025ElementParameters,
    global: Eeqbc2025GlobalParameters,
    distance: Real,
    vdw_radius: Real,
) -> Real {
    let argument = -global.bond_capacity_decay * (distance - vdw_radius) / vdw_radius;
    // Match ref/multicharge::get_cpair and rendered EEQBC SI Eq. 30. The
    // rendered main-paper Eq. 15 appears to omit this half factor.
    0.5 * (lhs.capacitance * rhs.capacitance).sqrt() * (1.0 + libm::erf(argument))
}

fn eeqbc_erf_count(
    distance: Real,
    covalent_radius: Real,
    global: Eeqbc2025GlobalParameters,
) -> Real {
    0.5 * (1.0
        + libm::erf(
            -global.coordination_steepness * (distance - covalent_radius)
                / covalent_radius.powf(global.coordination_norm_exp),
        ))
}

fn eeqbc_normalized_pauling(atomic_number: usize) -> Real {
    let mut en = if atomic_number < 90 {
        pauling_en(atomic_number)
    } else {
        1.30
    };

    match atomic_number {
        87 => en = 0.80,
        89 => en = 1.00,
        90 | 91 | 92 | 95 => en = 1.10,
        93 | 94 | 97 | 103 => en = 1.20,
        _ => {}
    }

    en / 3.98
}

fn pair_vdw_radius(atomic_number_i: usize, atomic_number_j: usize) -> Result<Real> {
    vdw_pair_radius(atomic_number_i, atomic_number_j).ok_or_else(|| {
        Error::InvalidInput(format!(
            "EEQBC2025 missing pair vdW radius for elements {atomic_number_i}-{atomic_number_j}"
        ))
    })
}

fn eeqbc_pair_vdw_radius(
    atomic_number_i: usize,
    atomic_number_j: usize,
    lhs: Eeqbc2025ElementParameters,
    rhs: Eeqbc2025ElementParameters,
) -> Result<Real> {
    Ok(pair_vdw_radius(atomic_number_i, atomic_number_j)?
        * 0.5
        * (lhs.vdw_radius_scale + rhs.vdw_radius_scale))
}

fn validate_lattice(lattice: ArrayView2<'_, Real>) -> Result<()> {
    if lattice.nrows() != 3 || lattice.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "EEQBC2025 lattice must be 3x3, got {}x{}",
            lattice.nrows(),
            lattice.ncols()
        )));
    }
    if !lattice.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "EEQBC2025 lattice contains non-finite values".to_string(),
        ));
    }

    let det = lattice[[0, 0]]
        * (lattice[[1, 1]] * lattice[[2, 2]] - lattice[[1, 2]] * lattice[[2, 1]])
        - lattice[[0, 1]] * (lattice[[1, 0]] * lattice[[2, 2]] - lattice[[1, 2]] * lattice[[2, 0]])
        + lattice[[0, 2]] * (lattice[[1, 0]] * lattice[[2, 1]] - lattice[[1, 1]] * lattice[[2, 0]]);
    if det.abs() <= EEQBC_EPS {
        return Err(Error::InvalidInput(
            "EEQBC2025 lattice volume is zero".to_string(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
struct WignerSeitzCell {
    natoms: usize,
    trans: Vec<[Real; 3]>,
    tridx: Vec<Vec<usize>>,
}

impl WignerSeitzCell {
    fn new(
        positions: ArrayView2<'_, Real>,
        lattice: ArrayView2<'_, Real>,
        periodic: [bool; 3],
    ) -> Result<Self> {
        let trans = lattice_points_for_cutoff(periodic, lattice, EEQBC_EPS)?;
        let natoms = positions.nrows();
        let mut tridx = vec![Vec::new(); natoms * natoms];

        for iat in 0..natoms {
            for jat in 0..natoms {
                let rij = position_difference(positions, iat, jat);
                let pairs = wigner_seitz_pairs(&trans, rij);
                tridx[pair_slot(natoms, jat, iat)] = pairs;
            }
        }

        Ok(Self {
            natoms,
            trans,
            tridx,
        })
    }

    fn indices(&self, jat: usize, iat: usize) -> Result<&[usize]> {
        let indices = &self.tridx[pair_slot(self.natoms, jat, iat)];
        if indices.is_empty() {
            Err(Error::InvalidInput(format!(
                "EEQBC2025 Wigner-Seitz image list is empty for atom pair {jat}-{iat}"
            )))
        } else {
            Ok(indices)
        }
    }

    fn translation(&self, index: usize) -> Result<[Real; 3]> {
        self.trans.get(index).copied().ok_or_else(|| {
            Error::InvalidInput(format!(
                "EEQBC2025 Wigner-Seitz translation index {index} is out of range"
            ))
        })
    }
}

fn pair_slot(natoms: usize, jat: usize, iat: usize) -> usize {
    jat * natoms + iat
}

fn wigner_seitz_pairs(trans: &[[Real; 3]], rij: [Real; 3]) -> Vec<usize> {
    let mut dist = Vec::with_capacity(trans.len());
    for translation in trans {
        let vec = sub_vec(rij, *translation);
        let r2 = norm2(vec);
        if r2 < EEQBC_EPS {
            continue;
        }
        dist.push(r2);
    }
    if dist.is_empty() {
        return Vec::new();
    }

    let mut min_index = 0usize;
    for idx in 1..dist.len() {
        if dist[idx] < dist[min_index] {
            min_index = idx;
        }
    }
    let min_dist = dist[min_index];

    let mut pairs = vec![min_index];
    for (idx, &r2) in dist.iter().enumerate() {
        if idx != min_index && (r2 - min_dist).abs() <= WIGNER_SEITZ_TOL {
            pairs.push(idx);
        }
    }
    pairs
}

fn translations_to_array2(translations: &[[Real; 3]]) -> Array2<Real> {
    let mut array = Array2::zeros((translations.len(), 3));
    for (itr, translation) in translations.iter().enumerate() {
        for axis in 0..3 {
            array[[itr, axis]] = translation[axis];
        }
    }
    array
}

fn lattice_points_for_cutoff(
    periodic: [bool; 3],
    lattice: ArrayView2<'_, Real>,
    cutoff: Real,
) -> Result<Vec<[Real; 3]>> {
    validate_lattice(lattice)?;
    if !periodic.iter().any(|&is_periodic| is_periodic) {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    }
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Error::InvalidInput(
            "EEQBC2025 lattice cutoff must be positive".to_string(),
        ));
    }

    let repetitions = lattice_repetitions(lattice, cutoff)?;
    Ok(lattice_points_from_repetitions(lattice, repetitions, true))
}

fn direction_lattice_points(lattice: ArrayView2<'_, Real>) -> Result<Vec<[Real; 3]>> {
    validate_lattice(lattice)?;
    Ok(lattice_points_from_repetitions(lattice, [2, 2, 2], true))
}

fn lattice_repetitions(lattice: ArrayView2<'_, Real>, cutoff: Real) -> Result<[usize; 3]> {
    let a = lattice_column(lattice, 0);
    let b = lattice_column(lattice, 1);
    let c = lattice_column(lattice, 2);
    let normal_a = normalize(cross(b, c))?;
    let normal_b = normalize(cross(c, a))?;
    let normal_c = normalize(cross(a, b))?;
    let heights = [dot(normal_a, a), dot(normal_b, b), dot(normal_c, c)];

    let mut repetitions = [0usize; 3];
    for axis in 0..3 {
        if heights[axis].abs() <= EEQBC_EPS {
            return Err(Error::InvalidInput(format!(
                "EEQBC2025 lattice height for axis {axis} is zero"
            )));
        }
        repetitions[axis] = (cutoff / heights[axis]).abs().ceil() as usize;
    }
    Ok(repetitions)
}

fn lattice_points_from_repetitions(
    lattice: ArrayView2<'_, Real>,
    repetitions: [usize; 3],
    origin: bool,
) -> Vec<[Real; 3]> {
    let expected = repetitions
        .iter()
        .fold(1usize, |acc, &rep| acc * (2 * rep + 1));
    let mut points = Vec::with_capacity(if origin { expected } else { expected - 1 });

    for ix in 0..=repetitions[0] {
        for iy in 0..=repetitions[1] {
            for iz in 0..=repetitions[2] {
                if !origin && ix == 0 && iy == 0 && iz == 0 {
                    continue;
                }
                for &jx in lattice_signs(ix) {
                    for &jy in lattice_signs(iy) {
                        for &jz in lattice_signs(iz) {
                            let mut point = [0.0; 3];
                            add_scaled_lattice_column(
                                &mut point,
                                lattice,
                                0,
                                ix as Real * jx as Real,
                            );
                            add_scaled_lattice_column(
                                &mut point,
                                lattice,
                                1,
                                iy as Real * jy as Real,
                            );
                            add_scaled_lattice_column(
                                &mut point,
                                lattice,
                                2,
                                iz as Real * jz as Real,
                            );
                            points.push(point);
                        }
                    }
                }
            }
        }
    }
    points
}

fn lattice_signs(index: usize) -> &'static [i32] {
    if index > 0 {
        &[1, -1]
    } else {
        &[1]
    }
}

fn add_scaled_lattice_column(
    point: &mut [Real; 3],
    lattice: ArrayView2<'_, Real>,
    column: usize,
    scale: Real,
) {
    for axis in 0..3 {
        point[axis] += lattice[[axis, column]] * scale;
    }
}

fn eeqbc_pair_capacity(
    kbc: Real,
    distance: Real,
    vdw_radius: Real,
    capacitance_i: Real,
    capacitance_j: Real,
) -> Real {
    let argument = -kbc * (distance - vdw_radius) / vdw_radius;
    0.5 * (capacitance_i * capacitance_j).sqrt() * (1.0 + libm::erf(argument))
}

fn eeqbc_bond_capacity_dir(
    kbc: Real,
    displacement: [Real; 3],
    translations: &[[Real; 3]],
    vdw_radius: Real,
    capacitance_i: Real,
    capacitance_j: Real,
) -> Real {
    let mut capacity = 0.0;
    for &translation in translations {
        let vec = add_vec(displacement, translation);
        let distance = norm(vec);
        if distance < EEQBC_EPS {
            continue;
        }
        capacity += eeqbc_pair_capacity(kbc, distance, vdw_radius, capacitance_i, capacitance_j);
    }
    capacity
}

fn eeqbc_amat_dir_3d(
    displacement: [Real; 3],
    gamma: Real,
    translations: &[[Real; 3]],
    kbc: Real,
    vdw_radius: Real,
    capacitance_i: Real,
    capacitance_j: Real,
) -> Real {
    let mut amat = 0.0;
    for &translation in translations {
        let vec = add_vec(displacement, translation);
        let distance = norm(vec);
        if distance < EEQBC_EPS {
            continue;
        }
        let capacity = eeqbc_pair_capacity(kbc, distance, vdw_radius, capacitance_i, capacitance_j);
        amat -= capacity * libm::erf(gamma * distance) / distance;
    }
    amat
}

fn finite_pair_distance(positions: ArrayView2<'_, Real>, iat: usize, jat: usize) -> Result<Real> {
    let distance = direct_distance(positions, iat, jat, [0.0, 0.0, 0.0]);
    if distance.is_finite() && distance * distance >= SELF_DISTANCE_EPS2 {
        Ok(distance)
    } else {
        Err(Error::InvalidInput(format!(
            "EEQBC2025 atoms {iat} and {jat} have zero pair distance"
        )))
    }
}

fn direct_distance(
    positions: ArrayView2<'_, Real>,
    iat: usize,
    jat: usize,
    translation: [Real; 3],
) -> Real {
    translated_distance2(positions, iat, jat, translation).sqrt()
}

fn translated_distance2(
    positions: ArrayView2<'_, Real>,
    iat: usize,
    jat: usize,
    translation: [Real; 3],
) -> Real {
    let dx = positions[[iat, 0]] - (positions[[jat, 0]] + translation[0]);
    let dy = positions[[iat, 1]] - (positions[[jat, 1]] + translation[1]);
    let dz = positions[[iat, 2]] - (positions[[jat, 2]] + translation[2]);
    dx * dx + dy * dy + dz * dz
}

fn position_difference(positions: ArrayView2<'_, Real>, lhs: usize, rhs: usize) -> [Real; 3] {
    [
        positions[[lhs, 0]] - positions[[rhs, 0]],
        positions[[lhs, 1]] - positions[[rhs, 1]],
        positions[[lhs, 2]] - positions[[rhs, 2]],
    ]
}

fn add_vec(lhs: [Real; 3], rhs: [Real; 3]) -> [Real; 3] {
    [lhs[0] + rhs[0], lhs[1] + rhs[1], lhs[2] + rhs[2]]
}

fn sub_vec(lhs: [Real; 3], rhs: [Real; 3]) -> [Real; 3] {
    [lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]]
}

fn lattice_column(lattice: ArrayView2<'_, Real>, column: usize) -> [Real; 3] {
    [
        lattice[[0, column]],
        lattice[[1, column]],
        lattice[[2, column]],
    ]
}

fn cross(lhs: [Real; 3], rhs: [Real; 3]) -> [Real; 3] {
    [
        lhs[1] * rhs[2] - rhs[1] * lhs[2],
        lhs[2] * rhs[0] - rhs[2] * lhs[0],
        lhs[0] * rhs[1] - rhs[0] * lhs[1],
    ]
}

fn dot(lhs: [Real; 3], rhs: [Real; 3]) -> Real {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

fn norm2(vec: [Real; 3]) -> Real {
    dot(vec, vec)
}

fn norm(vec: [Real; 3]) -> Real {
    norm2(vec).sqrt()
}

fn normalize(vec: [Real; 3]) -> Result<[Real; 3]> {
    let length = norm(vec);
    if length <= EEQBC_EPS {
        Err(Error::InvalidInput(
            "EEQBC2025 cannot normalize zero lattice normal".to_string(),
        ))
    } else {
        Ok([vec[0] / length, vec[1] / length, vec[2] / length])
    }
}

fn translation_iter(translations: ArrayView2<'_, Real>) -> Vec<[Real; 3]> {
    if translations.nrows() == 0 {
        return vec![[0.0, 0.0, 0.0]];
    }

    (0..translations.nrows())
        .map(|itr| {
            [
                translations[[itr, 0]],
                translations[[itr, 1]],
                translations[[itr, 2]],
            ]
        })
        .collect()
}

fn resize_or_zero(array: &mut Array1<Real>, len: usize) {
    if array.len() != len {
        *array = Array1::zeros(len);
    } else {
        array.fill(0.0);
    }
}

fn copy_slice_to_array(array: &mut Array1<Real>, slice: &[Real]) {
    for (dst, &src) in array.iter_mut().zip(slice.iter()) {
        *dst = src;
    }
}
