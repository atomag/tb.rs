// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! EEQBC2025 model boundary for g-xTB.
//!
//! The finite-system implementation follows `ref/multicharge`:
//! mctc-style erf coordination numbers, EN-weighted local charges, full
//! Maxwell capacitance matrix `C`, constrained Coulomb-like matrix `A`, and
//! `xvec = C * xtmp` before solving the `(N + 1)` charge system.
//!
//! `multicharge_2025` preserves public `ref/multicharge` parity and the older
//! standalone g-xTB release parameter file `ref/g-xtb/parameters/.eeq` (not the
//! embedded tables inside the modern `xtb --gxtb` binary). Production g-xTB
//! binary parity in this repo uses `gxtb_2025` instead.
//!
//! The separate `gxtb_2025` parameter set uses the closed g-xTB EEQBC2025 scalar helper
//! tables recovered from the binary; it keeps the same matrix equations but
//! changes the fitted table, `kcnrad`, `kbc`, and the vdW-radius scaling.

mod curvature;
#[path = "eeqbc_fragment.rs"]
pub mod fragment;
pub use curvature::CartesianChargeResponse;
pub(crate) use curvature::CartesianChargeCurvature;

use crate::error::{Error, Result};
use crate::lapack;
use mctc::data::{pauling_en, vdw_pair_radius};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{s, Array1, Array2, Array3, ArrayView1, ArrayView2};

const SELF_DISTANCE_EPS2: Real = 1.0e-12;
const EEQBC_EPS: Real = 1.490_116_119_384_765_6e-8;
const WIGNER_SEITZ_TOL: Real = 0.01;
// Numerical support for the Gaussian capacity tail, independent of cell size.
// ref/multicharge/model/eeqbc.f90:get_cpair/get_amat_dir_3d supplies the
// erfc[kbc*(r/rvdw-1)] kernel. At argument 8, erfc is below 1.2e-29.
// This changes summation convergence only; all fitted parameters stay fixed.
const CAPACITY_TAIL_ARGUMENT: Real = 8.0;

// Sparse BiCGSTAB convergence of the finite EEQBC2025 charge and adjoint solves.
const EEQBC_SPARSE_TOLERANCE: Real = 1.0e-12;
const EEQBC_SPARSE_MAX_ITER: usize = 200;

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

/// Reverse-mode EEQBC2025 charge response for one scalar charge adjoint.
///
/// `gradient[moved_atom, cart]` and `sigma[row, col]` are the contractions of
/// the full charge-response tensors with the supplied atomic charge adjoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Eeqbc2025ContractedChargeDerivatives {
    pub charges: Array1<Real>,
    pub gradient: Array2<Real>,
    pub sigma: Array2<Real>,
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
    /// Open multicharge-2025 / older standalone `ref/g-xtb/parameters/.eeq` table.
    ///
    /// Not production binary ownership. Prefer [`Self::gxtb_2025`] for `xtb --gxtb`
    /// parity (q-vSZP `get_qeff`, Molden/SCF S, component-cycle fixtures).
    pub fn multicharge_2025() -> Self {
        super::eeqbc2025_param::multicharge_2025_parameters()
    }

    /// Closed modern `xtb --gxtb` EEQBC2025 tables (ARM64/x64 scalar helpers).
    ///
    /// This is the production parameter table maintained in-repo under
    /// `eeqbc2025_gxtb_param.rs` (regenerate via `scripts/extract_gxtb_eeqbc_params.py`).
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

    fn periodic_capacity_repetitions(
        &self,
        positions: ArrayView2<'_, Real>,
        lattice: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
        wigner: &WignerSeitzCell,
    ) -> Result<[usize; 3]> {
        let mut shift = 0.0_f64;
        for i in 0..self.natoms() {
            for j in 0..=i {
                for &image in wigner.indices(j, i)? {
                    let d = if i == j { wigner.translation(image)? } else {
                        sub_vec(position_difference(positions, i, j), wigner.translation(image)?)
                    };
                    shift = shift.max(norm(d));
                }
            }
        }
        self.capacity_repetitions_for_shift(lattice, parameters, shift)
    }

    fn capacity_repetitions_for_shift(&self, lattice: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters, shift: f64) -> Result<[usize; 3]> {
        let decay = parameters.global.bond_capacity_decay;
        if !decay.is_finite() || decay <= 0.0 {
            return Err(Error::InvalidInput("periodic EEQBC capacity decay must be finite and positive".into()));
        }
        let mut present = self.atomic_numbers.clone();
        present.sort_unstable();
        present.dedup();
        let mut radius = 0.0_f64;
        for (i, &zi) in present.iter().enumerate() {
            for &zj in &present[..=i] {
                radius = radius.max(eeqbc_pair_vdw_radius(zi, zj,
                    parameters.element(zi)?, parameters.element(zj)?)?);
            }
        }
        radius *= 1.0 + CAPACITY_TAIL_ARGUMENT / decay;
        // The source kernel evaluates displacement + translation. Include a
        // bound on every WS representative so a shifted origin cannot truncate
        // an appreciable pair. Lattice heights also cover skew cells.
        let repetitions = lattice_repetitions(lattice, radius + shift)?;
        let count = repetitions.iter().try_fold(1usize, |n, &r| {
            r.checked_mul(2).and_then(|v| v.checked_add(1)).and_then(|v| n.checked_mul(v))
        }).ok_or_else(|| Error::InvalidInput("periodic EEQBC image count overflow".into()))?;
        if count > 2_000_000 {
            return Err(Error::InvalidInput("periodic EEQBC image support exceeds two million translations; inspect the lattice".into()));
        }
        Ok(repetitions)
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

        let (coordination_numbers, mut local_charges) =
            self.accumulate_coordination(input.positions, input.translations, parameters)?;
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

    /// Default atom-count threshold above which [`Self::solve_charges`] routes
    /// to the matrix-free sparse Jacobi-preconditioned BiCGSTAB solver instead
    /// of allocating dense `(N+1) x (N+1)` `cmat`/`amat` matrices and running
    /// $O(N^3)$ LU factorization.
    pub(crate) const EEQBC_PCG_MIN_NATOMS: usize = 256;

    /// Solve the finite EEQBC2025 constrained charge system.
    pub fn solve_charges(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<()> {
        if self.natoms() >= Self::EEQBC_PCG_MIN_NATOMS {
            return self.solve_charges_pcg_into_cache(
                input,
                parameters,
                EEQBC_SPARSE_TOLERANCE,
                EEQBC_SPARSE_MAX_ITER,
                cache,
            );
        }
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

        let solution = solve_eeqbc_lu(&cache.amat, &cache.xvec)?;
        for iat in 0..self.natoms() {
            cache.charges[iat] = solution[iat];
        }
        Ok(())
    }

    /// Solve the finite EEQBC2025 constrained charge system using a matrix-free
    /// Jacobi-preconditioned BiCGSTAB solver with spatial cutoff screening on `C`.
    ///
    /// Because `C_ij = 0.5 * sqrt(c_i c_j) * erfc(kbc * (r / rvdw - 1))` decays
    /// Gaussianly below `1.2e-29` beyond `r > rvdw * (1 + 8 / kbc)`, both `C`
    /// and `A_ij = C_ij * erf(gamma * r) / r` are strictly sparse in 3D space.
    /// This method evaluates `C` and `A` on the sparse neighbor graph without
    /// allocating dense `(N+1) x (N+1)` `cmat`/`amat` matrices.
    pub fn solve_charges_pcg(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        tolerance: Real,
        max_iter: usize,
    ) -> Result<Array1<Real>> {
        let mut cache = Eeqbc2025Cache {
            xvec: Array1::zeros(0),
            amat: Array2::zeros((0, 0)),
            cmat: Array2::zeros((0, 0)),
            charges: Array1::zeros(0),
            potential: Array1::zeros(0),
            coordination_numbers: Array1::zeros(0),
            local_charges: Array1::zeros(0),
            total_charge: 0.0,
        };
        self.solve_charges_pcg_into_cache(input, parameters, tolerance, max_iter, &mut cache)?;
        Ok(cache.charges)
    }

    fn solve_charges_pcg_into_cache(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        tolerance: Real,
        max_iter: usize,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<()> {
        self.validate_solve_input(&input, parameters)?;
        if self.natoms() == 0 {
            self.sparse_charge_system(input, parameters, tolerance, max_iter, cache)?;
            return Ok(());
        }
        let system = self.sparse_charge_system(input, parameters, tolerance, max_iter, cache)?;
        let charges = system.solve_constrained(
            &cache.xvec.as_slice().expect("EEQBC2025 xvec is contiguous")[..system.natoms],
            input.total_charge,
            tolerance,
            max_iter,
        )?;
        for (charge, value) in cache.charges.iter_mut().zip(charges) {
            *charge = value;
        }
        Ok(())
    }

    /// Assemble the finite EEQBC2025 system on the sparse capacity graph and
    /// solve its constraint direction `M^-1 1`.
    ///
    /// Fills `cache.xvec`, `potential`, `coordination_numbers`, and
    /// `local_charges`; the dense `cmat`/`amat` are never formed.
    fn sparse_charge_system(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        tolerance: Real,
        max_iter: usize,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<EeqbcSparseSystem> {
        let natoms = self.natoms();
        resize_or_zero(&mut cache.xvec, natoms + 1);
        resize_or_zero(&mut cache.charges, natoms);
        resize_or_zero(&mut cache.potential, natoms);
        resize_or_zero(&mut cache.coordination_numbers, natoms);
        resize_or_zero(&mut cache.local_charges, natoms);
        cache.total_charge = input.total_charge;
        if natoms == 0 {
            cache.xvec[0] = input.total_charge;
            return Ok(EeqbcSparseSystem::default());
        }
        let state = self.coordination_state(
            Eeqbc2025StateInput {
                positions: input.positions,
                translations: input.translations,
                total_charge: input.total_charge,
            },
            parameters,
        )?;
        let coordination_numbers = state.coordination_numbers.as_slice().ok_or_else(|| {
            Error::InvalidInput("EEQBC2025 coordination state is not contiguous".to_string())
        })?;
        let local_charges = state.local_charges.as_slice().ok_or_else(|| {
            Error::InvalidInput("EEQBC2025 local charge state is not contiguous".to_string())
        })?;
        copy_slice_to_array(&mut cache.coordination_numbers, coordination_numbers);
        copy_slice_to_array(&mut cache.local_charges, local_charges);

        let mut atom_parameters = Vec::with_capacity(natoms);
        let mut radii = Vec::with_capacity(natoms);
        let mut hardness = Vec::with_capacity(natoms);
        let mut chi = Vec::with_capacity(natoms);
        for iat in 0..natoms {
            let params = parameters.element(self.atomic_numbers[iat])?;
            let cn = coordination_numbers[iat];
            let qloc = local_charges[iat];
            let radius = eeqbc_effective_radius(params, parameters.global, cn, iat)?;
            let eta = params.hardness + params.hardness_charge * qloc;
            let psi = input
                .external_potential
                .map(|potential| potential[iat])
                .unwrap_or(0.0);
            let chi_i = -params.electronegativity
                + params.electronegativity_cn * cn
                + params.electronegativity_charge * qloc
                + psi;
            atom_parameters.push(params);
            radii.push(radius);
            hardness.push(eta);
            chi.push(chi_i);
            cache.potential[iat] = chi_i;
        }

        // Determine maximum support radius for C_ij.
        let mut max_rvdw = 0.0_f64;
        let mut present = self.atomic_numbers.clone();
        present.sort_unstable();
        present.dedup();
        for (i, &zi) in present.iter().enumerate() {
            for &zj in &present[..=i] {
                max_rvdw = max_rvdw.max(eeqbc_pair_vdw_radius(
                    zi,
                    zj,
                    parameters.element(zi)?,
                    parameters.element(zj)?,
                )?);
            }
        }
        let cap_cutoff =
            max_rvdw * (1.0 + CAPACITY_TAIL_ARGUMENT / parameters.global.bond_capacity_decay);
        let adj = crate::adjlist::AdjacencyList::from_coordinates(&input.positions, cap_cutoff);

        // Build sparse CSR-like off-diagonal entries for C and A, plus
        // diagonals. Rows are independent: fixed row chunks are built in
        // parallel and concatenated in row order.
        struct RowChunk {
            c_diag: Vec<Real>,
            a_diag: Vec<Real>,
            xvec: Vec<Real>,
            row_lengths: Vec<usize>,
            col_indices: Vec<usize>,
            a_offdiag: Vec<Real>,
            capacities: Vec<Real>,
        }
        let neighbor_count: usize =
            (0..natoms).map(|iat| adj.neighbors(iat).map_or(0, <[usize]>::len)).sum();
        let chunks = natoms.min(EEQBC_PAIR_CHUNKS);
        let workers =
            crate::parallel::thread_count(chunks, neighbor_count, EEQBC_PAIRS_PER_WORKER / 4);
        let parts = crate::parallel::map_chunks(chunks, workers, |chunk| -> Result<RowChunk> {
            let rows = crate::parallel::chunk_range(natoms, chunks, chunk);
            let mut part = RowChunk {
                c_diag: Vec::with_capacity(rows.len()),
                a_diag: Vec::with_capacity(rows.len()),
                xvec: Vec::with_capacity(rows.len()),
                row_lengths: Vec::with_capacity(rows.len()),
                col_indices: Vec::new(),
                a_offdiag: Vec::new(),
                capacities: Vec::new(),
            };
            for iat in rows {
                let mut c_diag = 0.0;
                let mut x_i = 0.0;
                let row_start = part.col_indices.len();
                for &jat in adj.neighbors(iat).unwrap_or(&[]) {
                    if jat == iat {
                        continue;
                    }
                    let distance = finite_pair_distance(input.positions, iat, jat)?;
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
                    if capacity == 0.0 {
                        continue;
                    }
                    c_diag += capacity;
                    x_i -= capacity * chi[jat];
                    let gam2 = 1.0 / (radii[iat] * radii[iat] + radii[jat] * radii[jat]);
                    let coulomb = libm::erf((distance * distance * gam2).sqrt()) / distance;
                    let aij = -capacity * coulomb;
                    part.col_indices.push(jat);
                    part.a_offdiag.push(aij);
                    part.capacities.push(capacity);
                }
                x_i += c_diag * chi[iat];
                let diag = hardness[iat] + (2.0 / std::f64::consts::PI).sqrt() / radii[iat];
                part.c_diag.push(c_diag);
                part.a_diag.push(1.0 + c_diag * diag);
                part.xvec.push(x_i);
                part.row_lengths.push(part.col_indices.len() - row_start);
            }
            Ok(part)
        });
        let mut c_diag = Vec::with_capacity(natoms);
        let mut a_diag = Vec::with_capacity(natoms);
        let mut row_offsets = Vec::with_capacity(natoms + 1);
        let mut col_indices = Vec::with_capacity(neighbor_count);
        let mut a_offdiag = Vec::with_capacity(neighbor_count);
        let mut capacities = Vec::with_capacity(neighbor_count);
        row_offsets.push(0);
        for part in parts {
            let part = part?;
            for (&length, &x_i) in part.row_lengths.iter().zip(&part.xvec) {
                cache.xvec[row_offsets.len() - 1] = x_i;
                row_offsets.push(row_offsets.last().unwrap() + length);
            }
            c_diag.extend(part.c_diag);
            a_diag.extend(part.a_diag);
            col_indices.extend(part.col_indices);
            a_offdiag.extend(part.a_offdiag);
            capacities.extend(part.capacities);
        }
        cache.xvec[natoms] = input.total_charge;

        let inv_diag: Vec<Real> = a_diag
            .iter()
            .map(|&d| if d.abs() > 1.0e-14 { 1.0 / d } else { 1.0 })
            .collect();
        let mut system = EeqbcSparseSystem {
            natoms,
            a_diag,
            inv_diag,
            row_offsets,
            col_indices,
            a_offdiag,
            capacities,
            c_diag,
            constraint: Vec::new(),
            constraint_sum: 0.0,
        };
        system.constraint = bicgstab_solve(
            natoms,
            &|x: &[Real], out: &mut [Real]| system.apply(x, out),
            &system.inv_diag,
            &vec![1.0; natoms],
            tolerance,
            max_iter,
        )?;
        system.constraint_sum = system.constraint.iter().sum();
        if system.constraint_sum.abs() <= 1.0e-15 {
            return Err(Error::Numerical(
                "EEQBC2025 PCG solve encountered zero constraint denominator".to_string(),
            ));
        }
        Ok(system)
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

        // Every Cartesian and strain response has the same EEQBC matrix A.
        // Factor A once with checked-in LAPACK DGETRF/DGETRS and reuse it for
        // the primal charge solve and all 3N+9 derivative directions.
        let (response_factors, response_pivots) = lapack::getrf(&cache.amat)?;
        let response_pivots = Array1::from_vec(response_pivots);
        let solve_rhs = Array2::from_shape_fn((self.natoms() + 1, 1), |(row, _)| cache.xvec[row]);
        let solution = lapack::getrs(&response_factors, &solve_rhs, &response_pivots)?
            .column(0)
            .to_owned();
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
                    &response_factors,
                    &response_pivots,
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
                    &response_factors,
                    &response_pivots,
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

    /// Solve finite EEQBC2025 and contract its charge response in reverse mode.
    ///
    /// For `A y = x`, each directional response is `dy = A^-1 r`. A scalar
    /// charge adjoint `a` therefore needs only one transposed solve,
    /// `z = A^-T [a,0]`, followed by `z^T r` for every geometry direction.
    /// This is exactly the same differentiated system as
    /// [`Self::solve_charges_with_derivatives`] without materializing all
    /// `3N+9` charge-response vectors.
    pub fn solve_charges_with_contracted_derivatives(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        charge_adjoint: ArrayView1<'_, Real>,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<Eeqbc2025ContractedChargeDerivatives> {
        self.validate_solve_input(&input, parameters)?;
        if charge_adjoint.len() != self.natoms()
            || !charge_adjoint.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "EEQBC2025 contracted response needs {} finite adjoint values, got {}",
                self.natoms(),
                charge_adjoint.len()
            )));
        }
        // The constrained EEQBC matrix is symmetric, so the adjoint
        // `z = A^-T [a, 0]` is one more sparse solve with the forward
        // constraint direction; the dense matrix is never formed or factored.
        let system = self.sparse_charge_system(
            input,
            parameters,
            EEQBC_SPARSE_TOLERANCE,
            EEQBC_SPARSE_MAX_ITER,
            cache,
        )?;
        let natoms = self.natoms();
        let charges = if natoms == 0 {
            Vec::new()
        } else {
            system.solve_constrained(
                &cache.xvec.as_slice().expect("EEQBC2025 xvec is contiguous")[..natoms],
                input.total_charge,
                EEQBC_SPARSE_TOLERANCE,
                EEQBC_SPARSE_MAX_ITER,
            )?
        };
        for (charge, &value) in cache.charges.iter_mut().zip(&charges) {
            *charge = value;
        }
        let z = if natoms == 0 {
            Vec::new()
        } else {
            system.solve_constrained(
                charge_adjoint.as_standard_layout().as_slice().expect("contiguous adjoint"),
                0.0,
                EEQBC_SPARSE_TOLERANCE,
                EEQBC_SPARSE_MAX_ITER,
            )?
        };
        let (gradient, sigma) = self.contract_finite_charge_response_geometry(
            input.positions,
            input.translations,
            parameters,
            cache,
            &system,
            &charges,
            &z,
        )?;
        Ok(Eeqbc2025ContractedChargeDerivatives {
            charges: cache.charges.clone(),
            gradient,
            sigma,
        })
    }

    /// Reverse the finite EEQBC geometry assembly once for one solved adjoint.
    ///
    /// This is the transpose of the checked-in directional equations in
    /// `charge_response_rhs_direction`: `x=C*chi`, off-diagonal
    /// `A_ij=C_ij*erf(beta*r)/r`, and
    /// `A_ii=1+C_ii*(eta+sqrt(2/pi)/R_i)`.  It introduces no new model term;
    /// it only accumulates the same `z^T(dx-dA*y)` coefficients before the
    /// Cartesian/CN pair traversals instead of rebuilding `dC`, `dA`, and
    /// `dx` for every one of the `3N+9` directions.
    ///
    /// Pairs outside the sparse capacity graph have `C_ij` and `dC_ij/dr`
    /// below `1e-28` and are skipped.
    #[allow(clippy::too_many_arguments)]
    fn contract_finite_charge_response_geometry(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
        cache: &Eeqbc2025Cache,
        system: &EeqbcSparseSystem,
        solution: &[Real],
        z: &[Real],
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let natoms = self.natoms();
        if solution.len() != natoms || z.len() != natoms || system.natoms != natoms {
            return Err(Error::InvalidInput(format!(
                "EEQBC2025 finite reverse response needs solution/adjoint length {natoms}, got {} and {}",
                solution.len(),
                z.len()
            )));
        }

        let mut atom_parameters = Vec::with_capacity(natoms);
        let mut radii = Vec::with_capacity(natoms);
        let mut diagonal_kernels = Vec::with_capacity(natoms);
        for atom in 0..natoms {
            let atom_parameter = parameters.element(self.atomic_numbers[atom])?;
            let radius = eeqbc_effective_radius(
                atom_parameter,
                parameters.global,
                cache.coordination_numbers[atom],
                atom,
            )?;
            let hardness = atom_parameter.hardness
                + atom_parameter.hardness_charge * cache.local_charges[atom];
            atom_parameters.push(atom_parameter);
            radii.push(radius);
            diagonal_kernels.push(hardness + (2.0 / std::f64::consts::PI).sqrt() / radius);
        }

        // chi_bar = C^T z from x=C*chi; C is symmetric with C_ii = sum_j C_ij
        // and off-diagonal -C_ij.
        let mut chi_adjoint = Array1::<Real>::zeros(natoms);
        for atom in 0..natoms {
            let mut value = system.c_diag[atom] * z[atom];
            for idx in system.row_offsets[atom]..system.row_offsets[atom + 1] {
                value -= system.capacities[idx] * z[system.col_indices[idx]];
            }
            chi_adjoint[atom] = value;
        }

        let mut cn_adjoint = Array1::<Real>::zeros(natoms);
        let mut local_charge_adjoint = Array1::<Real>::zeros(natoms);
        let mut radius_adjoint = Array1::<Real>::zeros(natoms);
        for atom in 0..natoms {
            let atom_parameter = atom_parameters[atom];
            cn_adjoint[atom] += chi_adjoint[atom] * atom_parameter.electronegativity_cn;
            local_charge_adjoint[atom] +=
                chi_adjoint[atom] * atom_parameter.electronegativity_charge;

            let diagonal_adjoint = -z[atom] * solution[atom] * system.c_diag[atom];
            local_charge_adjoint[atom] += diagonal_adjoint * atom_parameter.hardness_charge;
            radius_adjoint[atom] += diagonal_adjoint
                * (-(2.0 / std::f64::consts::PI).sqrt() / (radii[atom] * radii[atom]));
        }

        let mut gradient = Array2::<Real>::zeros((natoms, 3));
        let mut sigma = Array2::<Real>::zeros((3, 3));

        // Reverse the finite capacitance and screened-Coulomb atom pairs.
        for iat in 0..natoms {
            for idx in system.row_offsets[iat]..system.row_offsets[iat + 1] {
                let jat = system.col_indices[idx];
                if jat >= iat {
                    continue;
                }
                let vector = position_difference(positions, iat, jat);
                let distance = norm(vector);
                if distance <= 0.0 || !distance.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "EEQBC2025 finite reverse response encountered invalid distance for atoms {iat}-{jat}"
                    )));
                }
                let ipar = atom_parameters[iat];
                let jpar = atom_parameters[jat];
                let rvdw = eeqbc_pair_vdw_radius(
                    self.atomic_numbers[iat],
                    self.atomic_numbers[jat],
                    ipar,
                    jpar,
                )?;
                let beta = 1.0 / (radii[iat] * radii[iat] + radii[jat] * radii[jat]).sqrt();
                let argument = beta * distance;
                let erf_argument = libm::erf(argument);
                let exp_argument = (-(argument * argument)).exp();
                let coulomb = erf_argument / distance;

                // C is assembled from one positive pair capacity as
                // (+ii,+jj,-ij,-ji). Include both x=C*chi and A(C) uses.
                let capacity_adjoint = (z[iat] - z[jat])
                    * (cache.potential[iat] - cache.potential[jat])
                    - z[iat] * solution[iat] * diagonal_kernels[iat]
                    - z[jat] * solution[jat] * diagonal_kernels[jat]
                    + (z[iat] * solution[jat] + z[jat] * solution[iat]) * coulomb;
                let coulomb_adjoint =
                    (z[iat] * solution[jat] + z[jat] * solution[iat]) * system.capacities[idx];

                let dcoulomb_dr = 2.0 / std::f64::consts::PI.sqrt() * exp_argument * beta
                    / distance
                    - erf_argument / (distance * distance);
                let dcoulomb_dri =
                    2.0 / std::f64::consts::PI.sqrt() * exp_argument * (-radii[iat] * beta.powi(3));
                let dcoulomb_drj =
                    2.0 / std::f64::consts::PI.sqrt() * exp_argument * (-radii[jat] * beta.powi(3));
                let distance_adjoint = capacity_adjoint
                    * eeqbc_bond_capacity_radial_derivative(
                        ipar,
                        jpar,
                        parameters.global,
                        distance,
                        rvdw,
                    )
                    + coulomb_adjoint * dcoulomb_dr;
                radius_adjoint[iat] += coulomb_adjoint * dcoulomb_dri;
                radius_adjoint[jat] += coulomb_adjoint * dcoulomb_drj;

                for cart in 0..3 {
                    let cartesian = distance_adjoint * vector[cart] / distance;
                    gradient[[iat, cart]] += cartesian;
                    gradient[[jat, cart]] -= cartesian;
                }
                for row in 0..3 {
                    for col in 0..3 {
                        sigma[[row, col]] +=
                            distance_adjoint * vector[row] * vector[col] / distance;
                    }
                }
            }
        }

        for atom in 0..natoms {
            let atom_parameter = atom_parameters[atom];
            let radius_cn_derivative = -atom_parameter.radius * parameters.global.radius_cn_scale
                / atom_parameter
                    .average_coordination_number
                    .powf(parameters.global.coordination_norm_exp);
            cn_adjoint[atom] += radius_adjoint[atom] * radius_cn_derivative;
        }

        // Reverse the shared CN/local-charge pair recurrence directly. The
        // two forward passes differ only by the electronegativity weight and
        // the sign of the second atom's local-charge update.
        let cutoff2 = parameters.global.coordination_cutoff * parameters.global.coordination_cutoff;
        let sqrt_pi = std::f64::consts::PI.sqrt();
        let pairs = CoordinationPairTable::new(&self.atomic_numbers, parameters)?;
        let translations = translation_iter(translations);
        let work: Vec<usize> = (0..natoms).map(|iat| (iat + 1) * translations.len()).collect();
        let chunks = crate::parallel::balanced_ranges(&work, EEQBC_PAIR_CHUNKS);
        let workers =
            crate::parallel::thread_count(chunks.len(), work.iter().sum(), EEQBC_PAIRS_PER_WORKER);
        // Fixed `iat` chunks with private partials summed in chunk order.
        let parts = crate::parallel::map_dynamic(chunks, workers, |_, atoms| {
            let mut gradient = Array2::<Real>::zeros((natoms, 3));
            let mut sigma = [[0.0; 3]; 3];
            for iat in atoms {
                for jat in 0..=iat {
                    let en_weight = pairs.pauling(jat) - pairs.pauling(iat);
                    let (covalent_radius, covalent_scale) = pairs.radius(iat, jat);
                    for translation in &translations {
                        let vector = [
                            positions[[iat, 0]] - positions[[jat, 0]] - translation[0],
                            positions[[iat, 1]] - positions[[jat, 1]] - translation[1],
                            positions[[iat, 2]] - positions[[jat, 2]] - translation[2],
                        ];
                        let r2 = norm2(vector);
                        if r2 > cutoff2 || r2 < SELF_DISTANCE_EPS2 {
                            continue;
                        }
                        let distance = r2.sqrt();
                        let argument = -parameters.global.coordination_steepness
                            * (distance - covalent_radius)
                            / covalent_scale;
                        let radial = -parameters.global.coordination_steepness
                            / (sqrt_pi * covalent_scale)
                            * (-(argument * argument)).exp();
                        let mut count_adjoint =
                            cn_adjoint[iat] + en_weight * local_charge_adjoint[iat];
                        if iat != jat {
                            count_adjoint += cn_adjoint[jat] - en_weight * local_charge_adjoint[jat];
                        }
                        let distance_adjoint = count_adjoint * radial;
                        if iat != jat {
                            for cart in 0..3 {
                                let cartesian = distance_adjoint * vector[cart] / distance;
                                gradient[[iat, cart]] += cartesian;
                                gradient[[jat, cart]] -= cartesian;
                            }
                        }
                        for row in 0..3 {
                            for col in 0..3 {
                                sigma[row][col] +=
                                    distance_adjoint * vector[row] * vector[col] / distance;
                            }
                        }
                    }
                }
            }
            (gradient, sigma)
        });
        for (part_gradient, part_sigma) in parts {
            gradient += &part_gradient;
            for row in 0..3 {
                for col in 0..3 {
                    sigma[[row, col]] += part_sigma[row][col];
                }
            }
        }

        Ok((gradient, sigma))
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
        self.prepare_periodic_charge_system(input, parameters, cache)?;
        let solution = solve_eeqbc_lu(&cache.amat, &cache.xvec)?;
        for (i, charge) in cache.charges.iter_mut().enumerate() {
            *charge = solution[i];
        }
        Ok(())
    }

    fn prepare_periodic_charge_system(
        &self,
        input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<(WignerSeitzCell, Array2<Real>)> {
        self.validate_periodic_solve_input(&input, parameters)?;

        let cn_translations = lattice_points_for_cutoff(
            input.periodic,
            input.lattice,
            parameters.global.coordination_cutoff,
        )?;
        let cn_translation_array = translations_to_array2(&cn_translations);
        let (coordination_numbers, mut local_charges) =
            self.accumulate_coordination(input.positions, cn_translation_array.view(), parameters)?;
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

        Ok((wigner_seitz, cn_translation_array))
    }

    /// Solve the periodic EEQBC2025 constrained system and its analytic
    /// Cartesian/affine-strain response.
    ///
    /// The derivative follows the same periodic assembly used by
    /// [`Self::solve_charges_periodic`]. Wigner--Seitz membership and image
    /// weights are held fixed within a derivative direction, matching the
    /// piecewise-smooth contract in `ref/multicharge`; every selected image,
    /// directional lattice translation, CN/radius channel, and the special
    /// periodic self-capacitance subtraction in `xvec` is differentiated.
    pub fn solve_charges_periodic_with_derivatives(
        &self,
        input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<Eeqbc2025ChargeDerivatives> {
        self.solve_charges_periodic(input, parameters, cache)?;

        let cn_translations = lattice_points_for_cutoff(
            input.periodic,
            input.lattice,
            parameters.global.coordination_cutoff,
        )?;
        let cn_translation_array = translations_to_array2(&cn_translations);
        let (dcndr, dqlocdr, dcnd_l, dqlocd_l) = self.coordination_state_derivatives(
            input.positions,
            cn_translation_array.view(),
            parameters,
        )?;
        let wigner_seitz = WignerSeitzCell::new(input.positions, input.lattice, input.periodic)?;
        let response_geometry = self.periodic_response_geometry::<false>(
            input.positions,
            input.lattice,
            parameters,
            &wigner_seitz,
            cache,
        )?;
        let (response_factors, response_pivots) = lapack::getrf(&cache.amat)?;
        let response_pivots = Array1::from_vec(response_pivots);
        let solve_rhs = Array2::from_shape_fn((self.natoms() + 1, 1), |(row, _)| cache.xvec[row]);
        let solution = lapack::getrs(&response_factors, &solve_rhs, &response_pivots)?
            .column(0)
            .to_owned();
        let solution_slice = solution.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "EEQBC2025 periodic charge-response solution is not contiguous".to_string(),
            )
        })?;

        let natoms = self.natoms();
        let mut dqdr = Array3::<Real>::zeros((3, natoms, natoms));
        let mut dqd_l = Array3::<Real>::zeros((3, 3, natoms));
        for moved_atom in 0..natoms {
            for cart in 0..3 {
                let response = self.solve_periodic_charge_response_direction(
                    &response_geometry,
                    parameters,
                    cache,
                    solution_slice,
                    dcndr.slice(s![cart, moved_atom, ..]),
                    dqlocdr.slice(s![cart, moved_atom, ..]),
                    EeqbcDerivativeDirection::Cartesian {
                        atom: moved_atom,
                        cart,
                    },
                    &response_factors,
                    &response_pivots,
                )?;
                for iat in 0..natoms {
                    dqdr[[cart, moved_atom, iat]] = response[iat];
                }
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let response = self.solve_periodic_charge_response_direction(
                    &response_geometry,
                    parameters,
                    cache,
                    solution_slice,
                    dcnd_l.slice(s![row, col, ..]),
                    dqlocd_l.slice(s![row, col, ..]),
                    EeqbcDerivativeDirection::Strain { row, col },
                    &response_factors,
                    &response_pivots,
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

    /// Periodic reverse-mode counterpart of
    /// [`Self::solve_charges_with_contracted_derivatives`].
    pub fn solve_charges_periodic_with_contracted_derivatives(
        &self,
        input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
        charge_adjoint: ArrayView1<'_, Real>,
        cache: &mut Eeqbc2025Cache,
    ) -> Result<Eeqbc2025ContractedChargeDerivatives> {
        if charge_adjoint.len() != self.natoms()
            || !charge_adjoint.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "periodic EEQBC2025 contracted response needs {} finite adjoint values, got {}",
                self.natoms(),
                charge_adjoint.len()
            )));
        }
        self.solve_charges_periodic(input, parameters, cache)?;
        let (factors, pivots) = lapack::getrf(&cache.amat)?;
        let pivots = Array1::from_vec(pivots);
        let solve_rhs = Array2::from_shape_fn((self.natoms() + 1, 1), |(row, _)| cache.xvec[row]);
        let solution = lapack::getrs(&factors, &solve_rhs, &pivots)?
            .column(0)
            .to_owned();
        let solution_slice = solution.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "periodic EEQBC2025 charge-response solution is not contiguous".to_string(),
            )
        })?;
        let mut adjoint_rhs = Array2::<Real>::zeros((self.natoms() + 1, 1));
        for atom in 0..self.natoms() {
            adjoint_rhs[[atom, 0]] = charge_adjoint[atom];
        }
        let transposed_adjoint = lapack::getrs_t(&factors, &adjoint_rhs, &pivots)?;
        let z = transposed_adjoint.column(0);
        let cn_translations = lattice_points_for_cutoff(
            input.periodic,
            input.lattice,
            parameters.global.coordination_cutoff,
        )?;
        let cn_translation_array = translations_to_array2(&cn_translations);
        let (dcndr, dqlocdr, dcnd_l, dqlocd_l) = self.coordination_state_derivatives(
            input.positions,
            cn_translation_array.view(),
            parameters,
        )?;
        let wigner_seitz = WignerSeitzCell::new(input.positions, input.lattice, input.periodic)?;
        let response_geometry = self.periodic_response_geometry::<false>(
            input.positions,
            input.lattice,
            parameters,
            &wigner_seitz,
            cache,
        )?;
        let natoms = self.natoms();
        let mut gradient = Array2::<Real>::zeros((natoms, 3));
        let mut sigma = Array2::<Real>::zeros((3, 3));
        for moved_atom in 0..natoms {
            for cart in 0..3 {
                let rhs = self.periodic_charge_response_rhs(
                    &response_geometry,
                    parameters,
                    cache,
                    solution_slice,
                    dcndr.slice(s![cart, moved_atom, ..]),
                    dqlocdr.slice(s![cart, moved_atom, ..]),
                    EeqbcDerivativeDirection::Cartesian {
                        atom: moved_atom,
                        cart,
                    },
                )?;
                gradient[[moved_atom, cart]] = z.dot(&rhs);
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let rhs = self.periodic_charge_response_rhs(
                    &response_geometry,
                    parameters,
                    cache,
                    solution_slice,
                    dcnd_l.slice(s![row, col, ..]),
                    dqlocd_l.slice(s![row, col, ..]),
                    EeqbcDerivativeDirection::Strain { row, col },
                )?;
                sigma[[row, col]] = z.dot(&rhs);
            }
        }
        Ok(Eeqbc2025ContractedChargeDerivatives {
            charges: cache.charges.clone(),
            gradient,
            sigma,
        })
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

        let repetitions = self.periodic_capacity_repetitions(
            positions, lattice, parameters, wigner_seitz)?;
        let dtrans = lattice_points_from_repetitions(lattice, repetitions, true);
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

    /// CN and electronegativity-weighted local charges (before the uniform
    /// share) from one pair traversal. Fixed `iat` chunks keep private
    /// partial vectors summed in chunk order, so the result does not depend
    /// on the worker count.
    fn accumulate_coordination(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<(Array1<Real>, Array1<Real>)> {
        let natoms = self.natoms();
        let cutoff2 = parameters.global.coordination_cutoff * parameters.global.coordination_cutoff;
        let pairs = CoordinationPairTable::new(&self.atomic_numbers, parameters)?;
        let translations = translation_iter(translations);
        let work: Vec<usize> = (0..natoms).map(|iat| (iat + 1) * translations.len()).collect();
        let chunks = crate::parallel::balanced_ranges(&work, EEQBC_PAIR_CHUNKS);
        let workers = crate::parallel::thread_count(
            chunks.len(),
            work.iter().sum(),
            EEQBC_PAIRS_PER_WORKER,
        );
        let parts = crate::parallel::map_dynamic(chunks, workers, |_, atoms| {
            let mut coordination_numbers = vec![0.0; natoms];
            let mut local_charges = vec![0.0; natoms];
            for iat in atoms {
                for jat in 0..=iat {
                    let (covalent_radius, covalent_scale) = pairs.radius(iat, jat);
                    let den = pairs.pauling(jat) - pairs.pauling(iat);
                    for &translation in &translations {
                        let r2 = translated_distance2(positions, iat, jat, translation);
                        if r2 > cutoff2 || r2 < SELF_DISTANCE_EPS2 {
                            continue;
                        }
                        let count = eeqbc_erf_count_scaled(
                            r2.sqrt(),
                            covalent_radius,
                            covalent_scale,
                            parameters.global,
                        );
                        let weighted = den * count;
                        coordination_numbers[iat] += count;
                        local_charges[iat] += weighted;
                        if iat != jat {
                            coordination_numbers[jat] += count;
                            local_charges[jat] += weighted * -1.0;
                        }
                    }
                }
            }
            (coordination_numbers, local_charges)
        });
        let mut coordination_numbers = Array1::zeros(natoms);
        let mut local_charges = Array1::zeros(natoms);
        for (part_cn, part_charge) in parts {
            for atom in 0..natoms {
                coordination_numbers[atom] += part_cn[atom];
                local_charges[atom] += part_charge[atom];
            }
        }
        Ok((coordination_numbers, local_charges))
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
        factors: &Array2<Real>,
        pivots: &Array1<usize>,
    ) -> Result<Array1<Real>> {
        let rhs = self.charge_response_rhs_direction(
            positions, parameters, cache, solution, dcn, dqloc, direction,
        )?;
        let rhs = Array2::from_shape_fn((self.natoms() + 1, 1), |(row, _)| rhs[row]);
        Ok(lapack::getrs(factors, &rhs, pivots)?.column(0).to_owned())
    }

    fn charge_response_rhs_direction(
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

        Ok(rhs)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_periodic_charge_response_direction(
        &self,
        geometry: &EeqbcPeriodicResponseGeometry,
        parameters: &Eeqbc2025Parameters,
        cache: &Eeqbc2025Cache,
        solution: &[Real],
        dcn: ArrayView1<'_, Real>,
        dqloc: ArrayView1<'_, Real>,
        direction: EeqbcDerivativeDirection,
        factors: &Array2<Real>,
        pivots: &Array1<usize>,
    ) -> Result<Array1<Real>> {
        let rhs = self.periodic_charge_response_rhs(
            geometry, parameters, cache, solution, dcn, dqloc, direction,
        )?;
        let rhs = Array2::from_shape_fn((self.natoms() + 1, 1), |(row, _)| rhs[row]);
        Ok(lapack::getrs(factors, &rhs, pivots)?.column(0).to_owned())
    }

    #[allow(clippy::too_many_arguments)]
    fn periodic_charge_response_rhs_direction(
        &self,
        positions: ArrayView2<'_, Real>,
        lattice: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
        wigner_seitz: &WignerSeitzCell,
        cache: &Eeqbc2025Cache,
        solution: &[Real],
        dcn: ArrayView1<'_, Real>,
        dqloc: ArrayView1<'_, Real>,
        direction: EeqbcDerivativeDirection,
    ) -> Result<Array1<Real>> {
        let geometry = self.periodic_response_geometry::<false>(
            positions,
            lattice,
            parameters,
            wigner_seitz,
            cache,
        )?;
        self.periodic_charge_response_rhs(&geometry, parameters, cache, solution, dcn, dqloc, direction)
    }

    /// Evaluate every exp/erf lattice sum of the charge-response right-hand
    /// side once. All derivative directions reuse the result.
    fn periodic_response_geometry<const SECOND: bool>(
        &self,
        positions: ArrayView2<'_, Real>,
        lattice: ArrayView2<'_, Real>,
        parameters: &Eeqbc2025Parameters,
        wigner_seitz: &WignerSeitzCell,
        cache: &Eeqbc2025Cache,
    ) -> Result<EeqbcPeriodicResponseGeometry> {
        let natoms = self.natoms();
        let repetitions =
            self.periodic_capacity_repetitions(positions, lattice, parameters, wigner_seitz)?;
        let dtrans = lattice_points_from_repetitions(lattice, repetitions, true);
        let kbc = parameters.global.bond_capacity_decay;
        let mut atom_parameters = Vec::with_capacity(natoms);
        let mut radii = Vec::with_capacity(natoms);
        for iat in 0..natoms {
            let params = parameters.element(self.atomic_numbers[iat])?;
            radii.push(eeqbc_effective_radius(
                params,
                parameters.global,
                cache.coordination_numbers[iat],
                iat,
            )?);
            atom_parameters.push(params);
        }

        let mut pairs = Vec::with_capacity(natoms * natoms.saturating_sub(1) / 2);
        let mut selves = Vec::with_capacity(natoms);
        for iat in 0..natoms {
            let capi = atom_parameters[iat].capacitance;
            for jat in 0..iat {
                let rvdw = eeqbc_pair_vdw_radius(
                    self.atomic_numbers[iat],
                    self.atomic_numbers[jat],
                    atom_parameters[iat],
                    atom_parameters[jat],
                )?;
                let gamma = 1.0 / (radii[iat] * radii[iat] + radii[jat] * radii[jat]).sqrt();
                let image_indices = wigner_seitz.indices(jat, iat)?;
                let weight = 1.0 / image_indices.len() as Real;
                let mut images = Vec::with_capacity(image_indices.len());
                for &image_index in image_indices {
                    let image = wigner_seitz.translation(image_index)?;
                    images.push(eeqbc_response_image::<SECOND>(
                        kbc,
                        sub_vec(position_difference(positions, iat, jat), image),
                        &dtrans,
                        rvdw,
                        capi,
                        atom_parameters[jat].capacitance,
                        gamma,
                        weight,
                    ));
                }
                pairs.push(images);
            }

            let rvdw = eeqbc_pair_vdw_radius(
                self.atomic_numbers[iat],
                self.atomic_numbers[iat],
                atom_parameters[iat],
                atom_parameters[iat],
            )?;
            let gamma = 1.0 / (2.0 * radii[iat] * radii[iat]).sqrt();
            let image_indices = wigner_seitz.indices(iat, iat)?;
            let weight = 1.0 / image_indices.len() as Real;
            let mut images = Vec::with_capacity(image_indices.len());
            for &image_index in image_indices {
                images.push(eeqbc_response_image::<SECOND>(
                    kbc,
                    wigner_seitz.translation(image_index)?,
                    &dtrans,
                    rvdw,
                    capi,
                    capi,
                    gamma,
                    weight,
                ));
            }
            selves.push(images);
        }
        Ok(EeqbcPeriodicResponseGeometry { pairs, selves })
    }

    /// Right-hand side `dX - dA q` of the charge response for one direction.
    #[allow(clippy::too_many_arguments)]
    fn periodic_charge_response_rhs(
        &self,
        geometry: &EeqbcPeriodicResponseGeometry,
        parameters: &Eeqbc2025Parameters,
        cache: &Eeqbc2025Cache,
        solution: &[Real],
        dcn: ArrayView1<'_, Real>,
        dqloc: ArrayView1<'_, Real>,
        direction: EeqbcDerivativeDirection,
    ) -> Result<Array1<Real>> {
        let natoms = self.natoms();
        let mut radii = Vec::with_capacity(natoms);
        let mut dradii = Vec::with_capacity(natoms);
        let mut hardness = Vec::with_capacity(natoms);
        let mut dhardness = Vec::with_capacity(natoms);
        let mut xtmp = Array1::<Real>::zeros(natoms + 1);
        let mut dxtmp = Array1::<Real>::zeros(natoms + 1);

        for iat in 0..natoms {
            let params = parameters.element(self.atomic_numbers[iat])?;
            let radius = eeqbc_effective_radius(
                params,
                parameters.global,
                cache.coordination_numbers[iat],
                iat,
            )?;
            let dradius = -params.radius * parameters.global.radius_cn_scale
                / params
                    .average_coordination_number
                    .powf(parameters.global.coordination_norm_exp)
                * dcn[iat];
            let eta = params.hardness + params.hardness_charge * cache.local_charges[iat];
            let deta = params.hardness_charge * dqloc[iat];
            let dchi = params.electronegativity_cn * dcn[iat]
                + params.electronegativity_charge * dqloc[iat];

            radii.push(radius);
            dradii.push(dradius);
            hardness.push(eta);
            dhardness.push(deta);
            xtmp[iat] = cache.potential[iat];
            dxtmp[iat] = dchi;
        }
        xtmp[natoms] = cache.total_charge;

        let mut dcmat = Array2::<Real>::zeros((natoms + 1, natoms + 1));
        for iat in 0..natoms {
            for jat in 0..iat {
                for image in geometry.pair(iat, jat) {
                    let weighted = image.dcapacity.project(direction, Some((iat, jat))) * image.weight;
                    dcmat[[jat, iat]] -= weighted;
                    dcmat[[iat, jat]] -= weighted;
                    dcmat[[iat, iat]] += weighted;
                    dcmat[[jat, jat]] += weighted;
                }
            }
            for image in &geometry.selves[iat] {
                dcmat[[iat, iat]] += image.weight * image.dcapacity.project(direction, None);
            }
        }

        let mut damat = Array2::<Real>::zeros((natoms + 1, natoms + 1));
        for iat in 0..natoms {
            for jat in 0..iat {
                let gamma = 1.0 / (radii[iat] * radii[iat] + radii[jat] * radii[jat]).sqrt();
                let dgamma = -(radii[iat] * dradii[iat] + radii[jat] * dradii[jat]) * gamma.powi(3);
                for image in geometry.pair(iat, jat) {
                    let derivative = image.damat.project(direction, Some((iat, jat)))
                        + dgamma * image.damat_dgamma;
                    let weighted = derivative * image.weight;
                    damat[[jat, iat]] += weighted;
                    damat[[iat, jat]] += weighted;
                }
            }

            let gamma = 1.0 / (2.0 * radii[iat] * radii[iat]).sqrt();
            let dgamma = -2.0 * radii[iat] * dradii[iat] * gamma.powi(3);
            for image in &geometry.selves[iat] {
                damat[[iat, iat]] += image.weight
                    * (image.damat.project(direction, None) + dgamma * image.damat_dgamma);
            }

            let diag = hardness[iat] + (2.0 / std::f64::consts::PI).sqrt() / radii[iat];
            let ddiag = dhardness[iat]
                - (2.0 / std::f64::consts::PI).sqrt() * dradii[iat] / (radii[iat] * radii[iat]);
            damat[[iat, iat]] += dcmat[[iat, iat]] * diag + cache.cmat[[iat, iat]] * ddiag;
        }

        let mut dxvec = Array1::<Real>::zeros(natoms + 1);
        for iat in 0..=natoms {
            for jat in 0..=natoms {
                dxvec[iat] += dcmat[[iat, jat]] * xtmp[jat] + cache.cmat[[iat, jat]] * dxtmp[jat];
            }
        }
        for iat in 0..natoms {
            for image in &geometry.selves[iat] {
                let dcapacity = image.dcapacity.project(direction, None);
                dxvec[iat] -= image.weight * (dcapacity * xtmp[iat] + image.capacity * dxtmp[iat]);
            }
        }

        let mut rhs = dxvec;
        for iat in 0..=natoms {
            for jat in 0..=natoms {
                rhs[iat] -= damat[[iat, jat]] * solution[jat];
            }
        }
        Ok(rhs)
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

/// Lattice sums `sum_t w_t * dr_t/dx` with the direction factored out.
///
/// `dr/dx` is `+-v_c/r` for a Cartesian direction and `v_a v_b / r` for a
/// strain direction, so the weighted vectors and tensors summed once serve
/// every direction. This keeps all exp/erf work out of the per-direction loop.
#[derive(Debug, Clone, Copy, Default)]
struct EeqbcDirectionSums {
    radial: [Real; 3],
    strain: [[Real; 3]; 3],
}

impl EeqbcDirectionSums {
    fn add(&mut self, weight: Real, vec: [Real; 3], distance: Real) {
        for a in 0..3 {
            self.radial[a] += weight * (vec[a] / distance);
            for b in 0..3 {
                self.strain[a][b] += weight * (vec[a] * vec[b] / distance);
            }
        }
    }

    /// Distance derivative along `direction`, applied to the summed vectors.
    fn project(
        &self,
        direction: EeqbcDerivativeDirection,
        coordinate_atoms: Option<(usize, usize)>,
    ) -> Real {
        match direction {
            EeqbcDerivativeDirection::Cartesian { atom, cart } => {
                let Some((lhs, rhs)) = coordinate_atoms else {
                    return 0.0;
                };
                if atom == lhs {
                    self.radial[cart]
                } else if atom == rhs {
                    -self.radial[cart]
                } else {
                    0.0
                }
            }
            EeqbcDerivativeDirection::Strain { row, col } => self.strain[row][col],
        }
    }
}

/// Direction-independent lattice sums for one Wigner-Seitz pair image.
#[derive(Debug, Default)]
struct EeqbcResponseImage {
    weight: Real,
    /// Bond-capacity value summed over translations.
    capacity: Real,
    /// d(capacity)/dr weights.
    dcapacity: EeqbcDirectionSums,
    /// Explicit-geometry part of the Coulomb-matrix derivative.
    damat: EeqbcDirectionSums,
    /// Coefficient of d(gamma) in the Coulomb-matrix derivative.
    damat_dgamma: Real,
    curvature: Option<Box<EeqbcResponseImageCurvature>>,
}

#[derive(Debug, Default)]
struct EeqbcResponseImageCurvature {
    amat: Real,
    capacity_rr: [[Real; 3]; 3],
    amat_rr: [[Real; 3]; 3],
    amat_r_gamma: [Real; 3],
    amat_gamma_gamma: Real,
}

fn add_radial_curvature(
    target: &mut [[Real; 3]; 3],
    vector: [Real; 3],
    distance: Real,
    first: Real,
    second: Real,
) {
    let unit = vector.map(|v| v / distance);
    let tangent = first / distance;
    for a in 0..3 {
        for b in 0..3 {
            target[a][b] += (second - tangent) * unit[a] * unit[b] + tangent * Real::from(a == b);
        }
    }
}

/// Everything in the periodic charge-response right-hand side that does not
/// depend on the derivative direction. Building it once per geometry replaces
/// one full pair x translation sweep per Cartesian and strain direction.
struct EeqbcPeriodicResponseGeometry {
    /// Off-diagonal pairs `jat < iat`, indexed by `iat * (iat - 1) / 2 + jat`.
    pairs: Vec<Vec<EeqbcResponseImage>>,
    /// Each atom with its own periodic images.
    selves: Vec<Vec<EeqbcResponseImage>>,
}

impl EeqbcPeriodicResponseGeometry {
    fn pair(&self, iat: usize, jat: usize) -> &[EeqbcResponseImage] {
        &self.pairs[iat * (iat - 1) / 2 + jat]
    }
}

/// Sum the capacity and Coulomb kernels of one pair image over translations.
///
/// The Coulomb sums use the capacity orientation `displacement + t`. The
/// translation set is closed under `t -> -t`, and swapping the coordinate
/// atoms negates `v`, so this equals the original `-displacement + t` sweep.
fn eeqbc_response_image<const SECOND: bool>(
    kbc: Real,
    displacement: [Real; 3],
    translations: &[[Real; 3]],
    vdw_radius: Real,
    capacitance_i: Real,
    capacitance_j: Real,
    gamma: Real,
    weight: Real,
) -> EeqbcResponseImage {
    let prefactor = (capacitance_i * capacitance_j).sqrt();
    let sqrt_pi = std::f64::consts::PI.sqrt();
    let mut image = EeqbcResponseImage {
        weight,
        curvature: SECOND.then(|| Box::new(EeqbcResponseImageCurvature::default())),
        ..EeqbcResponseImage::default()
    };
    for &translation in translations {
        let vec = add_vec(displacement, translation);
        let distance = norm(vec);
        if distance < EEQBC_EPS {
            continue;
        }
        let argument = -kbc * (distance - vdw_radius) / vdw_radius;
        let capacity = 0.5 * prefactor * (1.0 + libm::erf(argument));
        let dc_dr = -prefactor * kbc / (sqrt_pi * vdw_radius) * (-(argument * argument)).exp();

        let screened_argument = gamma * distance;
        let screened_exp = (-(screened_argument * screened_argument)).exp();
        let erf_argument = libm::erf(screened_argument);
        let screened = erf_argument / distance;
        let dscreened_dr = 2.0 * gamma * screened_exp / (sqrt_pi * distance)
            - erf_argument / (distance * distance);
        let dscreened_dgamma = 2.0 * screened_exp / sqrt_pi;

        let damat_dr = -(dc_dr * screened + capacity * dscreened_dr);
        image.capacity += capacity;
        image.dcapacity.add(dc_dr, vec, distance);
        image.damat.add(damat_dr, vec, distance);
        image.damat_dgamma -= capacity * dscreened_dgamma;

        if let Some(curvature) = image.curvature.as_mut() {
            let ddc_dr2 = 2.0 * argument * kbc / vdw_radius * dc_dr;
            let dd_screened_dr2 =
                -2.0 * (gamma.powi(3) * dscreened_dgamma + dscreened_dr / distance);
            let dd_screened_dr_gamma = -2.0 * gamma * gamma * distance * dscreened_dgamma;
            let dd_screened_dgamma2 = -2.0 * gamma * distance * distance * dscreened_dgamma;
            let ddamat_dr2 =
                -(ddc_dr2 * screened + 2.0 * dc_dr * dscreened_dr + capacity * dd_screened_dr2);
            let ddamat_dr_gamma = -(dc_dr * dscreened_dgamma + capacity * dd_screened_dr_gamma);
            curvature.amat -= capacity * screened;
            add_radial_curvature(&mut curvature.capacity_rr, vec, distance, dc_dr, ddc_dr2);
            add_radial_curvature(&mut curvature.amat_rr, vec, distance, damat_dr, ddamat_dr2);
            for (cart, delta) in vec.into_iter().enumerate() {
                curvature.amat_r_gamma[cart] += ddamat_dr_gamma * delta / distance;
            }
            curvature.amat_gamma_gamma -= capacity * dd_screened_dgamma2;
        }
    }
    image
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

/// Fixed `iat` chunks of the EEQBC pair recurrences.
const EEQBC_PAIR_CHUNKS: usize = 128;
/// Atom-pair visits per worker of an EEQBC pair recurrence.
const EEQBC_PAIRS_PER_WORKER: usize = 16_384;

/// Per-element-pair inputs of the EEQBC CN count: the summed covalent radius
/// and its normalization power, plus each atom's normalized Pauling EN.
struct CoordinationPairTable {
    slot: Vec<usize>,
    slots: usize,
    radius: Vec<(Real, Real)>,
    pauling: Vec<Real>,
}

impl CoordinationPairTable {
    fn new(atomic_numbers: &[usize], parameters: &Eeqbc2025Parameters) -> Result<Self> {
        let mut present = atomic_numbers.to_vec();
        present.sort_unstable();
        present.dedup();
        let slots = present.len();
        let slot = atomic_numbers
            .iter()
            .map(|number| present.binary_search(number).expect("present element"))
            .collect();
        let covalent = present
            .iter()
            .map(|&number| Ok(parameters.element(number)?.covalent_radius))
            .collect::<Result<Vec<Real>>>()?;
        let mut radius = Vec::with_capacity(slots * slots);
        for &left in &covalent {
            for &right in &covalent {
                let sum = left + right;
                radius.push((sum, sum.powf(parameters.global.coordination_norm_exp)));
            }
        }
        let pauling = atomic_numbers.iter().map(|&number| eeqbc_normalized_pauling(number)).collect();
        Ok(Self { slot, slots, radius, pauling })
    }

    /// `(R_cov,ij, R_cov,ij^norm_exp)`.
    #[inline]
    fn radius(&self, iat: usize, jat: usize) -> (Real, Real) {
        self.radius[self.slot[iat] * self.slots + self.slot[jat]]
    }

    #[inline]
    fn pauling(&self, atom: usize) -> Real {
        self.pauling[atom]
    }
}

/// EEQBC error-function CN count with `covalent_scale = R_cov^norm_exp`
/// precomputed per element pair.
#[inline]
fn eeqbc_erf_count_scaled(
    distance: Real,
    covalent_radius: Real,
    covalent_scale: Real,
    global: Eeqbc2025GlobalParameters,
) -> Real {
    0.5 * (1.0
        + libm::erf(-global.coordination_steepness * (distance - covalent_radius) / covalent_scale))
}


pub(crate) fn eeqbc_normalized_pauling(atomic_number: usize) -> Real {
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

pub(crate) fn eeqbc_pair_vdw_radius(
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

/// Integer-only periodic topology consumed by the resident direct EEQBC graph.
/// The image lists preserve the exact ordering used by the maintained scalar
/// owner; no Cartesian derivative or solved response is materialized here.
#[cfg(feature = "webgpu")]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Eeqbc2025PeriodicImagesF32 {
    pub(crate) cn_images: Vec<[i32; 4]>,
    pub(crate) direct_images: Vec<[i32; 4]>,
    pub(crate) ws_images: Vec<[i32; 4]>,
}

#[cfg(feature = "webgpu")]
fn integer_images_from_repetitions(repetitions: [usize; 3], origin: bool) -> Result<Vec<[i32; 4]>> {
    let mut images = Vec::new();
    for ix in 0..=repetitions[0] {
        for iy in 0..=repetitions[1] {
            for iz in 0..=repetitions[2] {
                if !origin && ix == 0 && iy == 0 && iz == 0 {
                    continue;
                }
                for &jx in lattice_signs(ix) {
                    for &jy in lattice_signs(iy) {
                        for &jz in lattice_signs(iz) {
                            images.push([
                                i32::try_from(ix).map_err(|_| Error::InvalidInput("EEQBC image x exceeds i32".into()))? * jx,
                                i32::try_from(iy).map_err(|_| Error::InvalidInput("EEQBC image y exceeds i32".into()))? * jy,
                                i32::try_from(iz).map_err(|_| Error::InvalidInput("EEQBC image z exceeds i32".into()))? * jz,
                                0,
                            ]);
                        }
                    }
                }
            }
        }
    }
    Ok(images)
}

#[cfg(feature = "webgpu")]
impl Eeqbc2025Model {
    pub(crate) fn resident_periodic_images_f32(
        &self,
        structure: &Structure,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<Eeqbc2025PeriodicImagesF32> {
        let nat = self.natoms();
        if nat == 0 || structure.natoms != nat || structure.periodic != mctc::io::PeriodicBoundary::Bulk {
            return Err(Error::InvalidInput("resident EEQBC image topology requires nonempty bulk PBC".into()));
        }
        let lattice = crate::xtb::gxtb::model::gxtb_lattice_matrix(structure)?;
        let ws_repetitions = lattice_repetitions(lattice.view(), EEQBC_EPS)?;
        let ws_images = integer_images_from_repetitions(ws_repetitions, true)?;
        let cn_repetitions = lattice_repetitions(
            lattice.view(),
            parameters.global.coordination_cutoff,
        )?;
        let cn_images = integer_images_from_repetitions(cn_repetitions, true)?;
        let axes = [0, 1, 2].map(|axis| lattice_column(lattice.view(), axis));
        let mut corner = 0.0_f64;
        for sign_b in [-1.0, 1.0] {
            for sign_c in [-1.0, 1.0] {
                corner = corner.max(norm(std::array::from_fn(|k|
                    0.5 * (axes[0][k] + sign_b * axes[1][k] + sign_c * axes[2][k]))));
            }
        }
        let shortest_edge = axes.into_iter().map(norm).fold(f64::INFINITY, f64::min);
        let bound = corner.max(shortest_edge + EEQBC_EPS.sqrt());
        let shift = (bound * bound + WIGNER_SEITZ_TOL).sqrt();
        let repetitions = self.capacity_repetitions_for_shift(lattice.view(), parameters, shift)?;
        let direct_images = integer_images_from_repetitions(repetitions, true)?;
        Ok(Eeqbc2025PeriodicImagesF32 {
            cn_images,
            direct_images,
            ws_images,
        })
    }
}

fn wigner_seitz_pairs(trans: &[[Real; 3]], rij: [Real; 3]) -> Vec<usize> {
    // Track the original translation index for every surviving distance:
    // compact positions would point one translation too early whenever the
    // self-image is skipped (every iat == jat pair), handing consumers an
    // asymmetric image set that includes the excluded origin and breaks
    // inversion symmetry of the resulting charges and forces.
    let mut dist = Vec::with_capacity(trans.len());
    let mut orig = Vec::with_capacity(trans.len());
    for (itr, translation) in trans.iter().enumerate() {
        let vec = sub_vec(rij, *translation);
        let r2 = norm2(vec);
        if r2 < EEQBC_EPS {
            continue;
        }
        dist.push(r2);
        orig.push(itr);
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

    let mut pairs = vec![orig[min_index]];
    for (idx, &r2) in dist.iter().enumerate() {
        if idx != min_index && (r2 - min_dist).abs() <= WIGNER_SEITZ_TOL {
            pairs.push(orig[idx]);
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

#[allow(clippy::too_many_arguments)]
fn eeqbc_bond_capacity_dir_derivative(
    kbc: Real,
    displacement: [Real; 3],
    translations: &[[Real; 3]],
    vdw_radius: Real,
    capacitance_i: Real,
    capacitance_j: Real,
    direction: EeqbcDerivativeDirection,
    coordinate_atoms: Option<(usize, usize)>,
) -> Real {
    let prefactor = (capacitance_i * capacitance_j).sqrt();
    let sqrt_pi = std::f64::consts::PI.sqrt();
    let mut derivative = 0.0;
    for &translation in translations {
        let vec = add_vec(displacement, translation);
        let distance = norm(vec);
        if distance < EEQBC_EPS {
            continue;
        }
        let argument = -kbc * (distance - vdw_radius) / vdw_radius;
        let dc_dr = -prefactor * kbc / (sqrt_pi * vdw_radius) * (-(argument * argument)).exp();
        derivative +=
            dc_dr * periodic_distance_derivative(vec, distance, direction, coordinate_atoms);
    }
    derivative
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

#[allow(clippy::too_many_arguments)]
fn periodic_distance_derivative(
    vector: [Real; 3],
    distance: Real,
    direction: EeqbcDerivativeDirection,
    coordinate_atoms: Option<(usize, usize)>,
) -> Real {
    match direction {
        EeqbcDerivativeDirection::Cartesian { atom, cart } => {
            let Some((lhs, rhs)) = coordinate_atoms else {
                return 0.0;
            };
            if atom == lhs {
                vector[cart] / distance
            } else if atom == rhs {
                -vector[cart] / distance
            } else {
                0.0
            }
        }
        EeqbcDerivativeDirection::Strain { row, col } => vector[row] * vector[col] / distance,
    }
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

/// Finite EEQBC2025 system on the sparse capacity graph:
/// `M q + 1 lambda = b`, `1^T q = Q`, with `M_ii = 1 + C_ii (eta_i + sqrt(2/pi)/R_i)`
/// and `M_ij = -C_ij erf(beta r)/r` for neighbor pairs with nonzero capacity.
#[derive(Default)]
struct EeqbcSparseSystem {
    natoms: usize,
    a_diag: Vec<Real>,
    inv_diag: Vec<Real>,
    row_offsets: Vec<usize>,
    col_indices: Vec<usize>,
    a_offdiag: Vec<Real>,
    /// Positive pair capacity `C_ij` of each off-diagonal entry.
    capacities: Vec<Real>,
    /// `C_ii`, the capacity row sums.
    c_diag: Vec<Real>,
    /// `v = M^-1 1`, shared by every constrained solve.
    constraint: Vec<Real>,
    constraint_sum: Real,
}

impl EeqbcSparseSystem {
    fn apply(&self, x: &[Real], out: &mut [Real]) {
        for i in 0..self.natoms {
            let mut acc = self.a_diag[i] * x[i];
            for idx in self.row_offsets[i]..self.row_offsets[i + 1] {
                acc += self.a_offdiag[idx] * x[self.col_indices[idx]];
            }
            out[i] = acc;
        }
    }

    /// Solve the saddle-point system for `q` with one Jacobi-preconditioned
    /// BiCGSTAB solve: `M u = b`, `lambda = (1^T u - Q) / (1^T v)`,
    /// `q = u - lambda v`. `M` is symmetric, so this also solves the
    /// transposed (adjoint) system.
    fn solve_constrained(
        &self,
        rhs: &[Real],
        total: Real,
        tolerance: Real,
        max_iter: usize,
    ) -> Result<Vec<Real>> {
        let u = bicgstab_solve(
            self.natoms,
            &|x: &[Real], out: &mut [Real]| self.apply(x, out),
            &self.inv_diag,
            rhs,
            tolerance,
            max_iter,
        )?;
        let sum_u: Real = u.iter().sum();
        let lambda = (sum_u - total) / self.constraint_sum;
        Ok(u.iter()
            .zip(&self.constraint)
            .map(|(&u, &v)| u - lambda * v)
            .collect())
    }
}

fn solve_eeqbc_lu(amat: &Array2<Real>, xvec: &Array1<Real>) -> Result<Array1<Real>> {
    let (factors, pivots) = lapack::getrf(amat)?;
    let pivots = Array1::from_vec(pivots);
    let rhs = Array2::from_shape_fn((xvec.len(), 1), |(row, _)| xvec[row]);
    Ok(lapack::getrs(&factors, &rhs, &pivots)?.column(0).to_owned())
}

fn bicgstab_solve<F>(
    n: usize,
    apply_a: &F,
    inv_diag: &[Real],
    b: &[Real],
    tolerance: Real,
    max_iter: usize,
) -> Result<Vec<Real>>
where
    F: Fn(&[Real], &mut [Real]),
{
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let r_hat = r.clone();
    let b_norm = b.iter().map(|&v| v * v).sum::<Real>().sqrt().max(1.0);
    let tol = tolerance.max(1.0e-14) * b_norm;
    if r.iter().map(|&v| v * v).sum::<Real>().sqrt() <= tol {
        return Ok(x);
    }

    let mut rho_prev = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut v = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut p_hat = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut s_hat = vec![0.0; n];
    let mut t = vec![0.0; n];

    for _iter in 0..max_iter.max(1) {
        let rho: Real = r_hat.iter().zip(r.iter()).map(|(&rh, &ri)| rh * ri).sum();
        if rho.abs() <= 1.0e-30 {
            break;
        }
        let beta = (rho / rho_prev) * (alpha / omega);
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
            p_hat[i] = inv_diag[i] * p[i];
        }
        apply_a(&p_hat, &mut v);
        let rhat_v: Real = r_hat.iter().zip(v.iter()).map(|(&rh, &vi)| rh * vi).sum();
        if rhat_v.abs() <= 1.0e-30 {
            break;
        }
        alpha = rho / rhat_v;
        let mut s_norm2 = 0.0;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
            s_norm2 += s[i] * s[i];
        }
        if s_norm2.sqrt() <= tol {
            for i in 0..n {
                x[i] += alpha * p_hat[i];
            }
            return Ok(x);
        }
        for i in 0..n {
            s_hat[i] = inv_diag[i] * s[i];
        }
        apply_a(&s_hat, &mut t);
        let tt: Real = t.iter().map(|&ti| ti * ti).sum();
        if tt <= 1.0e-30 {
            break;
        }
        let ts: Real = t.iter().zip(s.iter()).map(|(&ti, &si)| ti * si).sum();
        omega = ts / tt;
        let mut r_norm2 = 0.0;
        for i in 0..n {
            x[i] += alpha * p_hat[i] + omega * s_hat[i];
            r[i] = s[i] - omega * t[i];
            r_norm2 += r[i] * r[i];
        }
        if r_norm2.sqrt() <= tol || omega.abs() <= 1.0e-30 {
            return Ok(x);
        }
        rho_prev = rho;
    }

    Err(Error::Numerical(
        "EEQBC2025 BiCGSTAB solver did not converge within max_iter".to_string(),
    ))
}

