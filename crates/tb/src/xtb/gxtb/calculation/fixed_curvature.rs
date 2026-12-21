//! Fixed-AO-density energy curvature. The derivatives act on
//! the same moving AO metric as the occupied-space and CP-SCF contributions.

use super::*;
use crate::multicharge::eeqbc2025::{Eeqbc2025PeriodicSolveInput, Eeqbc2025SolveInput};
use crate::repulsion::gxtb::{repulsion_response_with_pairs, GxtbRepulsionChargeLaw};
use crate::electronic::integrals::{MullikenProjectionCache, SparseIntegralKernelCache};
use crate::scf::dense_fock::DenseFockInput;
use crate::scf::fock::{
    add_scc_fock_tangent, build_final_fock_matrices_from_scratch_integrals_cached,
    prepare_shell_potential_for_fock,
};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::acp::{AcpModel, AcpNuclearResponse, AcpParameters};
use crate::xtb::gxtb::{
    charge::*,
    exchange::{Fock, NuclearExchange},
    model::{
        gxtb_h0_shell_selfenergy_from_internal_cn,
        gxtb_internal_coordination_numbers_with_derivatives, gxtb_internal_erf_count,
        gxtb_internal_erf_count_derivative, INTERNAL_CN_CUTOFF, INTERNAL_CN_KCN,
    },
    multipole::Electrostatics,
    multipole::electrostatics::MultipoleNuclearResponse,
    orbital_response::NuclearEnergyTerm,
    response::nuclear::LocalFockTangents,
    spin::Polarization,
    Model, PreparedSystem,
};
use crate::xtb::gxtb_xtb_param_data::{CN_RCOV, TB4_KSHELL_GLOBAL};
use crate::xtb::h0::gxtb_eht_cartesian_curvature;
use crate::xtb::qvszp::{
    contracted_descriptor_response, first_descriptor_response, metric_and_populations,
    nuclear_shells, AtomicChargeDerivatives, MetricTangents, MolecularBasisDerivatives,
    NuclearDescriptorResponse, NuclearMetricResponse,
};
use mctc::hyperdual::HyperDual as Jet;
use mctc::io::PeriodicBoundary;
use mctc::lattice::lattice_array;
use ndarray::{Array1, ArrayView1, ArrayView2};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(in crate::xtb::gxtb) struct NuclearBasisTangents {
    prepared: Arc<PreparedSystem>,
    sparse_cache: SparseIntegralKernelCache,
    eht: LocalFockTangents<5>,
    acp: AcpNuclearResponse,
    multipole: MultipoleNuclearResponse,
    cn_first: Array2<Real>,
    h0_first: Array2<Real>,
}

pub(in crate::xtb::gxtb) struct InteractionCurvature {
    pub(in crate::xtb::gxtb) kernel: Array2<Real>,
    pub(in crate::xtb::gxtb) mixed: Array2<Real>,
    pub(in crate::xtb::gxtb) fixed: Option<NuclearEnergyTerm>,
}

pub(in crate::xtb::gxtb) struct NuclearPotentialResponse<'a> {
    core: &'a NuclearBasisTangents,
    charge: &'a NuclearChargePotentials,
    projection: MullikenProjectionCache,
    state: ElectronicState,
    scratch: ScfPotentialScratch,
}

impl NuclearPotentialResponse<'_> {
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(in crate::xtb::gxtb) fn device_channels(&self) -> Vec<&Array2<Real>> {
        self.charge.kernel.iter()
            .chain(std::iter::once(self.core.multipole.density_kernel()))
            .collect()
    }

    /// Transpose of the Mulliken projection for one shell or moment.
    /// Reuse the integral cache's component ordering and spin conventions.
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(in crate::xtb::gxtb) fn device_field<const N: usize>(
        &self,
        structure: &Structure,
        index: usize,
    ) -> [Array2<Real>; N] {
        let basis = &self.core.prepared.acp_basis;
        let mut potential = ScfPotentialScratch::new(structure, basis, N);
        if index < N * basis.nsh {
            potential.vsh[[index % basis.nsh, index / basis.nsh]] = 1.;
        } else {
            let mut unit = Array1::zeros(self.core.multipole.density_kernel().nrows());
            unit[index - N * basis.nsh] = 1.;
            self.core.multipole.write_density_potential(unit.view(), &mut potential);
        }
        prepare_shell_potential_for_fock(&mut potential, basis, structure);
        let mut field = std::array::from_fn(|_| Array2::zeros((basis.nao, basis.nao)));
        self.add_fock(&mut field, Some(&potential));
        field
    }

    /// Prepare the fixed-geometry SCC tangent in shell and moment coordinates.
    pub(in crate::xtb::gxtb) fn prepare<const N: usize>(
        &mut self,
        structure: &Structure,
        density: &[Array2<Real>; N],
    ) {
        let prepared = &self.core.prepared;
        let basis = &prepared.acp_basis;
        self.project_density(density);
        self.scratch.reset();
        for (channel, kernel) in self.charge.kernel.iter().enumerate() {
            let mut shell = self.scratch.vsh.column_mut(channel);
            shell.assign(&kernel.dot(&self.state.qsh[channel]));
        }
        self.core.multipole.apply_density_kernel(&self.state, &mut self.scratch);
        prepare_shell_potential_for_fock(&mut self.scratch, basis, structure);
    }

    fn project_density(&mut self, density: &[Array2<Real>]) {
        self.state.refresh_mulliken_channels_for_density(
            &self.core.prepared.scf_integrals, &self.core.sparse_cache, &self.projection, density,
        );
    }

    /// Apply the shell and moment kernels to all density sources in a panel.
    pub(in crate::xtb::gxtb) fn prepare_panel<const N: usize>(
        &mut self,
        structure: &Structure,
        densities: &[[Array2<Real>; N]],
    ) -> Result<Vec<(ScfPotentialScratch, Array1<Real>)>> {
        let prepared = &self.core.prepared;
        let basis = &prepared.acp_basis;
        let moments = &self.core.multipole;
        let width = densities.len();
        let mut sources = Array2::zeros((moments.density_kernel().ncols(), width));
        let mut charge: [_; N] =
            std::array::from_fn(|_| Array2::zeros((basis.nsh, width)));
        for (column, density) in densities.iter().enumerate() {
            self.project_density(density);
            for (target, q) in charge.iter_mut().zip(&self.state.qsh) {
                target.column_mut(column).assign(q);
            }
            moments.write_density_sources(&self.state, sources.column_mut(column));
        }
        let multiply = |left: &Array2<Real>, right: &Array2<Real>| {
            algebra::blas::gemm_views(left.view(), right.view())
                .map_err(|error| Error::Linalg(error.to_string()))
        };
        let moment_response = multiply(moments.density_kernel(), &sources)?;
        let shell_response = self.charge.kernel.iter().zip(&charge)
            .map(|(kernel, q)| multiply(kernel, q))
            .collect::<Result<Vec<_>>>()?;
        Ok((0..width).map(|column| {
            let mut potential = ScfPotentialScratch::new(structure, basis, N);
            for (channel, response) in shell_response.iter().enumerate() {
                potential.vsh.column_mut(channel).assign(&response.column(column));
            }
            moments.write_density_potential(moment_response.column(column), &mut potential);
            prepare_shell_potential_for_fock(&mut potential, basis, structure);
            (potential, charge[0].column(column).to_owned())
        }).collect())
    }

    pub(in crate::xtb::gxtb) fn add_fock(
        &self,
        fock: &mut [Array2<Real>],
        panel_potential: Option<&ScfPotentialScratch>,
    ) {
        let prepared = &self.core.prepared;
        add_scc_fock_tangent(
            fock, panel_potential.unwrap_or(&self.scratch), &prepared.acp_basis,
            &prepared.scf_integrals,
        );
    }

    pub(in crate::xtb::gxtb) fn shell_charge_change(&self) -> ArrayView1<'_, Real> {
        self.state.qsh[0].view()
    }

    pub(in crate::xtb::gxtb) fn shell_field(&self) -> &Array2<Real> {
        &self.scratch.vsh
    }

    /// Apply the transpose of the explicit non-exchange Fock derivative.
    /// Add its overlap weight to the metric part before contracting that map.
    pub(in crate::xtb::gxtb) fn contract(
        &self,
        spin_density: &[Array2<Real>],
        normal_first: &Array2<Real>,
        overlap_weight: &mut Array2<Real>,
    ) -> Result<Array1<Real>> {
        let basis = &self.core.prepared.acp_basis;
        let density = match spin_density {
            [p] => std::borrow::Cow::Borrowed(p),
            [pa, pb] => std::borrow::Cow::Owned(pa + pb),
            _ => unreachable!("one or two nuclear response spin channels"),
        };
        let mut result = self.core.acp.contract(density.view(), normal_first, &self.core.cn_first)?;
        let eht = self.core.eht.contract(density.view());
        let moments = self.core.multipole.anisotropy_integrals.contract(density.view())
            + self.core.multipole.aes_integrals.contract(density.view());
        for (x, value) in result.iter_mut().enumerate() {
            *value += eht[[x / 3, x % 3]] + moments[[x / 3, x % 3]];
        }
        result += &self.core.cn_first.t().dot(&eht.column(3));
        result += &self.core.h0_first.t().dot(&eht.column(4));
        result += &normal_first.t().dot(&moments.column(3));
        result += &self.core.multipole.contract_moment_potential(&self.state);
        for (first, dq) in self.charge.first.iter().zip(&self.state.qsh) {
            result += &first.t().dot(dq);
        }
        for ((i, j), weight) in overlap_weight.indexed_iter_mut() {
            let (a, b) = (basis.ao2sh[i], basis.ao2sh[j]);
            *weight -= 0.5 * density[[i, j]] * (self.charge.base[0][a] + self.charge.base[0][b]);
            if let [pa, pb] = spin_density {
                *weight -= 0.5 * (pa[[i, j]] - pb[[i, j]])
                    * (self.charge.base[1][a] + self.charge.base[1][b]);
            }
        }
        Ok(result)
    }
}

impl NuclearBasisTangents {
    pub(in crate::xtb::gxtb) fn take_dipole_derivatives(&mut self) -> Array2<Real> {
        std::mem::take(&mut self.multipole.dipole_derivatives)
    }

    pub(in crate::xtb::gxtb) fn potential_response<'a>(
        &'a self,
        structure: &Structure,
        charge: &'a NuclearChargePotentials,
        nspin: usize,
    ) -> NuclearPotentialResponse<'a> {
        let basis = &self.prepared.acp_basis;
        let state = moment_buffers(basis, structure.natoms, nspin);
        NuclearPotentialResponse {
            core: self,
            charge,
            projection: MullikenProjectionCache::from_basis(basis, basis.nsh, structure.natoms),
            state,
            scratch: ScfPotentialScratch::new(structure, basis, nspin),
        }
    }

    pub(in crate::xtb::gxtb) fn direction(
        &self,
        structure: &Structure,
        normal_first: &Array2<Real>,
        charge: &NuclearChargePotentials,
        overlap_x: &Array2<Real>,
        x: usize,
    ) -> Result<Vec<Array2<Real>>> {
        let (atom, axis) = (x / 3, x % 3);
        let mut h0 = self.acp.direction(x, normal_first, &self.cn_first)?;
        self.eht.write(&mut h0, atom, axis, 1.0);
        self.multipole.anisotropy_integrals.write(&mut h0, atom, axis, 1.0);
        self.multipole.aes_integrals.write(&mut h0, atom, axis, 1.0);
        let basis = &self.prepared.acp_basis;
        let integrals = &self.prepared.scf_integrals;
        let nspin = charge.base.len();
        let mut potential = ScfPotentialScratch::new(structure, basis, nspin);
        for i in 0..structure.natoms {
            self.eht.write(&mut h0, i, 3, self.cn_first[[i, x]]);
            self.eht.write(&mut h0, i, 4, self.h0_first[[i, x]]);
            self.multipole.anisotropy_integrals.write(&mut h0, i, 3, normal_first[[i, x]]);
            self.multipole.aes_integrals.write(&mut h0, i, 3, normal_first[[i, x]]);
        }
        self.multipole.write_moment_potential(x, &mut potential);
        for (s, v) in charge.first.iter().enumerate() {
            potential.vsh.column_mut(s).assign(&v.column(x));
        }
        let overlap_potential = |mu, nu, channel: usize| {
            -0.5 * overlap_x[[mu, nu]] * (charge.base[channel][basis.ao2sh[mu]]
                + charge.base[channel][basis.ao2sh[nu]])
        };
        for ((mu, nu), value) in h0.indexed_iter_mut() {
            *value += overlap_potential(mu, nu, 0);
        }
        let mut result = build_final_fock_matrices_from_scratch_integrals_cached(
            nspin, &h0, &integrals.overlap, &potential, basis, integrals, &self.sparse_cache,
        )?;
        if nspin == 2 {
            for (s, matrix) in result.iter_mut().enumerate() {
                let sign = if s == 0 { 1.0 } else { -1.0 };
                for ((mu, nu), value) in matrix.indexed_iter_mut() {
                    *value += sign * overlap_potential(mu, nu, 1);
                }
            }
        }
        Ok(result)
    }
}

pub(super) fn moment_buffers(basis: &BasisSet, nat: usize, nspin: usize) -> ElectronicState {
    let mut state = ElectronicState::default();
    state.nspin = nspin;
    state.n0at.resize(nat, 0.0);
    state.n0sh.clear();
    state.qat = vec![Array1::zeros(nat); nspin];
    state.qsh = vec![Array1::zeros(basis.nsh); nspin];
    state.dpat = vec![Array2::zeros((3, nat)); nspin];
    state.qpat = vec![Array2::zeros((6, nat)); nspin];
    state.shell_to_atom.clone_from(&basis.sh2at);
    state
}

/// Generalized weights of the field-pair interaction energy at fixed AO density.
pub(in crate::xtb::gxtb) struct RamanWeights {
    pub(in crate::xtb::gxtb) states: [ElectronicState; 3],
    pub(in crate::xtb::gxtb) shell: Array2<Real>,
    pub(in crate::xtb::gxtb) cartesian: Array2<Real>,
}

pub(in crate::xtb::gxtb) const RAMAN_PAIRS: [(usize, usize); 6] =
    [(0,0), (0,1), (0,2), (1,1), (1,2), (2,2)];

impl GxtbCalculation {
    pub(in crate::xtb::gxtb) fn add_raman_interaction_weights(
        &self, cache: &mut crate::container::ContainerCache, weights: &mut RamanWeights,
    ) -> Result<()> {
        if self.has_interactions() {
            let structure = self.system.prepared_structure();
            for a in 0..3 {
                let change = self.system.interactions.quadratic_charge_geometry_response(
                    structure, cache, &weights.states[a])?.ok_or_else(|| Error::UnsupportedProperty(
                        "Raman requires the geometry derivative of the interaction charge kernel".into()))?;
                for (lane,(_,b)) in RAMAN_PAIRS.into_iter().enumerate().filter(|(_,p)| p.0==a) {
                    weights.cartesian.column_mut(lane).scaled_add(1.0,&change.dot(&weights.states[b].qat[0]));
                }
            }
        }
        Ok(())
    }

    pub(in crate::xtb::gxtb) fn raman_weights<const N: usize>(&self, densities: [[Array2<Real>; N]; 3]) -> Result<RamanWeights> {
        let structure = self.system.prepared_structure();
        let prepared = self.response_geometry()?;
        let basis = &prepared.acp_basis;
        let sparse = SparseIntegralKernelCache::from_integrals(&prepared.scf_integrals);
        let projection = MullikenProjectionCache::from_basis(basis, basis.nsh, structure.natoms);
        let states = densities.map(|p| {
            let mut state = moment_buffers(basis, structure.natoms, N);
            state.refresh_mulliken_channels_for_density(&prepared.scf_integrals, &sparse, &projection, &p);
            state.density = Vec::from(p);
            state
        });
        Ok(RamanWeights { states, shell: Array2::zeros((basis.nsh,6)),
            cartesian: Array2::zeros((3 * structure.natoms,6)) })
    }
}

struct Shell {
    chemical_potential: [f64; 3],
    reference_charge: f64,
    quartic: f64,
}

// Both local shell parameters are affine in sqrt(CN + epsilon).
fn cn_derivatives(value: Option<f64>, slope: Option<f64>, cn: f64, eps: f64) -> Result<[f64; 3]> {
    let (v, f) = value
        .zip(slope)
        .ok_or_else(|| Error::InvalidInput("missing shell charge parameters".into()))?;
    Ok([v, f, -0.5 * f / (cn + eps)])
}

const TERMS: [&str; 3] = ["tb1", "tb4", "spin"];

pub(in crate::xtb::gxtb) struct NuclearChargePotentials {
    base: Vec<Array1<Real>>,
    first: Vec<Array2<Real>>,
    kernel: Vec<Array2<Real>>,
}

impl NuclearChargePotentials {
    pub(in crate::xtb::gxtb) fn shell_kernels(&self) -> &[Array2<Real>] {
        &self.kernel
    }

    fn add_atomic(&mut self, basis: &BasisSet, base: ArrayView1<'_, Real>, first: ArrayView2<'_, Real>) {
        for (s, &atom) in basis.sh2at.iter().enumerate() {
            self.base[0][s] += base[atom];
            self.first[0].row_mut(s).scaled_add(1.0, &first.row(atom));
        }
    }

    fn add_atomic_kernel(&mut self, basis: &BasisSet, kernel: &Array2<Real>) {
        for ((s, t), value) in self.kernel[0].indexed_iter_mut() {
            *value += kernel[[basis.sh2at[s], basis.sh2at[t]]];
        }
    }
}

fn internal_cn_radial_derivatives(r: Real, rc: Real) -> [Real; 3] {
    let first = gxtb_internal_erf_count_derivative(r, rc);
    [
        gxtb_internal_erf_count(r, rc),
        first,
        -2.0 * (INTERNAL_CN_KCN / rc).powi(2) * (r - rc) * first,
    ]
}

fn add_internal_cn_curvature(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    terms: &mut [(&mut Array2<Real>, &Array1<Real>)],
) -> Result<()> {
    internal_cn_pair_curvature(structure, translations, |i, j, block| {
        for (hessian, adjoint) in terms.iter_mut() {
            let weight = adjoint[i] + adjoint[j];
            add_pair_curvature(hessian.view_mut(), i, j, block, weight);
        }
    })
}

fn add_pair_curvature(
    mut hessian: ndarray::ArrayViewMut2<'_, Real>,
    i: usize,
    j: usize,
    block: [[Real; 3]; 3],
    weight: Real,
) {
    for a in 0..3 {
        for b in 0..3 {
            let v = weight * block[a][b];
            hessian[[3 * i + a, 3 * i + b]] += v;
            hessian[[3 * j + a, 3 * j + b]] += v;
            hessian[[3 * i + a, 3 * j + b]] -= v;
            hessian[[3 * j + a, 3 * i + b]] -= v;
        }
    }
}

fn internal_cn_pair_curvature(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    mut emit: impl FnMut(usize, usize, [[Real; 3]; 3]),
) -> Result<()> {
    let central = Array2::zeros((1, 3));
    let translations = if translations.nrows() == 0 {
        central.view()
    } else {
        translations
    };
    let cutoff2 = INTERNAL_CN_CUTOFF * INTERNAL_CN_CUTOFF;
    for (i, &zi) in structure.elements.iter().enumerate() {
        for (j, &zj) in structure.elements[..i].iter().enumerate() {
            let delta = structure.positions[i] - structure.positions[j];
            let rc =
                CN_RCOV[zi.atomic_number() as usize - 1] + CN_RCOV[zj.atomic_number() as usize - 1];
            for image in translations.rows() {
                let vector = delta - nalgebra::Vector3::new(image[0], image[1], image[2]);
                let r2 = vector.norm_squared();
                if r2 == cutoff2 || r2 == 1.0e-12 {
                    return Err(Error::InvalidInput(
                        "internal CN curvature is undefined at the cutoff".into(),
                    ));
                }
                if r2 > cutoff2 || r2 < 1.0e-12 {
                    continue;
                }
                let r = r2.sqrt();
                let [_, first, second] = internal_cn_radial_derivatives(r, rc);
                let unit = vector / r;
                let tangent = first / r;
                let block = std::array::from_fn(|a| {
                    std::array::from_fn(|b| {
                        (second - tangent) * unit[a] * unit[b] + tangent * Real::from(a == b)
                    })
                });
                emit(i, j, block);
            }
        }
    }
    Ok(())
}

impl GxtbCalculation {
    /// Report support for the analytical Hessian at the configured geometry.
    pub fn supports_nuclear_hessian(&self, options: &ScfOptions) -> bool {
        (self.cpu_nuclear_response() || self.resident_nuclear_response_enabled() || self.supports_gamma_nuclear_response())
            && (!self.has_interactions()
                || (self.structure().periodic == PeriodicBoundary::None
                    && self.system.interactions.supports_fixed_charge_curvature()))
            && !self.has_solvation()
            && self.system.dispersion_kind() == crate::disp::DispersionKind::D4
            && options
                .external_electric_field
                .is_none_or(|field| field == [0.; 3])
    }

    pub(in crate::xtb::gxtb) fn resident_nuclear_response_enabled(&self) -> bool {
        cfg!(all(feature = "webgpu", not(target_arch = "wasm32")))
            && self.periodic.is_none()
            && self.structure().periodic == PeriodicBoundary::None
            && self.method.execution().scf.uses_resident_scf()
    }

    // Device preparations omit host integral and ACP blocks. Reuse the
    // geometry cache validated against the accepted device overlap.
    fn response_geometry(&self) -> Result<std::sync::Arc<PreparedSystem>> {
        let structure = self.system.prepared_structure();
        let prepared = self.system.prepared_components(structure, super::super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("missing nuclear response geometry".into()))?;
        if prepared.scf_integrals.overlap.is_empty() {
            let model = self.method.model_for_structure(structure)?;
            return Ok(self.density_component_geometry(&model)?.clone());
        }
        Ok(prepared)
    }

    fn supports_gamma_nuclear_response(&self) -> bool {
        use crate::xtb::gxtb::scf::IterationPolicy;
        let structure = self.structure();
        structure.periodic == PeriodicBoundary::Bulk
            && self.periodic.is_none()
            && self.method.execution().scf == IterationPolicy::CpuF64
    }

    pub(in crate::xtb::gxtb) fn interaction_curvature(&mut self, hessian_requested: bool) -> Result<Option<InteractionCurvature>> {
        if !self.has_interactions() {
            return Ok(None);
        }
        let structure = self.system.prepared_structure();
        let state = self.state.get().ok_or_else(|| Error::Numerical("missing converged g-xTB interaction state".into()))?;
        let interactions = &self.system.interactions;
        let cache = self.work.interaction_cache_mut();
        let kernel = interactions.quadratic_charge_kernel(structure, cache)?
            .ok_or_else(|| Error::UnsupportedProperty("interaction charge kernel".into()))?;
        let (mixed, fixed) = if hessian_requested {
            let term = interactions.fixed_charge_curvature(structure, cache, state)?;
            (term.mixed, Some(NuclearEnergyTerm {
                energy: term.energy, gradient: term.gradient, hessian: term.hessian,
            }))
        } else {
            let mixed = interactions.quadratic_charge_geometry_response(structure, cache, state)?
                .ok_or_else(|| Error::UnsupportedProperty("interaction charge-potential derivative".into()))?;
            (mixed, None)
        };
        Ok(Some(InteractionCurvature { kernel, mixed, fixed }))
    }

    pub(in crate::xtb::gxtb) fn response_charge_kernel(
        &self,
        cache: &mut crate::container::ContainerCache,
    ) -> Result<Option<Array2<Real>>> {
        crate::xtb::singlepoint::prepare_quadratic_interaction_kernel(
            self.system.prepared_structure(), &self.system, cache,
        )
    }

    fn response_exchange_owner(&self, model: &Model, prepared: &PreparedSystem) -> Result<Fock> {
        let structure = self.system.prepared_structure();
        model.mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
            structure,
            &prepared.acp_basis,
            &prepared.state,
        )
    }

    pub(in crate::xtb::gxtb) fn field_exchange(
        &self,
    ) -> Result<(Fock, crate::xtb::gxtb::exchange::ElectronicExchange)> {
        let structure = self.system.prepared_structure();
        let prepared = self
            .system
            .prepared_components(structure, super::super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("missing electric response geometry".into()))?;
        let model = self.method.model_for_structure(structure)?;
        let mut owner = self.response_exchange_owner(&model, &prepared)?;
        let electronic = owner.electronic_exchange(self.exchange_input()?)?;
        Ok((owner, electronic))
    }

    pub(in crate::xtb::gxtb) fn exchange_input(&self) -> Result<DenseFockInput<'_>> {
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing accepted density".into()))?;
        Ok(DenseFockInput {
            structure: self.system.prepared_structure(),
            basis: self.basis(),
            overlap: self.overlap()?,
            density: &state.density,
            nspin: state.nspin,
            charge_shell_charges: Some(state.qsh[0].view()),
        })
    }

    pub(in crate::xtb::gxtb) fn nuclear_metric_response(
        &self,
        weights: &Array2<Real>,
        interaction: Option<InteractionCurvature>,
        raman: Option<&mut RamanWeights>,
        hessian_requested: bool,
        sites: &[algebra::orbit::SiteImage<'_>],
    ) -> Result<(
        NuclearMetricResponse,
        BTreeMap<&'static str, NuclearEnergyTerm>,
        NuclearChargePotentials,
        NuclearDescriptorResponse,
    )> {
        let structure = self.system.prepared_structure();
        let prepared = self.response_geometry()?;
        let model = self.method.model_for_structure(structure)?;
        if model.eeqbc_fragment_spec().is_some() {
            let property = if structure.periodic == PeriodicBoundary::Bulk {
                "periodic fragment-constrained EEQBC basis curvature"
            } else {
                "fragment-constrained EEQBC basis curvature"
            };
            return Err(Error::UnsupportedProperty(property.into()));
        }
        let eeq = model.eeqbc2025();
        let parameters = model.eeqbc2025_parameters();
        let translations = prepared.state.translations();
        let [mut normal, mut h0] = if structure.periodic == PeriodicBoundary::Bulk {
            let lattice = lattice_array(structure.lattice.as_ref().ok_or_else(|| {
                Error::InvalidInput("fixed-lattice nuclear response requires a lattice".into())
            })?);
            let input = Eeqbc2025PeriodicSolveInput {
                positions: prepared.state.positions(), lattice: lattice.view(), periodic: [true; 3],
                external_potential: None, total_charge: structure.total_charge,
            };
            if hessian_requested {
                contracted_descriptor_response(structure, translations, eeq.periodic_charge_curvature(input, parameters)?)?
            } else {
                let q = eeq.solve_charges_periodic_with_derivatives(input, parameters, &mut eeq.new_cache())?;
                first_descriptor_response(structure, translations, q)?
            }
        } else {
            let input = Eeqbc2025SolveInput {
                positions: prepared.state.positions(), translations, external_potential: None,
                total_charge: structure.total_charge,
            };
            if hessian_requested {
                contracted_descriptor_response(structure, translations, eeq.molecular_charge_curvature(input, parameters)?)?
            } else {
                let q = eeq.solve_charges_with_derivatives(input, parameters, &mut eeq.new_cache())?;
                first_descriptor_response(structure, translations, q)?
            }
        };
        // The EEQBC value is a scalar on each site. Its Cartesian Jacobian
        // remains directional because a displacement can break the site symmetry.
        for descriptor in [&mut normal, &mut h0] {
            let mut sums = vec![(0., 0usize); sites.len()];
            for (site, &value) in sites.iter().zip(&descriptor.effective) {
                let entry = &mut sums[site.representative];
                entry.0 += value;
                entry.1 += 1;
            }
            for (site, value) in sites.iter().zip(&mut descriptor.effective) {
                let (sum, count) = sums[site.representative];
                *value = sum / count as f64;
            }
        }
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing g-xTB nuclear response density".into()))?;
        let channels = match state.density.as_slice() {
            [p] => std::borrow::Cow::Borrowed(std::slice::from_ref(p)),
            [pa, pb] => std::borrow::Cow::Owned(vec![pa + pb, pa - pb]),
            _ => {
                return Err(Error::InvalidInput(
                    "invalid nuclear response density channels".into(),
                ))
            }
        };
        let metric = metric_and_populations(
            structure,
            &prepared.acp_basis,
            &normal,
            false,
            weights,
            &channels,
            hessian_requested,
        )?;
        let (mut terms, mut potential) = charge_energy_terms(
            &model,
            structure,
            &prepared,
            state,
            &channels,
            &metric,
            raman,
            hessian_requested,
        )?;
        if let Some(InteractionCurvature { kernel, mixed, fixed }) = interaction {
            let dq = &metric.charge_derivatives.first;
            let base = kernel.dot(&state.qat[0]);
            let response = kernel.dot(dq);
            if let Some(mut term) = fixed {
                let cross = mixed.dot(dq);
                term.hessian += &dq.t().dot(&response);
                term.hessian += &cross;
                term.hessian += &cross.t();
                metric.first.add_atomic_curvature(
                    &prepared.acp_basis, base.view(), &metric.basis_derivatives.descriptors,
                    &mut term.hessian,
                )?;
                term.gradient += &dq.t().dot(&base);
                terms.insert("interactions", term);
            }
            potential.add_atomic(&prepared.acp_basis, base.view(), (&response + &mixed.t()).view());
            potential.add_atomic_kernel(&prepared.acp_basis, &kernel);
        }
        Ok((metric, terms, potential, h0))
    }

    pub(in crate::xtb::gxtb) fn add_basis_curvatures(
        &self,
        moving_basis: &MolecularBasisDerivatives,
        charges: &AtomicChargeDerivatives,
        overlap_first: &MetricTangents,
        h0_descriptors: NuclearDescriptorResponse,
        potential: &mut NuclearChargePotentials,
        terms: &mut BTreeMap<&'static str, NuclearEnergyTerm>,
        mut raman: Option<&mut RamanWeights>,
        hessian_requested: bool,
        sites: &[algebra::orbit::SiteImage<'_>],
    ) -> Result<(Fock, NuclearExchange, NuclearBasisTangents)> {
        let structure = self.system.prepared_structure();
        let prepared = self.response_geometry()?;
        let acp = AcpModel::new(AcpParameters::from_gxtb_tables())?;
        let source = prepared
            .acp_source
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("missing prepared g-xTB ACP source".into()))?;
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing g-xTB ACP density".into()))?;
        let density = match state.density.as_slice() {
            [p] => std::borrow::Cow::Borrowed(p),
            [pa, pb] => std::borrow::Cow::Owned(pa + pb),
            _ => return Err(Error::InvalidInput("invalid ACP density channels".into())),
        };
        let cn_first;
        let derivatives = if let Some(bundle) = &prepared.internal_coordination_derivatives {
            bundle.cartesian_derivatives()
        } else {
            (_, cn_first, _) = gxtb_internal_coordination_numbers_with_derivatives(
                structure,
                prepared.state.translations(),
            )?;
            cn_first.view()
        };
        let (mut acp, acp_cn, acp_tangents) = acp.fixed_density_curvature(
            structure,
            &prepared.acp_basis,
            source,
            density.view(),
            moving_basis,
            derivatives,
            hessian_requested,
        )?;
        let model = self.method.model_for_structure(structure)?;
        let basis = &prepared.acp_basis;
        let mut exchange_owner = self.response_exchange_owner(&model,&prepared)?;
        let (exchange, exchange_response) = exchange_owner.fixed_density_curvature(
            DenseFockInput {
                structure,
                basis,
                overlap: self.overlap()?,
                density: &state.density,
                nspin: state.density.len(),
                charge_shell_charges: Some(state.qsh[0].view()),
            },
            moving_basis,
            overlap_first,
            hessian_requested,
            sites,
        )?;
        if hessian_requested { terms.insert("combined_exchange", exchange); }
        let h0_basis = &prepared.h0_basis;
        let h0_basis_response = MolecularBasisDerivatives {
            shells: nuclear_shells(structure, h0_basis, &h0_descriptors.effective, true, hessian_requested)?,
            descriptors: h0_descriptors,
        };
        let h0 = CoreHamiltonian::new_gxtb(structure, h0_basis)?;
        let levels =
            gxtb_h0_shell_selfenergy_from_internal_cn(&h0, h0_basis, structure, &prepared.state)?;
        let integral_cutoff = if structure.periodic == mctc::io::PeriodicBoundary::None {
            h0_basis.realspace_cutoff(None)
        } else {
            basis.realspace_cutoff(None)
        };
        let (mut eht, eht_cn, eht_tangents) = gxtb_eht_cartesian_curvature(
            &h0,
            structure,
            h0_basis,
            &h0_basis_response,
            density.view(),
            derivatives,
            &levels,
            integral_cutoff,
            hessian_requested,
        )?;
        let cn = prepared.state.coordination_numbers().internal();
        let aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(structure, cn)?;
        let charge_curvature = |weights: ArrayView1<'_, Real>, target: &mut Array2<Real>| {
            if !hessian_requested {return Ok(());}
            overlap_first.add_atomic_curvature(basis, weights, &moving_basis.descriptors, target)
        };
        let ([mut aes, h1], aes_cn, multipole) = aes.multipole_curvatures(
            structure,
            &prepared.acp_basis,
            density.view(),
            state,
            moving_basis,
            charges,
            charge_curvature,
            cn,
            derivatives,
            raman.as_deref_mut(),
            hessian_requested,
        )?;
        potential.add_atomic(basis, multipole.atomic_base(), multipole.atomic_first());
        let rep = model.repulsion();
        let mut raman_cn = raman.as_ref().map(|_| Array2::zeros((structure.natoms,6)));
        let (mut repulsion, rep_potential, rep_first, rep_kernel) = repulsion_response_with_pairs(
            prepared.state.positions(),
            prepared.state.translations(),
            model.element_ids(),
            model.atomic_numbers(),
            cn,
            derivatives,
            state.qat[0].as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB repulsion curvature requires contiguous charges".into())
            })?,
            charges.first.view(),
            &rep.element.rep_alpha,
            &rep.element.rep_cn,
            GxtbRepulsionChargeLaw::linear(&rep.element.rep_zeff, &rep.element.rep_q),
            &rep.parameters,
            hessian_requested,
            |weights, target| charge_curvature(weights, target)
                .map_err(|error| mctc::Error::Numerical(error.to_string())),
            |i,j,unit,kernel,first| {
                if let Some(w) = raman.as_deref_mut() {
                    let [zi,zj] = [i,j].map(|a| model.atomic_numbers()[a]-1);
                    let law = &rep.element;
                    let field = w.states.each_ref().map(|v| [v.qat[0][i],v.qat[0][j]]);
                    let pairs = tb_gxtb_scalar::raman::rep(&[state.qat[0][i],state.qat[0][j]],&[kernel],
                        &[law.rep_zeff[zi],law.rep_q[zi],0.0,law.rep_zeff[zj],law.rep_q[zj],0.0],&field);
                    for (lane,[v]) in pairs.into_iter().enumerate() {
                        for a in 0..3 {
                            let change = v * first[0] * unit[a];
                            w.cartesian[[3*i+a,lane]] += change;
                            w.cartesian[[3*j+a,lane]] -= change;
                        }
                        let cn = raman_cn.as_mut().unwrap();
                        cn[[i,lane]] += v * first[1];
                        cn[[j,lane]] += v * first[2];
                    }
                }
            },
        )?;
        potential.add_atomic(basis, rep_potential.view(), rep_first.view());
        potential.add_atomic_kernel(basis, &rep_kernel);
        if hessian_requested {
            add_internal_cn_curvature(
                structure,
                prepared.state.translations(),
                &mut [
                    (&mut acp.hessian, &acp_cn),
                    (&mut aes.hessian, &aes_cn),
                    (&mut eht.hessian, &eht_cn),
                    (&mut repulsion.hessian, &repulsion.coordination_adjoint),
                ],
            )?;
            terms.insert(
                "current_charge_repulsion",
                NuclearEnergyTerm {
                    energy: repulsion.energy,
                    gradient: repulsion.gradient,
                    hessian: repulsion.hessian,
                },
            );
            terms.insert("acp", acp);
            terms.insert("aes", aes);
            terms.insert("h1_static", h1);
            terms.insert("eht", eht);
        }
        let cn_first = Array2::from_shape_fn((structure.natoms, 3 * structure.natoms), |(i, x)| {
            derivatives[[x % 3, x / 3, i]]
        });
        if let (Some(w),Some(cn)) = (raman,raman_cn) {
            w.cartesian += &cn_first.t().dot(&cn);
        }
        let tangents = NuclearBasisTangents {
            sparse_cache: SparseIntegralKernelCache::from_integrals(&prepared.scf_integrals),
            prepared,
            eht: eht_tangents,
            acp: acp_tangents,
            multipole,
            cn_first,
            h0_first: h0_basis_response.descriptors.first,
        };
        Ok((exchange_owner, exchange_response, tangents))
    }

    pub(in crate::xtb::gxtb) fn add_dispersion_curvature(
        &self,
        first: &Array2<Real>,
        overlap: &MetricTangents,
        descriptor: &NuclearDescriptorResponse,
        potential: &mut NuclearChargePotentials,
        terms: &mut BTreeMap<&'static str, NuclearEnergyTerm>,
        mut raman: Option<&mut RamanWeights>,
        hessian_requested: bool,
    ) -> Result<()> {
        let Some(dispersion) = self.system.dispersion.host(self.system.prepared_structure())?.scf_d4() else {
            return Ok(());
        };
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing g-xTB dispersion charge state".into()))?;
        let mut atom = Array2::zeros((if raman.is_some() { self.structure().natoms } else { 0 },6));
        let (values, base, change, kernel) = dispersion.rev_nuclear_response(
            self.system.prepared_structure(),
            &state.qat[0],
            first,
            raman.as_deref_mut().map(|w| (w.states.each_ref().map(|v| v.qat[0].view()), &mut atom,&mut w.cartesian)),
            hessian_requested,
            |weights, hessian| {
                overlap.add_atomic_curvature(self.basis(), weights, descriptor, hessian)
            },
        )?;
        if let Some(w) = raman {
            for (sh,&a) in self.basis().sh2at.iter().enumerate() {
                w.shell.row_mut(sh).scaled_add(1.0,&atom.row(a));
            }
        }
        potential.add_atomic(self.basis(), base.view(), change.view());
        potential.add_atomic_kernel(self.basis(), &kernel);
        let Some(values)=values else {return Ok(())};
        for (label, (energy, gradient, hessian)) in ["d4_pair", "d4_atm"].into_iter().zip(values) {
            terms.insert(
                label,
                NuclearEnergyTerm {
                    energy,
                    gradient,
                    hessian,
                },
            );
        }
        Ok(())
    }
}

/// Differentiate the released scalar kernels. Reference populations are constant.
/// At fixed AO density, the shell charge derivatives come entirely from S(R).
fn charge_energy_terms(
    model: &Model,
    structure: &Structure,
    prepared: &PreparedSystem,
    state: &ElectronicState,
    density: &[Array2<f64>],
    metric: &NuclearMetricResponse,
    mut raman: Option<&mut RamanWeights>,
    hessian_requested: bool,
) -> Result<(BTreeMap<&'static str, NuclearEnergyTerm>, NuclearChargePotentials)> {
    let basis = &prepared.acp_basis;
    let n = structure.natoms;
    let d = n * 3;
    let cn0 = prepared.state.coordination_numbers().internal();
    let numbers = model.atomic_numbers();
    let shells = (0..basis.nsh)
        .map(|s| {
            let i = basis.sh2at[s];
            let l = s - basis.ish_at[i];
            let z = numbers[i];
            let cn = cn0[i];
            Ok(Shell {
                chemical_potential: cn_derivatives(
                    gxtb_tb1_onsite_chemical_potential(z, l, cn),
                    gxtb_tb1_onsite_chemical_potential_cn_derivative(z, l, cn),
                    cn,
                    GXTB_TB1_CN_SQRT_EPS,
                )?,
                reference_charge: gxtb_tb1_reference_shell_charge(z, l)
                    .ok_or_else(|| Error::InvalidInput("missing shell reference charge".into()))?,
                quartic: GXTB_TB4_GLOBAL_SECOND_DERIVATIVE * TB4_KSHELL_GLOBAL[l],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let spin = Polarization::from_gxtb_tables(structure, basis)?;
    let qfirst = density
        .iter()
        .map(|p| metric.first.shell_charge_derivatives(p.view(), basis.nsh))
        .collect::<Vec<_>>();
    let second_order = SecondOrder::from_gxtb_tables(structure, basis, cn0)?;
    let screened = ScreenedCoulombCache::new(&second_order, structure, basis)?;
    let translations = prepared.state.translations();
    let (_, cn_gradient, _) =
        gxtb_internal_coordination_numbers_with_derivatives(structure, translations)?;
    let cn_first = Array2::from_shape_fn((n, d), |(i, x)| cn_gradient[[x % 3, x / 3, i]]);
    let cn_curvature = |weight: ndarray::ArrayView1<'_, Real>, hessian: &mut Array2<Real>| {
        internal_cn_pair_curvature(structure, translations, |i, j, block| {
            add_pair_curvature(hessian.view_mut(), i, j, block, weight[i] + weight[j]);
        })
    };
    let descriptor = &metric.basis_derivatives.descriptors;
    let shell_curvature = |weight: ArrayView1<'_, Real>, hessian: &mut Array2<Real>| {
        if !hessian_requested {return Ok(());}
        metric.first.add_shell_curvature(0, weight, descriptor, hessian)
    };
    let reference = Array1::from_iter(shells.iter().map(|shell| shell.reference_charge));
    let screened_term = screened.cartesian_response(
        &second_order,
        structure,
        basis,
        cn0,
        cn_first.view(),
        state.qsh[0].view(),
        qfirst[0].view(),
        reference.view(),
        raman.as_deref_mut(),
        hessian_requested,
        cn_curvature,
        shell_curvature,
    )?;
    let cubic_term = ThirdOrder::from_shell_hardness_with_translations(
        structure,
        basis,
        second_order.shell_hardness(),
        translations,
    )?
    .cartesian_response(
        &second_order,
        structure,
        basis,
        translations,
        cn0,
        cn_first.view(),
        state.qsh[0].view(),
        qfirst[0].view(),
        raman.as_deref_mut(),
        hessian_requested,
        cn_curvature,
        shell_curvature,
    )?;
    let mut result = TERMS.map(|_| if !hessian_requested { NuclearEnergyTerm::default() } else { NuclearEnergyTerm {
        energy: 0.,
        gradient: Array1::zeros(d),
        hessian: Array2::zeros((d, d)),
    }});
    let nspin = density.len();
    let mut potentials = NuclearChargePotentials {
        base: vec![Array1::zeros(basis.nsh); nspin],
        first: vec![Array2::zeros((basis.nsh, d)); nspin],
        kernel: vec![Array2::zeros((basis.nsh, basis.nsh)); nspin],
    };
    let mut cn_weights = TERMS.map(|_| Array1::zeros(n));
    let mut field_cn = raman.as_ref().map(|_| Array2::zeros((n,6)));
    let mut shell_weights = TERMS.map(|_| vec![Array1::zeros(basis.nsh); nspin]);
    for atom in 0..n {
        let start = basis.ish_at[atom];
        let count = basis.nsh_at[atom];
        let extent = 1 + nspin * count;
        if let Some(w) = raman.as_deref_mut() {
            let mut atom_weight = [0.0; 6];
            for sh in start..start + count {
                let q = state.qsh[0][sh];
                let m = [q, state.qat[0][atom]];
                let fields = w.states.each_ref().map(|v| [v.qsh[0][sh],v.qat[0][atom]]);
                let [v,slope,_] = shells[sh].chemical_potential;
                let first = tb_gxtb_scalar::raman::tb1(&m,&[v],&fields);
                let quartic = tb_gxtb_scalar::raman::tb4(&[q],&[shells[sh].quartic],
                    &fields.map(|pair| [pair[0]]));
                for (lane,([dq_shell,dq_atom,dv],[dq_quartic])) in first.into_iter().zip(quartic).enumerate() {
                    w.shell[[sh,lane]] += dq_shell + dq_quartic;
                    atom_weight[lane] += dq_atom;
                    field_cn.as_mut().unwrap()[[atom,lane]] += dv * slope;
                }
            }
            for sh in start..start + count {
                for lane in 0..6 { w.shell[[sh,lane]] += atom_weight[lane]; }
            }
        }
        let mut first = TERMS.map(|_| Array1::zeros(extent));
        let mut second = TERMS.map(|_| Array2::zeros((extent, extent)));
        for x in 0..extent {
            for y in 0..=x {
                let seed = |value, slot| Jet {
                    value,
                    x: Real::from(x == slot),
                    y: Real::from(y == slot),
                    xy: 0.0,
                };
                let cn = seed(cn0[atom], 0);
                let q = |channel: usize, s: usize| {
                    seed(state.qsh[channel][start + s], 1 + channel * count + s)
                };
                let qat = (0..count).fold(Jet::default(), |sum, s| sum + q(0, s));
                let gate = qat.compose(
                    gxtb_tb1_discontinuity_switch(qat.value),
                    gxtb_tb1_discontinuity_derivative(qat.value),
                    gxtb_tb1_discontinuity_second_derivative(qat.value),
                );
                let mut energies = TERMS.map(|_| Jet::default());
                for s in 0..count {
                    let shell = &shells[start + s];
                    let [value, slope, curvature] = shell.chemical_potential;
                    energies[0] = energies[0] + cn.compose(value, slope, curvature) * gate * q(0, s);
                    let squared = q(0, s) * q(0, s);
                    energies[1] = energies[1] + squared * squared * (shell.quartic / 24.0);
                    if nspin == 2 {
                        let spin_weights = spin.atom_wll(atom).expect("prepared spin parameters");
                        for t in 0..=s {
                            let weight = spin_weights[[s, t]] * if s == t { 0.5 } else { 1.0 };
                            energies[2] = energies[2] + q(1, s) * q(1, t) * weight;
                        }
                    }
                }
                for (k, e) in energies.into_iter().enumerate() {
                    if x == 0 {
                        result[k].energy += e.value;
                    }
                    if x == y {
                        first[k][x] = e.x;
                    }
                    second[k][[x, y]] = e.xy;
                    second[k][[y, x]] = e.xy;
                }
            }
        }
        let jacobian = Array2::from_shape_fn((extent, d), |(a, x)| {
            if a == 0 { cn_first[[atom, x]] } else {
                qfirst[(a - 1) / count][[start + (a - 1) % count, x]]
            }
        });
        for k in 0..TERMS.len() {
            let mixed = second[k].dot(&jacobian);
            if hessian_requested {
                result[k].gradient += &jacobian.t().dot(&first[k]);
                result[k].hessian += &jacobian.t().dot(&mixed);
            }
            cn_weights[k][atom] = first[k][0];
            for channel in 0..nspin {
                let slots = 1 + channel * count..1 + (channel + 1) * count;
                let shells = start..start + count;
                potentials.kernel[channel].slice_mut(ndarray::s![shells.clone(), shells])
                    .scaled_add(1.0, &second[k].slice(ndarray::s![slots.clone(), slots]));
                for s in 0..count {
                    let slot = 1 + channel * count + s;
                    shell_weights[k][channel][start + s] = first[k][slot];
                    potentials.base[channel][start + s] += first[k][slot];
                    potentials.first[channel].row_mut(start + s).scaled_add(1.0, &mixed.row(slot));
                }
            }
        }
    }
    for (k, term) in result.iter_mut().enumerate() {
        if !hessian_requested {break;}
        cn_curvature(cn_weights[k].view(), &mut term.hessian)?;
        for (channel, weights) in shell_weights[k].iter().enumerate() {
            metric.first.add_shell_curvature(channel, weights.view(), descriptor, &mut term.hessian)?;
        }
    }
    potentials.base[0] += &screened_term.potential;
    potentials.base[0] += &cubic_term.potential;
    potentials.first[0] += &screened_term.potential_first;
    potentials.first[0] += &cubic_term.potential_first;
    potentials.kernel[0] += &screened_term.potential_kernel;
    potentials.kernel[0] += &cubic_term.potential_kernel;
    let mut terms: BTreeMap<_, _> = TERMS.into_iter().zip(result).collect();
    terms.insert("tb2", screened_term.term);
    terms.insert("tb3", cubic_term.term);
    if let (Some(w),Some(cn)) = (raman,field_cn) {
        w.cartesian += &cn_first.t().dot(&cn);
    }
    Ok((terms, potentials))
}
