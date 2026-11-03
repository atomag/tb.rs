// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Continuous, explicitly selected EEQBC-Fragment prototype.
//!
//! Immutable atom labels specify asymptotic integer charge sectors. Their
//! instantaneous charges can exchange through the original bond capacities.
//! With `F[f,i]=1` for atom i in sector f, L the inter-sector capacity Laplacian,
//! D=diag(N_f), and Q the specified charges, solve
//!
//! ```text
//! (D+L) u = Q,  q_local = q_EN/CN + F^T u,
//! [A F^T; F -L] [q; lambda] = [b; Q].
//! ```
//!
//! A and b use the unchanged EEQBC2025 assembly with the selected local source.
//! The constrained auxiliary functional is
//! q^T A q/2 - b^T q + (Fq-Q)^T L^+ (Fq-Q)/2,
//! on the range of L. It has charge-squared units; it is NOT an energy in Ha.
//! The physical model is E_gxtb[P,R;q*(R)] and needs its charge chain rule.
//! No auxiliary penalty is added to that physical energy.
//!
//! L uses capacities in atomic units with a fixed one-au normalization. This
//! defines a new prototype; contact charges are measured against references.
//! There is no distance threshold, geometry repartition, or fitted voltage term.
//! See docs/gxtb-eeqbc-fragment-model-2026-10-13.md for provenance and limits.

use super::*;

/// Immutable disjoint asymptotic charge sectors, in prepared atom order.
#[derive(Debug, Clone, PartialEq)]
pub struct EeqbcFragmentSpec {
    atom_fragments: Vec<usize>,
    fragment_charges: Vec<Real>,
    fragment_sizes: Vec<usize>,
}

impl EeqbcFragmentSpec {
    pub fn new(atom_fragments: Vec<usize>, fragment_charges: Vec<Real>) -> Result<Self> {
        if atom_fragments.is_empty() || fragment_charges.is_empty() {
            return Err(Error::InvalidInput("EEQBC-Fragment needs nonempty charge sectors".into()));
        }
        if fragment_charges.iter().any(|q| !q.is_finite() || (q-q.round()).abs() > 1e-10) {
            return Err(Error::InvalidInput("EEQBC-Fragment asymptotic charges must be finite integers".into()));
        }
        let mut fragment_sizes = vec![0; fragment_charges.len()];
        for &f in &atom_fragments {
            let size = fragment_sizes.get_mut(f).ok_or_else(|| Error::InvalidInput(
                "EEQBC-Fragment atom label exceeds the charge-sector count".into()))?;
            *size += 1;
        }
        if fragment_sizes.contains(&0) {
            return Err(Error::InvalidInput("EEQBC-Fragment charge sectors must all contain atoms".into()));
        }
        Ok(Self { atom_fragments, fragment_charges, fragment_sizes })
    }

    pub fn single(natoms: usize, charge: Real) -> Result<Self> {
        Self::new(vec![0; natoms], vec![charge])
    }

    pub fn atom_fragments(&self) -> &[usize] { &self.atom_fragments }
    pub fn fragment_charges(&self) -> &[Real] { &self.fragment_charges }

    fn validate(&self, natoms: usize, charge: Real) -> Result<()> {
        let expected: Real = self.fragment_charges.iter().sum();
        if self.atom_fragments.len() != natoms || !charge.is_finite()
            || (expected-charge).abs() > 1e-10 {
            return Err(Error::InvalidInput(format!(
                "EEQBC-Fragment sectors require {} atoms and total charge {expected}, got {natoms} and {charge}",
                self.atom_fragments.len())));
        }
        Ok(())
    }
}

/// Separate model; the published EEQBC2025 path remains available unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct EeqbcFragmentModel {
    legacy: Eeqbc2025Model,
    spec: EeqbcFragmentSpec,
}

struct FragmentGeometry<'a> {
    positions: ArrayView2<'a, Real>,
    translations: Array2<Real>,
    lattice: Option<ArrayView2<'a, Real>>,
    wigner: Option<WignerSeitzCell>,
    capacity_translations: Vec<[Real; 3]>,
    external_potential: Option<&'a [Real]>,
    total_charge: Real,
}

struct FragmentSystem {
    factors: Array2<Real>,
    pivots: Array1<usize>,
    solution: Array1<Real>,
    descriptor: Array1<Real>,
    descriptor_factors: Array2<Real>,
    descriptor_pivots: Array1<usize>,
}

impl EeqbcFragmentModel {
    pub fn from_structure(structure: &Structure, spec: EeqbcFragmentSpec) -> Result<Self> {
        spec.validate(structure.natoms, structure.total_charge)?;
        Ok(Self { legacy: Eeqbc2025Model::from_structure(structure)?, spec })
    }

    pub fn spec(&self) -> &EeqbcFragmentSpec { &self.spec }
    pub fn natoms(&self) -> usize { self.legacy.natoms() }
    pub fn new_cache(&self) -> Eeqbc2025Cache { self.legacy.new_cache() }

    fn finite_geometry<'a>(&self, input: Eeqbc2025SolveInput<'a>,
        parameters: &Eeqbc2025Parameters) -> Result<FragmentGeometry<'a>> {
        self.spec.validate(self.natoms(), input.total_charge)?;
        self.legacy.validate_solve_input(&input, parameters)?;
        Ok(FragmentGeometry {
            positions: input.positions, translations: input.translations.to_owned(),
            lattice: None, wigner: None, capacity_translations: Vec::new(),
            external_potential: input.external_potential, total_charge: input.total_charge,
        })
    }

    fn periodic_geometry<'a>(&self, input: Eeqbc2025PeriodicSolveInput<'a>,
        parameters: &Eeqbc2025Parameters) -> Result<FragmentGeometry<'a>> {
        self.spec.validate(self.natoms(), input.total_charge)?;
        self.legacy.validate_periodic_solve_input(&input, parameters)?;
        let translations = translations_to_array2(&lattice_points_for_cutoff(
            input.periodic, input.lattice, parameters.global.coordination_cutoff)?);
        let wigner = WignerSeitzCell::new(input.positions, input.lattice, input.periodic)?;
        let repetitions = self.legacy.periodic_capacity_repetitions(
            input.positions, input.lattice, parameters, &wigner)?;
        let capacity_translations = lattice_points_from_repetitions(input.lattice, repetitions, true);
        Ok(FragmentGeometry {
            positions: input.positions, translations, lattice: Some(input.lattice),
            wigner: Some(wigner), capacity_translations,
            external_potential: input.external_potential, total_charge: input.total_charge,
        })
    }

    fn assemble(&self, geometry: &FragmentGeometry<'_>, parameters: &Eeqbc2025Parameters,
        state: &Eeqbc2025State, cache: &mut Eeqbc2025Cache) -> Result<()> {
        let cn = state.coordination_numbers.as_slice().ok_or_else(||
            Error::InvalidInput("EEQBC-Fragment CN layout is not contiguous".into()))?;
        let local = state.local_charges.as_slice().ok_or_else(||
            Error::InvalidInput("EEQBC-Fragment local-charge layout is not contiguous".into()))?;
        match (geometry.lattice, geometry.wigner.as_ref()) {
            (Some(lattice), Some(wigner)) => self.legacy.assemble_periodic_validated(
                geometry.positions, lattice, cn, local, geometry.external_potential,
                geometry.total_charge, parameters, wigner, cache),
            (None, None) => self.legacy.assemble_validated(
                geometry.positions, cn, local, geometry.external_potential,
                geometry.total_charge, parameters, cache),
            _ => Err(Error::InvalidInput("EEQBC-Fragment periodic geometry is incomplete".into())),
        }
    }

    fn prepare(&self, geometry: &FragmentGeometry<'_>, parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache) -> Result<FragmentSystem> {
        let n = self.natoms();
        let nf = self.spec.fragment_charges.len();
        // The zero-charge state provides the EN/CN term without any global shift.
        let mut state = self.legacy.coordination_state(Eeqbc2025StateInput {
            positions: geometry.positions, translations: geometry.translations.view(),
            total_charge: 0.0,
        }, parameters)?;
        self.assemble(geometry, parameters, &state, cache)?;
        let mut graph = Array2::<Real>::zeros((nf,nf));
        for i in 0..n {
            let fi = self.spec.atom_fragments[i];
            for j in 0..i {
                let fj = self.spec.atom_fragments[j];
                if fi == fj { continue; }
                let capacity = -cache.cmat[[i,j]];
                if !capacity.is_finite() || capacity < 0.0 {
                    return Err(Error::InvalidInput("EEQBC-Fragment capacity is negative or nonfinite".into()));
                }
                add_edge(&mut graph, fi, fj, capacity);
            }
        }
        let mut descriptor_matrix = graph.clone();
        for (f,&count) in self.spec.fragment_sizes.iter().enumerate() {
            descriptor_matrix[[f,f]] += count as Real;
        }
        let (descriptor_factors, descriptor_pivots) = factor(&descriptor_matrix)?;
        let descriptor = if self.spec.fragment_charges.iter().all(|q| *q == 0.0) {
            Array1::zeros(nf)
        } else {
            factored_solve(&descriptor_factors, &descriptor_pivots,
                &Array1::from_vec(self.spec.fragment_charges.clone()))?
        };
        if descriptor.iter().any(|u| *u != 0.0) {
            for (i,local) in state.local_charges.iter_mut().enumerate() {
                *local += descriptor[self.spec.atom_fragments[i]];
            }
            self.assemble(geometry, parameters, &state, cache)?;
        }
        let mut matrix = Array2::<Real>::zeros((n+nf,n+nf));
        let mut rhs = Array1::<Real>::zeros(n+nf);
        for i in 0..n {
            for j in 0..n { matrix[[i,j]] = cache.amat[[i,j]]; }
            let f = self.spec.atom_fragments[i];
            matrix[[i,n+f]] = 1.0;
            matrix[[n+f,i]] = 1.0;
            rhs[i] = cache.xvec[i];
        }
        for f in 0..nf {
            for g in 0..nf { matrix[[n+f,n+g]] = -graph[[f,g]]; }
            rhs[n+f] = self.spec.fragment_charges[f];
        }
        let (factors,pivots) = factor(&matrix)?;
        let solution = factored_solve(&factors,&pivots,&rhs)?;
        // A finite backward residual and charge sum are mandatory at this boundary.
        let mut residual = 0.0_f64;
        let mut scale = 1.0_f64;
        for i in 0..n+nf {
            let mut value = -rhs[i];
            let mut row_scale = rhs[i].abs();
            for j in 0..n+nf {
                let term = matrix[[i,j]]*solution[j];
                value += term;
                row_scale += term.abs();
            }
            residual = residual.max(value.abs());
            scale = scale.max(row_scale);
        }
        let charge: Real = solution.iter().take(n).sum();
        if solution.iter().any(|q| !q.is_finite()) || residual > 1e-11*scale
            || (charge-geometry.total_charge).abs() > 1e-9 {
            return Err(Error::InvalidInput(format!(
                "EEQBC-Fragment solve residual={residual:e}, charge error={:e}",
                charge-geometry.total_charge)));
        }
        for i in 0..n { cache.charges[i] = solution[i]; }
        Ok(FragmentSystem { factors,pivots,solution,descriptor,
            descriptor_factors,descriptor_pivots })
    }

    pub fn solve_charges(&self, input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters, cache: &mut Eeqbc2025Cache) -> Result<()> {
        self.spec.validate(self.natoms(),input.total_charge)?;
        if self.spec.fragment_charges.len() == 1 {
            return self.legacy.solve_charges(input,parameters,cache);
        }
        let geometry = self.finite_geometry(input,parameters)?;
        self.prepare(&geometry,parameters,cache)?;
        Ok(())
    }

    pub fn solve_charges_periodic(&self, input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters, cache: &mut Eeqbc2025Cache) -> Result<()> {
        self.spec.validate(self.natoms(),input.total_charge)?;
        if self.spec.fragment_charges.len() == 1 {
            return self.legacy.solve_charges_periodic(input,parameters,cache);
        }
        let geometry = self.periodic_geometry(input,parameters)?;
        self.prepare(&geometry,parameters,cache)?;
        Ok(())
    }

    pub fn solve_charges_with_derivatives(&self, input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters, cache: &mut Eeqbc2025Cache)
        -> Result<Eeqbc2025ChargeDerivatives> {
        self.spec.validate(self.natoms(),input.total_charge)?;
        if self.spec.fragment_charges.len() == 1 {
            return self.legacy.solve_charges_with_derivatives(input,parameters,cache);
        }
        let geometry = self.finite_geometry(input,parameters)?;
        self.full_response(&geometry,parameters,cache)
    }

    pub fn solve_charges_periodic_with_derivatives(&self, input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters, cache: &mut Eeqbc2025Cache)
        -> Result<Eeqbc2025ChargeDerivatives> {
        self.spec.validate(self.natoms(),input.total_charge)?;
        if self.spec.fragment_charges.len() == 1 {
            return self.legacy.solve_charges_periodic_with_derivatives(input,parameters,cache);
        }
        let geometry = self.periodic_geometry(input,parameters)?;
        self.full_response(&geometry,parameters,cache)
    }

    pub fn solve_charges_with_contracted_derivatives(&self, input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters, adjoint: ArrayView1<'_, Real>, cache: &mut Eeqbc2025Cache)
        -> Result<Eeqbc2025ContractedChargeDerivatives> {
        self.spec.validate(self.natoms(),input.total_charge)?;
        if self.spec.fragment_charges.len() == 1 {
            return self.legacy.solve_charges_with_contracted_derivatives(input,parameters,adjoint,cache);
        }
        let geometry = self.finite_geometry(input,parameters)?;
        self.contracted_response(&geometry,parameters,cache,adjoint)
    }

    pub fn solve_charges_periodic_with_contracted_derivatives(&self, input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters, adjoint: ArrayView1<'_, Real>, cache: &mut Eeqbc2025Cache)
        -> Result<Eeqbc2025ContractedChargeDerivatives> {
        self.spec.validate(self.natoms(),input.total_charge)?;
        if self.spec.fragment_charges.len() == 1 {
            return self.legacy.solve_charges_periodic_with_contracted_derivatives(input,parameters,adjoint,cache);
        }
        let geometry = self.periodic_geometry(input,parameters)?;
        self.contracted_response(&geometry,parameters,cache,adjoint)
    }

    fn full_response(&self, geometry: &FragmentGeometry<'_>, parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache) -> Result<Eeqbc2025ChargeDerivatives> {
        let n = self.natoms();
        let system = self.prepare(geometry,parameters,cache)?;
        let mut dqdr = Array3::zeros((3,n,n));
        let mut dqd_l = Array3::zeros((3,3,n));
        self.response_directions(geometry,parameters,cache,&system,|direction,rhs| {
            let dq = factored_solve(&system.factors,&system.pivots,rhs)?;
            for i in 0..n {
                match direction {
                    EeqbcDerivativeDirection::Cartesian {atom,cart} => dqdr[[cart,atom,i]] = dq[i],
                    EeqbcDerivativeDirection::Strain {row,col} => dqd_l[[row,col,i]] = dq[i],
                }
            }
            Ok(())
        })?;
        Ok(Eeqbc2025ChargeDerivatives { charges: cache.charges.clone(),dqdr,dqd_l })
    }

    fn contracted_response(&self, geometry: &FragmentGeometry<'_>, parameters: &Eeqbc2025Parameters,
        cache: &mut Eeqbc2025Cache, adjoint: ArrayView1<'_, Real>) -> Result<Eeqbc2025ContractedChargeDerivatives> {
        let n = self.natoms();
        if adjoint.len()!=n || adjoint.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidInput("EEQBC-Fragment charge adjoint has invalid length or values".into()));
        }
        let system = self.prepare(geometry,parameters,cache)?;
        let mut rhs = Array1::zeros(system.solution.len());
        for (i,&value) in adjoint.iter().enumerate() { rhs[i] = value; }
        // The complete saddle matrix is symmetric; one solve is the adjoint.
        let z = factored_solve(&system.factors,&system.pivots,&rhs)?;
        let mut gradient = Array2::zeros((n,3));
        let mut sigma = Array2::zeros((3,3));
        self.response_directions(geometry,parameters,cache,&system,|direction,rhs| {
            let value: Real = z.iter().zip(rhs).map(|(a,b)| a*b).sum();
            match direction {
                EeqbcDerivativeDirection::Cartesian {atom,cart} => gradient[[atom,cart]] = value,
                EeqbcDerivativeDirection::Strain {row,col} => sigma[[row,col]] = value,
            }
            Ok(())
        })?;
        Ok(Eeqbc2025ContractedChargeDerivatives { charges: cache.charges.clone(),gradient,sigma })
    }

    fn response_directions(&self, geometry: &FragmentGeometry<'_>, parameters: &Eeqbc2025Parameters,
        cache: &Eeqbc2025Cache, system: &FragmentSystem,
        mut visit: impl FnMut(EeqbcDerivativeDirection,&Array1<Real>)->Result<()>) -> Result<()> {
        let n = self.natoms();
        let nf = self.spec.fragment_charges.len();
        let (dcn_r,dlocal_r,dcn_l,dlocal_l) = self.legacy.coordination_state_derivatives(
            geometry.positions,geometry.translations.view(),parameters)?;
        let mut atomic_solution = Array1::zeros(n+1);
        for i in 0..n { atomic_solution[i]=system.solution[i]; }
        let atomic_solution = atomic_solution.as_slice().ok_or_else(||
            Error::InvalidInput("EEQBC-Fragment solution layout is not contiguous".into()))?;
        let cartesian = (0..n).flat_map(|atom| (0..3).map(move |cart|
            EeqbcDerivativeDirection::Cartesian{atom,cart}));
        let strain = (0..3).flat_map(|row| (0..3).map(move |col|
            EeqbcDerivativeDirection::Strain{row,col}));
        for direction in cartesian.chain(strain) {
            let (dcn,mut dlocal) = match direction {
                EeqbcDerivativeDirection::Cartesian{atom,cart} =>
                    (dcn_r.slice(s![cart,atom,..]),dlocal_r.slice(s![cart,atom,..]).to_owned()),
                EeqbcDerivativeDirection::Strain{row,col} =>
                    (dcn_l.slice(s![row,col,..]),dlocal_l.slice(s![row,col,..]).to_owned()),
            };
            let dgraph = self.graph_derivative(geometry,parameters,direction)?;
            // du = -(D+L)^-1 dL u: the nonlocal descriptor response must follow L.
            let mut descriptor_rhs = Array1::zeros(nf);
            for f in 0..nf {
                for g in 0..nf { descriptor_rhs[f] -= dgraph[[f,g]]*system.descriptor[g]; }
            }
            if descriptor_rhs.iter().any(|v| *v != 0.0) {
                let du = factored_solve(&system.descriptor_factors,
                    &system.descriptor_pivots,&descriptor_rhs)?;
                for i in 0..n { dlocal[i] += du[self.spec.atom_fragments[i]]; }
            }
            let legacy_rhs = match (geometry.lattice,geometry.wigner.as_ref()) {
                (Some(lattice),Some(wigner)) => self.legacy.periodic_charge_response_rhs_direction(
                    geometry.positions,lattice,parameters,wigner,cache,atomic_solution,
                    dcn,dlocal.view(),direction)?,
                (None,None) => self.legacy.charge_response_rhs_direction(
                    geometry.positions,parameters,cache,atomic_solution,dcn,dlocal.view(),direction)?,
                _ => return Err(Error::InvalidInput("EEQBC-Fragment derivative geometry is incomplete".into())),
            };
            let mut rhs = Array1::zeros(n+nf);
            for i in 0..n { rhs[i]=legacy_rhs[i]; }
            // d(Fq-L lambda)=0 gives F dq-L d_lambda=+dL lambda.
            for f in 0..nf {
                for g in 0..nf { rhs[n+f] += dgraph[[f,g]]*system.solution[n+g]; }
            }
            visit(direction,&rhs)?;
        }
        Ok(())
    }

    fn graph_derivative(&self, geometry: &FragmentGeometry<'_>,
        parameters: &Eeqbc2025Parameters, direction: EeqbcDerivativeDirection)
        -> Result<Array2<Real>> {
        let nf = self.spec.fragment_charges.len();
        let mut graph = Array2::zeros((nf,nf));
        let atoms: Vec<_> = self.legacy.atomic_numbers.iter()
            .map(|&z| parameters.element(z)).collect::<Result<_>>()?;
        for i in 0..self.natoms() {
            let fi = self.spec.atom_fragments[i];
            for j in 0..i {
                let fj = self.spec.atom_fragments[j];
                if fi==fj { continue; }
                let rvdw = eeqbc_pair_vdw_radius(self.legacy.atomic_numbers[i],
                    self.legacy.atomic_numbers[j],atoms[i],atoms[j])?;
                let derivative = if let Some(wigner)=geometry.wigner.as_ref() {
                    let indices = wigner.indices(j,i)?;
                    let weight = 1.0/indices.len() as Real;
                    let mut value=0.0;
                    for &index in indices {
                        let displacement=sub_vec(position_difference(geometry.positions,i,j),
                            wigner.translation(index)?);
                        value += weight*eeqbc_bond_capacity_dir_derivative(
                            parameters.global.bond_capacity_decay,displacement,
                            &geometry.capacity_translations,rvdw,atoms[i].capacitance,
                            atoms[j].capacitance,direction,Some((i,j)));
                    }
                    value
                } else {
                    let dr=finite_pair_distance_derivative(geometry.positions,i,j,direction)?;
                    if dr==0.0 { continue; }
                    eeqbc_bond_capacity_radial_derivative(atoms[i],atoms[j],parameters.global,
                        finite_pair_distance(geometry.positions,i,j)?,rvdw)*dr
                };
                add_edge(&mut graph,fi,fj,derivative);
            }
        }
        Ok(graph)
    }
}

fn add_edge(matrix: &mut Array2<Real>, i: usize,j: usize,value: Real) {
    matrix[[i,i]]+=value;
    matrix[[j,j]]+=value;
    matrix[[i,j]]-=value;
    matrix[[j,i]]-=value;
}

fn factor(matrix: &Array2<Real>) -> Result<(Array2<Real>,Array1<usize>)> {
    let (factors,pivots)=lapack::getrf(matrix)?;
    Ok((factors,Array1::from_vec(pivots)))
}

fn factored_solve(factors: &Array2<Real>,pivots: &Array1<usize>,rhs: &Array1<Real>)
    -> Result<Array1<Real>> {
    let column=Array2::from_shape_fn((rhs.len(),1),|(i,_)|rhs[i]);
    Ok(lapack::getrs(factors,&column,pivots)?.column(0).to_owned())
}
