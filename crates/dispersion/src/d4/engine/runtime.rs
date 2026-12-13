use super::*;

//============================================================================
// Concrete D4 Runtime Interface
//============================================================================

impl D4Dispersion {
    /// Rebuild the g-xTB D4S-rev backend for a new same-topology geometry.
    pub fn rebuilt_for_geometry(&self, structure: &Structure) -> Result<Self> {
        if !matches!(self.model, D4DispersionModel::D4SRev(_)) {
            return Err(Error::InvalidInput(
                "only the g-xTB D4S-rev model can be rebuilt for a g-xTB geometry".to_string(),
            ));
        }
        let mut rebuilt = Self::from_gxtb(structure);
        rebuilt.damping = self.damping;
        rebuilt.screened_pair = self.screened_pair;
        rebuilt.atm_gradient_multiplicity = self.atm_gradient_multiplicity;
        rebuilt.cutoff = self.cutoff;
        rebuilt.cutoff_widths = self.cutoff_widths;
        Ok(rebuilt)
    }

    pub fn non_scf_energy(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<Real> {
        // Ensure the D4 cache is initialized for subsequent SCF calls.
        self.update(structure, d4_cache)?;
                self.compute_non_scf_energy(structure, d4_cache)
    }

    pub fn non_scf_energies(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<Array1<Real>> {
        self.update(structure, d4_cache)?;
                self.compute_non_scf_energies(structure, d4_cache)
    }

    pub fn non_scf_energy_atomwise(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<(Real, Array1<Real>)> {
        self.update(structure, d4_cache)?;
        self.non_scf_energy_atomwise_prepared(structure, d4_cache)
    }

    pub fn non_scf_energy_atomwise_prepared(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<(Real, Array1<Real>)> {
                let energies = self.compute_non_scf_energies(structure, d4_cache)?;
        Ok((energies.sum(), energies))
    }

    pub fn non_scf_gradient_sigma(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        self.update(structure, d4_cache)?;
                let (_energy, gradient, sigma) =
            self.compute_non_scf_gradient_sigma(structure, d4_cache)?;
        Ok((gradient, sigma))
    }

    pub fn non_scf_full(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<(Real, Array2<Real>, Array2<Real>)> {
        self.update(structure, d4_cache)?;
                self.compute_non_scf_gradient_sigma(structure, d4_cache)
    }

    pub fn non_scf_full_atomwise(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        self.update(structure, d4_cache)?;
        self.non_scf_full_atomwise_prepared(structure, d4_cache)
    }

    pub fn non_scf_full_atomwise_prepared(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        if d4_cache.cn.len() != structure.natoms || d4_cache.element_indices.len() != structure.natoms
        {
            return Err(Error::InvalidInput(
                "D4 cache was not updated for this structure".to_string(),
            ));
        }
        self.compute_non_scf_gradient_sigma_atomwise(structure, d4_cache)
    }

    /// Evaluate selfconsistent energy of the dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_energy
    pub fn scf_energy(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
    ) -> Result<Real> {
        let mut energy = 0.0;
        self.accumulate_scf_energy(structure, d4_cache, charges, &mut energy)?;
        Ok(energy)
    }

    pub fn accumulate_scf_energy(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
        energy: &mut Real,
    ) -> Result<()> {
        let nat = structure.natoms;
        if nat == 0 || (nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None) {
            return Ok(());
        }

        let model = &self.model;
        let mref = model.max_reference_count();
        let q = normalized_charge_slice(charges, nat);
        if d4_cache.ensure_rev_scf(q.as_ref())? {
            *energy += d4_cache.cached_scf_energy.unwrap();
            return Ok(());
        }

        if let D4DispersionModel::D4(standard) = model {
            // SCF asks for the accepted-density energy before it asks for that
            // density's next potential. Compute only `gw` + `dgwdq` (no `dgwdcn`)
            // so both scalars share one sparse factorized matvec.
            d4_cache.ensure_standard_flat_weights(standard, q.as_ref(), false, true)?;
            if let Some(cached_energy) = d4_cache.cached_scf_energy {
                *energy += cached_energy;
                return Ok(());
            }
            if !d4_cache.cached_full_vvec_valid {
                apply_standard_d4_cached_kernel_into(model, structure, d4_cache)?;
                d4_cache.cached_full_vvec_valid = true;
            }

            let gw = d4_cache.gw_flat.as_slice();
            let dgwdq = d4_cache.dgwdq_flat.as_slice();
            let vvec = d4_cache
                .vvec
                .as_ref()
                .expect("D4 cache allocation must provide vvec");
            let element_indices = d4_cache.element_indices.as_slice();
            let mut computed_energy = 0.0;
            let mut computed_potential = Array1::<Real>::zeros(nat);
            for iat in 0..nat {
                let nref = standard.reference_count(element_indices[iat]).min(mref);
                let base = iat * mref;
                let mut pot = 0.0;
                for iref in 0..nref {
                    let v = vvec[base + iref];
                    computed_energy += 0.5 * v * gw[base + iref];
                    pot += v * dgwdq[base + iref];
                }
                computed_potential[iat] = pot;
            }
            d4_cache.cached_scf_energy = Some(computed_energy);
            d4_cache.cached_scf_potential = Some(computed_potential);
            *energy += computed_energy;
            return Ok(());
        }

        // Multi-coupling D4S path
        d4_cache.ensure_weight_state(model, structure, q.as_ref(), true);
        if let Some(cached_energy) = d4_cache.cached_scf_energy {
            *energy += cached_energy;
            return Ok(());
        }

        let gwvec = d4_cache
            .gwvec
            .as_ref()
            .expect("D4 cache allocation must provide gwvec");
        let dispmat = d4_cache.dispmat.as_ref().ok_or_else(|| {
            Error::InvalidInput("D4 dispersion matrix cache not available after update".to_string())
        })?;
        let dgwdq = d4_cache
            .dgwdq
            .as_ref()
            .expect("D4 cache allocation must provide dgwdq");
        let element_indices = d4_cache.element_indices_for(nat)?;
        if d4_cache.active_dispersion_partners.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4 multi-coupling active-pair cache has {} rows, expected {nat}",
                d4_cache.active_dispersion_partners.len()
            )));
        }
        let mut computed_energy = 0.0;
        let mut computed_potential = Array1::<Real>::zeros(nat);
        for iat in 0..nat {
            let izp = element_indices[iat];
            for &jat in &d4_cache.active_dispersion_partners[iat] {
                let jzp = element_indices[jat];
                for iref in 0..model.reference_count(izp).min(mref) {
                    for jref in 0..model.reference_count(jzp).min(mref) {
                        let dispersion_element = dispmat[[iref, iat, jref, jat]];
                        let partner_weight = gwvec[[jref, jat, iat]];
                        computed_energy +=
                            0.5 * dispersion_element * gwvec[[iref, iat, jat]] * partner_weight;
                        computed_potential[iat] +=
                            dispersion_element * dgwdq[[iref, iat, jat]] * partner_weight;
                    }
                }
            }
        }
        d4_cache.cached_scf_energy = Some(computed_energy);
        d4_cache.cached_scf_potential = Some(computed_potential);
        *energy += computed_energy;
        Ok(())
    }

    pub fn scf_energies(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
    ) -> Result<Array1<Real>> {
        let nat = structure.natoms;
        if nat == 0 || (nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None) {
            return Ok(Array1::zeros(nat));
        }
        let model = &self.model;
        let mref = model.max_reference_count();
        let q = normalized_charge_slice(charges, nat);
        if let Some(factors) = d4_cache.rev_factor.as_ref() {
            if q.iter().any(|x| !x.is_finite()) {
                return Err(Error::InvalidInput("D4S-rev needs finite charges".into()));
            }
            return Ok(factors.energy_potential(q.as_ref()).0);
        }

        let mut energies = Array1::zeros(nat);

        if let D4DispersionModel::D4(standard) = model {
            d4_cache.ensure_standard_flat_weights(standard, q.as_ref(), false, false)?;
            if !d4_cache.cached_full_vvec_valid {
                apply_standard_d4_cached_kernel_into(model, structure, d4_cache)?;
                d4_cache.cached_full_vvec_valid = true;
            }

            let gw = d4_cache.gw_flat.as_slice();
            let vvec = d4_cache
                .vvec
                .as_ref()
                .expect("D4 cache allocation must provide vvec");
            let element_indices = d4_cache.element_indices.as_slice();
            for iat in 0..nat {
                let nref = standard.reference_count(element_indices[iat]).min(mref);
                let base = iat * mref;
                let mut e_i = 0.0;
                for iref in 0..nref {
                    e_i += 0.5 * vvec[base + iref] * gw[base + iref];
                }
                energies[iat] = e_i;
            }
            return Ok(energies);
        }

        d4_cache.ensure_weight_state(model, structure, q.as_ref(), false);
        let gwvec = d4_cache
            .gwvec
            .as_ref()
            .expect("D4 cache allocation must provide gwvec");
        let dispmat = d4_cache.dispmat.as_ref().ok_or_else(|| {
            Error::InvalidInput("D4 dispersion matrix cache not available after update".to_string())
        })?;
        let element_indices = d4_cache.element_indices_for(nat)?;
        if d4_cache.active_dispersion_partners.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4 multi-coupling active-pair cache has {} rows, expected {nat}",
                d4_cache.active_dispersion_partners.len()
            )));
        }
        for iat in 0..nat {
            let izp = element_indices[iat];
            for &jat in &d4_cache.active_dispersion_partners[iat] {
                let jzp = element_indices[jat];
                for iref in 0..model.reference_count(izp).min(mref) {
                    for jref in 0..model.reference_count(jzp).min(mref) {
                        energies[iat] += 0.5
                            * dispmat[[iref, iat, jref, jat]]
                            * gwvec[[iref, iat, jat]]
                            * gwvec[[jref, jat, iat]];
                    }
                }
            }
        }
        Ok(energies)
    }

    /// Evaluate gradient contributions from the selfconsistent dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_gradient
    pub fn scf_gradient(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
    ) -> Result<Array2<Real>> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        self.accumulate_scf_gradient_maybe_sigma(
            structure,
            d4_cache,
            charges,
            &mut gradient,
            None,
        )?;
        Ok(gradient)
    }

    pub fn accumulate_scf_gradient_sigma(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        self.accumulate_scf_gradient_maybe_sigma(
            structure,
            d4_cache,
            charges,
            gradient,
            Some(sigma),
        )
    }

    fn accumulate_scf_gradient_maybe_sigma(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
        gradient: &mut Array2<Real>,
        mut sigma: Option<&mut Array2<Real>>,
    ) -> Result<()> {
        let nat = structure.natoms;
        if nat == 0 || (nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None) {
            return Ok(());
        }

        let q = normalized_charge_slice(charges, nat);
        let model = &self.model;
        let gradient_debug = d4_gradient_debug_enabled();
        let deriv_debug = d4_deriv_debug_enabled();
        let pair_debug = gradient_debug || deriv_debug;

        // Fast zero-N^2-C6 hot path for standard D4 (`ncoup == 1`) when debug
        // snapshots are not enabled.
        if let D4DispersionModel::D4(standard) = model {
            if !pair_debug {
                d4_cache.ensure_standard_flat_weights(standard, q.as_ref(), true, false)?;
                let _ = self.ensure_pair_cache_with_grad(structure, d4_cache)?;
                let debug_pair_split = d4_pair_split_debug_enabled();
                let mut split = debug_pair_split.then(|| pair::PairSplitDebug::new(nat));
                let mut dedcn = Array1::zeros(nat);
                let mref = standard.max_reference_count();
                {
                    let pairs = d4_cache
                        .pair_cache
                        .as_ref()
                        .expect("pair_cache was ensured");
                    pairs.accumulate_derivatives_flat(
                        standard,
                        &d4_cache.element_indices,
                        &d4_cache.gw_flat,
                        &d4_cache.dgwdcn_flat,
                        mref,
                        gradient,
                        sigma.as_deref_mut(),
                        &mut dedcn,
                        split.as_mut(),
                    );
                }
                if let Some(split) = split.as_ref() {
                    debug_print_d4_gradient_if_requested(
                        "pair_self",
                        &Array2::zeros((nat, 3)),
                        &split.self_sigma,
                        Some(&split.self_dedcn),
                    );
                    debug_print_d4_gradient_if_requested(
                        "pair_cross",
                        gradient,
                        &split.cross_sigma,
                        Some(&split.cross_dedcn),
                    );
                }
                self.accumulate_cn_chain_rule(
                    structure,
                    d4_cache,
                    dedcn.as_slice().expect("contiguous dedcn"),
                    gradient,
                    sigma,
                )?;
                return Ok(());
            }
        }

        // Fast zero-N^2-C6 hot path for factored D4S-rev when debug snapshots are disabled.
        if !pair_debug && d4_cache.rev_factor.is_some() {
            let _ = self.ensure_pair_cache_with_grad(structure, d4_cache)?;
            let debug_pair_split = d4_pair_split_debug_enabled();
            let mut split = debug_pair_split.then(|| pair::PairSplitDebug::new(nat));
            let mut dedcn = Array1::zeros(nat);
            {
                let factors = d4_cache.rev_factor.as_ref().expect("rev_factor checked");
                let (values, _) = factors.charge_values(q.as_ref());
                let pairs = d4_cache
                    .pair_cache
                    .as_ref()
                    .expect("pair_cache was ensured");
                pairs.accumulate_derivatives_with(
                    gradient,
                    sigma.as_deref_mut(),
                    &mut dedcn,
                    split.as_mut(),
                    |i, j| factors.pair_c6_deriv_scaled(i, j, &values),
                );
            }
            if let Some(split) = split.as_ref() {
                debug_print_d4_gradient_if_requested(
                    "pair_self",
                    &Array2::zeros((nat, 3)),
                    &split.self_sigma,
                    Some(&split.self_dedcn),
                );
                debug_print_d4_gradient_if_requested(
                    "pair_cross",
                    gradient,
                    &split.cross_sigma,
                    Some(&split.cross_dedcn),
                );
            }
            self.accumulate_cn_chain_rule(
                structure,
                d4_cache,
                dedcn.as_slice().expect("contiguous dedcn"),
                gradient,
                sigma,
            )?;
            return Ok(());
        }

        d4_cache.ensure_q_state(model, structure, q.as_ref());
        let _ = self.ensure_pair_cache_with_grad(structure, d4_cache)?;
        let mut dedcn = Array1::zeros(nat);

        if pair_debug {
            let mut pair_gradient = Array2::zeros((nat, 3));
            let mut pair_sigma = Array2::zeros((3, 3));
            {
                let (c6, dc6dcn, _) = d4_cache.cached_state();
                let pairs = d4_cache
                    .pair_cache
                    .as_ref()
                    .expect("pair_cache was ensured");
                let debug_pair_split = d4_pair_split_debug_enabled();
                let mut split = debug_pair_split.then(|| pair::PairSplitDebug::new(nat));
                pairs.accumulate_derivatives_dense(
                    c6,
                    dc6dcn,
                    &mut pair_gradient,
                    Some(&mut pair_sigma),
                    &mut dedcn,
                    split.as_mut(),
                );
                if let Some(split) = split.as_ref() {
                    debug_print_d4_gradient_if_requested(
                        "pair_self",
                        &Array2::zeros((nat, 3)),
                        &split.self_sigma,
                        Some(&split.self_dedcn),
                    );
                    debug_print_d4_gradient_if_requested(
                        "pair_cross",
                        &pair_gradient,
                        &split.cross_sigma,
                        Some(&split.cross_dedcn),
                    );
                }
            }
            debug_print_d4_gradient_if_requested("pair", &pair_gradient, &pair_sigma, Some(&dedcn));
            *gradient += &pair_gradient;
            if let Some(sig) = sigma.as_deref_mut() {
                *sig += &pair_sigma;
            }

            let mut chain_gradient = Array2::zeros((nat, 3));
            let mut chain_sigma = Array2::zeros((3, 3));
            self.accumulate_cn_chain_rule(
                structure,
                d4_cache,
                dedcn.as_slice().expect("contiguous dedcn"),
                &mut chain_gradient,
                Some(&mut chain_sigma),
            )?;
            *gradient += &chain_gradient;
            if let Some(sig) = sigma.as_deref_mut() {
                *sig += &chain_sigma;
            }

            debug_print_d4_gradient_if_requested(
                "chain",
                &chain_gradient,
                &chain_sigma,
                Some(&dedcn),
            );
            let total_sigma_fallback;
            let total_sigma_ref = if let Some(sig) = sigma.as_deref() {
                sig
            } else {
                total_sigma_fallback = &pair_sigma + &chain_sigma;
                &total_sigma_fallback
            };
            debug_print_d4_gradient_if_requested("total", gradient, total_sigma_ref, Some(&dedcn));
            if deriv_debug {
                let (_, dc6dcn, dc6dq) = d4_cache.cached_state();
                let gwdcn0 = d4_cache
                    .cached_gwdcn
                    .as_ref()
                    .map(|g| g.index_axis(Axis(2), 0).to_owned())
                    .unwrap_or_else(|| Array2::zeros((model.max_reference_count(), nat)));
                let q_owned = Array1::from_vec(q.into_owned());
                debug_print_d4_deriv_if_requested(
                    &q_owned,
                    &gwdcn0,
                    dc6dcn,
                    dc6dq,
                    &dedcn,
                    &pair_sigma,
                    &chain_sigma,
                );
            }
        } else {
            let debug_pair_split = d4_pair_split_debug_enabled();
            let mut split = debug_pair_split.then(|| pair::PairSplitDebug::new(nat));
            {
                let (c6, dc6dcn, _) = d4_cache.cached_state();
                let pairs = d4_cache
                    .pair_cache
                    .as_ref()
                    .expect("pair_cache was ensured");
                pairs.accumulate_derivatives_dense(
                    c6,
                    dc6dcn,
                    gradient,
                    sigma.as_deref_mut(),
                    &mut dedcn,
                    split.as_mut(),
                );
            }
            if let Some(split) = split.as_ref() {
                debug_print_d4_gradient_if_requested(
                    "pair_self",
                    &Array2::zeros((nat, 3)),
                    &split.self_sigma,
                    Some(&split.self_dedcn),
                );
                debug_print_d4_gradient_if_requested(
                    "pair_cross",
                    gradient,
                    &split.cross_sigma,
                    Some(&split.cross_dedcn),
                );
            }
            self.accumulate_cn_chain_rule(
                structure,
                d4_cache,
                dedcn.as_slice().expect("contiguous dedcn"),
                gradient,
                sigma,
            )?;
        }

        Ok(())
    }

    pub fn scf_gradient_sigma(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        self.accumulate_scf_gradient_sigma(
            structure,
            d4_cache,
            charges,
            &mut gradient,
            &mut sigma,
        )?;
        Ok((gradient, sigma))
    }

    /// Evaluate the exact fixed-charge mixed derivative `(d^2 E_D4 / dq dR) . dq`
    /// and corresponding strain derivative `(d^2 E_D4 / dq d_eps) . dq` along
    /// `response_wavefunction.qat` at fixed `base_wavefunction.qat`.
    pub fn accumulate_scf_gradient_sigma_response(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        base_charges: &[Real],
        response_charges: &[Real],
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        let nat = structure.natoms;
        if nat == 0 || (nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None) {
            return Ok(());
        }

        let q = normalized_charge_slice(base_charges, nat);
        let dq = normalized_charge_slice(response_charges, nat);
        if q.iter().any(|x| !x.is_finite()) || dq.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "D4S-rev response needs finite atom charges".into(),
            ));
        }
        if d4_cache.rev_factor.is_none() {
            return Err(Error::InvalidInput(
                "analytic SCF dispersion gradient response requires the D4S-rev factorized backend"
                    .to_string(),
            ));
        }
        let _ = self.ensure_pair_cache_with_grad(structure, d4_cache)?;
        let mut dedcn = Array1::zeros(nat);
        {
            let rev = d4_cache.rev_factor.as_ref().expect("rev_factor checked");
            let (values, first) = rev.charge_values(q.as_ref());
            let dn: Vec<Real> = first
                .iter()
                .zip(dq.as_ref().iter())
                .map(|(&di, &dqi)| di * dqi)
                .collect();
            let pairs = d4_cache
                .pair_cache
                .as_ref()
                .expect("pair_cache was ensured");
            pairs.accumulate_derivatives_with(
                gradient,
                Some(sigma),
                &mut dedcn,
                None,
                |i, j| rev.pair_c6_deriv_response(i, j, &values, &dn),
            );
        }
        self.accumulate_cn_chain_rule(
            structure,
            d4_cache,
            dedcn.as_slice().expect("contiguous dedcn"),
            gradient,
            Some(sigma),
        )?;
        Ok(())
    }

    /// Evaluate charge dependent potential shift from the dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_potential
    pub fn scf_potential(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
    ) -> Result<Array1<Real>> {
        let nat = structure.natoms;
        let mut potential = Array1::zeros(nat);
        self.accumulate_scf_potential_impl(structure, d4_cache, charges, &mut potential)?;
        Ok(potential)
    }

    pub fn accumulate_scf_potential(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
        potential: &mut Array1<Real>,
    ) -> Result<()> {
        self.accumulate_scf_potential_impl(structure, d4_cache, charges, potential)
    }

    pub fn accumulate_scf_potential_response(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        base_charges: &[Real],
        response_charges: &[Real],
        potential: &mut Array1<Real>,
    ) -> Result<()> {
        self.accumulate_scf_potential_response_impl(
            structure,
            d4_cache,
            base_charges,
            response_charges,
            potential,
        )
    }
}

impl D4Dispersion {
    fn accumulate_scf_potential_response_impl(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        base_charges: &[Real],
        response_charges: &[Real],
        potential: &mut Array1<Real>,
    ) -> Result<()> {
        let nat = structure.natoms;
        let active_nat = nat.min(potential.len());
        if active_nat == 0
            || (active_nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None)
        {
            return Ok(());
        }

        if let Some(rev) = d4_cache.rev_factor.as_ref() {
            let q = normalized_charge_slice(base_charges, nat);
            let dq = normalized_charge_slice(response_charges, nat);
            let response = rev.potential_response(q.as_ref(), dq.as_ref());
            for iat in 0..active_nat {
                potential[iat] += response[iat];
            }
            return Ok(());
        }
        let standard = self.model.as_standard().ok_or_else(|| {
            Error::InvalidInput(
                "analytic SCF potential response requires the standard D4 backend".to_string(),
            )
        })?;
        if standard.ncoup != 1 {
            return Err(Error::InvalidInput(format!(
                "analytic SCF potential response requires one coupling channel, got {}",
                standard.ncoup
            )));
        }

        let has_pairs = d4_cache
            .pair_cache
            .as_ref()
            .map(|p| p.has_symmetric_adjacency())
            .unwrap_or(false);
        if !has_pairs {
            return Err(Error::InvalidInput(
                "D4 dispersion pair cache not available after update".to_string(),
            ));
        }

        let q = normalized_charge_slice(base_charges, nat);
        let dq = normalized_charge_slice(response_charges, nat);
        let q = q.as_ref();
        let dq = dq.as_ref();
        d4_cache.ensure_standard_flat_weights(standard, q, false, true)?;
        if !d4_cache.cached_full_vvec_valid {
            apply_standard_d4_cached_kernel_into(&self.model, structure, d4_cache)?;
            d4_cache.cached_full_vvec_valid = true;
        }

        let mref = standard.max_reference_count();
        let element_indices = d4_cache.element_indices_for(nat)?;
        let species_atoms = d4_cache.species_atoms_for(standard.unique_vec.len())?;

        let gw = d4_cache.gw_flat.as_slice();
        let dgwdq = d4_cache.dgwdq_flat.as_slice();
        let vvec = d4_cache
            .vvec
            .as_ref()
            .expect("D4 cache allocation must provide vvec");
        let pairs = d4_cache
            .pair_cache
            .as_ref()
            .expect("standard D4 response requires pair cache");

        let mut dgw_flat = vec![0.0; nat * mref];
        let mut d2gwdq_flat = vec![0.0; nat * mref];
        for iat in 0..nat {
            let izp = element_indices[iat];
            let zi = standard.zeff[izp];
            let gi = standard.eta[izp] * standard.gc;
            let qmod = q[iat] + zi;
            let qstep = dq[iat];
            let base = iat * mref;
            for iref in 0..standard.reference_count(izp).min(mref) {
                dgw_flat[base + iref] = dgwdq[base + iref] * qstep;
                let qref = standard.ref_q(izp, iref) + zi;
                let zeta_value = zeta(standard.ga, gi, qref, qmod);
                let gwk = if zeta_value.abs() > Real::EPSILON {
                    gw[base + iref] / zeta_value
                } else {
                    0.0
                };
                d2gwdq_flat[base + iref] = gwk * d2zeta_dq2(standard.ga, gi, qref, qmod) * qstep;
            }
        }

        let mut dvvec = vec![0.0; nat * mref];
        let mut scratch = vec![0.0; nat * mref];
        pairs.apply_factorized_flat(
            &self.model,
            element_indices,
            species_atoms,
            &dgw_flat,
            1.0,
            &mut scratch,
            &mut dvvec,
            mref,
        );

        for iat in 0..active_nat {
            let izp = element_indices[iat];
            let base = iat * mref;
            for iref in 0..standard.reference_count(izp).min(mref) {
                potential[iat] += dvvec[base + iref] * dgwdq[base + iref]
                    + vvec[base + iref] * d2gwdq_flat[base + iref];
            }
        }

        Ok(())
    }

    fn accumulate_scf_potential_impl(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        charges: &[Real],
        potential: &mut Array1<Real>,
    ) -> Result<()> {
        let nat = structure.natoms.min(potential.len());
        if nat == 0 || (nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None) {
            return Ok(());
        }

        let model = &self.model;
        let mref = model.max_reference_count();
        let q = normalized_charge_slice(charges, structure.natoms);
        if d4_cache.ensure_rev_scf(q.as_ref())? {
            d4_cache.debug_potential_calls += 1;
            for (target, value) in potential
                .iter_mut()
                .take(nat)
                .zip(d4_cache.cached_scf_potential.as_ref().unwrap())
            {
                *target += *value;
            }
            return Ok(());
        }

        if let D4DispersionModel::D4(standard) = model {
            let storage_exists = d4_cache
                .pair_cache
                .as_ref()
                .map(|p| p.has_symmetric_adjacency())
                .unwrap_or(false);
            if !storage_exists {
                return Err(Error::InvalidInput(
                    "D4 dispersion cache not available after update".to_string(),
                ));
            }

            d4_cache.debug_potential_calls += 1;
            let debug_iter = d4_cache.debug_potential_calls;

            d4_cache.ensure_standard_flat_weights(standard, q.as_ref(), false, true)?;
            if let Some(cached_potential) = d4_cache.cached_scf_potential.as_ref() {
                if cached_potential.len() >= nat {
                    for iat in 0..nat {
                        potential[iat] += cached_potential[iat];
                    }
                    return Ok(());
                }
            }

            if !d4_cache.cached_full_vvec_valid {
                apply_standard_d4_cached_kernel_into(model, structure, d4_cache)?;
                d4_cache.cached_full_vvec_valid = true;
            }
            let gw = d4_cache.gw_flat.as_slice();
            let dgwdq = d4_cache.dgwdq_flat.as_slice();
            let vvec = d4_cache
                .vvec
                .as_ref()
                .expect("D4 cache allocation must provide vvec");
            let element_indices = d4_cache.element_indices.as_slice();
            let mut computed_energy = 0.0;
            let mut computed_potential = Array1::<Real>::zeros(nat);
            for iat in 0..nat {
                let nref = standard.reference_count(element_indices[iat]).min(mref);
                let base = iat * mref;
                let mut pot = 0.0;
                for iref in 0..nref {
                    let v = vvec[base + iref];
                    pot += v * dgwdq[base + iref];
                    computed_energy += 0.5 * v * gw[base + iref];
                }
                potential[iat] += pot;
                computed_potential[iat] = pot;
            }
            if nat == structure.natoms {
                d4_cache.cached_scf_energy = Some(computed_energy);
                d4_cache.cached_scf_potential = Some(computed_potential);
            }

            if env_flag_set("TB_DEBUG_D4_POT") {
                let full_nat = structure.natoms;
                let gwvec0 = flat_to_array2(gw, mref, full_nat);
                let dgwdq0 = flat_to_array2(dgwdq, mref, full_nat);
                let vvec0 = flat_to_array2(vvec, mref, full_nat);
                let vvec_eff = &vvec0 * &dgwdq0;
                debug_print_d4_potential_if_requested(
                    debug_iter,
                    q.as_ref(),
                    &gwvec0,
                    &dgwdq0,
                    &vvec_eff,
                    potential,
                );
            }
            return Ok(());
        }

        // Multi-coupling D4S path
        if d4_cache.dispmat.is_none() {
            return Err(Error::InvalidInput(
                "D4 dispersion cache not available after update".to_string(),
            ));
        }

        d4_cache.debug_potential_calls += 1;
        d4_cache.ensure_weight_state(model, structure, q.as_ref(), true);
        if let Some(cached_potential) = d4_cache.cached_scf_potential.as_ref() {
            if cached_potential.len() >= nat {
                for iat in 0..nat {
                    potential[iat] += cached_potential[iat];
                }
                return Ok(());
            }
        }

        let gwvec = d4_cache
            .gwvec
            .as_ref()
            .expect("D4 cache allocation must provide gwvec");
        let dgwdq = d4_cache
            .dgwdq
            .as_ref()
            .expect("D4 cache allocation must provide dgwdq");
        let dispmat = d4_cache.dispmat.as_ref().expect("dispmat must exist");
        let element_indices = d4_cache.element_indices_for(structure.natoms)?;
        if d4_cache.active_dispersion_partners.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "D4 multi-coupling active-pair cache has {} rows, expected {}",
                d4_cache.active_dispersion_partners.len(),
                structure.natoms
            )));
        }
        let mut computed_energy = 0.0;
        let mut computed_potential = Array1::<Real>::zeros(nat);
        for iat in 0..nat {
            let izp = element_indices[iat];
            for &jat in &d4_cache.active_dispersion_partners[iat] {
                let jzp = element_indices[jat];
                for iref in 0..model.reference_count(izp).min(mref) {
                    for jref in 0..model.reference_count(jzp).min(mref) {
                        let dispersion_element = dispmat[[iref, iat, jref, jat]];
                        let partner_weight = gwvec[[jref, jat, iat]];
                        let potential_value =
                            dispersion_element * dgwdq[[iref, iat, jat]] * partner_weight;
                        potential[iat] += potential_value;
                        computed_potential[iat] += potential_value;
                        computed_energy +=
                            0.5 * dispersion_element * gwvec[[iref, iat, jat]] * partner_weight;
                    }
                }
            }
        }
        if nat == structure.natoms {
            d4_cache.cached_scf_energy = Some(computed_energy);
            d4_cache.cached_scf_potential = Some(computed_potential);
        }

        Ok(())
    }
}


/// Result of a standalone EEQ2019-D4 dispersion evaluation.
#[derive(Debug, Clone)]
pub struct EeqD4Result {
    /// Total dispersion energy (`pair_energy + atm_energy`), in Hartree.
    pub energy: Real,
    /// Two-body pair dispersion energy, in Hartree.
    pub pair_energy: Real,
    /// Three-body ATM dispersion energy, in Hartree.
    pub atm_energy: Real,
    /// EEQ2019 atomic partial charges, in electron units.
    pub charges: Vec<Real>,
    /// Analytical Cartesian gradient (including EEQ charge-response adjoint), in Hartree/Bohr.
    pub gradient: Option<Array2<Real>>,
    /// Analytical lattice virial `sigma` (including EEQ charge-response adjoint), in Hartree.
    pub virial: Option<Array2<Real>>,
}

impl D4Dispersion {
    /// Evaluate standalone EEQ2019 DFT-D4 energy and optional analytical gradient/virial
    /// (including the constrained EEQ2019 charge-response adjoint).
    ///
    /// The charge solve and dispersion terms use the same wrapped geometry.
    pub fn evaluate_eeq(
        &self,
        structure: &Structure,
        cache: &mut DispersionCache,
        with_derivatives: bool,
    ) -> Result<EeqD4Result> {
        let eeq = crate::d4::charges::Eeq2019State::new(structure, structure.total_charge)
            .ok_or_else(|| Error::Numerical("native DFT-D4 EEQ2019 solve failed".into()))?;
        let charges = eeq.charges().to_vec();
        let structure = eeq.structure();
        let (atm_energy, non_scf_derivatives) = if with_derivatives {
            let (energy, gradient, virial) = self.non_scf_full(structure, cache)?;
            (energy, Some((gradient, virial)))
        } else {
            self.update_for_request(structure, cache, false)?;
            let energy = self.compute_non_scf_energy(structure, cache)?;
            (energy, None)
        };
        let pair_energy = self.scf_energy(structure, cache, &charges)?;
        let energy = atm_energy + pair_energy;
        let (gradient, virial) = if let Some((mut gradient, mut virial)) = non_scf_derivatives {
            let (pair_gradient, pair_virial) =
                self.scf_gradient_sigma(structure, cache, &charges)?;
            gradient += &pair_gradient;
            virial += &pair_virial;
            let potential = self.scf_potential(structure, cache, &charges)?;
            let response = eeq
                .contract_response(potential.as_slice().unwrap_or(&[]))
                .ok_or_else(|| {
                    Error::Numerical("native DFT-D4 EEQ2019 charge-response solve failed".into())
                })?;
            for atom in 0..structure.natoms {
                for axis in 0..3 {
                    gradient[[atom, axis]] += response.gradient[atom][axis];
                }
            }
            for row in 0..3 {
                for col in 0..3 {
                    virial[[row, col]] += response.virial[(row, col)];
                }
            }
            (Some(gradient), Some(virial))
        } else {
            (None, None)
        };
        Ok(EeqD4Result {
            energy,
            pair_energy,
            atm_energy,
            charges,
            gradient,
            virial,
        })
    }
}
