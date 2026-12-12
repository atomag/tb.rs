// CoreHamiltonian constructors, matrix assembly, and parameter accessors.
// Associated items included inside impl CoreHamiltonian.

impl CoreHamiltonian {
    // Resident SCF uses the method tag and reference occupations. The device
    // owns H0. Only an explicit host query needs the diatomic parameter tables.
    #[cfg(feature = "webgpu")]
    pub(crate) fn molecular_gxtb_reference(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let element_map = gxtb_h0_basis_type_elements(structure, basis)?;
        let ntyp = element_map.len();
        let mshell = basis.max_shell_per_element();
        let mut refocc = Array2::zeros((mshell, ntyp));
        for (i, element) in element_map.iter().enumerate() {
            let z = usize::from(element.atomic_number());
            let count = basis.nsh_id[i];
            if gxtb_h0_shell_count(z) != Some(count) || count > mshell {
                return Err(Error::InvalidInput("invalid molecular reference shell layout".into()));
            }
            for shell in 0..count {
                refocc[[shell, i]] = gxtb_xtb_param_data::H0_REFERENCE_OCC[z - 1][shell];
            }
        }
        Ok(Self {
            method: CoreMethod::Gxtb,
            ntyp, mshell, element_map, refocc,
            selfenergy: Array2::zeros((0, 0)),
            kcn: Array2::zeros((0, 0)),
            kcn_en: Array2::zeros((0, 0)),
            kq1: Array2::zeros((0, 0)),
            kq2: Array2::zeros((0, 0)),
            hscale: Array4::zeros((0, 0, 0, 0)),
            shpoly: Array2::zeros((0, 0)),
            shpoly2: Array2::zeros((0, 0)),
            shpoly4: Array2::zeros((0, 0)),
            rad: Array1::zeros(0),
            ksig: Array2::zeros((0, 0)),
            kpi: Array2::zeros((0, 0)),
            kdel: Array2::zeros((0, 0)),
        })
    }

    fn from_parameter_tables(
        structure: &Structure,
        basis: &BasisSet,
        tables: H0ParameterTables<'_>,
    ) -> Result<Self> {
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let mut kq1 = Array2::zeros((mshell, ntyp));
        let mut kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let shpoly2 = Array2::zeros((mshell, ntyp));
        let shpoly4 = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            rad[[type_idx]] = shell_cutoff_radius(z);

            for shell in 0..mshell {
                if shell < tables.selfenergy[z].len() {
                    selfenergy[[shell, type_idx]] = tables.selfenergy[z][shell];
                }
                if shell < tables.kq1[z].len() {
                    kq1[[shell, type_idx]] = tables.kq1[z][shell];
                }
                if shell < tables.kq2[z].len() {
                    kq2[[shell, type_idx]] = tables.kq2[z][shell];
                }

                if let Some(param_idx) =
                    h0_shell_value_index(basis, ntyp, type_idx, shell, tables.angular_shell_values)
                {
                    if param_idx < tables.kcn[z].len() {
                        kcn[[shell, type_idx]] = tables.kcn[z][param_idx];
                    }
                    if param_idx < tables.shpoly[z].len() {
                        shpoly[[shell, type_idx]] = tables.shpoly[z][param_idx];
                    }
                    if param_idx < tables.refocc[z].len() {
                        refocc[[shell, type_idx]] = tables.refocc[z][param_idx];
                    }
                }
            }

            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;

                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        if shell_i < tables.hscale[z][other_z].len()
                            && shell_j < tables.hscale[z][other_z][shell_i].len()
                        {
                            hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                                tables.hscale[z][other_z][shell_i][shell_j];
                        }
                    }
                }

                ksig[[type_idx, other_type_idx]] = tables.ksig[z][other_z];
                kpi[[type_idx, other_type_idx]] = tables.kpi[z][other_z];
                kdel[[type_idx, other_type_idx]] = tables.kdel[z][other_z];
            }
        }

        Ok(Self {
            method: tables.method,
            ntyp,
            mshell,
            element_map: unique_elements,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            shpoly2,
            shpoly4,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a new GFN2-xTB Hamiltonian
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `basis` - Basis set
    pub fn new_gfn2(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let kq1 = Array2::zeros((mshell, ntyp));
        let kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let shpoly2 = Array2::zeros((mshell, ntyp));
        let shpoly4 = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let ksig = Array2::ones((ntyp, ntyp));
        let kpi = Array2::ones((ntyp, ntyp));
        let kdel = Array2::ones((ntyp, ntyp));

        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            if z == 0 || z > parameters::basis::MAX_ELEM {
                continue;
            }
            rad[[type_idx]] = shell_cutoff_radius(z);

            for shell in 0..mshell {
                if shell < parameters::basis::MAX_SHELL {
                    selfenergy[[shell, type_idx]] = parameters::h0::GFN2_SELFENERGY[z][shell];
                }
                if let Some(param_idx) = h0_shell_value_index(basis, ntyp, type_idx, shell, true) {
                    if param_idx < parameters::basis::MAX_SHELL {
                        kcn[[shell, type_idx]] = parameters::h0::GFN2_KCN[z][param_idx];
                        shpoly[[shell, type_idx]] = parameters::h0::GFN2_SHPOLY[z][param_idx];
                        refocc[[shell, type_idx]] = parameters::h0::GFN2_REFOCC[z][param_idx];
                    }
                }
            }

            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;
                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                            gfn2_h0_hscale(z, other_z, shell_i, shell_j);
                    }
                }
            }
        }

        Ok(Self {
            method: CoreMethod::Gfn2,
            ntyp,
            mshell,
            element_map: unique_elements,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            shpoly2,
            shpoly4,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }
    /// Create a new g-xTB H0 object from the real extracted g-xTB tables.
    ///
    /// This mirrors the closed `new_gxtb_h0spec`/H0 accessor split:
    ///
    /// - SI Sec. 1.7.1, Eq. 65 shell levels are copied by q-vSZP shell index
    ///   from `ps_h0_selfenergy` and `ps_h0_selfenergy_cn`.
    /// - SI Eq. 67 prints a first-order shell polynomial in `R_AB/R_AB^cov`.
    ///   The closed generic H0 object has a wider contract: a zero base
    ///   square-root slot plus decompiled `get_shpoly2` and `get_shpoly4`
    ///   slots for the linear and quadratic-distance terms.
    /// - SI Eq. 64 global Wolfsberg scaling uses the angular matrix recovered
    ///   from decompiled `new_gxtb_h0spec`/`get_hscale`.
    /// - Diatomic-frame sigma/pi/delta scales use decompiled `get_diat_scale`.
    ///
    /// g-xTB has no GFN-style H0 charge-shift accessor in the recovered x64
    /// spec object; charge dependence enters the q-vSZP basis update instead.
    pub fn new_gxtb(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let element_map = gxtb_h0_basis_type_elements(structure, basis)?;
        let ntyp = element_map.len();
        let mshell = basis.max_shell_per_element();

        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let kq1 = Array2::zeros((mshell, ntyp));
        let kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let shpoly = Array2::zeros((mshell, ntyp));
        let mut shpoly2 = Array2::zeros((mshell, ntyp));
        let mut shpoly4 = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        for (type_idx, &element) in element_map.iter().enumerate() {
            let z = element.atomic_number() as usize;
            let z0 = gxtb_element_index(z).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB H0 has no parameter table for atomic number {z}"
                ))
            })?;
            let basis_shells = *basis.nsh_id.get(type_idx).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB H0 basis is missing shell count for element type {type_idx}"
                ))
            })?;
            let expected_shells = gxtb_xtb_param_data::NSHELL[z0];
            if basis_shells != expected_shells {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 needs q-vSZP shell layout for atomic number {z}: expected {expected_shells} shells, got {basis_shells}"
                )));
            }

            rad[[type_idx]] = gxtb_h0_radius(z).ok_or_else(|| {
                Error::InvalidInput(format!("g-xTB H0 missing radius for atomic number {z}"))
            })?;
            for shell in 0..basis_shells {
                let angular =
                    h0_basis_shell_angular(basis, ntyp, type_idx, shell).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB H0 could not read angular momentum for type {type_idx} shell {shell}"
                        ))
                    })?;
                selfenergy[[shell, type_idx]] = gxtb_h0_selfenergy(z, shell).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing selfenergy for atomic number {z} shell {shell}"
                    ))
                })?;
                kcn[[shell, type_idx]] = gxtb_h0_cn_shift(z, shell).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing CN shift for atomic number {z} shell {shell}"
                    ))
                })?;
                shpoly2[[shell, type_idx]] = gxtb_h0_shpoly2(z, angular).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing shpoly2 for atomic number {z} angular momentum {angular}"
                    ))
                })?;
                shpoly4[[shell, type_idx]] = gxtb_h0_shpoly4(z, angular).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing shpoly4 for atomic number {z} angular momentum {angular}"
                    ))
                })?;
                refocc[[shell, type_idx]] = gxtb_h0_reference_occ(z, shell).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing reference occupation for atomic number {z} shell {shell}"
                    ))
                })?;
            }

            for (other_type_idx, &other_element) in element_map.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;
                let other_z0 = gxtb_element_index(other_z).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 has no parameter table for atomic number {other_z}"
                    ))
                })?;
                let other_basis_shells = *basis.nsh_id.get(other_type_idx).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 basis is missing shell count for element type {other_type_idx}"
                    ))
                })?;
                let other_expected_shells = gxtb_xtb_param_data::NSHELL[other_z0];
                if other_basis_shells != other_expected_shells {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB H0 needs q-vSZP shell layout for atomic number {other_z}: expected {other_expected_shells} shells, got {other_basis_shells}"
                    )));
                }

                for shell_i in 0..basis_shells {
                    let angular_i =
                        h0_basis_shell_angular(basis, ntyp, type_idx, shell_i).ok_or_else(
                            || {
                                Error::InvalidInput(format!(
                                    "g-xTB H0 could not read angular momentum for type {type_idx} shell {shell_i}"
                                ))
                            },
                        )?;
                    for shell_j in 0..other_basis_shells {
                        let angular_j = h0_basis_shell_angular(
                            basis,
                            ntyp,
                            other_type_idx,
                            shell_j,
                        )
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "g-xTB H0 could not read angular momentum for type {other_type_idx} shell {shell_j}"
                            ))
                        })?;
                        hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                            gxtb_h0_angular_hscale(angular_i, angular_j).ok_or_else(|| {
                                Error::InvalidInput(format!(
                                    "g-xTB H0 missing hscale for angular momenta {angular_i}/{angular_j}"
                                ))
                            })?;
                    }
                }

                ksig[[type_idx, other_type_idx]] =
                    gxtb_h0_diatomic_scale(z, other_z, BondType::Sigma).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB H0 missing sigma scale for atomic numbers {z}/{other_z}"
                        ))
                    })?;
                kpi[[type_idx, other_type_idx]] = gxtb_h0_diatomic_scale(z, other_z, BondType::Pi)
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB H0 missing pi scale for atomic numbers {z}/{other_z}"
                        ))
                    })?;
                kdel[[type_idx, other_type_idx]] =
                    gxtb_h0_diatomic_scale(z, other_z, BondType::Delta).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB H0 missing delta scale for atomic numbers {z}/{other_z}"
                        ))
                    })?;
            }
        }

        Ok(Self {
            method: CoreMethod::Gxtb,
            ntyp,
            mshell,
            element_map,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            shpoly2,
            shpoly4,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a g-xTB-shaped Hamiltonian from caller-supplied parameter tables.
    ///
    /// This wires g-xTB into the existing H0 infrastructure without installing
    /// provisional parameter values. Use it with real extracted g-xTB tables.
    pub fn new_gxtb_from_tables(
        structure: &Structure,
        basis: &BasisSet,
        tables: GxtbH0ParameterTables<'_>,
    ) -> Result<Self> {
        let mut h0 = Self::from_parameter_tables(
            structure,
            basis,
            H0ParameterTables {
                method: CoreMethod::Gxtb,
                selfenergy: tables.selfenergy,
                kcn: tables.kcn,
                kq1: tables.kq1,
                kq2: tables.kq2,
                hscale: tables.hscale,
                shpoly: tables.shpoly,
                refocc: tables.refocc,
                ksig: tables.ksig,
                kpi: tables.kpi,
                kdel: tables.kdel,
                angular_shell_values: tables.angular_shell_values,
            },
        )?;
        fill_h0_shell_table_from_parameter_values(
            basis,
            &h0.element_map,
            tables.shpoly2,
            tables.angular_shell_values,
            &mut h0.shpoly2,
        );
        fill_h0_shell_table_from_parameter_values(
            basis,
            &h0.element_map,
            tables.shpoly4,
            tables.angular_shell_values,
            &mut h0.shpoly4,
        );
        Ok(h0)
    }

    /// Return the closed internal Hamiltonian method tag for static SCF dispatch.
    pub(crate) const fn method_kind(&self) -> CoreMethod {
        self.method
    }

    /// Returns true when this Hamiltonian was constructed from GFN2 parameters.
    pub fn is_gfn2(&self) -> bool {
        matches!(self.method, CoreMethod::Gfn2)
    }

    /// Returns true when this Hamiltonian was constructed with g-xTB H0 tables.
    pub fn is_gxtb(&self) -> bool {
        matches!(self.method, CoreMethod::Gxtb)
    }

    fn shell_polynomial_factors(distance: Real, rad_sum: Real) -> (Real, Real, Real) {
        // SI Sec. 1.7.1 Eqs. 66-67 describe the first-order g-xTB term.
        // The closed generic H0 worker also consumes the legacy square-root
        // slot and the decompiled `get_shpoly4` slot with these three factors.
        let scaled_distance = (distance / rad_sum.max(1.0e-12)).max(0.0);
        (
            scaled_distance.sqrt(),
            scaled_distance,
            distance * scaled_distance,
        )
    }

    // Recovery ledger, 2026-07:
    /// EHT/H0 response owns two independent surfaces: shell levels shifted by
    /// internal CN (SI Eq. 65) and the shell-polynomial distance gate (SI Eq. 67).
    /// The binary call path initializes this layer before SCF and does not rebase
    /// it after density refresh. The recovered generic-H0 square-root/linear/
    /// quadratic replay is now the production default because `new_gxtb_h0spec`
    /// exposes both `get_shpoly2` and `get_shpoly4` as live generic-H0 slots.
    fn shell_polynomial_value(
        &self,
        element_type: usize,
        shell: usize,
        sqrt_arg: Real,
        linear_arg: Real,
        quadratic_arg: Real,
    ) -> Real {
        // Released `new_gxtb_h0spec` exposes all three generic-H0 slots.  This
        // evidence-bound combination is the only runtime owner; former
        // recovery-time candidate modes are intentionally unavailable.
        1.0 + self.get_shpoly(element_type, shell) * sqrt_arg
            + self.get_shpoly2(element_type, shell) * linear_arg
            + self.get_shpoly4(element_type, shell) * quadratic_arg
    }

    fn shell_polynomial_radial_derivative(
        &self,
        element_type: usize,
        shell: usize,
        d_sqrt_arg_dr: Real,
        d_linear_arg_dr: Real,
        d_quadratic_arg_dr: Real,
    ) -> Real {
        self.get_shpoly(element_type, shell) * d_sqrt_arg_dr
            + self.get_shpoly2(element_type, shell) * d_linear_arg_dr
            + self.get_shpoly4(element_type, shell) * d_quadratic_arg_dr
    }

    /// Build Hamiltonian matrix from overlap and parameters
    pub fn build_hamiltonian(
        &self,
        overlap: &Array2<Real>,
        species: &[Element],
        shell_offsets: &[usize],
    ) -> Array2<Real> {
        let mut hamiltonian = overlap.clone();

        // Apply diagonal scaling
        for i in 0..species.len() {
            let element_i = species[i];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or_else(|| {
                    panic!(
                        "Hamiltonian has no parameters for atomic number {}",
                        element_i.atomic_number()
                    )
                });
            let shell_start = shell_offsets[i];
            let shell_end = shell_offsets[i + 1];

            for ish in 0..(shell_end - shell_start) {
                let diag_index = shell_start + ish;
                let selfenergy = self.get_selfenergy(type_i, ish);
                hamiltonian[[diag_index, diag_index]] = selfenergy;
            }
        }

        // Apply off-diagonal scaling
        for i in 0..species.len() {
            let element_i = species[i];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or_else(|| {
                    panic!(
                        "Hamiltonian has no parameters for atomic number {}",
                        element_i.atomic_number()
                    )
                });
            let shell_start_i = shell_offsets[i];
            let shell_end_i = shell_offsets[i + 1];

            for j in (i + 1)..species.len() {
                let element_j = species[j];
                let type_j = self
                    .element_map
                    .iter()
                    .position(|&e| e == element_j)
                    .unwrap_or_else(|| {
                        panic!(
                            "Hamiltonian has no parameters for atomic number {}",
                            element_j.atomic_number()
                        )
                    });
                let shell_start_j = shell_offsets[j];
                let shell_end_j = shell_offsets[j + 1];

                for ish in 0..(shell_end_i - shell_start_i) {
                    let si = shell_start_i + ish;
                    for jsh in 0..(shell_end_j - shell_start_j) {
                        let sj = shell_start_j + jsh;

                        let hscale = self.get_hscale(type_i, type_j, ish, jsh);
                        hamiltonian[[si, sj]] = hscale * overlap[[si, sj]];
                        hamiltonian[[sj, si]] = hamiltonian[[si, sj]];
                    }
                }
            }
        }

        hamiltonian
    }

    /// Get shell self-energy in batch form (Fortran-style), optionally including
    /// CN/EN and charge dependent terms and their first derivatives.
    pub fn get_selfenergy_batch(
        &self,
        elements: &[Element],
        shells: &[usize],
        cn: Option<&[Real]>,
        en: Option<&[Real]>,
        q: Option<&[Real]>,
        mut dsedcn: Option<&mut [Real]>,
        mut dsedq: Option<&mut [Real]>,
    ) -> Vec<Real> {
        let n = elements.len();
        assert_eq!(
            shells.len(),
            n,
            "selfenergy batch needs one shell index per element"
        );
        if let Some(cn) = cn {
            assert_eq!(cn.len(), n, "selfenergy batch CN length mismatch");
        }
        if let Some(en) = en {
            assert_eq!(en.len(), n, "selfenergy batch EN length mismatch");
        }
        if let Some(q) = q {
            assert_eq!(q.len(), n, "selfenergy batch charge length mismatch");
        }
        if let Some(out) = dsedcn.as_ref() {
            assert_eq!(out.len(), n, "selfenergy dsedcn output length mismatch");
        }
        if let Some(out) = dsedq.as_ref() {
            assert_eq!(out.len(), n, "selfenergy dsedq output length mismatch");
        }

        let mut values = vec![0.0; n];
        self.get_selfenergy_batch_into(
            elements,
            shells,
            cn,
            en,
            q,
            &mut values,
            dsedcn.take(),
            dsedq.take(),
        )
        .expect("allocated selfenergy batch output must match input slices");

        values
    }

    pub fn get_selfenergy_batch_into(
        &self,
        elements: &[Element],
        shells: &[usize],
        cn: Option<&[Real]>,
        en: Option<&[Real]>,
        q: Option<&[Real]>,
        values: &mut [Real],
        dsedcn: Option<&mut [Real]>,
        dsedq: Option<&mut [Real]>,
    ) -> Result<()> {
        let n = elements.len();
        if shells.len() != n {
            return Err(Error::InvalidInput(format!(
                "selfenergy shell index length {} does not match element length {n}",
                shells.len()
            )));
        }
        for (name, len) in [
            ("coordination-number", cn.map(|v| v.len())),
            ("electronegativity", en.map(|v| v.len())),
            ("charge", q.map(|v| v.len())),
        ] {
            if let Some(len) = len {
                if len != n {
                    return Err(Error::InvalidInput(format!(
                        "selfenergy {name} length {len} does not match element length {n}"
                    )));
                }
            }
        }

        if values.len() != n {
            return Err(Error::InvalidInput(format!(
                "selfenergy output length {} does not match required {}",
                values.len(),
                n
            )));
        }
        if let Some(out) = dsedcn.as_ref() {
            if out.len() != n {
                return Err(Error::InvalidInput(format!(
                    "selfenergy dsedcn length {} does not match required {}",
                    out.len(),
                    n
                )));
            }
        }
        if let Some(out) = dsedq.as_ref() {
            if out.len() != n {
                return Err(Error::InvalidInput(format!(
                    "selfenergy dsedq length {} does not match required {}",
                    out.len(),
                    n
                )));
            }
        }

        let mut dsedcn = dsedcn;
        let mut dsedq = dsedq;

        values.iter_mut().for_each(|value| *value = 0.0);
        if let Some(out) = dsedcn.as_deref_mut() {
            out.iter_mut().for_each(|value| *value = 0.0);
        }
        if let Some(out) = dsedq.as_deref_mut() {
            out.iter_mut().for_each(|value| *value = 0.0);
        }

        for (i, (&element, &sh)) in elements.iter().zip(shells).enumerate() {
            let et = self
                .element_map
                .iter()
                .position(|&e| e == element)
                .unwrap_or_else(|| {
                    panic!(
                        "Hamiltonian has no parameters for atomic number {}",
                        element.atomic_number()
                    )
                });
            assert!(
                sh < self.mshell,
                "Hamiltonian has no parameter slot for shell {sh}"
            );

            let mut value = self.selfenergy[[sh, et]];
            let mut d_cn = 0.0;
            let mut d_q = 0.0;

            if let Some(cn_vals) = cn {
                let cn_i = cn_vals[i];
                value -= self.kcn[[sh, et]] * cn_i;
                d_cn -= self.kcn[[sh, et]];

                if let Some(en_vals) = en {
                    let en_i = en_vals[i];
                    value -= self.kcn_en[[sh, et]] * cn_i * en_i;
                    d_cn -= self.kcn_en[[sh, et]] * en_i;
                }
            }

            if let Some(q_vals) = q {
                let q_i = q_vals[i];
                value -= self.kq1[[sh, et]] * q_i + self.kq2[[sh, et]] * q_i * q_i;
                d_q -= self.kq1[[sh, et]] + 2.0 * self.kq2[[sh, et]] * q_i;
            }

            values[i] = value;
            if let Some(out) = dsedcn.as_deref_mut() {
                out[i] = d_cn;
            }
            if let Some(out) = dsedq.as_deref_mut() {
                out[i] = d_q;
            }
        }

        Ok(())
    }

    /// Assemble a Hamiltonian matrix from an optional base matrix and multipole
    /// integrals. Off-diagonal shell couplings are built from overlap, hscale and
    /// shell-distance scaling.
    pub fn assemble_hamiltonian(
        &self,
        base: Option<&Array2<Real>>,
        integrals: HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<HamiltonianAssembly> {
        self.assemble_hamiltonian_with_shell_selfenergy(base, integrals, structure, basis, None)
    }

    /// Assemble a Hamiltonian matrix while optionally overriding per-shell self energies.
    /// When `shell_selfenergy` is provided, it must be sized as `basis.nsh` and indexed by
    /// global shell id (`ish`).
    pub fn assemble_hamiltonian_with_shell_selfenergy(
        &self,
        base: Option<&Array2<Real>>,
        integrals: HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<HamiltonianAssembly> {
        self.assemble_hamiltonian_with_shell_selfenergy_ref(
            base,
            &integrals,
            structure,
            basis,
            shell_selfenergy,
        )
    }

    pub fn assemble_hamiltonian_with_shell_selfenergy_and_translations(
        &self,
        base: Option<&Array2<Real>>,
        integrals: HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        translations: ArrayView2<'_, Real>,
    ) -> Result<HamiltonianAssembly> {
        self.assemble_hamiltonian_with_shell_selfenergy_ref_with_translations(
            base,
            &integrals,
            structure,
            basis,
            shell_selfenergy,
            translations,
        )
    }

    pub(crate) fn assemble_hamiltonian_with_shell_selfenergy_ref(
        &self,
        base: Option<&Array2<Real>>,
        integrals: &HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<HamiltonianAssembly> {
        let cutoff = basis.realspace_cutoff(None);
        let translations_vec = lattice_translations_for_cutoff(structure, cutoff)?;
        let mut translations = Array2::zeros((translations_vec.len(), 3));
        for (row, translation) in translations_vec.iter().enumerate() {
            translations[[row, 0]] = translation[0];
            translations[[row, 1]] = translation[1];
            translations[[row, 2]] = translation[2];
        }
        self.assemble_hamiltonian_with_shell_selfenergy_ref_with_translations(
            base,
            integrals,
            structure,
            basis,
            shell_selfenergy,
            translations.view(),
        )
    }

    pub(crate) fn assemble_hamiltonian_with_shell_selfenergy_ref_with_translations(
        &self,
        base: Option<&Array2<Real>>,
        integrals: &HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        translations: ArrayView2<'_, Real>,
    ) -> Result<HamiltonianAssembly> {
        let nao = basis.nao();
        if integrals.overlap.nrows() != nao || integrals.overlap.ncols() != nao {
            return Err(Error::InvalidInput(format!(
                "overlap dimensions {}x{} do not match basis nao {}",
                integrals.overlap.nrows(),
                integrals.overlap.ncols(),
                nao
            )));
        }

        let shell_selfenergy = if let Some(se) = shell_selfenergy {
            if se.len() != basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "shell_selfenergy length {} does not match basis shells {}",
                    se.len(),
                    basis.nsh
                )));
            }
            Some(se)
        } else {
            None
        };

        let mut hamiltonian = if let Some(base_h) = base {
            if base_h.nrows() != nao || base_h.ncols() != nao {
                return Err(Error::InvalidInput(format!(
                    "base Hamiltonian dimensions {}x{} do not match basis nao {}",
                    base_h.nrows(),
                    base_h.ncols(),
                    nao
                )));
            }
            base_h.clone()
        } else {
            Array2::zeros((nao, nao))
        };

        let mut atom_type_indices = Vec::new();
        prepare_atom_type_indices(structure, basis, self, &mut atom_type_indices)?;

        let cutoff = basis.realspace_cutoff(None);
        let cutoff2 = cutoff * cutoff;
        let translations = translation_rows_from_view(translations)?;
        let ntyp_basis = basis.nsh_id.len().max(1);

        // Fortran-style AO Hamiltonian assembly:
        // hij = 0.5 * (self_i + self_j) * hscale * shpoly    for inter-atomic terms
        // hij = 0.5 * (self_i + self_j)                      for onsite terms
        // H(mu,nu) += S(mu,nu) * hij
        for iat in 0..structure.natoms {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let pos_i = structure.positions[iat];

            for jat in 0..structure.natoms {
                let type_j = atom_type_indices[jat];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let pos_j = structure.positions[jat];

                for tr in &translations {
                    let dx = pos_i.x - pos_j.x - tr[0];
                    let dy = pos_i.y - pos_j.y - tr[1];
                    let dz = pos_i.z - pos_j.z - tr[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff2 {
                        continue;
                    }
                    let distance = r2.sqrt();
                    let rvec = [dx, dy, dz];

                    // In periodic systems, only (i == j, T = 0) is onsite.
                    // Self-image terms (i == j, T != 0) are interatomic.
                    let is_onsite = iat == jat
                        && tr[0].abs() < 1.0e-12
                        && tr[1].abs() < 1.0e-12
                        && tr[2].abs() < 1.0e-12;
                    let gxtb_scaled_overlap = if self.is_gxtb() && !is_onsite {
                        Some(gxtb_diatomic_scaled_overlap_block(
                            basis, iat, jat, type_i, type_j, r2, &rvec, self,
                        )?)
                    } else {
                        None
                    };

                    for local_ish in 0..nsh_i {
                        let ish = is + local_ish;
                        let iao_i = basis.iao_sh[ish];
                        let nao_i = basis.nao_sh[ish];
                        let se_i = shell_selfenergy
                            .map(|se| se[ish])
                            .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                        let ish_type = basis.sh2type[ish];
                        let idx_i = local_ish * ntyp_basis + ish_type;
                        let cgto_i =
                            basis
                                .cgtos
                                .get(idx_i)
                                .and_then(|shells| shells.first())
                                .ok_or_else(|| {
                                    Error::InvalidInput(format!(
                                        "missing CGTO for shell i: atom={iat} shell={local_ish} type={ish_type}"
                                    ))
                                })?;

                        for local_jsh in 0..nsh_j {
                            let jsh = js + local_jsh;
                            let iao_j = basis.iao_sh[jsh];
                            let nao_j = basis.nao_sh[jsh];
                            let se_j = shell_selfenergy
                                .map(|se| se[jsh])
                                .unwrap_or_else(|| self.get_selfenergy(type_j, local_jsh));
                            let jsh_type = basis.sh2type[jsh];
                            let idx_j = local_jsh * ntyp_basis + jsh_type;
                            let cgto_j = basis
                                .cgtos
                                .get(idx_j)
                                .and_then(|shells| shells.first())
                                .ok_or_else(|| {
                                    Error::InvalidInput(format!(
                                        "missing CGTO for shell j: atom={jat} shell={local_jsh} type={jsh_type}"
                                    ))
                                })?;

                            let mut hij = 0.5 * (se_i + se_j);

                            if !is_onsite {
                                // Fortran orientation for H(row=j,col=i):
                                // hscale(jsh, ish, jzp, izp)
                                let hscale = self.get_hscale(type_j, type_i, local_jsh, local_ish);
                                let rad_i = self.rad[type_i];
                                let rad_j = self.rad[type_j];
                                let rad_sum = (rad_i + rad_j).max(1.0e-12);
                                let (sqrt_arg, linear_arg, quadratic_arg) =
                                    Self::shell_polynomial_factors(distance, rad_sum);
                                let shpoly_i = self.shell_polynomial_value(
                                    type_i,
                                    local_ish,
                                    sqrt_arg,
                                    linear_arg,
                                    quadratic_arg,
                                );
                                let shpoly_j = self.shell_polynomial_value(
                                    type_j,
                                    local_jsh,
                                    sqrt_arg,
                                    linear_arg,
                                    quadratic_arg,
                                );
                                let shpoly = shpoly_i * shpoly_j;
                                hij *= hscale * shpoly;
                            }

                            if hij == 0.0 {
                                continue;
                            }

                            if let Some(scaled_overlap) = gxtb_scaled_overlap.as_ref() {
                                let row_offset = SMAP[local_jsh];
                                let col_offset = SMAP[local_ish];
                                for mu in 0..nao_i {
                                    for nu in 0..nao_j {
                                        let row = iao_j + nu;
                                        let col = iao_i + mu;
                                        hamiltonian[[row, col]] += hij
                                            * scaled_overlap[[row_offset + nu, col_offset + mu]];
                                    }
                                }
                            } else {
                                let s = overlap_cgto(cgto_j, cgto_i, r2, &rvec, basis.intcut);
                                for mu in 0..nao_i {
                                    for nu in 0..nao_j {
                                        let row = iao_j + nu;
                                        let col = iao_i + mu;
                                        hamiltonian[[row, col]] += hij * s[[nu, mu]];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Keep numerical symmetry robust against roundoff.
        hamiltonian = (&hamiltonian + &hamiltonian.t()) * 0.5;

        Ok(HamiltonianAssembly { hamiltonian })
    }

    /// Build overlap, dipole, quadrupole and H0 together in one forward traversal.
    ///
    /// This mirrors tblite's `get_hamiltonian` structure:
    /// - offsite shell pairs over an adjacency list
    /// - onsite shell pairs in a dedicated zero-vector pass
    fn build_h0_dense_reference_impl(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        realspace_cutoff: Option<Real>,
        mut sparse_accumulator: Option<&mut SparseIntegralAccumulator>,
        symmetrize_hamiltonian: bool,
        metadata_cache: Option<&mut H0PreparedMetadata>,
        mut timing: Option<&mut H0ForwardTimingSummary>,
    ) -> Result<DenseH0Assembly> {
        if let Some(se) = shell_selfenergy {
            if se.len() != basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "shell_selfenergy length {} does not match basis shells {}",
                    se.len(),
                    basis.nsh
                )));
            }
        }

        let nao = basis.nao();
        let mut overlap = Array2::zeros((nao, nao));
        let collect_dense_multipoles = sparse_accumulator.is_none();
        let mut dipole =
            collect_dense_multipoles.then(|| std::array::from_fn(|_| Array2::zeros((nao, nao))));
        let mut quadrupole =
            collect_dense_multipoles.then(|| std::array::from_fn(|_| Array2::zeros((nao, nao))));
        let mut hamiltonian: Array2<Real> = Array2::zeros((nao, nao));

        let cutoff = realspace_cutoff.unwrap_or_else(|| basis.realspace_cutoff(None));
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "H0 real-space cutoff must be positive and finite, got {cutoff}"
            )));
        }
        let adjacency_started = timing.as_ref().map(|_| Instant::now());
        let periodic_pairs = PeriodicPairList::new(structure, cutoff)?;
        if let (Some(stats), Some(started)) = (timing.as_deref_mut(), adjacency_started) {
            stats.adjacency_time += started.elapsed();
        }

        let mut local_metadata = H0PreparedMetadata::default();
        let metadata = if let Some(cache) = metadata_cache {
            cache.ensure(structure, basis, self)?;
            cache
        } else {
            local_metadata.ensure(structure, basis, self)?;
            &mut local_metadata
        };
        let atom_type_indices = metadata.atom_type_indices();
        let shell_cgto_indices = metadata.shell_cgto_indices();
        let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();
        let mut multipole_workspace = MultipoleCgtoWorkspace::default();

        let nat = structure.natoms;

        let offsite_started = timing.as_ref().map(|_| Instant::now());
        for iat in 0..nat {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            for &pair in periodic_pairs.pairs_for_atom(iat) {
                if pair.is_central_self() {
                    continue;
                }
                let jat = pair.jat;
                let type_j = atom_type_indices[jat];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let vec = pair.displacement(structure);
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 <= Real::EPSILON {
                    continue;
                }
                let distance = r2.sqrt();
                let (sqrt_arg, linear_arg, quadratic_arg) =
                    Self::shell_polynomial_factors(distance, self.rad[type_j] + self.rad[type_i]);
                let gxtb_scaled_overlap = if self.is_gxtb() {
                    Some(gxtb_diatomic_scaled_overlap_block(
                        basis, iat, jat, type_i, type_j, r2, &vec, self,
                    )?)
                } else {
                    None
                };

                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let iao_i = basis.iao_sh[ish];
                    let se_i = shell_selfenergy
                        .map(|se| se[ish])
                        .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                    let idx_i = shell_cgto_indices[ish];
                    let cgto_i = basis
                        .cgtos
                        .get(idx_i)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing CGTO for shell i: atom={iat} shell={local_ish} idx={idx_i}"
                            ))
                        })?;
                    let shpoly_i = self.shell_polynomial_value(
                        type_i,
                        local_ish,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let nao_i = basis.nao_sh[ish];

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let se_j = shell_selfenergy
                            .map(|se| se[jsh])
                            .unwrap_or_else(|| self.get_selfenergy(type_j, local_jsh));
                        let hscale = self.get_hscale(type_j, type_i, local_jsh, local_ish);
                        let shpoly_j = self.shell_polynomial_value(
                            type_j,
                            local_jsh,
                            sqrt_arg,
                            linear_arg,
                            quadratic_arg,
                        );
                        let hij = 0.5 * (se_i + se_j) * hscale * shpoly_i * shpoly_j;
                        if hij == 0.0 {
                            continue;
                        }

                        let iao_j = basis.iao_sh[jsh];
                        let nao_j = basis.nao_sh[jsh];
                        let idx_j = shell_cgto_indices[jsh];
                        let cgto_j = basis
                            .cgtos
                            .get(idx_j)
                            .and_then(|shells| shells.first())
                            .ok_or_else(|| {
                                Error::InvalidInput(format!(
                                "missing CGTO for shell j: atom={jat} shell={local_jsh} idx={idx_j}"
                            ))
                            })?;
                        if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
                            continue;
                        }

                        let span = AoShellBlockSpan {
                            row_shell: jsh,
                            col_shell: ish,
                            row_start: iao_j,
                            col_start: iao_i,
                            nrows: nao_j,
                            ncols: nao_i,
                        };
                        let reverse_span = SparseIntegralAccumulator::reverse_span(span);
                        let reverse_shift = (iat != jat).then_some(&vec);
                        let raw_overlap_hij = if gxtb_scaled_overlap.is_some() {
                            // g-xTB H0 uses the diatomic-frame scaled overlap in
                            // Eq. 64 / SI Eq. 63.  The fused H0 path must still
                            // materialize raw overlap, dipole, and quadrupole
                            // integrals for the non-H0 terms, so suppress only
                            // the raw-overlap Hamiltonian accumulation here.
                            0.0
                        } else {
                            hij
                        };
                        let (overlap_nonzero, reverse_overlap_nonzero) = {
                            let mut multipole_writer = if let (Some(dipole), Some(quadrupole)) =
                                (dipole.as_mut(), quadrupole.as_mut())
                            {
                                H0MultipoleWriter::Dense { dipole, quadrupole }
                            } else {
                                let acc = sparse_accumulator.as_deref_mut().ok_or_else(|| {
                                    Error::InvalidInput(
                                        "missing H0 multipole integral writer".to_string(),
                                    )
                                })?;
                                H0MultipoleWriter::Sparse(SparseMultipoleShellPairWriter::new(
                                    acc,
                                    span,
                                    reverse_span,
                                ))
                            };

                            if let Some(result) = accumulate_h0_shell_pair_direct_spd(
                                &mut overlap,
                                &mut hamiltonian,
                                &mut multipole_writer,
                                span,
                                raw_overlap_hij,
                                reverse_shift,
                                cgto_j,
                                cgto_i,
                                r2,
                                &vec,
                                basis.intcut,
                            ) {
                                if let Some(stats) = timing.as_deref_mut() {
                                    stats.direct_spd_shell_pairs += 1;
                                }
                                result
                            } else {
                                if let Some(stats) = timing.as_deref_mut() {
                                    stats.generic_shell_pairs += 1;
                                }
                                multipole_cgto_into(
                                    cgto_j,
                                    cgto_i,
                                    r2,
                                    &vec,
                                    basis.intcut,
                                    &mut multipole_workspace,
                                );
                                accumulate_h0_shell_pair_generic(
                                    &mut overlap,
                                    &mut hamiltonian,
                                    &mut multipole_writer,
                                    span,
                                    raw_overlap_hij,
                                    reverse_shift,
                                    &multipole_workspace.overlap,
                                    &multipole_workspace.dipole,
                                    &multipole_workspace.quadrupole,
                                )
                            }
                        };

                        if let Some(scaled_overlap) = gxtb_scaled_overlap.as_ref() {
                            let row_offset = SMAP[local_jsh];
                            let col_offset = SMAP[local_ish];
                            for row_local in 0..span.nrows {
                                let row = span.row_start + row_local;
                                for col_local in 0..span.ncols {
                                    let col = span.col_start + col_local;
                                    let value = hij
                                        * scaled_overlap
                                            [[row_offset + row_local, col_offset + col_local]];
                                    hamiltonian[[row, col]] += value;
                                    if reverse_shift.is_some() {
                                        hamiltonian[[col, row]] += value;
                                    }
                                }
                            }
                        }

                        if let Some(acc) = sparse_accumulator.as_deref_mut() {
                            if overlap_nonzero {
                                acc.record_overlap_span(span);
                            }
                            if reverse_overlap_nonzero {
                                acc.record_overlap_span(reverse_span);
                            }
                        }
                    }
                }
            }
        }

        if let (Some(stats), Some(started)) = (timing.as_deref_mut(), offsite_started) {
            stats.dense_offsite_time += started.elapsed();
        }

        let vec0 = [0.0, 0.0, 0.0];
        let onsite_started = timing.as_ref().map(|_| Instant::now());
        for iat in 0..nat {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let se_i = shell_selfenergy
                    .map(|se| se[ish])
                    .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                let idx_i = shell_cgto_indices[ish];
                let cgto_i = basis
                    .cgtos
                    .get(idx_i)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing onsite CGTO for shell i: atom={iat} shell={local_ish} idx={idx_i}"
                        ))
                    })?;

                for local_jsh in 0..=local_ish {
                    if let Some(stats) = timing.as_deref_mut() {
                        stats.dense_onsite_shell_pairs += 1;
                    }
                    let jsh = is + local_jsh;
                    let iao_j = basis.iao_sh[jsh];
                    let nao_i = basis.nao_sh[ish];
                    let nao_j = basis.nao_sh[jsh];
                    let se_j = shell_selfenergy
                        .map(|se| se[jsh])
                        .unwrap_or_else(|| self.get_selfenergy(type_i, local_jsh));
                    let idx_j = shell_cgto_indices[jsh];
                    let cgto_j = basis
                        .cgtos
                        .get(idx_j)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                            "missing onsite CGTO for shell j: atom={iat} shell={local_jsh} idx={idx_j}"
                        ))
                        })?;
                    if shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] < 0.0 {
                        continue;
                    }

                    let hij = 0.5 * (se_i + se_j);
                    if hij == 0.0 {
                        continue;
                    }

                    let span = AoShellBlockSpan {
                        row_shell: jsh,
                        col_shell: ish,
                        row_start: iao_j,
                        col_start: iao_i,
                        nrows: nao_j,
                        ncols: nao_i,
                    };
                    let reverse_span = SparseIntegralAccumulator::reverse_span(span);
                    let reverse_shift = (local_ish != local_jsh).then_some(&vec0);
                    let (overlap_nonzero, reverse_overlap_nonzero) = {
                        let mut multipole_writer = if let (Some(dipole), Some(quadrupole)) =
                            (dipole.as_mut(), quadrupole.as_mut())
                        {
                            H0MultipoleWriter::Dense { dipole, quadrupole }
                        } else {
                            let acc = sparse_accumulator.as_deref_mut().ok_or_else(|| {
                                Error::InvalidInput(
                                    "missing H0 multipole integral writer".to_string(),
                                )
                            })?;
                            H0MultipoleWriter::Sparse(SparseMultipoleShellPairWriter::new(
                                acc,
                                span,
                                reverse_span,
                            ))
                        };

                        if let Some(result) = accumulate_h0_shell_pair_direct_spd(
                            &mut overlap,
                            &mut hamiltonian,
                            &mut multipole_writer,
                            span,
                            hij,
                            reverse_shift,
                            cgto_j,
                            cgto_i,
                            0.0,
                            &vec0,
                            basis.intcut,
                        ) {
                            if let Some(stats) = timing.as_deref_mut() {
                                stats.direct_spd_shell_pairs += 1;
                            }
                            result
                        } else {
                            if let Some(stats) = timing.as_deref_mut() {
                                stats.generic_shell_pairs += 1;
                            }
                            multipole_cgto_into(
                                cgto_j,
                                cgto_i,
                                0.0,
                                &vec0,
                                basis.intcut,
                                &mut multipole_workspace,
                            );
                            accumulate_h0_shell_pair_generic(
                                &mut overlap,
                                &mut hamiltonian,
                                &mut multipole_writer,
                                span,
                                hij,
                                reverse_shift,
                                &multipole_workspace.overlap,
                                &multipole_workspace.dipole,
                                &multipole_workspace.quadrupole,
                            )
                        }
                    };

                    if let Some(acc) = sparse_accumulator.as_deref_mut() {
                        if overlap_nonzero {
                            acc.record_overlap_span(span);
                        }
                        if reverse_overlap_nonzero {
                            acc.record_overlap_span(reverse_span);
                        }
                    }
                }
            }
        }

        if let (Some(stats), Some(started)) = (timing.as_deref_mut(), onsite_started) {
            stats.dense_onsite_time += started.elapsed();
        }

        if symmetrize_hamiltonian {
            let sym_started = timing.as_ref().map(|_| Instant::now());
            #[cfg(debug_assertions)]
            {
                let mut asym: Real = 0.0;
                for (x, y) in hamiltonian.iter().zip(hamiltonian.t().iter()) {
                    let diff: Real = (x - y).abs();
                    asym = asym.max(diff);
                }
                debug_assert!(
                    asym < 1.0e-12,
                    "forward dense H0 lost symmetry before finalize: {asym:.3e}"
                );
            }
            if let (Some(stats), Some(started)) = (timing.as_deref_mut(), sym_started) {
                stats.symmetrize_time += started.elapsed();
            }
        }

        Ok(DenseH0Assembly {
            overlap,
            hamiltonian,
        })
    }

    #[cfg(test)]
    fn build_h0_dense_reference(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<DenseH0Assembly> {
        self.build_h0_dense_reference_impl(
            structure,
            basis,
            shell_selfenergy,
            None,
            None,
            true,
            None,
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn build_integrals_and_hamiltonian_fused(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        self.build_integrals_and_hamiltonian_fused_with_metadata_cache(
            structure,
            basis,
            shell_selfenergy,
            None,
        )
    }

    pub(crate) fn build_integrals_and_hamiltonian_fused_with_metadata_cache(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        metadata_cache: Option<&mut H0PreparedMetadata>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        self.build_integrals_and_hamiltonian_fused_with_metadata_cache_and_cutoff(
            structure,
            basis,
            shell_selfenergy,
            None,
            metadata_cache,
        )
    }

    /// Build the g-xTB H0 overlap bundle and H_EHT without evaluating unused
    /// H0-basis dipole/quadrupole integrals.
    ///
    /// The descriptor-adapted H0 basis only supplies scaled overlaps to
    /// H_EHT. Density-dependent SCF multipoles belong to the separate normal
    /// q-vSZP basis. The former production setup nevertheless ran the full
    /// multipole recurrence for the H0 basis and discarded those tensors.
    /// This exact overlap-only traversal retains the public H0 overlap bundle
    /// while leaving its unused multipole block lists empty.
    pub(crate) fn build_gxtb_overlap_and_hamiltonian_fused(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        self.build_gxtb_overlap_and_hamiltonian_fused_at_cutoff(
            structure,
            basis,
            shell_selfenergy,
            basis.realspace_cutoff(None),
        )
    }

    /// Build the H0 overlap and EHT matrix at a caller-owned periodic boundary.
    pub(crate) fn build_gxtb_overlap_and_hamiltonian_fused_at_cutoff(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        realspace_cutoff: Real,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        let (integrals, hamiltonian) = self
            .build_gxtb_overlap_and_hamiltonian_at_cutoff_impl::<true, _>(
                structure,
                basis,
                shell_selfenergy,
                realspace_cutoff,
                |_, _, _, _| {},
            )?;
        Ok((
            integrals.expect("retained-overlap H0 traversal must return its integral bundle"),
            hamiltonian,
        ))
    }

    /// Build only H_EHT at a caller-owned periodic boundary.
    ///
    /// Calculator runtime keeps the final one-electron matrix and the separate
    /// normal-q-vSZP SCF integral bundle. It has no owner for the H0 overlap, so
    /// this mode omits the dense overlap matrix, raw-block clones, and sparse
    /// overlap-span ledger at their producer.
    pub(crate) fn build_gxtb_hamiltonian_only_at_cutoff(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        realspace_cutoff: Real,
    ) -> Result<Array2<Real>> {
        let (periodic_pairs, metadata) =
            self.gxtb_h0_traversal(structure, basis, shell_selfenergy, realspace_cutoff)?;
        let natoms = structure.natoms;
        let nao = basis.nao();
        // AO rows of atom `iat` are `ao_start[iat]..ao_start[iat + 1]`.
        let mut ao_start = vec![nao; natoms + 1];
        for iat in (0..natoms).rev() {
            ao_start[iat] = if basis.nsh_at[iat] == 0 {
                ao_start[iat + 1]
            } else {
                basis.iao_sh[basis.ish_at[iat]]
            };
        }
        let atom_contiguous = ao_start[0] == 0
            && ao_start.windows(2).all(|pair| pair[0] <= pair[1])
            && (0..natoms).all(|iat| {
                (basis.ish_at[iat]..basis.ish_at[iat] + basis.nsh_at[iat]).all(|ish| {
                    basis.iao_sh[ish] >= ao_start[iat]
                        && basis.iao_sh[ish] + basis.nao_sh[ish] <= ao_start[iat + 1]
                })
            });
        if !atom_contiguous {
            return Err(Error::InvalidInput(
                "g-xTB H0 needs atom-contiguous AO ordering".to_string(),
            ));
        }

        // The pair list is lower triangular (`jat <= iat`). Each element of a
        // diagonal atom block or of the lower atom-block triangle is summed
        // only by its row atom, in the serial pair order, so fixed `iat`
        // chunks own disjoint row slabs and every TB_THREADS gives the serial
        // bits. A distinct-atom pair writes only its lower copy; the mirror
        // below copies the identical upper one.
        const ATOM_CHUNKS: usize = 64;
        let pair_work: Vec<usize> = (0..natoms)
            .map(|iat| periodic_pairs.pairs_for_atom(iat).len())
            .collect();
        let mut hamiltonian = Array2::<Real>::zeros((nao, nao));
        let mut rest = hamiltonian
            .as_slice_mut()
            .expect("fresh H0 matrix is standard layout");
        let mut items = Vec::with_capacity(ATOM_CHUNKS);
        for atoms in balanced_ranges(&pair_work, ATOM_CHUNKS) {
            let rows = ao_start[atoms.end] - ao_start[atoms.start];
            let (slab, tail) = std::mem::take(&mut rest).split_at_mut(rows * nao);
            rest = tail;
            items.push((atoms, slab));
        }
        // Each balanced slab owns complete atom rows, including all primitive contractions.
        let workers = thread_count(items.len(), items.len(), 1);
        crate::parallel::map_dynamic(items, workers, |_, (atoms, slab)| -> Result<()> {
            let first_row = ao_start[atoms.start];
            let mut add =
                |row: usize, col: usize, value: Real| slab[(row - first_row) * nao + col] += value;
            for iat in atoms.clone() {
                let is = basis.ish_at[iat];
                self.visit_gxtb_offsite_shell_blocks(
                    structure,
                    basis,
                    shell_selfenergy,
                    &periodic_pairs,
                    &metadata,
                    iat,
                    false,
                    |pair, local_ish, local_jsh, hij, _, scaled| {
                        let ish = is + local_ish;
                        let jsh = basis.ish_at[pair.jat] + local_jsh;
                        for nu in 0..basis.nao_sh[jsh] {
                            for mu in 0..basis.nao_sh[ish] {
                                let row = basis.iao_sh[jsh] + nu;
                                let col = basis.iao_sh[ish] + mu;
                                let value =
                                    hij * scaled[[SMAP[local_jsh] + nu, SMAP[local_ish] + mu]];
                                if pair.jat == iat {
                                    add(row, col, value);
                                } else {
                                    add(col, row, value);
                                }
                            }
                        }
                    },
                )?;
            }
            for iat in atoms {
                let is = basis.ish_at[iat];
                self.visit_gxtb_onsite_shell_blocks(
                    basis,
                    shell_selfenergy,
                    &metadata,
                    iat,
                    |local_ish, local_jsh, hij, block| {
                        let (ish, jsh) = (is + local_ish, is + local_jsh);
                        for nu in 0..basis.nao_sh[jsh] {
                            for mu in 0..basis.nao_sh[ish] {
                                let row = basis.iao_sh[jsh] + nu;
                                let col = basis.iao_sh[ish] + mu;
                                add(row, col, hij * block[[nu, mu]]);
                                if local_ish != local_jsh {
                                    add(col, row, hij * block[[nu, mu]]);
                                }
                            }
                        }
                    },
                )?;
            }
            Ok(())
        })
        .into_iter()
        .collect::<Result<()>>()?;
        let mut atom_row_end = vec![0; nao];
        for iat in 0..natoms {
            atom_row_end[ao_start[iat]..ao_start[iat + 1]].fill(ao_start[iat + 1]);
        }
        crate::scf::fock::mirror_lower_to_upper_from(&mut hamiltonian, |row| {
            atom_row_end[row]
        });
        Ok(hamiltonian)
    }

    /// Retain the EHT image coefficients in the original diatomic traversal.
    /// This is the EHT term only; ACP and the local vector term have their own
    /// integral owners and must be included before a complete Bloch SCF solve.
    pub fn build_gxtb_hamiltonian_images_at_cutoff(
        &self, structure: &Structure, basis: &BasisSet,
        shell_selfenergy: &[Real], realspace_cutoff: Real,
    ) -> Result<(Array2<Real>, std::collections::BTreeMap<[i32; 3], Array2<Real>>)> {
        let mut images = std::collections::BTreeMap::new();
        let (_, folded) = self.build_gxtb_overlap_and_hamiltonian_at_cutoff_impl::<false, _>(
            structure, basis, shell_selfenergy, realspace_cutoff,
            |r, row, col, value| {
                let block = images.entry(r).or_insert_with(|| Array2::zeros((basis.nao, basis.nao)));
                block[[row,col]] += value;
            },
        )?;
        Ok((folded,images))
    }

    fn build_gxtb_overlap_and_hamiltonian_at_cutoff_impl<const RETAIN_OVERLAP: bool, F>(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        realspace_cutoff: Real,
        mut image_sink: F,
    ) -> Result<(Option<HamiltonianIntegrals>, Array2<Real>)>
    where F: FnMut([i32; 3], usize, usize, Real),
    {
        let (periodic_pairs, metadata) =
            self.gxtb_h0_traversal(structure, basis, shell_selfenergy, realspace_cutoff)?;
        let nao = basis.nao();
        let mut overlap = RETAIN_OVERLAP.then(|| Array2::<Real>::zeros((nao, nao)));
        let mut hamiltonian = Array2::<Real>::zeros((nao, nao));
        let mut accumulator =
            RETAIN_OVERLAP.then(|| SparseIntegralAccumulator::new(basis.nsh, nao));

        for iat in 0..structure.natoms {
            let is = basis.ish_at[iat];
            self.visit_gxtb_offsite_shell_blocks(
                structure,
                basis,
                shell_selfenergy,
                &periodic_pairs,
                &metadata,
                iat,
                RETAIN_OVERLAP,
                |pair, local_ish, local_jsh, hij, raw, scaled| {
                    let jat = pair.jat;
                    let ish = is + local_ish;
                    let jsh = basis.ish_at[jat] + local_jsh;
                    let (iao_i, nao_i) = (basis.iao_sh[ish], basis.nao_sh[ish]);
                    let (iao_j, nao_j) = (basis.iao_sh[jsh], basis.nao_sh[jsh]);
                    let span = AoShellBlockSpan {
                        row_shell: jsh,
                        col_shell: ish,
                        row_start: iao_j,
                        col_start: iao_i,
                        nrows: nao_j,
                        ncols: nao_i,
                    };
                    let mut nonzero = false;
                    for nu in 0..nao_j {
                        for mu in 0..nao_i {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            let block_row = SMAP[local_jsh] + nu;
                            let block_col = SMAP[local_ish] + mu;
                            let raw_value = if RETAIN_OVERLAP {
                                let raw_value = raw
                                    .expect("retained-overlap H0 traversal requires raw blocks")
                                    [[block_row, block_col]];
                                overlap
                                    .as_mut()
                                    .expect("retained-overlap H0 traversal requires output")
                                    [[row, col]] += raw_value;
                                nonzero |= raw_value != 0.0;
                                raw_value
                            } else {
                                0.0
                            };
                            let value = hij * scaled[[block_row, block_col]];
                            hamiltonian[[row, col]] += value;
                            image_sink(pair.image.map(|v| -v), row, col, value);
                            if iat != jat {
                                if RETAIN_OVERLAP {
                                    overlap
                                        .as_mut()
                                        .expect("retained-overlap H0 traversal requires output")
                                        [[col, row]] += raw_value;
                                }
                                hamiltonian[[col, row]] += value;
                                image_sink(pair.image, col, row, value);
                            }
                        }
                    }
                    if RETAIN_OVERLAP && nonzero {
                        let accumulator = accumulator
                            .as_mut()
                            .expect("retained-overlap H0 traversal requires sparse spans");
                        accumulator.record_overlap_span(span);
                        if iat != jat {
                            accumulator
                                .record_overlap_span(SparseIntegralAccumulator::reverse_span(span));
                        }
                    }
                },
            )?;
        }

        for iat in 0..structure.natoms {
            let is = basis.ish_at[iat];
            self.visit_gxtb_onsite_shell_blocks(
                basis,
                shell_selfenergy,
                &metadata,
                iat,
                |local_ish, local_jsh, hij, block| {
                    let (ish, jsh) = (is + local_ish, is + local_jsh);
                    let (iao_i, nao_i) = (basis.iao_sh[ish], basis.nao_sh[ish]);
                    let (iao_j, nao_j) = (basis.iao_sh[jsh], basis.nao_sh[jsh]);
                    let span = AoShellBlockSpan {
                        row_shell: jsh,
                        col_shell: ish,
                        row_start: iao_j,
                        col_start: iao_i,
                        nrows: nao_j,
                        ncols: nao_i,
                    };
                    let mut nonzero = false;
                    for nu in 0..nao_j {
                        for mu in 0..nao_i {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            let value = block[[nu, mu]];
                            if RETAIN_OVERLAP {
                                overlap
                                    .as_mut()
                                    .expect("retained-overlap H0 traversal requires output")
                                    [[row, col]] += value;
                                nonzero |= value != 0.0;
                            }
                            hamiltonian[[row, col]] += hij * value;
                            image_sink([0; 3], row, col, hij * value);
                            if local_ish != local_jsh {
                                if RETAIN_OVERLAP {
                                    overlap
                                        .as_mut()
                                        .expect("retained-overlap H0 traversal requires output")
                                        [[col, row]] += value;
                                }
                                hamiltonian[[col, row]] += hij * value;
                                image_sink([0; 3], col, row, hij * value);
                            }
                        }
                    }
                    if RETAIN_OVERLAP && nonzero {
                        let accumulator = accumulator
                            .as_mut()
                            .expect("retained-overlap H0 traversal requires sparse spans");
                        accumulator.record_overlap_span(span);
                        if local_ish != local_jsh {
                            accumulator
                                .record_overlap_span(SparseIntegralAccumulator::reverse_span(span));
                        }
                    }
                },
            )?;
        }

        let integrals = if RETAIN_OVERLAP {
            Some(
                accumulator
                    .expect("retained-overlap H0 traversal requires sparse spans")
                    .into_integrals(
                        overlap.expect("retained-overlap H0 traversal requires output"),
                        basis.nsh,
                    ),
            )
        } else {
            None
        };
        Ok((integrals, hamiltonian))
    }

    /// Validated pair list and prepared metadata of one g-xTB EHT traversal.
    fn gxtb_h0_traversal(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        realspace_cutoff: Real,
    ) -> Result<(PeriodicPairList, H0PreparedMetadata)> {
        if !realspace_cutoff.is_finite() || realspace_cutoff <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 cutoff must be positive and finite, got {realspace_cutoff}"
            )));
        }
        if !self.is_gxtb() {
            return Err(Error::InvalidInput(
                "specialized H0 construction is defined only for g-xTB".to_string(),
            ));
        }
        if shell_selfenergy.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 needs {} shell energies, got {}",
                basis.nsh,
                shell_selfenergy.len()
            )));
        }
        let periodic_pairs = PeriodicPairList::new(structure, realspace_cutoff)?;
        let mut metadata = H0PreparedMetadata::default();
        metadata.ensure(structure, basis, self)?;
        Ok((periodic_pairs, metadata))
    }

    /// Visit the screened off-site EHT shell blocks of atom `iat` in pair
    /// order as `visit(pair, local_ish, local_jsh, hij, raw, scaled)`. The
    /// diatomic blocks are indexed by `SMAP`; `raw` is present when requested.
    #[allow(clippy::too_many_arguments)]
    fn visit_gxtb_offsite_shell_blocks(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        periodic_pairs: &PeriodicPairList,
        metadata: &H0PreparedMetadata,
        iat: usize,
        retain_raw: bool,
        mut visit: impl FnMut(&PeriodicPair, usize, usize, Real, Option<&Array2<Real>>, &Array2<Real>),
    ) -> Result<()> {
        let atom_type_indices = metadata.atom_type_indices();
        let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for pair in periodic_pairs.pairs_for_atom(iat) {
            if pair.is_central_self() {
                continue;
            }
            let jat = pair.jat;
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let vec = pair.displacement(structure);
            let r2 = vec.iter().map(|value| value * value).sum::<Real>();
            if r2 <= Real::EPSILON {
                continue;
            }
            let distance = r2.sqrt();
            let (sqrt_arg, linear_arg, quadratic_arg) =
                Self::shell_polynomial_factors(distance, self.rad[type_j] + self.rad[type_i]);
            let (raw, scaled) = gxtb_diatomic_overlap_blocks(
                basis, iat, jat, type_i, type_j, r2, &vec, self, retain_raw,
            )?;
            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let shpoly_i = self.shell_polynomial_value(
                    type_i,
                    local_ish,
                    sqrt_arg,
                    linear_arg,
                    quadratic_arg,
                );
                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
                        continue;
                    }
                    let shpoly_j = self.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let hij = 0.5
                        * (shell_selfenergy[ish] + shell_selfenergy[jsh])
                        * self.get_hscale(type_j, type_i, local_jsh, local_ish)
                        * shpoly_i
                        * shpoly_j;
                    if hij != 0.0 {
                        visit(pair, local_ish, local_jsh, hij, raw.as_ref(), &scaled);
                    }
                }
            }
        }
        Ok(())
    }

    /// Visit the onsite EHT shell blocks of atom `iat` (`local_jsh <=
    /// local_ish`) as `visit(local_ish, local_jsh, hij, overlap_block)`.
    fn visit_gxtb_onsite_shell_blocks(
        &self,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        metadata: &H0PreparedMetadata,
        iat: usize,
        mut visit: impl FnMut(usize, usize, Real, &Array2<Real>),
    ) -> Result<()> {
        let shell_cgto_indices = metadata.shell_cgto_indices();
        let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();
        let cgto = |shell: usize, side: &str| {
            basis
                .cgtos
                .get(shell_cgto_indices[shell])
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite specialized H0 {side} CGTO shell={shell}"
                    ))
                })
        };
        let zero = [0.0; 3];
        let is = basis.ish_at[iat];
        for local_ish in 0..basis.nsh_at[iat] {
            let ish = is + local_ish;
            let cgto_i = cgto(ish, "column")?;
            for local_jsh in 0..=local_ish {
                let jsh = is + local_jsh;
                if shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] < 0.0 {
                    continue;
                }
                let cgto_j = cgto(jsh, "row")?;
                let block = overlap_cgto(cgto_j, cgto_i, 0.0, &zero, basis.intcut);
                let hij = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]);
                if hij != 0.0 {
                    visit(local_ish, local_jsh, hij, &block);
                }
            }
        }
        Ok(())
    }

    /// Build the fused H0/integral bundle with a caller-owned periodic boundary.
    ///
    /// Checked-in `tblite/xtb/singlepoint.f90:220-230` computes one cutoff from
    /// the calculator basis, constructs one adjacency list, and passes that list
    /// into `get_hamiltonian`. The released g-xTB basis then supplies its
    /// H0-adapted q-vSZP exponent payload inside the retained image blocks; it
    /// does not widen the caller's image list from those adapted exponents.
    /// `mno2_h0_periodic_cutoff_topology.json` pins this distinction at 8,100
    /// released calls versus the formerly wider 8,704-call Rust traversal.
    pub(crate) fn build_integrals_and_hamiltonian_fused_at_cutoff(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        realspace_cutoff: Real,
        metadata_cache: Option<&mut H0PreparedMetadata>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        self.build_integrals_and_hamiltonian_fused_with_metadata_cache_and_cutoff(
            structure,
            basis,
            shell_selfenergy,
            Some(realspace_cutoff),
            metadata_cache,
        )
    }

    fn build_integrals_and_hamiltonian_fused_with_metadata_cache_and_cutoff(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        realspace_cutoff: Option<Real>,
        metadata_cache: Option<&mut H0PreparedMetadata>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        let mut timing = H0ForwardTimingSummary::from_env();
        let total_started = timing.as_ref().map(|_| Instant::now());
        let mut sparse_accumulator = SparseIntegralAccumulator::new(basis.nsh, basis.nao());
        let dense = self.build_h0_dense_reference_impl(
            structure,
            basis,
            shell_selfenergy,
            realspace_cutoff,
            Some(&mut sparse_accumulator),
            true,
            metadata_cache,
            timing.as_mut(),
        )?;
        let DenseH0Assembly {
            overlap,
            hamiltonian,
            ..
        } = dense;
        let sparse_started = timing.as_ref().map(|_| Instant::now());
        let integrals = sparse_accumulator.into_integrals(overlap, basis.nsh);
        if let (Some(stats), Some(started)) = (timing.as_mut(), sparse_started) {
            stats.sparse_materialization_time += started.elapsed();
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), total_started) {
            stats.total_time += started.elapsed();
            stats.emit();
        }
        Ok((integrals, hamiltonian))
    }

    /// Get self-energy for shell
    pub fn get_selfenergy(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.selfenergy[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Apply coordination number shift
    pub fn apply_cn_shift(&self, element_type: usize, shell: usize, cn: Real) -> Real {
        // CN-dependent energy shift
        if element_type < self.ntyp && shell < self.mshell {
            self.kcn[[shell, element_type]] * cn
        } else {
            0.0
        }
    }

    /// Apply EN-weighted coordination number shift
    pub fn apply_cn_en_shift(&self, element_type: usize, shell: usize, cn: Real, en: Real) -> Real {
        // EN-weighted CN-dependent energy shift
        if element_type < self.ntyp && shell < self.mshell {
            self.kcn_en[[shell, element_type]] * cn * en
        } else {
            0.0
        }
    }

    /// Apply charge-dependent shift
    pub fn apply_charge_shift(&self, element_type: usize, shell: usize, q: Real) -> Real {
        // First-order charge shift: kq1 * q
        // Second-order: kq2 * q^2
        if element_type < self.ntyp && shell < self.mshell {
            self.kq1[[shell, element_type]] * q + self.kq2[[shell, element_type]] * q * q
        } else {
            0.0
        }
    }

    /// Get Hamiltonian scaling factor
    pub fn get_hscale(
        &self,
        element_i: usize,
        element_j: usize,
        shell_i: usize,
        shell_j: usize,
    ) -> Real {
        if shell_i < self.mshell
            && shell_j < self.mshell
            && element_i < self.ntyp
            && element_j < self.ntyp
        {
            self.hscale[[shell_i, shell_j, element_i, element_j]]
        } else {
            0.0
        }
    }

    /// Get shell polynomial (distance scaling)
    pub fn get_shpoly(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.shpoly[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get second shell polynomial slot (linear distance scaling)
    pub fn get_shpoly2(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.shpoly2[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get fourth shell polynomial slot (closed g-xTB quadratic-distance scaling)
    pub fn get_shpoly4(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.shpoly4[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get reference occupation
    pub fn get_reference_occ(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.refocc[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get diatomic scaling factors
    pub fn get_diatomic_scale(
        &self,
        element_i: usize,
        element_j: usize,
        bond_type: crate::xtb::spec::BondType,
    ) -> Real {
        if element_i >= self.ntyp || element_j >= self.ntyp {
            return 1.0;
        }
        match bond_type {
            crate::xtb::spec::BondType::Sigma => self.ksig[[element_i, element_j]],
            crate::xtb::spec::BondType::Pi => self.kpi[[element_i, element_j]],
            crate::xtb::spec::BondType::Delta => self.kdel[[element_i, element_j]],
        }
    }
}

include!("eht_curvature.rs");
