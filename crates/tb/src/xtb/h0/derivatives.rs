// H0 derivative inputs, workspaces, pair workers, and reduction kernels.
// Included into xtb::h0 to retain private, allocation-free boundaries.

/// Exact density/X-matrix input used by Hamiltonian derivatives.
#[derive(Debug, Clone, Copy)]
pub enum HamiltonianMatrixInput<'a> {
    Materialized(&'a Array2<Real>),
    Sum(&'a Array2<Real>, &'a Array2<Real>),
    Difference(&'a Array2<Real>, &'a Array2<Real>),
    Sum3(&'a Array2<Real>, &'a Array2<Real>, &'a Array2<Real>),
    DifferencePlus(&'a Array2<Real>, &'a Array2<Real>, &'a Array2<Real>),
    /// Real translation blocks for a uniform Bloch mesh. The current block
    /// defaults to R=0; periodic pair workers select their actual image.
    Periodic { blocks: &'a [Array2<Real>], mesh: [usize; 3], current: usize },
}

impl<'a> HamiltonianMatrixInput<'a> {
    pub fn materialized(matrix: &'a Array2<Real>) -> Self {
        Self::Materialized(matrix)
    }

    pub fn sum(left: &'a Array2<Real>, right: &'a Array2<Real>) -> Self {
        debug_assert_eq!(left.dim(), right.dim());
        Self::Sum(left, right)
    }

    pub fn difference(left: &'a Array2<Real>, right: &'a Array2<Real>) -> Self {
        debug_assert_eq!(left.dim(), right.dim());
        Self::Difference(left, right)
    }

    pub fn plus(self, matrix: &'a Array2<Real>) -> Self {
        debug_assert_eq!(self.dim(), matrix.dim());
        match self {
            Self::Materialized(left) => Self::Sum(left, matrix),
            Self::Sum(left, right) => Self::Sum3(left, right, matrix),
            Self::Difference(left, right) => Self::DifferencePlus(left, right, matrix),
            Self::Sum3(_, _, _) | Self::DifferencePlus(_, _, _) => {
                panic!("Hamiltonian matrix input supports one appended adjoint")
            }
            Self::Periodic { .. } => panic!("periodic adjoints must be combined per image before contraction"),
        }
    }

    #[inline]
    pub fn dim(self) -> (usize, usize) {
        match self {
            Self::Materialized(matrix) => matrix.dim(),
            Self::Sum(left, _)
            | Self::Difference(left, _)
            | Self::Sum3(left, _, _)
            | Self::DifferencePlus(left, _, _) => left.dim(),
            Self::Periodic { blocks, current, .. } => blocks[current].dim(),
        }
    }

    #[inline]
    pub fn value(self, row: usize, col: usize) -> Real {
        match self {
            Self::Materialized(matrix) => matrix[[row, col]],
            Self::Sum(left, right) => left[[row, col]] + right[[row, col]],
            Self::Difference(left, right) => left[[row, col]] - right[[row, col]],
            Self::Sum3(left, right, third) => {
                left[[row, col]] + right[[row, col]] + third[[row, col]]
            }
            Self::DifferencePlus(left, right, third) => {
                left[[row, col]] - right[[row, col]] + third[[row, col]]
            }
            Self::Periodic { blocks, current, .. } => blocks[current][[row,col]],
        }
    }

    pub fn periodic(blocks:&'a [Array2<Real>],mesh:[usize;3])->Result<Self> {
        let count=mesh.iter().try_fold(1usize,|n,&m|if m==0{None}else{n.checked_mul(m)});
        let n=blocks.first().map_or(0,|b|b.nrows());
        if n==0 || count!=Some(blocks.len()) || blocks.iter().any(|b|b.dim()!=(n,n) || b.iter().any(|x|!x.is_finite())) {
            return Err(Error::InvalidInput("invalid image-resolved Hamiltonian density".into()));
        }
        Ok(Self::Periodic {blocks,mesh,current:0})
    }

    fn at_image(self,image:[i32;3])->Self {
        match self {
            Self::Periodic {blocks,mesh,..}=>{
                let r:[usize;3]=std::array::from_fn(|a|(image[a] as i64).rem_euclid(mesh[a] as i64) as usize);
                Self::Periodic {blocks,mesh,current:(r[0]*mesh[1]+r[1])*mesh[2]+r[2]}
            }
            _=>self,
        }
    }

    fn is_image_resolved(self)->bool {matches!(self,Self::Periodic{..})}
}

/// Spin-resolved density/X-matrix views for Hamiltonian derivatives.
#[derive(Debug, Clone, Copy)]
pub struct HamiltonianSpinInputs<'a> {
    pub charge_density: HamiltonianMatrixInput<'a>,
    pub magnet_density: Option<HamiltonianMatrixInput<'a>>,
    pub charge_xmat: HamiltonianMatrixInput<'a>,
}

impl<'a> HamiltonianSpinInputs<'a> {
    pub fn restricted(density: &'a Array2<Real>, xmat: &'a Array2<Real>) -> Self {
        Self {
            charge_density: HamiltonianMatrixInput::materialized(density),
            magnet_density: None,
            charge_xmat: HamiltonianMatrixInput::materialized(xmat),
        }
    }

    pub fn unrestricted(
        charge_density: &'a Array2<Real>,
        magnet_density: &'a Array2<Real>,
        charge_xmat: &'a Array2<Real>,
    ) -> Self {
        Self {
            charge_density: HamiltonianMatrixInput::materialized(charge_density),
            magnet_density: Some(HamiltonianMatrixInput::materialized(magnet_density)),
            charge_xmat: HamiltonianMatrixInput::materialized(charge_xmat),
        }
    }

    pub fn unrestricted_factorized(
        density_alpha: &'a Array2<Real>,
        density_beta: &'a Array2<Real>,
        xmat_alpha: &'a Array2<Real>,
        xmat_beta: &'a Array2<Real>,
    ) -> Self {
        Self {
            charge_density: HamiltonianMatrixInput::sum(density_alpha, density_beta),
            magnet_density: Some(HamiltonianMatrixInput::difference(
                density_alpha,
                density_beta,
            )),
            charge_xmat: HamiltonianMatrixInput::sum(xmat_alpha, xmat_beta),
        }
    }
}

/// Reusable scratch for Hamiltonian-gradient kernel and loop metadata.
#[derive(Debug, Clone, Default)]
pub struct HamiltonianGradientWorkspace {
    h0_metadata: H0PreparedMetadata,
}

#[derive(Debug, Clone, Copy, Default)]
struct H0ShellMeta {
    cgto_index: usize,
    iao_start: usize,
    nao: usize,
    shpoly: Real,
}

#[derive(Debug, Default, Clone)]
struct H0GradientTimingSummary {
    total_time: Duration,
    preparation_time: Duration,
    kernel_time: Duration,
    contraction_time: Duration,
    atom_pairs: usize,
    shell_pair_candidates: usize,
    shell_pairs: usize,
    kernel_calls: usize,
}

#[derive(Debug, Default, Clone)]
struct H0ForwardTimingSummary {
    total_time: Duration,
    translations_time: Duration,
    adjacency_time: Duration,
    dense_offsite_time: Duration,
    dense_onsite_time: Duration,
    dense_onsite_shell_pairs: usize,
    direct_spd_shell_pairs: usize,
    generic_shell_pairs: usize,
    sparse_materialization_time: Duration,
    symmetrize_time: Duration,
}

impl H0ForwardTimingSummary {
    fn from_env() -> Option<Self> {
        diagnostic_env_var_os!("TB_DEBUG_H0_FORWARD_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_H0_FORWARD total_ms={:.3}",
            1_000.0 * self.total_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=translations total_ms={:.3}",
            1_000.0 * self.translations_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=adjacency total_ms={:.3}",
            1_000.0 * self.adjacency_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=dense_offsite total_ms={:.3}",
            1_000.0 * self.dense_offsite_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=dense_onsite total_ms={:.3}",
            1_000.0 * self.dense_onsite_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_COUNTER name=dense_onsite_shell_pairs total={}",
            self.dense_onsite_shell_pairs
        );
        eprintln!(
            "DBG_H0_FORWARD_COUNTER name=direct_spd_shell_pairs total={}",
            self.direct_spd_shell_pairs
        );
        eprintln!(
            "DBG_H0_FORWARD_COUNTER name=generic_shell_pairs total={}",
            self.generic_shell_pairs
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=sparse_materialization total_ms={:.3}",
            1_000.0 * self.sparse_materialization_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=symmetrize total_ms={:.3}",
            1_000.0 * self.symmetrize_time.as_secs_f64()
        );
    }
}

#[derive(Debug, Clone)]
struct H0DerivativeAtomPotentials {
    vdp: Vec<[Real; 3]>,
    vqp: Vec<[Real; 6]>,
}

#[derive(Debug, Clone)]
struct H0GradientPartial {
    gradient: Vec<Real>,
    sigma: [Real; 9],
    d_edcn: Vec<Real>,
    h0_qeff_adjoint: Vec<Real>,
    normal_qeff_adjoint: Vec<Real>,
    timing: H0GradientTimingSummary,
}

impl H0GradientPartial {
    fn new(nat: usize, collect_timing: bool) -> Self {
        Self {
            gradient: vec![0.0; 3 * nat],
            sigma: [0.0; 9],
            d_edcn: vec![0.0; nat],
            h0_qeff_adjoint: vec![0.0; nat],
            normal_qeff_adjoint: vec![0.0; nat],
            timing: if collect_timing {
                H0GradientTimingSummary::default()
            } else {
                H0GradientTimingSummary {
                    total_time: Duration::ZERO,
                    preparation_time: Duration::ZERO,
                    kernel_time: Duration::ZERO,
                    contraction_time: Duration::ZERO,
                    atom_pairs: 0,
                    shell_pair_candidates: 0,
                    shell_pairs: 0,
                    kernel_calls: 0,
                }
            },
        }
    }

    fn add_gradient_pair(&mut self, iat: usize, jat: usize, d_g: &[Real; 3]) {
        // `iat == jat` is reachable for a periodic self-pair and must still cancel,
        // so the two atom rows are updated through the same buffer rather than
        // split into disjoint borrows.
        for (dir, &value) in d_g.iter().enumerate() {
            self.gradient[3 * iat + dir] += value;
            self.gradient[3 * jat + dir] -= value;
        }
    }

    fn add_sigma_pair(&mut self, vec: &[Real; 3], d_g: &[Real; 3]) {
        for row in 0..3 {
            for col in 0..3 {
                self.sigma[3 * row + col] += 0.5 * (vec[row] * d_g[col] + d_g[row] * vec[col]);
            }
        }
    }

    fn add_to(&self, gradient: &mut Array2<Real>, sigma: &mut Array2<Real>, d_edcn: &mut [Real]) {
        for (iat, value) in self.d_edcn.iter().enumerate() {
            d_edcn[iat] += value;
        }
        for iat in 0..d_edcn.len() {
            for dir in 0..3 {
                gradient[[iat, dir]] += self.gradient[3 * iat + dir];
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += self.sigma[3 * row + col];
            }
        }
    }
}

fn build_h0_derivative_atom_potentials(
    pot: &FinalizedScfPotential<'_>,
    nat: usize,
) -> H0DerivativeAtomPotentials {
    let mut vdp = Vec::with_capacity(nat);
    let mut vqp = Vec::with_capacity(nat);
    for iat in 0..nat {
        vdp.push([
            pot.vdp[[0, iat, 0]],
            pot.vdp[[1, iat, 0]],
            pot.vdp[[2, iat, 0]],
        ]);
        vqp.push([
            pot.vqp[[0, iat, 0]],
            pot.vqp[[1, iat, 0]],
            pot.vqp[[2, iat, 0]],
            pot.vqp[[3, iat, 0]],
            pot.vqp[[4, iat, 0]],
            pot.vqp[[5, iat, 0]],
        ]);
    }
    H0DerivativeAtomPotentials { vdp, vqp }
}

impl H0GradientTimingSummary {
    fn from_env() -> Option<Self> {
        diagnostic_env_var_os!("TB_DEBUG_H0_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_H0_TIMING total_ms={:.3} atom_pairs={} shell_pair_candidates={} shell_pairs={} kernel_calls={}",
            1_000.0 * self.total_time.as_secs_f64(),
            self.atom_pairs,
            self.shell_pair_candidates,
            self.shell_pairs,
            self.kernel_calls
        );
        eprintln!(
            "DBG_H0_BUCKET name=prepare total_ms={:.3}",
            1_000.0 * self.preparation_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_BUCKET name=kernel total_ms={:.3}",
            1_000.0 * self.kernel_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_BUCKET name=contraction total_ms={:.3}",
            1_000.0 * self.contraction_time.as_secs_f64()
        );
    }

    fn merge_worker(&mut self, worker: &H0GradientTimingSummary) {
        self.kernel_time += worker.kernel_time;
        self.contraction_time += worker.contraction_time;
        self.atom_pairs += worker.atom_pairs;
        self.shell_pair_candidates += worker.shell_pair_candidates;
        self.shell_pairs += worker.shell_pairs;
        self.kernel_calls += worker.kernel_calls;
    }
}

#[allow(clippy::too_many_arguments)]
fn h0_gradient_partial_for_range(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    multipole_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    shell_pair_screening_cutoff2: &[Real],
    multipole_shell_pair_screening_cutoff2: &[Real],
    h0_derivative_cgtos: Option<&[Vec<Cgto>]>,
    normal_derivative_cgtos: Option<&[Vec<Cgto>]>,
    spin_inputs: HamiltonianSpinInputs<'_>,
    vao_charge: &[Real],
    vao_magnet: Option<&[Real]>,
    atom_potentials: &H0DerivativeAtomPotentials,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
    collect_timing: bool,
) -> Result<H0GradientPartial> {
    let nat = structure.natoms;
    let charge_xmat = spin_inputs.charge_xmat;
    if let (Some(magnet_density), Some(vao_magnet)) = (spin_inputs.magnet_density, vao_magnet) {
        let spin = H0UnrestrictedSpinContraction {
            charge_density: spin_inputs.charge_density,
            magnet_density,
            vao_charge,
            vao_magnet,
        };
        h0_gradient_partial_for_range_with_spin(
            atom_range,
            h0,
            nat,
            structure,
            basis,
            multipole_basis,
            context,
            atom_type_indices,
            shell_meta,
            shell_pair_screening_cutoff2,
            multipole_shell_pair_screening_cutoff2,
            h0_derivative_cgtos,
            normal_derivative_cgtos,
            &spin,
            charge_xmat,
            atom_potentials,
            shell_selfenergy,
            dsedcn,
            collect_timing,
        )
    } else {
        let spin = H0RestrictedSpinContraction {
            charge_density: spin_inputs.charge_density,
            vao_charge,
        };
        h0_gradient_partial_for_range_with_spin(
            atom_range,
            h0,
            nat,
            structure,
            basis,
            multipole_basis,
            context,
            atom_type_indices,
            shell_meta,
            shell_pair_screening_cutoff2,
            multipole_shell_pair_screening_cutoff2,
            h0_derivative_cgtos,
            normal_derivative_cgtos,
            &spin,
            charge_xmat,
            atom_potentials,
            shell_selfenergy,
            dsedcn,
            collect_timing,
        )
    }
}

#[derive(Debug, Clone)]
struct H0MultipoleGradDirectWorkspaceCache {
    entries: Vec<MultipoleGradH0DirectWorkspace>,
    generic: MultipoleGradH0Workspace,
}

impl Default for H0MultipoleGradDirectWorkspaceCache {
    fn default() -> Self {
        let count = (MAXL + 1) * (MAXL + 1);
        Self {
            entries: (0..count)
                .map(|_| MultipoleGradH0DirectWorkspace::default())
                .collect(),
            generic: MultipoleGradH0Workspace::default(),
        }
    }
}

impl H0MultipoleGradDirectWorkspaceCache {
    #[inline]
    fn direct_mut(
        &mut self,
        angular_j: usize,
        angular_i: usize,
    ) -> &mut MultipoleGradH0DirectWorkspace {
        debug_assert!(angular_j <= MAXL);
        debug_assert!(angular_i <= MAXL);
        let idx = angular_j * (MAXL + 1) + angular_i;
        &mut self.entries[idx]
    }

    #[inline]
    fn direct_and_generic_mut(
        &mut self,
        angular_j: usize,
        angular_i: usize,
    ) -> (
        &mut MultipoleGradH0DirectWorkspace,
        &mut MultipoleGradH0Workspace,
    ) {
        debug_assert!(angular_j <= MAXL);
        debug_assert!(angular_i <= MAXL);
        let idx = angular_j * (MAXL + 1) + angular_i;
        (&mut self.entries[idx], &mut self.generic)
    }
}

#[inline]
fn can_use_direct_h0_derivative_shell(cgto: &Cgto) -> bool {
    cgto.angular <= 2
}

fn ensure_h0_derivative_recurrence_support(
    basis: &BasisSet,
    shell_meta: &[H0ShellMeta],
) -> Result<()> {
    for (ish, meta) in shell_meta.iter().enumerate().take(basis.nsh) {
        let cgto = basis
            .cgtos
            .get(meta.cgto_index)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO while validating H0 derivative shell support: shell={ish}"
                ))
            })?;
        if cgto.angular > MAXL {
            return Err(Error::InvalidInput(format!(
                "H0 derivative recurrence supports angular momentum up to l={MAXL}, got shell={ish} l={}",
                cgto.angular,
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_h0_direct_weights_with_spin<S: H0SpinContraction>(
    workspace: &mut MultipoleGradH0DirectWorkspace,
    angular_j: usize,
    angular_i: usize,
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    ii: usize,
    jj: usize,
    nao_i: usize,
    nao_j: usize,
    pair_multiplicity: Real,
    hij: Real,
) -> bool {
    workspace.ensure_dims_from_angular(angular_j, angular_i);
    debug_assert_eq!(workspace.nao_i_stride(), nao_i);
    let pair_scale = 0.5 * pair_multiplicity;

    // Both weight buffers are laid out `[jao][iao]` with row stride `nao_i`, so a
    // `chunks_exact_mut(nao_i)` walk visits them contiguously. That means running
    // `jao` outside `iao` rather than the reverse; every destination element is
    // written exactly once from pure reads, and the only cross-element state is a
    // commutative OR, so the values produced are identical.
    let row_stride = nao_i.max(1);

    if angular_j <= 1 && angular_i <= 1 {
        let mut any_cart_weight = false;
        {
            let (cart_density, cart_dstmp_coeff) = workspace.cartesian_weight_buffers_mut();
            for (jao, (density_row, coeff_row)) in cart_density
                .chunks_exact_mut(row_stride)
                .zip(cart_dstmp_coeff.chunks_exact_mut(row_stride))
                .take(nao_j)
                .enumerate()
            {
                let row = jj + jao;
                for (iao, (density, coeff)) in
                    density_row.iter_mut().zip(coeff_row.iter_mut()).enumerate()
                {
                    let col = ii + iao;
                    let (pij, overlap_force) = spin.density_and_overlap_force_at(row, col);
                    let hpij = pij * hij;
                    let dstmp_coeff = pair_scale
                        * (overlap_force + 2.0 * hpij - 2.0 * charge_xmat.value(row, col));
                    *density = pair_scale * pij;
                    *coeff = dstmp_coeff;
                    any_cart_weight |= pij != 0.0 || dstmp_coeff != 0.0;
                }
            }
        }
        workspace.set_cart_weights_nonzero(any_cart_weight);
        return any_cart_weight;
    }

    let mut any_spherical_weight = false;
    {
        let (sph_density, sph_dstmp_coeff) = workspace.spherical_weight_buffers_mut();
        for (jao, (density_row, coeff_row)) in sph_density
            .chunks_exact_mut(row_stride)
            .zip(sph_dstmp_coeff.chunks_exact_mut(row_stride))
            .take(nao_j)
            .enumerate()
        {
            let row = jj + jao;
            for (iao, (density, coeff)) in
                density_row.iter_mut().zip(coeff_row.iter_mut()).enumerate()
            {
                let col = ii + iao;
                let (pij, overlap_force) = spin.density_and_overlap_force_at(row, col);
                let hpij = pij * hij;
                let dstmp_coeff =
                    pair_scale * (overlap_force + 2.0 * hpij - 2.0 * charge_xmat.value(row, col));
                *density = pair_scale * pij;
                *coeff = dstmp_coeff;
                any_spherical_weight |= pij != 0.0 || dstmp_coeff != 0.0;
            }
        }
    }

    if any_spherical_weight {
        workspace.back_transform_spherical_weights(angular_j, angular_i);
        workspace.cart_weights_nonzero()
    } else {
        workspace.mark_cart_weights_zero();
        false
    }
}

#[allow(clippy::too_many_arguments)]

fn gxtb_eht_derivative_components_for_range(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    charge_density: HamiltonianMatrixInput<'_>,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
) -> Result<GxtbEhtDerivativeComponents> {
    let nat = structure.natoms;
    let mut scaled_overlap = H0GradientPartial::new(nat, false);
    let mut shell_distance_polynomial = H0GradientPartial::new(nat, false);
    let mut d_edcn = Array1::<Real>::zeros(nat);

    for iat in atom_range {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            let distance = r2.sqrt();
            if distance <= 1.0e-14 {
                continue;
            }
            let pair_factor = pair.multiplicity;

            let rad_sum = (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12);
            let sqrt_arg = (distance / rad_sum).sqrt();
            let linear_arg = distance / rad_sum;
            let quadratic_arg = distance * distance / rad_sum;
            let d_sqrt_arg_dr = if sqrt_arg.abs() > 1.0e-16 {
                0.5 / (rad_sum * sqrt_arg)
            } else {
                0.0
            };
            let d_linear_arg_dr = 1.0 / rad_sum;
            let d_quadratic_arg_dr = 2.0 * distance / rad_sum;
            let overlap_block = gxtb_diatomic_scaled_overlap_block_with_raw_gradient(
                basis, iat, jat, type_i, type_j, r2, &vec, h0,
            )?;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let ii = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let iaosh = SMAP[local_ish];
                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let jj = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let jaosh = SMAP[local_jsh];
                    let hscale = h0.hscale[[local_jsh, local_ish, type_j, type_i]];
                    let shpolyi = h0.shell_polynomial_value(
                        type_i,
                        local_ish,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let shpolyj = h0.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let dshpolyi_dr = h0.shell_polynomial_radial_derivative(
                        type_i,
                        local_ish,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );
                    let dshpolyj_dr = h0.shell_polynomial_radial_derivative(
                        type_j,
                        local_jsh,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );
                    let shpoly = shpolyi * shpolyj;
                    let dshpoly_dr = dshpolyi_dr * shpolyj + shpolyi * dshpolyj_dr;
                    let hs = hscale * shpoly;
                    let hij = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * hs;
                    let dhij_dr =
                        0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * hscale * dshpoly_dr;
                    let dhdcni = 0.5 * dsedcn[ish] * hs;
                    let dhdcnj = 0.5 * dsedcn[jsh] * hs;
                    let mut overlap_force = [0.0; 3];
                    let mut polynomial_force = [0.0; 3];
                    let mut dcni = 0.0;
                    let mut dcnj = 0.0;

                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = jj + nu;
                            let col = ii + mu;
                            let density = charge_density.at_image(pair.image.map(|v|-v)).value(row, col);
                            let block_row = jaosh + nu;
                            let block_col = iaosh + mu;
                            let overlap = overlap_block.scaled_overlap[[block_row, block_col]];
                            dcni += pair_factor * density * overlap * dhdcni;
                            dcnj += pair_factor * density * overlap * dhdcnj;
                            for dir in 0..3 {
                                overlap_force[dir] += pair_factor
                                    * density
                                    * hij
                                    * overlap_block.scaled_doverlap[[dir, block_row, block_col]];
                                polynomial_force[dir] +=
                                    pair_factor * density * overlap * dhij_dr * vec[dir] / distance;
                            }
                        }
                    }
                    d_edcn[iat] += dcni;
                    d_edcn[jat] += dcnj;
                    scaled_overlap.add_gradient_pair(iat, jat, &overlap_force);
                    if charge_density.is_image_resolved() {
                        for a in 0..3 {for b in 0..3 {scaled_overlap.sigma[3*a+b]+=overlap_force[a]*vec[b];}}
                    } else {scaled_overlap.add_sigma_pair(&vec, &overlap_force);}
                    shell_distance_polynomial.add_gradient_pair(iat, jat, &polynomial_force);
                    if charge_density.is_image_resolved() {
                        for a in 0..3 {for b in 0..3 {shell_distance_polynomial.sigma[3*a+b]+=polynomial_force[a]*vec[b];}}
                    } else {shell_distance_polynomial.add_sigma_pair(&vec, &polynomial_force);}
                }
            }
        }
    }

    for iat in 0..nat {
        let is = basis.ish_at[iat];
        for local_ish in 0..basis.nsh_at[iat] {
            let ish = is + local_ish;
            let ii = basis.iao_sh[ish];
            for iao in 0..basis.nao_sh[ish] {
                d_edcn[iat] += dsedcn[ish] * charge_density.value(ii + iao, ii + iao);
            }
        }
    }

    let mut scaled_overlap_result = GxtbCartesianDerivativeComponent::zeros(nat);
    let mut shell_polynomial_result = GxtbCartesianDerivativeComponent::zeros(nat);
    let mut unused_cn = vec![0.0; nat];
    scaled_overlap.add_to(
        &mut scaled_overlap_result.gradient,
        &mut scaled_overlap_result.sigma,
        &mut unused_cn,
    );
    unused_cn.fill(0.0);
    shell_distance_polynomial.add_to(
        &mut shell_polynomial_result.gradient,
        &mut shell_polynomial_result.sigma,
        &mut unused_cn,
    );

    Ok(GxtbEhtDerivativeComponents {
        scaled_overlap: scaled_overlap_result,
        shell_distance_polynomial: shell_polynomial_result,
        cn_shell_energy_d_edcn: d_edcn,
    })
}

/// Descriptor coefficient adjoint for image-resolved EHT density. Uses the
/// same diatomic-frame derivative blocks as the existing fused H0 response.
pub(crate) fn gxtb_eht_image_basis_response(
    h0:&CoreHamiltonian,structure:&Structure,basis:&BasisSet,context:&HamiltonianDerivativeContext,
    density:HamiltonianMatrixInput<'_>,levels:&[Real],derivatives:&[Vec<Cgto>],
)->Result<Array1<Real>> {
    if levels.len()!=basis.nsh || derivatives.len()!=structure.natoms {
        return Err(Error::InvalidInput("invalid EHT image basis response".into()));
    }
    let mut types=Vec::new();prepare_atom_type_indices(structure,basis,h0,&mut types)?;
    let mut out=Array1::zeros(structure.natoms);
    for iat in 0..structure.natoms {for &pair in context.atom_pairs_for_atom(iat) {
        let(jat,v)=context.atom_pair_vector(structure,iat,pair);let r2=v.iter().map(|x|x*x).sum::<Real>();
        if r2<1e-24{continue;}
        let block=gxtb_diatomic_scaled_overlap_block_with_raw_gradient_and_basis_derivatives(
            basis,iat,jat,types[iat],types[jat],r2,&v,h0,Some(derivatives))?;
        let di=block.h0_basis_derivative_i.as_ref().expect("requested derivative");
        let dj=block.h0_basis_derivative_j.as_ref().expect("requested derivative");
        let(sa,la,qa)=CoreHamiltonian::shell_polynomial_factors(r2.sqrt(),h0.rad[types[iat]]+h0.rad[types[jat]]);
        for il in 0..basis.nsh_at[iat] {for jl in 0..basis.nsh_at[jat] {
            let i=basis.ish_at[iat]+il;let j=basis.ish_at[jat]+jl;
            let hij=0.5*(levels[i]+levels[j])*h0.get_hscale(types[jat],types[iat],jl,il)
                *h0.shell_polynomial_value(types[iat],il,sa,la,qa)*h0.shell_polynomial_value(types[jat],jl,sa,la,qa);
            for mu in 0..basis.nao_sh[i] {for nu in 0..basis.nao_sh[j] {
                let row=basis.iao_sh[j]+nu;let col=basis.iao_sh[i]+mu;
                let mut weight=density.at_image(pair.image.map(|v|-v)).value(row,col);
                if iat!=jat {weight+=density.at_image(pair.image).value(col,row);}
                out[iat]+=weight*hij*di[[SMAP[jl]+nu,SMAP[il]+mu]];
                out[jat]+=weight*hij*dj[[SMAP[jl]+nu,SMAP[il]+mu]];
            }}
        }}
    }}
    // Central overlaps also depend on contraction coefficients; evaluate both
    // endpoints rather than assuming unit normalization under a variation.
    let types_count=basis.nsh_id.len();
    for atom in 0..structure.natoms {for il in 0..basis.nsh_at[atom] {for jl in 0..basis.nsh_at[atom] {
        let i=basis.ish_at[atom]+il;let j=basis.ish_at[atom]+jl;
        let ci=&basis.cgtos[il*types_count+basis.sh2type[i]][0];let cj=&basis.cgtos[jl*types_count+basis.sh2type[j]][0];
        let left=overlap_cgto(&derivatives[atom][jl],ci,0.0,&[0.0;3],basis.intcut);
        let right=overlap_cgto(cj,&derivatives[atom][il],0.0,&[0.0;3],basis.intcut);
        for ((nu,mu),&v) in left.indexed_iter(){out[atom]+=0.5*(levels[i]+levels[j])
            *density.at_image([0;3]).value(basis.iao_sh[j]+nu,basis.iao_sh[i]+mu)*(v+right[[nu,mu]]);}
    }}}
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn gxtb_h0_gradient_partial_for_range_with_spin<S: H0SpinContraction>(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    nat: usize,
    structure: &Structure,
    basis: &BasisSet,
    multipole_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    shell_pair_screening_cutoff2: &[Real],
    multipole_shell_pair_screening_cutoff2: &[Real],
    h0_derivative_cgtos: Option<&[Vec<Cgto>]>,
    normal_derivative_cgtos: Option<&[Vec<Cgto>]>,
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    atom_potentials: &H0DerivativeAtomPotentials,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
    collect_timing: bool,
) -> Result<H0GradientPartial> {
    let mut partial = H0GradientPartial::new(nat, collect_timing);
    let mut multipole_grad_direct_workspaces = H0MultipoleGradDirectWorkspaceCache::default();
    let mut multipole_workspace = MultipoleCgtoWorkspace::default();

    for iat in atom_range {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            let distance = r2.sqrt();

            if distance <= 1.0e-14 {
                continue;
            }
            let pair_factor = pair.multiplicity;

            if collect_timing {
                partial.timing.atom_pairs += 1;
                partial.timing.shell_pair_candidates += nsh_i * nsh_j;
            }

            let rad_sum = (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12);
            let sqrt_arg = (distance / rad_sum).sqrt();
            let linear_arg = distance / rad_sum;
            let quadratic_arg = distance * distance / rad_sum;
            let d_sqrt_arg_dr = if sqrt_arg.abs() > 1.0e-16 {
                0.5 / (rad_sum * sqrt_arg)
            } else {
                0.0
            };
            let d_linear_arg_dr = 1.0 / rad_sum;
            let d_quadratic_arg_dr = 2.0 * distance / rad_sum;

            let overlap_block =
                gxtb_diatomic_scaled_overlap_block_with_raw_gradient_and_basis_derivatives(
                    basis,
                    iat,
                    jat,
                    type_i,
                    type_j,
                    r2,
                    &vec,
                    h0,
                    h0_derivative_cgtos,
                )?;
            let block_overlap = &overlap_block.scaled_overlap;
            let block_doverlap = &overlap_block.scaled_doverlap;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let meta_i = shell_meta[ish];
                let ii = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let iaosh = SMAP[local_ish];
                let multipole_cgto_i = &multipole_basis.cgtos[meta_i.cgto_index][0];

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let meta_j = shell_meta[jsh];

                    let pair_key = shell_pair_key(basis.nsh, jsh, ish);
                    // The released fused worker evaluates the H0-adapted EHT
                    // block and the normal-q-vSZP overlap/multipole block with
                    // their own primitive screening. Keep the shell pair when
                    // either basis remains active; using only the H0 cutoff
                    // drops the more diffuse normal-basis tail.
                    if r2 > shell_pair_screening_cutoff2[pair_key]
                        && r2 > multipole_shell_pair_screening_cutoff2[pair_key]
                    {
                        continue;
                    }

                    let jj = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let jaosh = SMAP[local_jsh];
                    let multipole_cgto_j = &multipole_basis.cgtos[meta_j.cgto_index][0];

                    if collect_timing {
                        partial.timing.shell_pairs += 1;
                    }

                    debug_assert!(local_jsh < h0.mshell && local_ish < h0.mshell);
                    let hscale = h0.hscale[[local_jsh, local_ish, type_j, type_i]];
                    let shpolyi = h0.shell_polynomial_value(
                        type_i,
                        local_ish,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let shpolyj = h0.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let dshpolyi_dr = h0.shell_polynomial_radial_derivative(
                        type_i,
                        local_ish,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );
                    let dshpolyj_dr = h0.shell_polynomial_radial_derivative(
                        type_j,
                        local_jsh,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );

                    let shpoly = shpolyi * shpolyj;
                    let dshpoly_dr = dshpolyi_dr * shpolyj + shpolyi * dshpolyj_dr;
                    let hs = hscale * shpoly;
                    let dhs_dr = hscale * dshpoly_dr;
                    let hij = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * hs;
                    let dhij_dr = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * dhs_dr;
                    let dhdcni = 0.5 * dsedcn[ish] * hs;
                    let dhdcnj = 0.5 * dsedcn[jsh] * hs;

                    let mut d_g = [0.0; 3];
                    let mut dcni = 0.0;
                    let mut dcnj = 0.0;

                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = jj + nu;
                            let col = ii + mu;
                            let (density, _) = spin.density_and_overlap_force_at(row, col);
                            if let (Some(derivative_i), Some(derivative_j)) = (
                                overlap_block.h0_basis_derivative_i.as_ref(),
                                overlap_block.h0_basis_derivative_j.as_ref(),
                            ) {
                                let density_weight = if pair.is_same_atom() {
                                    spin.charge_density_at(row, col)
                                } else {
                                    spin.charge_density_at(row, col)
                                        + spin.charge_density_at(col, row)
                                };
                                partial.h0_qeff_adjoint[iat] +=
                                    density_weight * hij * derivative_i[[jaosh + nu, iaosh + mu]];
                                partial.h0_qeff_adjoint[jat] +=
                                    density_weight * hij * derivative_j[[jaosh + nu, iaosh + mu]];
                            }

                            // g-xTB splits the one-electron Lagrangian at this boundary:
                            // only the EHT Hamiltonian term contracts the
                            // diatomic-frame-scaled derivative dS^sc.  The raw
                            // overlap/Pulay term is contracted together with
                            // the normal-basis multipoles below; that kernel
                            // already evaluates the identical overlap-gradient
                            // recurrence, so a second normal-basis atom-block
                            // build here would be duplicate work.
                            let scaled_h0_force = pair_factor * density * hij;
                            let scaled_overlap = block_overlap[[jaosh + nu, iaosh + mu]];

                            dcni += pair_factor * density * scaled_overlap * dhdcni;
                            dcnj += pair_factor * density * scaled_overlap * dhdcnj;

                            for dir in 0..3 {
                                let dscaled = block_doverlap[[dir, jaosh + nu, iaosh + mu]];
                                let dhij = dhij_dr * vec[dir] / distance;
                                d_g[dir] += scaled_h0_force * dscaled
                                    + pair_factor * density * scaled_overlap * dhij;
                            }
                        }
                    }

                    // The released g-xTB H0 worker keeps the diatomic-frame
                    // EHT overlap response above, but it still contracts the
                    // ordinary AO dipole/quadrupole integral derivatives with
                    // the accepted density and final multipole potentials.
                    // The old specialized branch returned before this shared
                    // contraction and silently dropped both response owners.
                    // The normal q-vSZP coefficient adjoint contracts the same
                    // normal-basis multipole block with the same weights; it
                    // belongs to the normal-basis primitive screen only.
                    let normal_derivatives = match normal_derivative_cgtos {
                        Some(cgtos)
                            if r2 <= multipole_shell_pair_screening_cutoff2[pair_key] =>
                        {
                            let derivative_i = cgtos[iat].get(local_ish).ok_or_else(|| {
                                Error::InvalidInput(format!(
                                    "missing normal q-vSZP derivative CGTO atom={iat} shell={local_ish}"
                                ))
                            })?;
                            let derivative_j = cgtos[jat].get(local_jsh).ok_or_else(|| {
                                Error::InvalidInput(format!(
                                    "missing normal q-vSZP derivative CGTO atom={jat} shell={local_jsh}"
                                ))
                            })?;
                            Some((derivative_j, derivative_i))
                        }
                        _ => None,
                    };
                    if can_use_direct_h0_derivative_shell(multipole_cgto_j)
                        && can_use_direct_h0_derivative_shell(multipole_cgto_i)
                    {
                        let direct_workspace = multipole_grad_direct_workspaces
                            .direct_mut(multipole_cgto_j.angular, multipole_cgto_i.angular);
                        prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            multipole_cgto_j.angular,
                            multipole_cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair_factor,
                            0.0,
                        );
                        let has_direct_weights = direct_workspace.cart_weights_nonzero();
                        if has_direct_weights {
                            let mut unused_dcni = 0.0;
                            let mut unused_dcnj = 0.0;
                            multipole_grad_cgto_h0_weighted_contract_spd_into(
                                multipole_cgto_j,
                                multipole_cgto_i,
                                r2,
                                &vec,
                                multipole_basis.intcut,
                                &atom_potentials.vdp[iat],
                                &atom_potentials.vdp[jat],
                                &atom_potentials.vqp[iat],
                                &atom_potentials.vqp[jat],
                                direct_workspace.cart_dstmp_coeff(),
                                direct_workspace.cart_density(),
                                0.0,
                                0.0,
                                0.0,
                                &[0.0; 3],
                                &mut d_g,
                                &mut unused_dcni,
                                &mut unused_dcnj,
                            );
                            if let Some((derivative_j, derivative_i)) = normal_derivatives {
                                let (row_adjoint, column_adjoint) =
                                    multipole_coefficient_derivative_h0_weighted_contract_spd(
                                        multipole_cgto_j,
                                        multipole_cgto_i,
                                        derivative_j,
                                        derivative_i,
                                        r2,
                                        &vec,
                                        multipole_basis.intcut,
                                        &atom_potentials.vdp[iat],
                                        &atom_potentials.vdp[jat],
                                        &atom_potentials.vqp[iat],
                                        &atom_potentials.vqp[jat],
                                        direct_workspace.cart_dstmp_coeff(),
                                        direct_workspace.cart_density(),
                                    );
                                partial.normal_qeff_adjoint[iat] += column_adjoint;
                                partial.normal_qeff_adjoint[jat] += row_adjoint;
                            }
                        }
                    } else {
                        let (direct_workspace, generic_workspace) =
                            multipole_grad_direct_workspaces.direct_and_generic_mut(
                                multipole_cgto_j.angular,
                                multipole_cgto_i.angular,
                            );
                        prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            multipole_cgto_j.angular,
                            multipole_cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair_factor,
                            0.0,
                        );
                        let has_direct_weights = direct_workspace.cart_weights_nonzero();
                        if has_direct_weights {
                            let mut unused_dcni = 0.0;
                            let mut unused_dcnj = 0.0;
                            multipole_grad_cgto_h0_weighted_contract_generic_into(
                                multipole_cgto_j,
                                multipole_cgto_i,
                                r2,
                                &vec,
                                multipole_basis.intcut,
                                &atom_potentials.vdp[iat],
                                &atom_potentials.vdp[jat],
                                &atom_potentials.vqp[iat],
                                &atom_potentials.vqp[jat],
                                direct_workspace.spherical_dstmp_coeff(),
                                direct_workspace.spherical_density(),
                                0.0,
                                0.0,
                                0.0,
                                &[0.0; 3],
                                &mut d_g,
                                &mut unused_dcni,
                                &mut unused_dcnj,
                                generic_workspace,
                            );
                        }
                        if let Some((derivative_j, derivative_i)) = normal_derivatives {
                            let pair_scale = 0.5 * pair_factor;
                            partial.normal_qeff_adjoint[iat] += normal_qvszp_materialized_adjoint(
                                multipole_cgto_j,
                                derivative_i,
                                r2,
                                &vec,
                                multipole_basis.intcut,
                                &mut multipole_workspace,
                                spin,
                                charge_xmat,
                                ii,
                                jj,
                                nao_i,
                                nao_j,
                                pair_scale,
                                atom_potentials,
                                iat,
                                jat,
                            );
                            partial.normal_qeff_adjoint[jat] += normal_qvszp_materialized_adjoint(
                                derivative_j,
                                multipole_cgto_i,
                                r2,
                                &vec,
                                multipole_basis.intcut,
                                &mut multipole_workspace,
                                spin,
                                charge_xmat,
                                ii,
                                jj,
                                nao_i,
                                nao_j,
                                pair_scale,
                                atom_potentials,
                                iat,
                                jat,
                            );
                        }
                    }

                    partial.d_edcn[iat] += dcni;
                    partial.d_edcn[jat] += dcnj;
                    partial.add_gradient_pair(iat, jat, &d_g);
                    partial.add_sigma_pair(&vec, &d_g);
                }
            }
        }
    }

    Ok(partial)
}

fn h0_gradient_partial_for_range_with_spin<S: H0SpinContraction>(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    nat: usize,
    structure: &Structure,
    basis: &BasisSet,
    multipole_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    shell_pair_screening_cutoff2: &[Real],
    multipole_shell_pair_screening_cutoff2: &[Real],
    h0_derivative_cgtos: Option<&[Vec<Cgto>]>,
    normal_derivative_cgtos: Option<&[Vec<Cgto>]>,
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    atom_potentials: &H0DerivativeAtomPotentials,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
    collect_timing: bool,
) -> Result<H0GradientPartial> {
    if h0.is_gxtb() {
        return gxtb_h0_gradient_partial_for_range_with_spin(
            atom_range,
            h0,
            nat,
            structure,
            basis,
            multipole_basis,
            context,
            atom_type_indices,
            shell_meta,
            shell_pair_screening_cutoff2,
            multipole_shell_pair_screening_cutoff2,
            h0_derivative_cgtos,
            normal_derivative_cgtos,
            spin,
            charge_xmat,
            atom_potentials,
            shell_selfenergy,
            dsedcn,
            collect_timing,
        );
    }

    let mut partial = H0GradientPartial::new(nat, collect_timing);
    let mut multipole_grad_direct_workspaces = H0MultipoleGradDirectWorkspaceCache::default();

    for iat in atom_range {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            let rr = ((r2.sqrt()) / (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12)).sqrt();

            // Slice the per-shell tables to this atom's shell block once, so the
            // shell loops walk slices of matching length instead of recomputing a
            // global shell index for every lookup. `shell_pair_key` is
            // column-major in `ish`, so one column slice serves the whole inner
            // loop. Traversal order is unchanged.
            let shell_meta_i = &shell_meta[is..is + nsh_i];
            let selfenergy_i = &shell_selfenergy[is..is + nsh_i];
            let dsedcn_i = &dsedcn[is..is + nsh_i];
            let shell_meta_j = &shell_meta[js..js + nsh_j];
            let selfenergy_j = &shell_selfenergy[js..js + nsh_j];
            let dsedcn_j = &dsedcn[js..js + nsh_j];

            for (local_ish, ((&meta_i, &selfenergy_ish), &dsedcn_ish)) in shell_meta_i
                .iter()
                .zip(selfenergy_i)
                .zip(dsedcn_i)
                .enumerate()
            {
                let ish = is + local_ish;
                let ii = meta_i.iao_start;
                let nao_i = meta_i.nao;
                let cgto_i = &basis.cgtos[meta_i.cgto_index][0];
                let shpolyi = 1.0 + meta_i.shpoly * rr;
                let screening_column =
                    &shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, 0, ish)..][..basis.nsh];
                let screening_j = &screening_column[js..js + nsh_j];

                for (local_jsh, (((&meta_j, &selfenergy_jsh), &dsedcn_jsh), &screening)) in
                    shell_meta_j
                        .iter()
                        .zip(selfenergy_j)
                        .zip(dsedcn_j)
                        .zip(screening_j)
                        .enumerate()
                {
                    let jj = meta_j.iao_start;
                    let nao_j = meta_j.nao;
                    let cgto_j = &basis.cgtos[meta_j.cgto_index][0];

                    if r2 > screening {
                        continue;
                    }

                    let vdp_i = &atom_potentials.vdp[iat];
                    let vdp_j = &atom_potentials.vdp[jat];
                    let vqp_i = &atom_potentials.vqp[iat];
                    let vqp_j = &atom_potentials.vqp[jat];

                    if collect_timing {
                        partial.timing.shell_pairs += 1;
                    }
                    let shpolyj = 1.0 + meta_j.shpoly * rr;
                    let shpoly = shpolyi * shpolyj;
                    let dshpoly =
                        (shpolyi * meta_j.shpoly + shpolyj * meta_i.shpoly) * 0.5 * rr / r2;
                    let dsv_scale = if shpoly.abs() > 1.0e-16 {
                        dshpoly / shpoly
                    } else {
                        0.0
                    };
                    let dsv = [dsv_scale * vec[0], dsv_scale * vec[1], dsv_scale * vec[2]];

                    debug_assert!(local_jsh < h0.mshell && local_ish < h0.mshell);
                    let hscale = h0.hscale[[local_jsh, local_ish, type_j, type_i]];
                    let hs = hscale * shpoly;
                    let hij = 0.5 * (selfenergy_ish + selfenergy_jsh) * hs;
                    let dhdcni = dsedcn_ish * hs;
                    let dhdcnj = dsedcn_jsh * hs;
                    let mut d_g = [0.0; 3];
                    let mut dcni = 0.0;
                    let mut dcnj = 0.0;

                    let contraction_started = collect_timing.then(Instant::now);
                    let kernel_started;
                    if can_use_direct_h0_derivative_shell(cgto_j)
                        && can_use_direct_h0_derivative_shell(cgto_i)
                    {
                        let direct_workspace = multipole_grad_direct_workspaces
                            .direct_mut(cgto_j.angular, cgto_i.angular);
                        let has_direct_weights = prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            cgto_j.angular,
                            cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair.multiplicity,
                            hij,
                        );
                        if let Some(started) = contraction_started {
                            partial.timing.contraction_time += started.elapsed();
                        }
                        kernel_started = collect_timing.then(Instant::now);
                        if has_direct_weights {
                            multipole_grad_cgto_h0_weighted_contract_spd_into(
                                cgto_j,
                                cgto_i,
                                r2,
                                &vec,
                                basis.intcut,
                                vdp_i,
                                vdp_j,
                                vqp_i,
                                vqp_j,
                                direct_workspace.cart_dstmp_coeff(),
                                direct_workspace.cart_density(),
                                hij,
                                dhdcni,
                                dhdcnj,
                                &dsv,
                                &mut d_g,
                                &mut dcni,
                                &mut dcnj,
                            );
                        }
                    } else {
                        let (direct_workspace, generic_workspace) =
                            multipole_grad_direct_workspaces
                                .direct_and_generic_mut(cgto_j.angular, cgto_i.angular);
                        let has_direct_weights = prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            cgto_j.angular,
                            cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair.multiplicity,
                            hij,
                        );
                        if let Some(started) = contraction_started {
                            partial.timing.contraction_time += started.elapsed();
                        }
                        kernel_started = collect_timing.then(Instant::now);
                        if has_direct_weights {
                            multipole_grad_cgto_h0_weighted_contract_generic_into(
                                cgto_j,
                                cgto_i,
                                r2,
                                &vec,
                                basis.intcut,
                                vdp_i,
                                vdp_j,
                                vqp_i,
                                vqp_j,
                                direct_workspace.spherical_dstmp_coeff(),
                                direct_workspace.spherical_density(),
                                hij,
                                dhdcni,
                                dhdcnj,
                                &dsv,
                                &mut d_g,
                                &mut dcni,
                                &mut dcnj,
                                generic_workspace,
                            );
                        }
                    }
                    if let Some(started) = kernel_started {
                        partial.timing.kernel_calls += 1;
                        partial.timing.kernel_time += started.elapsed();
                    }

                    partial.d_edcn[iat] += dcni;
                    partial.d_edcn[jat] += dcnj;
                    partial.add_gradient_pair(iat, jat, &d_g);
                    partial.add_sigma_pair(&vec, &d_g);
                }
            }
        }
    }

    Ok(partial)
}

fn prepare_atom_type_indices(
    structure: &Structure,
    basis: &BasisSet,
    h0: &CoreHamiltonian,
    out: &mut Vec<usize>,
) -> Result<()> {
    out.clear();
    out.reserve(structure.natoms);
    if matches!(h0.method, CoreMethod::Gxtb) {
        if basis.atom_types.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 basis atom-type map length {} does not match atom count {}",
                basis.atom_types.len(),
                structure.natoms
            )));
        }
        for (iat, &type_idx) in basis.atom_types.iter().enumerate() {
            if type_idx >= h0.ntyp {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 basis atom {iat} references type {type_idx}, but Hamiltonian has {} types",
                    h0.ntyp
                )));
            }
            out.push(type_idx);
        }
        return Ok(());
    }

    for iat in 0..structure.natoms {
        let elem = structure.elements[iat];
        let Some(type_idx) = h0.element_map.iter().position(|&e| e == elem) else {
            return Err(Error::InvalidInput(format!(
                "missing element mapping for atom {iat} ({elem:?}) in Hamiltonian gradient"
            )));
        };
        out.push(type_idx);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]

fn gxtb_diatomic_scaled_overlap_block(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
) -> Result<Array2<Real>> {
    let (_, scaled) =
        gxtb_diatomic_overlap_blocks(basis, iat, jat, type_i, type_j, r2, rvec, h0, false)?;
    Ok(scaled)
}

#[allow(clippy::too_many_arguments)]
fn gxtb_diatomic_overlap_blocks(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
    retain_raw: bool,
) -> Result<(Option<Array2<Real>>, Array2<Real>)> {
    let ntyp_basis = basis.nsh_id.len().max(1);
    let is = basis.ish_at[iat];
    let js = basis.ish_at[jat];
    let nsh_i = basis.nsh_at[iat];
    let nsh_j = basis.nsh_at[jat];
    if nsh_i >= SMAP.len() || nsh_j >= SMAP.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB diatomic H0 transform supports up to {} contiguous angular shells, got atoms {iat}/{jat} with {nsh_i}/{nsh_j}",
            SMAP.len() - 1
        )));
    }

    let mut block_overlap = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));
    for local_ish in 0..nsh_i {
        let ish = is + local_ish;
        let ish_type = basis.sh2type[ish];
        let idx_i = local_ish * ntyp_basis + ish_type;
        let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO for g-xTB H0 column shell: atom={iat} shell={local_ish} type={ish_type}"
                ))
            })?;
        if cgto_i.angular != local_ish {
            return Err(Error::InvalidInput(format!(
                "g-xTB diatomic H0 transform needs shell index to match angular momentum on atom {iat}: shell {local_ish} has l={}",
                cgto_i.angular
            )));
        }
        let iaosh = SMAP[local_ish];
        let nao_i = basis.nao_sh[ish];

        for local_jsh in 0..nsh_j {
            let jsh = js + local_jsh;
            let jsh_type = basis.sh2type[jsh];
            let idx_j = local_jsh * ntyp_basis + jsh_type;
            let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing CGTO for g-xTB H0 row shell: atom={jat} shell={local_jsh} type={jsh_type}"
                    ))
                })?;
            if cgto_j.angular != local_jsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB diatomic H0 transform needs shell index to match angular momentum on atom {jat}: shell {local_jsh} has l={}",
                    cgto_j.angular
                )));
            }
            let jaosh = SMAP[local_jsh];
            let nao_j = basis.nao_sh[jsh];
            let s = overlap_cgto(cgto_j, cgto_i, r2, rvec, basis.intcut);
            for mu in 0..nao_i {
                for nu in 0..nao_j {
                    block_overlap[[jaosh + nu, iaosh + mu]] = s[[nu, mu]];
                }
            }
        }
    }

    let raw_overlap = retain_raw.then(|| block_overlap.clone());
    let transform_vec = *rvec;
    diat_trafo_gxtb_ordered(
        &mut block_overlap,
        &transform_vec,
        h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
        h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
        h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
        nsh_j,
        nsh_i,
    );
    Ok((raw_overlap, block_overlap))
}

fn gxtb_diatomic_scaled_overlap_basis_derivative_block(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
    target_atom: usize,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<Array2<Real>> {
    let ntyp_basis = basis.nsh_id.len().max(1);
    let is = basis.ish_at[iat];
    let js = basis.ish_at[jat];
    let nsh_i = basis.nsh_at[iat];
    let nsh_j = basis.nsh_at[jat];
    if nsh_i >= SMAP.len() || nsh_j >= SMAP.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB q-vSZP diatomic basis derivative supports up to {} contiguous angular shells, got atoms {iat}/{jat} with {nsh_i}/{nsh_j}",
            SMAP.len() - 1
        )));
    }

    let mut block_derivative = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));
    for local_ish in 0..nsh_i {
        let ish = is + local_ish;
        let ish_type = basis.sh2type[ish];
        let idx_i = local_ish * ntyp_basis + ish_type;
        let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO for g-xTB H0 q-vSZP derivative column shell: atom={iat} shell={local_ish} type={ish_type}"
                ))
            })?;
        let dcgto_i = if iat == target_atom {
            Some(
                derivative_cgtos
                    .get(iat)
                    .and_then(|shells| shells.get(local_ish))
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                    "missing g-xTB q-vSZP derivative CGTO for column atom={iat} shell={local_ish}"
                ))
                    })?,
            )
        } else {
            None
        };
        let iaosh = SMAP[local_ish];
        let nao_i = basis.nao_sh[ish];

        for local_jsh in 0..nsh_j {
            let jsh = js + local_jsh;
            let jsh_type = basis.sh2type[jsh];
            let idx_j = local_jsh * ntyp_basis + jsh_type;
            let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing CGTO for g-xTB H0 q-vSZP derivative row shell: atom={jat} shell={local_jsh} type={jsh_type}"
                    ))
                })?;
            let dcgto_j = if jat == target_atom {
                Some(
                    derivative_cgtos
                        .get(jat)
                        .and_then(|shells| shells.get(local_jsh))
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                        "missing g-xTB q-vSZP derivative CGTO for row atom={jat} shell={local_jsh}"
                    ))
                        })?,
                )
            } else {
                None
            };
            let jaosh = SMAP[local_jsh];
            let nao_j = basis.nao_sh[jsh];

            if let Some(dcgto_i) = dcgto_i {
                let ds = overlap_cgto(cgto_j, dcgto_i, r2, rvec, basis.intcut);
                for mu in 0..nao_i {
                    for nu in 0..nao_j {
                        block_derivative[[jaosh + nu, iaosh + mu]] += ds[[nu, mu]];
                    }
                }
            }
            if let Some(dcgto_j) = dcgto_j {
                let ds = overlap_cgto(dcgto_j, cgto_i, r2, rvec, basis.intcut);
                for mu in 0..nao_i {
                    for nu in 0..nao_j {
                        block_derivative[[jaosh + nu, iaosh + mu]] += ds[[nu, mu]];
                    }
                }
            }
        }
    }

    let transform_vec = *rvec;
    diat_trafo_gxtb_ordered(
        &mut block_derivative,
        &transform_vec,
        h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
        h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
        h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
        nsh_j,
        nsh_i,
    );
    Ok(block_derivative)
}

fn gxtb_diatomic_scaled_overlap_both_basis_derivative_blocks(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<(Array2<Real>, Array2<Real>)> {
    let ntyp_basis = basis.nsh_id.len().max(1);
    let is = basis.ish_at[iat];
    let js = basis.ish_at[jat];
    let nsh_i = basis.nsh_at[iat];
    let nsh_j = basis.nsh_at[jat];
    if nsh_i >= SMAP.len() || nsh_j >= SMAP.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB paired q-vSZP derivative supports up to {} contiguous angular shells, got atoms {iat}/{jat} with {nsh_i}/{nsh_j}",
            SMAP.len() - 1
        )));
    }
    let mut derivative_i_block = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));
    let mut derivative_j_block = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));

    for local_ish in 0..nsh_i {
        let ish = is + local_ish;
        let idx_i = local_ish * ntyp_basis + basis.sh2type[ish];
        let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing paired q-vSZP derivative column CGTO atom={iat} shell={local_ish}"
                ))
            })?;
        let derivative_i = derivative_cgtos
            .get(iat)
            .and_then(|shells| shells.get(local_ish))
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing paired q-vSZP column derivative CGTO atom={iat} shell={local_ish}"
                ))
            })?;
        let iaosh = SMAP[local_ish];
        let nao_i = basis.nao_sh[ish];

        for local_jsh in 0..nsh_j {
            let jsh = js + local_jsh;
            let idx_j = local_jsh * ntyp_basis + basis.sh2type[jsh];
            let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing paired q-vSZP derivative row CGTO atom={jat} shell={local_jsh}"
                    ))
                })?;
            let derivative_j = derivative_cgtos
                .get(jat)
                .and_then(|shells| shells.get(local_jsh))
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing paired q-vSZP row derivative CGTO atom={jat} shell={local_jsh}"
                    ))
                })?;
            let jaosh = SMAP[local_jsh];
            let nao_j = basis.nao_sh[jsh];
            let (left, right) = overlap_left_and_right_coefficient_derivatives_cgto(
                cgto_j,
                cgto_i,
                derivative_j,
                derivative_i,
                r2,
                rvec,
                basis.intcut,
            )?;
            for mu in 0..nao_i {
                for nu in 0..nao_j {
                    derivative_j_block[[jaosh + nu, iaosh + mu]] = left[[nu, mu]];
                    derivative_i_block[[jaosh + nu, iaosh + mu]] = right[[nu, mu]];
                }
            }
        }
    }

    let transform_vec = *rvec;
    for block in [&mut derivative_i_block, &mut derivative_j_block] {
        diat_trafo_gxtb_ordered(
            block,
            &transform_vec,
            h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
            h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
            h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
            nsh_j,
            nsh_i,
        );
    }
    Ok((derivative_i_block, derivative_j_block))
}

pub(crate) fn gxtb_h0_qvszp_basis_derivative_hamiltonian(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    target_atom: usize,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<Array2<Real>> {
    gxtb_h0_qvszp_basis_derivative_hamiltonian_with_same_atom(
        h0,
        structure,
        basis,
        shell_selfenergy,
        target_atom,
        derivative_cgtos,
        true,
    )
}

#[cfg(test)]
pub(crate) fn gxtb_h0_qvszp_released_offsite_basis_derivative_hamiltonian(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    target_atom: usize,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<Array2<Real>> {
    gxtb_h0_qvszp_basis_derivative_hamiltonian_with_same_atom(
        h0,
        structure,
        basis,
        shell_selfenergy,
        target_atom,
        derivative_cgtos,
        false,
    )
}

/// Contract every SI Eqs. 63/64/68 q-vSZP H0 basis derivative with one AO
/// density in a single image-complete pair traversal.
///
/// This execution form avoids rebuilding the periodic pair list, H0 metadata,
/// and a full AO derivative matrix separately for every target atom.
pub(crate) fn gxtb_h0_qvszp_basis_derivative_adjoint(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    derivative_cgtos: &[Vec<Cgto>],
    density: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    // SI Eqs. 63/64/68 differentiate the same image-summed H0 trace energy;
    // translated same-atom blocks are therefore retained in this production
    // adjoint.
    gxtb_h0_qvszp_basis_derivative_adjoint_with_same_atom(
        h0,
        structure,
        basis,
        shell_selfenergy,
        derivative_cgtos,
        density,
        true,
    )
}

#[cfg(test)]
pub(crate) fn gxtb_h0_qvszp_released_offsite_basis_derivative_adjoint(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    derivative_cgtos: &[Vec<Cgto>],
    density: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    gxtb_h0_qvszp_basis_derivative_adjoint_with_same_atom(
        h0,
        structure,
        basis,
        shell_selfenergy,
        derivative_cgtos,
        density,
        false,
    )
}

fn gxtb_h0_qvszp_basis_derivative_adjoint_with_same_atom(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    derivative_cgtos: &[Vec<Cgto>],
    density: ArrayView2<'_, Real>,
    include_same_atom: bool,
) -> Result<Array1<Real>> {
    if derivative_cgtos.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB contracted H0 q-vSZP derivative CGTO atom count {} is inconsistent with {} atoms",
            derivative_cgtos.len(),
            structure.natoms
        )));
    }
    if shell_selfenergy.len() != basis.nsh || density.dim() != (basis.nao(), basis.nao()) {
        return Err(Error::InvalidInput(format!(
            "g-xTB contracted H0 q-vSZP derivative needs {} shell energies and density ({},{}), got {} and {:?}",
            basis.nsh,
            basis.nao(),
            basis.nao(),
            shell_selfenergy.len(),
            density.dim()
        )));
    }

    let cutoff = basis.realspace_cutoff(None);
    let periodic_pairs = PeriodicPairList::new(structure, cutoff)?;
    let mut metadata = H0PreparedMetadata::default();
    metadata.ensure(structure, basis, h0)?;
    let atom_type_indices = metadata.atom_type_indices();
    let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();
    let mut adjoint = Array1::<Real>::zeros(structure.natoms);

    for iat in 0..structure.natoms {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for &pair in periodic_pairs.pairs_for_atom(iat) {
            if pair.is_central_self() {
                continue;
            }
            let jat = pair.jat;
            if !include_same_atom && iat == jat {
                continue;
            }
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let rvec = pair.displacement(structure);
            let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
            if r2 <= Real::EPSILON {
                continue;
            }
            let distance = r2.sqrt();
            let (sqrt_arg, linear_arg, quadratic_arg) = CoreHamiltonian::shell_polynomial_factors(
                distance,
                h0.rad[type_j] + h0.rad[type_i],
            );
            let (derivative_i, derivative_j) =
                gxtb_diatomic_scaled_overlap_both_basis_derivative_blocks(
                    basis,
                    iat,
                    jat,
                    type_i,
                    type_j,
                    r2,
                    &rvec,
                    h0,
                    derivative_cgtos,
                )?;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let se_i = shell_selfenergy[ish];
                let shpoly_i = h0.shell_polynomial_value(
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
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let se_j = shell_selfenergy[jsh];
                    let hscale = h0.get_hscale(type_j, type_i, local_jsh, local_ish);
                    let shpoly_j = h0.shell_polynomial_value(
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
                    let row_offset = SMAP[local_jsh];
                    let col_offset = SMAP[local_ish];
                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            let density_weight = if pair.is_same_atom() {
                                density[[row, col]]
                            } else {
                                density[[row, col]] + density[[col, row]]
                            };
                            adjoint[iat] += density_weight
                                * hij
                                * derivative_i[[row_offset + nu, col_offset + mu]];
                            adjoint[jat] += density_weight
                                * hij
                                * derivative_j[[row_offset + nu, col_offset + mu]];
                        }
                    }
                }
            }
        }
    }

    Ok(adjoint)
}

fn gxtb_h0_qvszp_basis_derivative_hamiltonian_with_same_atom(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    target_atom: usize,
    derivative_cgtos: &[Vec<Cgto>],
    include_same_atom: bool,
) -> Result<Array2<Real>> {
    if target_atom >= structure.natoms || derivative_cgtos.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 q-vSZP basis derivative target {target_atom} or derivative CGTO atom count {} is inconsistent with {} atoms",
            derivative_cgtos.len(),
            structure.natoms
        )));
    }
    if shell_selfenergy.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 q-vSZP derivative needs {} shell self-energies, got {}",
            basis.nsh,
            shell_selfenergy.len()
        )));
    }

    let cutoff = basis.realspace_cutoff(None);
    let periodic_pairs = PeriodicPairList::new(structure, cutoff)?;
    let mut metadata = H0PreparedMetadata::default();
    metadata.ensure(structure, basis, h0)?;
    let atom_type_indices = metadata.atom_type_indices();
    let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();
    let ntyp_basis = basis.nsh_id.len().max(1);
    let mut hamiltonian = Array2::zeros((basis.nao(), basis.nao()));

    for iat in 0..structure.natoms {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for &pair in periodic_pairs.pairs_for_atom(iat) {
            if pair.is_central_self() {
                continue;
            }
            let jat = pair.jat;
            if iat != target_atom && jat != target_atom {
                continue;
            }
            if !include_same_atom && iat == jat {
                continue;
            }
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];

            let rvec = pair.displacement(structure);
            let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
            if r2 <= Real::EPSILON {
                continue;
            }
            let distance = r2.sqrt();
            let (sqrt_arg, linear_arg, quadratic_arg) = CoreHamiltonian::shell_polynomial_factors(
                distance,
                h0.rad[type_j] + h0.rad[type_i],
            );
            let scaled_derivative = gxtb_diatomic_scaled_overlap_basis_derivative_block(
                basis,
                iat,
                jat,
                type_i,
                type_j,
                r2,
                &rvec,
                h0,
                target_atom,
                derivative_cgtos,
            )?;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let se_i = shell_selfenergy[ish];
                let shpoly_i = h0.shell_polynomial_value(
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
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let se_j = shell_selfenergy[jsh];
                    let hscale = h0.get_hscale(type_j, type_i, local_jsh, local_ish);
                    let shpoly_j = h0.shell_polynomial_value(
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

                    let row_offset = SMAP[local_jsh];
                    let col_offset = SMAP[local_ish];
                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            let value = hij * scaled_derivative[[row_offset + nu, col_offset + mu]];
                            hamiltonian[[row, col]] += value;
                            if !pair.is_same_atom() {
                                hamiltonian[[col, row]] += value;
                            }
                        }
                    }
                }
            }
        }
    }

    if include_same_atom {
        let iat = target_atom;
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let vec0 = [0.0, 0.0, 0.0];
        for local_ish in 0..nsh_i {
            let ish = is + local_ish;
            let iao_i = basis.iao_sh[ish];
            let nao_i = basis.nao_sh[ish];
            let se_i = shell_selfenergy[ish];
            let ish_type = basis.sh2type[ish];
            let idx_i = local_ish * ntyp_basis + ish_type;
            let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing onsite CGTO for g-xTB H0 q-vSZP derivative column atom={iat} shell={local_ish}"
                ))
            })?;
            let dcgto_i = derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing onsite H0 q-vSZP derivative CGTO atom={iat} shell={local_ish}"
                ))
            })?;

            for local_jsh in 0..=local_ish {
                let jsh = is + local_jsh;
                let iao_j = basis.iao_sh[jsh];
                let nao_j = basis.nao_sh[jsh];
                let se_j = shell_selfenergy[jsh];
                let jsh_type = basis.sh2type[jsh];
                let idx_j = local_jsh * ntyp_basis + jsh_type;
                let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite CGTO for g-xTB H0 q-vSZP derivative row atom={iat} shell={local_jsh}"
                    ))
                })?;
                let dcgto_j = derivative_cgtos[iat].get(local_jsh).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite H0 q-vSZP derivative CGTO atom={iat} shell={local_jsh}"
                    ))
                })?;
                let hij = 0.5 * (se_i + se_j);
                if hij == 0.0 {
                    continue;
                }
                let ds_i = overlap_cgto(cgto_j, dcgto_i, 0.0, &vec0, basis.intcut);
                let ds_j = overlap_cgto(dcgto_j, cgto_i, 0.0, &vec0, basis.intcut);
                for mu in 0..nao_i {
                    for nu in 0..nao_j {
                        let row = iao_j + nu;
                        let col = iao_i + mu;
                        let value = hij * (ds_i[[nu, mu]] + ds_j[[nu, mu]]);
                        hamiltonian[[row, col]] += value;
                        if local_ish != local_jsh {
                            hamiltonian[[col, row]] += value;
                        }
                    }
                }
            }
        }
    }

    Ok(hamiltonian)
}

#[derive(Debug, Clone)]
struct GxtbDiatomicOverlapGradientBlock {
    scaled_overlap: Array2<Real>,
    scaled_doverlap: Array3<Real>,
    h0_basis_derivative_i: Option<Array2<Real>>,
    h0_basis_derivative_j: Option<Array2<Real>>,
}

fn gxtb_diatomic_scaled_overlap_block_with_raw_gradient(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
) -> Result<GxtbDiatomicOverlapGradientBlock> {
    gxtb_diatomic_scaled_overlap_block_with_raw_gradient_and_basis_derivatives(
        basis, iat, jat, type_i, type_j, r2, rvec, h0, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn gxtb_diatomic_scaled_overlap_block_with_raw_gradient_and_basis_derivatives(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
    derivative_cgtos: Option<&[Vec<Cgto>]>,
) -> Result<GxtbDiatomicOverlapGradientBlock> {
    let ntyp_basis = basis.nsh_id.len().max(1);
    let is = basis.ish_at[iat];
    let js = basis.ish_at[jat];
    let nsh_i = basis.nsh_at[iat];
    let nsh_j = basis.nsh_at[jat];
    if nsh_i >= SMAP.len() || nsh_j >= SMAP.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB diatomic H0 gradient transform supports up to {} contiguous angular shells, got atoms {iat}/{jat} with {nsh_i}/{nsh_j}",
            SMAP.len() - 1
        )));
    }

    let mut block_overlap = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));
    let mut block_doverlap = Array3::zeros((3, SMAP[nsh_j], SMAP[nsh_i]));
    let mut derivative_i_block =
        derivative_cgtos.map(|_| Array2::zeros((SMAP[nsh_j], SMAP[nsh_i])));
    let mut derivative_j_block =
        derivative_cgtos.map(|_| Array2::zeros((SMAP[nsh_j], SMAP[nsh_i])));

    for local_ish in 0..nsh_i {
        let ish = is + local_ish;
        let ish_type = basis.sh2type[ish];
        let idx_i = local_ish * ntyp_basis + ish_type;
        let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO for g-xTB H0 gradient column shell: atom={iat} shell={local_ish} type={ish_type}"
                ))
            })?;
        if cgto_i.angular != local_ish {
            return Err(Error::InvalidInput(format!(
                "g-xTB diatomic H0 gradient transform needs shell index to match angular momentum on atom {iat}: shell {local_ish} has l={}",
                cgto_i.angular
            )));
        }
        let iaosh = SMAP[local_ish];
        let nao_i = basis.nao_sh[ish];

        for local_jsh in 0..nsh_j {
            let jsh = js + local_jsh;
            let jsh_type = basis.sh2type[jsh];
            let idx_j = local_jsh * ntyp_basis + jsh_type;
            let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing CGTO for g-xTB H0 gradient row shell: atom={jat} shell={local_jsh} type={jsh_type}"
                    ))
                })?;
            if cgto_j.angular != local_jsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB diatomic H0 gradient transform needs shell index to match angular momentum on atom {jat}: shell {local_jsh} has l={}",
                    cgto_j.angular
                )));
            }
            let jaosh = SMAP[local_jsh];
            let nao_j = basis.nao_sh[jsh];

            // The released H0-adapted EHT path calls
            // `overlap_grad_cgto`, not `multipole_grad_cgto`. Use the direct
            // source translation so dipole/quadrupole tensors are never built
            // for this overlap-only block.
            let fused_derivatives = if let Some(derivative_cgtos) = derivative_cgtos {
                let derivative_i = derivative_cgtos
                    .get(iat)
                    .and_then(|shells| shells.get(local_ish))
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing fused q-vSZP column derivative CGTO atom={iat} shell={local_ish}"
                        ))
                    })?;
                let derivative_j = derivative_cgtos
                    .get(jat)
                    .and_then(|shells| shells.get(local_jsh))
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing fused q-vSZP row derivative CGTO atom={jat} shell={local_jsh}"
                        ))
                    })?;
                Some(
                    overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered(
                        cgto_j,
                        cgto_i,
                        derivative_j,
                        derivative_i,
                        r2,
                        rvec,
                        basis.intcut,
                    )?,
                )
            } else {
                None
            };
            let (stmp, dstmp, derivative_j, derivative_i) =
                if let Some((stmp, dstmp, derivative_j, derivative_i)) = fused_derivatives {
                    (stmp, dstmp, Some(derivative_j), Some(derivative_i))
                } else {
                    let (stmp, dstmp) =
                        overlap_grad_cgto_gxtb_ordered(cgto_j, cgto_i, r2, rvec, basis.intcut);
                    (stmp, dstmp, None, None)
                };
            if stmp.nrows() != nao_j || stmp.ncols() != nao_i {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 overlap-gradient shape mismatch for atom pair {iat}/{jat} shells {local_ish}/{local_jsh}: basis expects {nao_j}x{nao_i}, kernel returned {}x{}",
                    stmp.nrows(),
                    stmp.ncols()
                )));
            }

            for mu in 0..nao_i {
                for nu in 0..nao_j {
                    block_overlap[[jaosh + nu, iaosh + mu]] = stmp[[nu, mu]];
                    for dir in 0..3 {
                        block_doverlap[[dir, jaosh + nu, iaosh + mu]] = dstmp[dir][[nu, mu]];
                    }
                    if let (Some(target), Some(source)) =
                        (derivative_i_block.as_mut(), derivative_i.as_ref())
                    {
                        target[[jaosh + nu, iaosh + mu]] = source[[nu, mu]];
                    }
                    if let (Some(target), Some(source)) =
                        (derivative_j_block.as_mut(), derivative_j.as_ref())
                    {
                        target[[jaosh + nu, iaosh + mu]] = source[[nu, mu]];
                    }
                }
            }
        }
    }

    let mut scaled_doverlap = block_doverlap;
    let transform_vec = *rvec;
    // Only s, p, and d shells have diatomic scale factors. A larger frame
    // changes the released transverse pole convention for the scaled blocks.
    diat_trafo_grad_tblite_source(
        &mut block_overlap,
        &mut scaled_doverlap,
        &transform_vec,
        h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
        h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
        h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
        nsh_j.min(3),
        nsh_i.min(3),
    );
    for block in [&mut derivative_i_block, &mut derivative_j_block] {
        if let Some(block) = block.as_mut() {
            diat_trafo_gxtb_ordered(
                block,
                &transform_vec,
                h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
                h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
                h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
                nsh_j,
                nsh_i,
            );
        }
    }
    Ok(GxtbDiatomicOverlapGradientBlock {
        scaled_overlap: block_overlap,
        scaled_doverlap,
        h0_basis_derivative_i: derivative_i_block,
        h0_basis_derivative_j: derivative_j_block,
    })
}

/// One shell-pair block contribution from the recovered binary-style g-xTB H0 pair traversal.
///
/// `iat` is the column/Ket atom and `jat` is the row/Bra atom, matching the
/// Fortran `get_hamiltonian` storage convention
/// `hamiltonian(jj+jao, ii+iao) += block_overlap(jaosh+jao, iaosh+iao) * hij`.
/// For `iat != jat`, the closed H0 producer mirrors the same transformed block
/// into the transpose entry after the atom-pair contribution is formed.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbH0PairBlockContribution {
    pub iat: usize,
    pub jat: usize,
    pub translation_index: usize,
    pub translation: [Real; 3],
    pub vector: [Real; 3],
    pub distance: Real,
    pub row_shell: usize,
    pub col_shell: usize,
    pub local_row_shell: usize,
    pub local_col_shell: usize,
    pub row_start: usize,
    pub col_start: usize,
    pub nrows: usize,
    pub ncols: usize,
    pub hfactor: Real,
    /// Cartesian derivative of the shell-distance polynomial divided by the
    /// polynomial itself. This is the released caller's `dsv` vector and is
    /// kept on the diagnostic boundary so forward and derivative prefactors
    /// can be checked independently of the overlap kernel.
    pub shell_distance_derivative: [Real; 3],
    pub values: Vec<Real>,
}

impl GxtbH0PairBlockContribution {
    pub fn value(&self, row_local: usize, col_local: usize) -> Real {
        self.values[row_local * self.ncols + col_local]
    }

    pub fn frobenius_norm(&self) -> Real {
        self.values
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt()
    }

    pub fn max_abs(&self) -> Real {
        self.values
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()))
    }

    pub fn mirrors_to_transpose(&self) -> bool {
        self.iat != self.jat
    }
}

/// Recovered binary-style g-xTB H0 pair/block contributions.
///
/// This is a diagnostic decomposition of the same CEH/tblite-style H0 pair
/// producer recovered from the closed binary and from the open tblite H0 source:
///
/// 1. traverse the half neighbor list (`complete = false`);
/// 2. build one full atom-pair raw overlap block over all shells;
/// 3. transform and scale that full block in the diatomic frame once;
/// 4. apply the shell-pair H0 prefactor to slices of the transformed block;
/// 5. mirror the already transformed contribution for `iat != jat`.
///
/// The function intentionally omits the onsite diagonal pass because the
/// Fe3O4/PBC H0 diagonal is already parity-closed; it isolates the pair/block
/// part that controls the remaining off-diagonal residual.
pub fn gxtb_h0_pair_block_contributions(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
) -> Result<Vec<GxtbH0PairBlockContribution>> {
    if !h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "g-xTB H0 pair/block diagnostics require a g-xTB CoreHamiltonian".to_string(),
        ));
    }
    if shell_selfenergy.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "shell selfenergy length {} does not match basis shells {}",
            shell_selfenergy.len(),
            basis.nsh
        )));
    }

    let cutoff = basis.realspace_cutoff(None);
    let periodic_pairs = PeriodicPairList::new(structure, cutoff)?;

    let mut metadata = H0PreparedMetadata::default();
    metadata.ensure(structure, basis, h0)?;
    let atom_type_indices = metadata.atom_type_indices();
    let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();

    let nat = structure.natoms;
    let mut contributions = Vec::new();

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
            let translation = pair.cartesian_translation(structure);
            let pos_i = structure.positions[iat];
            let pos_j = structure.positions[jat];
            let vec = [
                pos_i.x - pos_j.x - translation[0],
                pos_i.y - pos_j.y - translation[1],
                pos_i.z - pos_j.z - translation[2],
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            if r2 <= Real::EPSILON {
                continue;
            }
            let distance = r2.sqrt();
            let (sqrt_arg, linear_arg, quadratic_arg) = CoreHamiltonian::shell_polynomial_factors(
                distance,
                h0.rad[type_j] + h0.rad[type_i],
            );
            let rad_sum = (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12);
            let d_sqrt_arg_dr = if sqrt_arg.abs() > 1.0e-16 {
                0.5 / (rad_sum * sqrt_arg)
            } else {
                0.0
            };
            let d_linear_arg_dr = 1.0 / rad_sum;
            let d_quadratic_arg_dr = 2.0 * distance / rad_sum;
            let scaled_overlap =
                gxtb_diatomic_scaled_overlap_block(basis, iat, jat, type_i, type_j, r2, &vec, h0)?;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let se_i = shell_selfenergy[ish];
                let shpoly_i = h0.shell_polynomial_value(
                    type_i,
                    local_ish,
                    sqrt_arg,
                    linear_arg,
                    quadratic_arg,
                );
                let dshpoly_i_dr = h0.shell_polynomial_radial_derivative(
                    type_i,
                    local_ish,
                    d_sqrt_arg_dr,
                    d_linear_arg_dr,
                    d_quadratic_arg_dr,
                );

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
                        continue;
                    }
                    let se_j = shell_selfenergy[jsh];
                    let hscale = h0.get_hscale(type_j, type_i, local_jsh, local_ish);
                    let shpoly_j = h0.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let dshpoly_j_dr = h0.shell_polynomial_radial_derivative(
                        type_j,
                        local_jsh,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );
                    let shpoly = shpoly_i * shpoly_j;
                    let dshpoly_dr = dshpoly_i_dr * shpoly_j + shpoly_i * dshpoly_j_dr;
                    let dsv_scale = if shpoly.abs() > 1.0e-16 {
                        dshpoly_dr / (shpoly * distance)
                    } else {
                        0.0
                    };
                    let shell_distance_derivative =
                        [dsv_scale * vec[0], dsv_scale * vec[1], dsv_scale * vec[2]];
                    let hfactor = 0.5 * (se_i + se_j) * hscale * shpoly;
                    if hfactor == 0.0 {
                        continue;
                    }

                    let row_offset = SMAP[local_jsh];
                    let col_offset = SMAP[local_ish];
                    let mut values = Vec::with_capacity(nao_j * nao_i);
                    for row_local in 0..nao_j {
                        for col_local in 0..nao_i {
                            values.push(
                                hfactor
                                    * scaled_overlap
                                        [[row_offset + row_local, col_offset + col_local]],
                            );
                        }
                    }

                    contributions.push(GxtbH0PairBlockContribution {
                        iat,
                        jat,
                        translation_index: pair.translation_index,
                        translation,
                        vector: vec,
                        distance,
                        row_shell: jsh,
                        col_shell: ish,
                        local_row_shell: local_jsh,
                        local_col_shell: local_ish,
                        row_start: iao_j,
                        col_start: iao_i,
                        nrows: nao_j,
                        ncols: nao_i,
                        hfactor,
                        shell_distance_derivative,
                        values,
                    });
                }
            }
        }
    }

    Ok(contributions)
}

fn prepare_shell_metadata(
    basis: &BasisSet,
    h0: &CoreHamiltonian,
    atom_type_indices: &[usize],
    out: &mut Vec<H0ShellMeta>,
) -> Result<()> {
    out.resize(
        basis.nsh,
        H0ShellMeta {
            cgto_index: usize::MAX,
            ..H0ShellMeta::default()
        },
    );
    let ntyp_basis = basis.nsh_id.len().max(1);

    for iat in 0..basis.nsh_at.len() {
        let type_idx = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let sh_type = basis.sh2type[ish];
            let idx = local_ish * ntyp_basis + sh_type;
            let Some(cgto_vec) = basis.cgtos.get(idx) else {
                return Err(Error::InvalidInput(format!(
                    "missing CGTO index for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            };
            if cgto_vec.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "empty CGTO vector for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            }
            out[ish] = H0ShellMeta {
                cgto_index: idx,
                iao_start: basis.iao_sh[ish],
                nao: basis.nao_sh[ish],
                shpoly: h0.get_shpoly(type_idx, local_ish),
            };
        }
    }
    if let Some((ish, _)) = out
        .iter()
        .enumerate()
        .find(|(_, meta)| meta.cgto_index == usize::MAX)
    {
        return Err(Error::InvalidInput(format!(
            "incomplete shell-to-CGTO map: shell {ish} was not assigned"
        )));
    }
    Ok(())
}

fn prepare_shell_cgto_indices(basis: &BasisSet, out: &mut Vec<usize>) -> Result<()> {
    out.resize(basis.nsh, usize::MAX);
    let ntyp_basis = basis.nsh_id.len().max(1);

    for iat in 0..basis.nsh_at.len() {
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let sh_type = basis.sh2type[ish];
            let idx = local_ish * ntyp_basis + sh_type;
            let Some(cgto_vec) = basis.cgtos.get(idx) else {
                return Err(Error::InvalidInput(format!(
                    "missing CGTO index for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            };
            if cgto_vec.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "empty CGTO vector for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            }
            out[ish] = idx;
        }
    }
    if let Some((ish, _)) = out.iter().enumerate().find(|(_, idx)| **idx == usize::MAX) {
        return Err(Error::InvalidInput(format!(
            "incomplete shell-to-CGTO map: shell {ish} was not assigned"
        )));
    }
    Ok(())
}

fn prepare_shell_pair_screening_cutoffs(
    basis: &BasisSet,
    shell_cgto_indices: &[usize],
    intcut: Real,
    out: &mut Vec<Real>,
) -> Result<()> {
    if shell_cgto_indices.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "shell CGTO index length {} does not match basis shells {}",
            shell_cgto_indices.len(),
            basis.nsh
        )));
    }
    let nsh = basis.nsh;
    // `a_i a_j / (a_i + a_j)` increases in both positive exponents, so the
    // primitive-pair minimum of `cgto_pair_screening_cutoff2` is taken at the
    // two smallest exponents. Shells with a non-positive exponent (or none)
    // keep the full primitive-pair evaluation.
    let mut cgtos = Vec::with_capacity(nsh);
    let mut min_exponents = Vec::with_capacity(nsh);
    for (shell, &cgto_index) in shell_cgto_indices.iter().enumerate() {
        let cgto = basis
            .cgtos
            .get(cgto_index)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!("missing CGTO for shell-pair screening shell {shell}"))
            })?;
        let exponents = &cgto.exponents[..cgto.nprim];
        let regular = !exponents.is_empty() && exponents.iter().all(|&exponent| exponent > 0.0);
        min_exponents.push(regular.then(|| exponents.iter().copied().fold(Real::INFINITY, Real::min)));
        cgtos.push(cgto);
    }
    out.clear();
    out.resize(nsh * nsh, Real::NEG_INFINITY);
    if nsh == 0 {
        return Ok(());
    }
    // `shell_pair_key` lays the table out column-major: column `ish` is
    // `out[ish * nsh..][..nsh]`, indexed by the row shell. Columns are disjoint.
    let columns_per_chunk = nsh.div_ceil(64).max(1);
    let workers = crate::parallel::thread_count(nsh, nsh * nsh, 1 << 20);
    let chunks: Vec<_> = out.chunks_mut(columns_per_chunk * nsh).collect();
    crate::parallel::map_dynamic(chunks, workers, |chunk, block| {
        for (local, column) in block.chunks_exact_mut(nsh).enumerate() {
            let col_shell = chunk * columns_per_chunk + local;
            let cgto_i = cgtos[col_shell];
            for (row_shell, entry) in column.iter_mut().enumerate() {
                *entry = match (min_exponents[col_shell], min_exponents[row_shell]) {
                    (Some(ai), Some(aj)) => intcut / (ai * aj / (ai + aj)),
                    _ => cgto_pair_screening_cutoff2(cgtos[row_shell], cgto_i, intcut),
                };
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
trait H0SpinContraction {
    fn charge_density_at(&self, row: usize, col: usize) -> Real;
    fn density_and_overlap_force_at(&self, row: usize, col: usize) -> (Real, Real);
}

struct H0RestrictedSpinContraction<'a> {
    charge_density: HamiltonianMatrixInput<'a>,
    vao_charge: &'a [Real],
}

impl H0SpinContraction for H0RestrictedSpinContraction<'_> {
    #[inline]
    fn charge_density_at(&self, row: usize, col: usize) -> Real {
        self.charge_density.value(row, col)
    }

    #[inline]
    fn density_and_overlap_force_at(&self, row: usize, col: usize) -> (Real, Real) {
        let charge_density = self.charge_density.value(row, col);
        let force = -charge_density * (self.vao_charge[row] + self.vao_charge[col]);
        (charge_density, force)
    }
}

struct H0UnrestrictedSpinContraction<'a> {
    charge_density: HamiltonianMatrixInput<'a>,
    magnet_density: HamiltonianMatrixInput<'a>,
    vao_charge: &'a [Real],
    vao_magnet: &'a [Real],
}

impl H0SpinContraction for H0UnrestrictedSpinContraction<'_> {
    #[inline]
    fn charge_density_at(&self, row: usize, col: usize) -> Real {
        self.charge_density.value(row, col)
    }

    #[inline]
    fn density_and_overlap_force_at(&self, row: usize, col: usize) -> (Real, Real) {
        let (charge_density, magnet_density) = match (self.charge_density, self.magnet_density) {
            (
                HamiltonianMatrixInput::Sum(charge_left, charge_right),
                HamiltonianMatrixInput::Difference(magnet_left, magnet_right),
            ) if std::ptr::eq(charge_left, magnet_left)
                && std::ptr::eq(charge_right, magnet_right) =>
            {
                let left = charge_left[[row, col]];
                let right = charge_right[[row, col]];
                (left + right, left - right)
            }
            _ => (
                self.charge_density.value(row, col),
                self.magnet_density.value(row, col),
            ),
        };
        let charge_force = -charge_density * (self.vao_charge[row] + self.vao_charge[col]);
        let magnet_force = -magnet_density * (self.vao_magnet[row] + self.vao_magnet[col]);
        (charge_density, charge_force + magnet_force)
    }
}

/// Materialized normal q-vSZP coefficient contraction for shells beyond the
/// specialized s/p/d kernel. `atom_potentials.vdp` already carries the static
/// anisotropy field in the fused H0 traversal.
#[allow(clippy::too_many_arguments)]
fn normal_qvszp_materialized_adjoint<S: H0SpinContraction>(
    row_cgto: &Cgto,
    col_cgto: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    workspace: &mut MultipoleCgtoWorkspace,
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    ii: usize,
    jj: usize,
    nao_i: usize,
    nao_j: usize,
    pair_scale: Real,
    atom_potentials: &H0DerivativeAtomPotentials,
    iat: usize,
    jat: usize,
) -> Real {
    multipole_cgto_into(row_cgto, col_cgto, r2, vec, intcut, workspace);
    let mut adjoint = 0.0;
    for mu in 0..nao_i {
        for nu in 0..nao_j {
            let row = jj + nu;
            let col = ii + mu;
            let overlap = workspace.overlap[[nu, mu]];
            let dip_i = std::array::from_fn::<_, 3, _>(|c| workspace.dipole[c][[nu, mu]]);
            let quad_i = std::array::from_fn::<_, 6, _>(|c| workspace.quadrupole[c][[nu, mu]]);
            let (dip_j, quad_j) = shift_multipole_operator_values(vec, overlap, &dip_i, &quad_i);
            let (density, overlap_force) = spin.density_and_overlap_force_at(row, col);
            let mut value =
                pair_scale * (overlap_force - 2.0 * charge_xmat.value(row, col)) * overlap;
            for c in 0..3 {
                value -= pair_scale
                    * density
                    * (dip_i[c] * atom_potentials.vdp[iat][c] + dip_j[c] * atom_potentials.vdp[jat][c]);
            }
            for c in 0..6 {
                value -= pair_scale
                    * density
                    * (quad_i[c] * atom_potentials.vqp[iat][c] + quad_j[c] * atom_potentials.vqp[jat][c]);
            }
            adjoint += value;
        }
    }
    adjoint
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gxtb_h0_qvszp_normal_effective_charge_adjoint_with_anisotropy(
    h0: &CoreHamiltonian,
    structure: &Structure,
    h0_basis: &BasisSet,
    normal_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    spin_inputs: HamiltonianSpinInputs<'_>,
    potential: &FinalizedScfPotential<'_>,
    derivative_cgtos: &[Vec<Cgto>],
    include_anisotropy_field: bool,
    include_offsite: bool,
) -> Result<Array1<Real>> {
    if !h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "q-vSZP H0 coefficient adjoints are defined only for g-xTB".to_string(),
        ));
    }
    if h0_basis.nao != normal_basis.nao
        || h0_basis.nsh != normal_basis.nsh
        || h0_basis.nsh_at != normal_basis.nsh_at
        || h0_basis.iao_sh != normal_basis.iao_sh
        || h0_basis.nao_sh != normal_basis.nao_sh
    {
        return Err(Error::InvalidInput(
            "q-vSZP H0 coefficient-adjoint bases do not share AO/shell ordering".to_string(),
        ));
    }
    if derivative_cgtos.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "q-vSZP derivative CGTO atom count {} does not match {} atoms",
            derivative_cgtos.len(),
            structure.natoms
        )));
    }

    // The normal q-vSZP coefficient adjoint is emitted by the released
    // worker's normal-basis `multipole_grad_cgto` phase. Its primitive screen
    // therefore belongs to `normal_basis`; the distinct H0-adapted overlap
    // callback has a separate adjoint below. Reusing the H0 cutoff here drops
    // the more diffuse normal-basis long-range response.
    // The onsite owner screens its few same-atom pairs directly, so the full
    // shell-pair table is built only when this call also owns the offsite pairs.
    let mut shell_pair_screening_cutoff2 = Vec::new();
    if include_offsite {
        let mut normal_shell_cgto_indices = Vec::new();
        prepare_shell_cgto_indices(normal_basis, &mut normal_shell_cgto_indices)?;
        prepare_shell_pair_screening_cutoffs(
            normal_basis,
            &normal_shell_cgto_indices,
            normal_basis.intcut,
            &mut shell_pair_screening_cutoff2,
        )?;
    }
    let atom_potentials = build_h0_derivative_atom_potentials(potential, structure.natoms);
    // Argument-9 mutation at the released x86 H0 boundary proves that this
    // static field contributes to the normal q-vSZP coefficient callback in
    // addition to its Cartesian integral and field-coordinate writers.  With
    // argument 9 zeroed, the complete NaCoO2 tail equals the Rust result that
    // omits this term; restoring it accounts for the entire tail delta.  The
    // contraction below uses the same recovered local-origin dipole operator
    // as the forward H0 field, with no fitted scale or residual correction.
    let anisotropy_field = if include_anisotropy_field {
        gxtb_h0_anisotropy_field(structure)?
    } else {
        Array2::zeros((structure.natoms, 3))
    };
    let vao_charge = potential.vao.column(0).to_vec();
    let vao_magnet = if potential.nspin > 1 {
        spin_inputs
            .magnet_density
            .map(|_| potential.vao.column(1).to_vec())
    } else {
        None
    };

    if let (Some(magnet_density), Some(vao_magnet)) =
        (spin_inputs.magnet_density, vao_magnet.as_deref())
    {
        let spin = H0UnrestrictedSpinContraction {
            charge_density: spin_inputs.charge_density,
            magnet_density,
            vao_charge: &vao_charge,
            vao_magnet,
        };
        gxtb_h0_qvszp_normal_adjoint_with_spin(
            structure,
            h0_basis,
            normal_basis,
            context,
            &shell_pair_screening_cutoff2,
            &spin,
            spin_inputs.charge_xmat,
            &atom_potentials,
            anisotropy_field.view(),
            derivative_cgtos,
            include_offsite,
        )
    } else {
        let spin = H0RestrictedSpinContraction {
            charge_density: spin_inputs.charge_density,
            vao_charge: &vao_charge,
        };
        gxtb_h0_qvszp_normal_adjoint_with_spin(
            structure,
            h0_basis,
            normal_basis,
            context,
            &shell_pair_screening_cutoff2,
            &spin,
            spin_inputs.charge_xmat,
            &atom_potentials,
            anisotropy_field.view(),
            derivative_cgtos,
            include_offsite,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn gxtb_h0_qvszp_normal_adjoint_with_spin<S: H0SpinContraction>(
    structure: &Structure,
    h0_basis: &BasisSet,
    normal_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    shell_pair_screening_cutoff2: &[Real],
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    atom_potentials: &H0DerivativeAtomPotentials,
    anisotropy_field: ArrayView2<'_, Real>,
    derivative_cgtos: &[Vec<Cgto>],
    include_offsite: bool,
) -> Result<Array1<Real>> {
    let nat = structure.natoms;
    let mut adjoint = Array1::<Real>::zeros(nat);
    let debug_channels = diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some();
    let mut offsite_scalar = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut offsite_pulay = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut offsite_dipole = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut offsite_anisotropy = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut offsite_quadrupole = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_scalar = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_pulay = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_dipole = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_anisotropy = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_quadrupole = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let ntyp_basis = normal_basis.nsh_id.len().max(1);
    let mut workspace = MultipoleCgtoWorkspace::default();
    let mut direct_workspaces = H0MultipoleGradDirectWorkspaceCache::default();

    // The fused H0 Cartesian traversal can accumulate this offsite owner in
    // its own pair loop; it then requests only the onsite owner below.
    for iat in (0..nat).filter(|_| include_offsite) {
        let is = normal_basis.ish_at[iat];
        let nsh_i = normal_basis.nsh_at[iat];
        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let js = normal_basis.ish_at[jat];
            let nsh_j = normal_basis.nsh_at[jat];
            let r2 = vec.iter().map(|value| value * value).sum::<Real>();
            if r2 <= Real::EPSILON {
                continue;
            }

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let ii = normal_basis.iao_sh[ish];
                let nao_i = normal_basis.nao_sh[ish];
                let idx_i = local_ish * ntyp_basis + normal_basis.sh2type[ish];
                let cgto_i = normal_basis
                    .cgtos
                    .get(idx_i)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing normal q-vSZP column CGTO atom={iat} shell={local_ish}"
                        ))
                    })?;

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    if r2 > shell_pair_screening_cutoff2[shell_pair_key(h0_basis.nsh, jsh, ish)] {
                        continue;
                    }
                    let jj = normal_basis.iao_sh[jsh];
                    let nao_j = normal_basis.nao_sh[jsh];
                    let idx_j = local_jsh * ntyp_basis + normal_basis.sh2type[jsh];
                    let cgto_j = normal_basis
                        .cgtos
                        .get(idx_j)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing normal q-vSZP row CGTO atom={jat} shell={local_jsh}"
                            ))
                        })?;

                    let derivative_i = derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing normal q-vSZP column derivative CGTO atom={iat} shell={local_ish}"
                        ))
                    })?;
                    let derivative_j = derivative_cgtos[jat].get(local_jsh).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing normal q-vSZP row derivative CGTO atom={jat} shell={local_jsh}"
                        ))
                    })?;

                    // The coefficient derivative changes only contraction
                    // coefficients; exponents and primitive recurrence are
                    // identical for its row and column owners.  Contract both
                    // adjoints directly in one primitive-pair traversal.  The
                    // detailed debug ledger keeps the materialized path below
                    // so its separate scalar/dipole/quadrupole channels remain
                    // inspectable.
                    if !debug_channels
                        && can_use_direct_h0_derivative_shell(cgto_j)
                        && can_use_direct_h0_derivative_shell(cgto_i)
                    {
                        let direct_workspace =
                            direct_workspaces.direct_mut(cgto_j.angular, cgto_i.angular);
                        let has_weights = prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            cgto_j.angular,
                            cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair.multiplicity,
                            0.0,
                        );
                        if has_weights {
                            let vdp_i = std::array::from_fn(|component| {
                                atom_potentials.vdp[iat][component]
                                    + anisotropy_field[[iat, component]]
                            });
                            let vdp_j = std::array::from_fn(|component| {
                                atom_potentials.vdp[jat][component]
                                    + anisotropy_field[[jat, component]]
                            });
                            let (row_adjoint, column_adjoint) =
                                multipole_coefficient_derivative_h0_weighted_contract_spd(
                                    cgto_j,
                                    cgto_i,
                                    derivative_j,
                                    derivative_i,
                                    r2,
                                    &vec,
                                    normal_basis.intcut,
                                    &vdp_i,
                                    &vdp_j,
                                    &atom_potentials.vqp[iat],
                                    &atom_potentials.vqp[jat],
                                    direct_workspace.cart_dstmp_coeff(),
                                    direct_workspace.cart_density(),
                                );
                            adjoint[iat] += column_adjoint;
                            adjoint[jat] += row_adjoint;
                        }
                        continue;
                    }

                    let pair_scale = 0.5 * pair.multiplicity;
                    let mut contract = |target: usize, row_cgto: &Cgto, col_cgto: &Cgto| {
                        multipole_cgto_into(
                            row_cgto,
                            col_cgto,
                            r2,
                            &vec,
                            normal_basis.intcut,
                            &mut workspace,
                        );
                        for mu in 0..nao_i {
                            for nu in 0..nao_j {
                                let row = jj + nu;
                                let col = ii + mu;
                                let overlap = workspace.overlap[[nu, mu]];
                                let dip_i = std::array::from_fn::<_, 3, _>(|component| {
                                    workspace.dipole[component][[nu, mu]]
                                });
                                let quad_i = std::array::from_fn::<_, 6, _>(|component| {
                                    workspace.quadrupole[component][[nu, mu]]
                                });
                                let (dip_j, quad_j) =
                                    shift_multipole_operator_values(&vec, overlap, &dip_i, &quad_i);
                                let (density, overlap_force) =
                                    spin.density_and_overlap_force_at(row, col);
                                let scalar_value = pair_scale * overlap_force * overlap;
                                let pulay_value =
                                    pair_scale * -2.0 * charge_xmat.value(row, col) * overlap;
                                let overlap_value = scalar_value + pulay_value;
                                let mut dipole_value = 0.0;
                                let mut anisotropy_value = 0.0;
                                for component in 0..3 {
                                    dipole_value -= pair_scale
                                        * density
                                        * (dip_i[component] * atom_potentials.vdp[iat][component]
                                            + dip_j[component]
                                                * atom_potentials.vdp[jat][component]);
                                    anisotropy_value -= pair_scale
                                        * density
                                        * (dip_i[component] * anisotropy_field[[iat, component]]
                                            + dip_j[component]
                                                * anisotropy_field[[jat, component]]);
                                }
                                let mut quadrupole_value = 0.0;
                                for component in 0..6 {
                                    quadrupole_value -= pair_scale
                                        * density
                                        * (quad_i[component] * atom_potentials.vqp[iat][component]
                                            + quad_j[component]
                                                * atom_potentials.vqp[jat][component]);
                                }
                                if let Some(channel) = offsite_scalar.as_mut() {
                                    channel[target] += scalar_value;
                                }
                                if let Some(channel) = offsite_pulay.as_mut() {
                                    channel[target] += pulay_value;
                                }
                                if let Some(channel) = offsite_dipole.as_mut() {
                                    channel[target] += dipole_value;
                                }
                                if let Some(channel) = offsite_anisotropy.as_mut() {
                                    channel[target] += anisotropy_value;
                                }
                                if let Some(channel) = offsite_quadrupole.as_mut() {
                                    channel[target] += quadrupole_value;
                                }
                                adjoint[target] += overlap_value
                                    + dipole_value
                                    + anisotropy_value
                                    + quadrupole_value;
                            }
                        }
                    };

                    contract(iat, cgto_j, derivative_i);
                    contract(jat, derivative_j, cgto_i);
                }
            }
        }
    }

    // The released coordinate traversal rejects every `iat == jat` neighbour,
    // including non-zero periodic images.  The coefficient callback has one
    // separate zero-translation onsite owner, however: changing a q-vSZP
    // contraction changes both the overlap and atom-centred dipole/quadrupole
    // blocks between shells on that atom.  Ghidra's released x86 worker shows
    // the onsite `multipole_grad_cgto` overlap output contracted with the same
    // finalized AO scalar potential and energy-weighted density used by the
    // offsite normal-basis phase before the q-vSZP accumulators are updated.
    // These coefficient derivatives are absent from the coordinate traversal
    // above and must not be confused with periodic self images.
    let zero = [0.0, 0.0, 0.0];
    for iat in 0..nat {
        let is = normal_basis.ish_at[iat];
        let nsh_i = normal_basis.nsh_at[iat];
        for local_ish in 0..nsh_i {
            let ish = is + local_ish;
            let ii = normal_basis.iao_sh[ish];
            let nao_i = normal_basis.nao_sh[ish];
            let idx_i = local_ish * ntyp_basis + normal_basis.sh2type[ish];
            let cgto_i = normal_basis
                .cgtos
                .get(idx_i)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite normal q-vSZP column CGTO atom={iat} shell={local_ish}"
                    ))
                })?;
            let derivative_i = derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing onsite normal q-vSZP column derivative CGTO atom={iat} shell={local_ish}"
                ))
            })?;

            for local_jsh in 0..nsh_i {
                let jsh = is + local_jsh;
                let jj = normal_basis.iao_sh[jsh];
                let nao_j = normal_basis.nao_sh[jsh];
                let idx_j = local_jsh * ntyp_basis + normal_basis.sh2type[jsh];
                let cgto_j = normal_basis
                    .cgtos
                    .get(idx_j)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing onsite normal q-vSZP row CGTO atom={iat} shell={local_jsh}"
                        ))
                    })?;
                if cgto_pair_screening_cutoff2(cgto_j, cgto_i, normal_basis.intcut) < 0.0 {
                    continue;
                }
                let derivative_j = derivative_cgtos[iat].get(local_jsh).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite normal q-vSZP row derivative CGTO atom={iat} shell={local_jsh}"
                    ))
                })?;

                if !debug_channels
                    && can_use_direct_h0_derivative_shell(cgto_j)
                    && can_use_direct_h0_derivative_shell(cgto_i)
                {
                    let direct_workspace =
                        direct_workspaces.direct_mut(cgto_j.angular, cgto_i.angular);
                    let has_weights = prepare_h0_direct_weights_with_spin(
                        direct_workspace,
                        cgto_j.angular,
                        cgto_i.angular,
                        spin,
                        charge_xmat,
                        ii,
                        jj,
                        nao_i,
                        nao_j,
                        2.0,
                        0.0,
                    );
                    if has_weights {
                        let vdp = std::array::from_fn(|component| {
                            atom_potentials.vdp[iat][component] + anisotropy_field[[iat, component]]
                        });
                        let zero_vdp = [0.0; 3];
                        let zero_vqp = [0.0; 6];
                        let (row_adjoint, column_adjoint) =
                            multipole_coefficient_derivative_h0_weighted_contract_spd(
                                cgto_j,
                                cgto_i,
                                derivative_j,
                                derivative_i,
                                0.0,
                                &zero,
                                normal_basis.intcut,
                                &vdp,
                                &zero_vdp,
                                &atom_potentials.vqp[iat],
                                &zero_vqp,
                                direct_workspace.cart_dstmp_coeff(),
                                direct_workspace.cart_density(),
                            );
                        adjoint[iat] += row_adjoint + column_adjoint;
                    }
                    continue;
                }

                let mut contract = |row_cgto: &Cgto, col_cgto: &Cgto| {
                    multipole_cgto_into(
                        row_cgto,
                        col_cgto,
                        0.0,
                        &zero,
                        normal_basis.intcut,
                        &mut workspace,
                    );
                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = jj + nu;
                            let col = ii + mu;
                            let (density, overlap_force) =
                                spin.density_and_overlap_force_at(row, col);
                            let overlap = workspace.overlap[[nu, mu]];
                            let scalar_value = overlap_force * overlap;
                            let pulay_value = -2.0 * charge_xmat.value(row, col) * overlap;
                            let overlap_value = scalar_value + pulay_value;
                            let mut dipole_value = 0.0;
                            let mut anisotropy_value = 0.0;
                            for component in 0..3 {
                                dipole_value -= density
                                    * workspace.dipole[component][[nu, mu]]
                                    * atom_potentials.vdp[iat][component];
                                anisotropy_value -= density
                                    * workspace.dipole[component][[nu, mu]]
                                    * anisotropy_field[[iat, component]];
                            }
                            let mut quadrupole_value = 0.0;
                            for component in 0..6 {
                                quadrupole_value -= density
                                    * workspace.quadrupole[component][[nu, mu]]
                                    * atom_potentials.vqp[iat][component];
                            }
                            if let Some(channel) = onsite_scalar.as_mut() {
                                channel[iat] += scalar_value;
                            }
                            if let Some(channel) = onsite_pulay.as_mut() {
                                channel[iat] += pulay_value;
                            }
                            if let Some(channel) = onsite_dipole.as_mut() {
                                channel[iat] += dipole_value;
                            }
                            if let Some(channel) = onsite_anisotropy.as_mut() {
                                channel[iat] += anisotropy_value;
                            }
                            if let Some(channel) = onsite_quadrupole.as_mut() {
                                channel[iat] += quadrupole_value;
                            }
                            adjoint[iat] +=
                                overlap_value + dipole_value + anisotropy_value + quadrupole_value;
                        }
                    }
                };
                contract(cgto_j, derivative_i);
                contract(derivative_j, cgto_i);
            }
        }
    }

    if debug_channels {
        eprintln!("DBG_QVSZP_OFFSITE_SCALAR {offsite_scalar:?}");
        eprintln!("DBG_QVSZP_OFFSITE_PULAY {offsite_pulay:?}");
        eprintln!("DBG_QVSZP_OFFSITE_DIPOLE {offsite_dipole:?}");
        eprintln!("DBG_QVSZP_OFFSITE_ANISOTROPY {offsite_anisotropy:?}");
        eprintln!("DBG_QVSZP_OFFSITE_QUADRUPOLE {offsite_quadrupole:?}");
        eprintln!("DBG_QVSZP_ONSITE_SCALAR {onsite_scalar:?}");
        eprintln!("DBG_QVSZP_ONSITE_PULAY {onsite_pulay:?}");
        eprintln!("DBG_QVSZP_ONSITE_DIPOLE {onsite_dipole:?}");
        eprintln!("DBG_QVSZP_ONSITE_ANISOTROPY {onsite_anisotropy:?}");
        eprintln!("DBG_QVSZP_ONSITE_QUADRUPOLE {onsite_quadrupole:?}");
    }

    Ok(adjoint)
}

/// Result from Hamiltonian gradient calculation
#[derive(Debug, Clone)]
pub struct HamiltonianGradientResult {
    /// Electronic gradient [natoms, 3]
    pub gradient: Array2<Real>,
    /// Electronic stress tensor [3, 3]
    pub sigma: Array2<Real>,
    /// Derivative of the electronic energy with respect to coordination number `[natoms]`.
    pub d_edcn: Array1<Real>,
}

/// One named Cartesian derivative owner in the finite g-xTB H0 ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbCartesianDerivativeComponent {
    pub gradient: Array2<Real>,
    pub sigma: Array2<Real>,
}

impl GxtbCartesianDerivativeComponent {
    fn zeros(natoms: usize) -> Self {
        Self {
            gradient: Array2::zeros((natoms, 3)),
            sigma: Array2::zeros((3, 3)),
        }
    }
}

/// Product-rule split of the finite fixed-density g-xTB EHT derivative.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbEhtDerivativeComponents {
    /// Scaled AO-overlap and diatomic-frame transformation response.
    pub scaled_overlap: GxtbCartesianDerivativeComponent,
    /// Explicit shell-distance polynomial response.
    pub shell_distance_polynomial: GxtbCartesianDerivativeComponent,
    /// CN shell-energy response before applying the shared CN Jacobian.
    pub cn_shell_energy_d_edcn: Array1<Real>,
}

/// Driver-owned canonical periodic traversal for the H0 derivative path.
#[derive(Debug, Clone)]
pub struct HamiltonianDerivativeContext {
    /// Offsite atom/image records generated by [`PeriodicPairList`].
    atom_pairs: Vec<PeriodicPair>,
    /// Prefix offsets into `atom_pairs`, one range per source atom.
    atom_pair_offsets: Vec<usize>,
    /// Shell-pair work units per source atom, after self/zero-distance pairs are removed.
    atom_work: Vec<usize>,
    total_shell_pair_work: usize,
}

impl HamiltonianDerivativeContext {
    #[inline]
    fn atom_pairs_for_atom(&self, iat: usize) -> &[PeriodicPair] {
        let start = self.atom_pair_offsets[iat];
        let end = self.atom_pair_offsets[iat + 1];
        &self.atom_pairs[start..end]
    }

    #[inline]
    fn atom_pair_vector(
        &self,
        structure: &Structure,
        iat: usize,
        pair: PeriodicPair,
    ) -> (usize, [Real; 3]) {
        debug_assert_eq!(pair.iat, iat);
        debug_assert!(pair.jat < structure.natoms);
        (pair.jat, pair.displacement(structure))
    }

    #[inline]
    fn atom_work(&self) -> &[usize] {
        &self.atom_work
    }

    #[inline]
    fn total_shell_pair_work(&self) -> usize {
        self.total_shell_pair_work
    }

    /// Return a diagnostic context containing exactly one already-released
    /// atom/image pair, selected by its physical displacement.
    ///
    /// This does not construct a new traversal or alter the normal runtime
    /// route. It narrows an existing context so provenance-bound binary
    /// captures can replay one deferred worker reduction without duplicating
    /// the H0 contraction.
    pub(crate) fn isolated_pair_matching_vector(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        iat: usize,
        jat: usize,
        target_vector: [Real; 3],
    ) -> Result<Self> {
        if iat >= structure.natoms || jat >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "H0 diagnostic pair atom indices ({iat}, {jat}) exceed {} atoms",
                structure.natoms
            )));
        }
        if basis.nsh_at.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "H0 diagnostic pair basis atom count {} does not match {} atoms",
                basis.nsh_at.len(),
                structure.natoms
            )));
        }

        let tolerance = 2.0e-12;
        let mut matched = None;
        for &pair in self.atom_pairs_for_atom(iat) {
            if pair.jat != jat {
                continue;
            }
            let (_, vector) = self.atom_pair_vector(structure, iat, pair);
            let max_error = vector
                .iter()
                .zip(target_vector.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, Real::max);
            if max_error <= tolerance {
                if matched.replace(pair).is_some() {
                    return Err(Error::InvalidInput(format!(
                        "H0 diagnostic pair ({iat}, {jat}) vector {target_vector:?} is ambiguous"
                    )));
                }
            }
        }
        let pair = matched.ok_or_else(|| {
            Error::InvalidInput(format!(
                "H0 diagnostic pair ({iat}, {jat}) vector {target_vector:?} is absent from the released traversal"
            ))
        })?;

        let nat = structure.natoms;
        let mut atom_pairs = Vec::with_capacity(1);
        let mut atom_pair_offsets = Vec::with_capacity(nat + 1);
        let mut atom_work = vec![0usize; nat];
        for atom in 0..nat {
            atom_pair_offsets.push(atom_pairs.len());
            if atom == iat {
                atom_pairs.push(pair);
                atom_work[atom] = basis.nsh_at[iat] * basis.nsh_at[jat];
            }
        }
        atom_pair_offsets.push(atom_pairs.len());

        Ok(Self {
            atom_pairs,
            atom_pair_offsets,
            total_shell_pair_work: atom_work[iat],
            atom_work,
        })
    }
}

pub(crate) fn build_hamiltonian_derivative_context(
    structure: &Structure,
    basis: &BasisSet,
    accuracy: Real,
) -> Result<HamiltonianDerivativeContext> {
    let cutoff = basis.realspace_cutoff(Some(accuracy));
    build_hamiltonian_derivative_context_with_cutoff(structure, basis, cutoff)
}

pub(crate) fn build_hamiltonian_derivative_context_with_cutoff(
    structure: &Structure,
    basis: &BasisSet,
    cutoff: Real,
) -> Result<HamiltonianDerivativeContext> {
    let pair_list = PeriodicPairList::new(structure, cutoff)?;
    let nat = structure.natoms;
    let mut atom_pairs = Vec::with_capacity(pair_list.pairs().len().saturating_sub(nat));
    let mut atom_pair_offsets = Vec::with_capacity(nat + 1);
    let mut atom_work = vec![0usize; nat];
    let mut total_shell_pair_work = 0usize;

    for iat in 0..nat {
        atom_pair_offsets.push(atom_pairs.len());
        let nsh_i = basis.nsh_at[iat];
        for &pair in pair_list.pairs_for_atom(iat) {
            if pair.is_central_self() {
                continue;
            }
            let pair_work = nsh_i * basis.nsh_at[pair.jat];
            atom_work[iat] += pair_work;
            total_shell_pair_work += pair_work;
            atom_pairs.push(pair);
        }
    }
    atom_pair_offsets.push(atom_pairs.len());
    atom_pairs.shrink_to_fit();

    Ok(HamiltonianDerivativeContext {
        atom_pairs,
        atom_pair_offsets,
        atom_work,
        total_shell_pair_work,
    })
}

fn shift_operator_values(
    vec: &[Real; 3],
    s: Real,
    di: &[Real; 3],
    qi: &[Real; 6],
) -> ([Real; 3], [Real; 6]) {
    let dj = [di[0] + vec[0] * s, di[1] + vec[1] * s, di[2] + vec[2] * s];

    let qxx = 2.0 * vec[0] * di[0] + vec[0] * vec[0] * s;
    let qyy = 2.0 * vec[1] * di[1] + vec[1] * vec[1] * s;
    let qzz = 2.0 * vec[2] * di[2] + vec[2] * vec[2] * s;
    let qxy = vec[0] * di[1] + vec[1] * di[0] + vec[0] * vec[1] * s;
    let qxz = vec[0] * di[2] + vec[2] * di[0] + vec[0] * vec[2] * s;
    let qyz = vec[1] * di[2] + vec[2] * di[1] + vec[1] * vec[2] * s;
    let tr = 0.5 * (qxx + qyy + qzz);

    // Internal order: [xx, xy, xz, yy, yz, zz].
    let qj = [
        qi[0] + 1.5 * qxx - tr,
        qi[1] + 1.5 * qxy,
        qi[2] + 1.5 * qxz,
        qi[3] + 1.5 * qyy - tr,
        qi[4] + 1.5 * qyz,
        qi[5] + 1.5 * qzz - tr,
    ];

    (dj, qj)
}

/// Get unique elements from structure
fn get_unique_elements(structure: &Structure) -> Vec<mctc::io::Element> {
    let mut unique = Vec::new();
    for &element in &structure.elements {
        if !unique.contains(&element) {
            unique.push(element);
        }
    }
    unique
}
