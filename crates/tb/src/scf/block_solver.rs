use crate::basis::BasisSet;
use crate::electronic::integrals::HamiltonianIntegrals;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::solver::{GeneralizedEigenSolver, ScfEigensolver};
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use std::cmp::Ordering;

const EQUIVALENT_BLOCK_TOL: f64 = 1.0e-10;

#[derive(Debug, Clone)]
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, x: usize) -> usize {
        let parent = self.parent[x];
        if parent != x {
            let root = self.find(parent);
            self.parent[x] = root;
        }
        self.parent[x]
    }

    fn union(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let mut root_a = self.find(a);
        let mut root_b = self.find(b);
        if root_a == root_b {
            return;
        }
        if self.rank[root_a] < self.rank[root_b] {
            std::mem::swap(&mut root_a, &mut root_b);
        }
        self.parent[root_b] = root_a;
        if self.rank[root_a] == self.rank[root_b] {
            self.rank[root_a] = self.rank[root_a].saturating_add(1);
        }
    }
}

struct ScfAoBlock {
    indices: Vec<usize>,
    solver: GeneralizedEigenSolver,
    overlap: Array2<f64>,
    fock: Array2<f64>,
    eigenvalues: Array1<f64>,
}

#[derive(Debug, Clone, Copy)]
struct BlockColumn {
    global_col: usize,
}

pub(crate) struct ScfBlockEigensolver {
    blocks: Vec<ScfAoBlock>,
    ao_to_block: Vec<usize>,
    order: Vec<(f64, usize, usize)>,
    spin_columns: Vec<Vec<Vec<BlockColumn>>>,
    density_clean: Vec<bool>,
    xmat_clean: Vec<bool>,
    validate_fock_blocks: bool,
}

impl ScfBlockEigensolver {
    pub(crate) fn from_exact_scf_graph(
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        h0_matrix: &Array2<f64>,
        algorithm: ScfEigensolver,
    ) -> Result<Option<Self>> {
        let blocks = exact_scf_ao_blocks(basis, integrals, h0_matrix)?;
        if blocks.len() <= 1 {
            return Ok(None);
        }

        let ao_to_block = ao_to_block_map(basis.nao(), &blocks)?;
        let mut solver_blocks = Vec::with_capacity(blocks.len());
        for indices in blocks {
            let n = indices.len();
            let overlap = gather_square_block(&integrals.overlap, &indices);
            let mut solver = GeneralizedEigenSolver::with_algorithm(n, algorithm)?;
            solver.prepare_overlap(&overlap)?;
            solver_blocks.push(ScfAoBlock {
                indices,
                solver,
                overlap,
                fock: Array2::zeros((n, n)),
                eigenvalues: Array1::zeros(n),
            });
        }

        Ok(Some(Self {
            order: Vec::with_capacity(basis.nao()),
            blocks: solver_blocks,
            ao_to_block,
            spin_columns: Vec::new(),
            density_clean: Vec::new(),
            xmat_clean: Vec::new(),
            validate_fock_blocks: cfg!(debug_assertions)
                || diagnostic_env_var_os!("TB_DEBUG_BLOCK_SCF_VALIDATE").is_some(),
        }))
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn max_block_size(&self) -> usize {
        self.blocks
            .iter()
            .map(|block| block.indices.len())
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn block_sizes(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .map(|block| block.indices.len())
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn solve_into(
        &mut self,
        fock_and_coeff: &mut Array2<f64>,
        eigenvalues_out: &mut Array1<f64>,
    ) -> Result<()> {
        self.solve_into_for_spin(0, fock_and_coeff, eigenvalues_out)
    }

    pub(crate) fn solve_into_for_spin(
        &mut self,
        ispin: usize,
        fock_and_coeff: &mut Array2<f64>,
        eigenvalues_out: &mut Array1<f64>,
    ) -> Result<()> {
        let n = fock_and_coeff.nrows();
        if fock_and_coeff.ncols() != n || eigenvalues_out.len() < n {
            return Err(Error::InvalidInput(
                "block SCF eigensolver: incompatible Fock/eigenvalue dimensions".to_string(),
            ));
        }
        if self.validate_fock_blocks {
            self.validate_block_diagonal_fock(fock_and_coeff)?;
        }

        self.order.clear();
        for (block_idx, block) in self.blocks.iter_mut().enumerate() {
            gather_square_block_into(fock_and_coeff, &block.indices, &mut block.fock);
            block.solver.solve_values_into_prepared_in_place(
                &mut block.fock,
                &block.overlap,
                &mut block.eigenvalues,
            )?;
            for local_col in 0..block.indices.len() {
                self.order
                    .push((block.eigenvalues[local_col], block_idx, local_col));
            }
        }

        while self.spin_columns.len() <= ispin {
            self.spin_columns.push(Vec::new());
        }
        self.spin_columns[ispin] = vec![Vec::new(); self.blocks.len()];

        self.order.sort_by(eigenpair_order);
        fock_and_coeff.fill(0.0);
        for (global_col, &(eigenvalue, block_idx, local_col)) in self.order.iter().enumerate() {
            eigenvalues_out[global_col] = eigenvalue;
            self.spin_columns[ispin][block_idx].push(BlockColumn { global_col });
            let block = &self.blocks[block_idx];
            for (local_row, &global_row) in block.indices.iter().enumerate() {
                fock_and_coeff[[global_row, global_col]] = block.fock[[local_row, local_col]];
            }
        }
        Ok(())
    }

    pub(crate) fn update_wavefunction_density(&mut self, wfn: &mut ElectronicState) -> Result<()> {
        self.update_wavefunction_projector(wfn, false)
    }

    pub(crate) fn update_wavefunction_energy_weighted_density(
        &mut self,
        wfn: &mut ElectronicState,
    ) -> Result<()> {
        self.update_wavefunction_projector(wfn, true)
    }

    /// Project charge, spin-charge, dipole and quadrupole mixed variables onto the equal-block
    /// subspace for exact disconnected, equivalent AO blocks.
    pub(crate) fn symmetrize_equivalent_block_state(
        &self,
        wfn: &mut ElectronicState,
        basis: &BasisSet,
        structure: &Structure,
    ) -> Result<bool> {
        let Some((atom_blocks, shell_blocks)) = self.equivalent_atom_shell_blocks(basis, structure)
        else {
            return Ok(false);
        };

        symmetrize_array1_channels(&mut wfn.qat, &atom_blocks);
        symmetrize_array1_channels(&mut wfn.qsh, &shell_blocks);
        symmetrize_moment_channels(&mut wfn.dpat, &atom_blocks, 3);
        symmetrize_moment_channels(&mut wfn.qpat, &atom_blocks, 6);
        Ok(true)
    }

    fn equivalent_atom_shell_blocks(
        &self,
        basis: &BasisSet,
        structure: &Structure,
    ) -> Option<(Vec<Vec<usize>>, Vec<Vec<usize>>)> {
        if self.blocks.len() <= 1 {
            return None;
        }

        let mut atom_blocks = Vec::with_capacity(self.blocks.len());
        let mut shell_blocks = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let mut atoms = Vec::<usize>::new();
            let mut shells = Vec::<usize>::new();
            for &ao in &block.indices {
                let atom = *basis.ao2at.get(ao)?;
                if atoms.last().copied() != Some(atom) && !atoms.contains(&atom) {
                    atoms.push(atom);
                }
                let shell = *basis.ao2sh.get(ao)?;
                if shells.last().copied() != Some(shell) && !shells.contains(&shell) {
                    shells.push(shell);
                }
            }
            atoms.sort_unstable();
            shells.sort_unstable();
            atom_blocks.push(atoms);
            shell_blocks.push(shells);
        }

        let first_atoms = atom_blocks.first()?;
        let first_shells = shell_blocks.first()?;
        if first_atoms.is_empty() || first_shells.is_empty() {
            return None;
        }

        for atoms in &atom_blocks[1..] {
            if atoms.len() != first_atoms.len() {
                return None;
            }
            for (lhs, rhs) in first_atoms.iter().zip(atoms.iter()) {
                if structure.elements.get(*lhs)? != structure.elements.get(*rhs)? {
                    return None;
                }
            }
        }
        for shells in &shell_blocks[1..] {
            if shells.len() != first_shells.len() {
                return None;
            }
            for (lhs, rhs) in first_shells.iter().zip(shells.iter()) {
                if basis.nao_sh.get(*lhs)? != basis.nao_sh.get(*rhs)?
                    || basis.sh2type.get(*lhs)? != basis.sh2type.get(*rhs)?
                {
                    return None;
                }
            }
        }
        if !self.have_equivalent_static_blocks() {
            return None;
        }

        Some((atom_blocks, shell_blocks))
    }

    fn have_equivalent_static_blocks(&self) -> bool {
        let Some(first) = self.blocks.first() else {
            return false;
        };
        self.blocks.iter().skip(1).all(|block| {
            matrix_max_abs_delta(&block.overlap, &first.overlap)
                .is_some_and(|delta| delta <= EQUIVALENT_BLOCK_TOL)
        })
    }

    fn update_wavefunction_projector(
        &mut self,
        wfn: &mut ElectronicState,
        energy_weighted: bool,
    ) -> Result<()> {
        let ElectronicState {
            nspin,
            coeff,
            emo,
            focc,
            density,
            xmat,
            ..
        } = wfn;
        let targets = if energy_weighted { xmat } else { density };
        let clean = if energy_weighted {
            &mut self.xmat_clean
        } else {
            &mut self.density_clean
        };
        if !matches!(*nspin, 1 | 2) {
            return Err(Error::InvalidInput(format!(
                "block SCF projector requires one or two spin channels, got {nspin}"
            )));
        }
        let nchannels = *nspin;
        if coeff.len() != nchannels
            || targets.len() != nchannels
            || self.spin_columns.len() != nchannels
        {
            return Err(Error::InvalidInput(format!(
                "block SCF projector channel mismatch: nspin={nchannels}, coefficients={}, targets={}, column maps={}",
                coeff.len(),
                targets.len(),
                self.spin_columns.len()
            )));
        }
        if focc.len() != nchannels.max(2) {
            return Err(Error::InvalidInput(format!(
                "block SCF projector occupation-channel mismatch: got {}, expected {}",
                focc.len(),
                nchannels.max(2)
            )));
        }
        if energy_weighted && emo.len() != nchannels {
            return Err(Error::InvalidInput(format!(
                "block SCF energy-weighted projector energy-channel mismatch: got {}, expected {nchannels}",
                emo.len()
            )));
        }
        clean.resize(nchannels, false);

        for ispin in 0..nchannels {
            let columns_by_block = &self.spin_columns[ispin];
            if columns_by_block.len() != self.blocks.len() {
                return Err(Error::InvalidInput(format!(
                    "block SCF projector block-column map has {} blocks, expected {}",
                    columns_by_block.len(),
                    self.blocks.len()
                )));
            }
            let coeff_channel = &coeff[ispin];
            let nao = coeff_channel.nrows();
            if coeff_channel.ncols() != nao {
                return Err(Error::InvalidInput(
                    "block SCF eigensolver: coefficient matrix must be square".to_string(),
                ));
            }
            let occupation_channels: &[usize] = if *nspin == 1 { &[0, 1] } else { &[ispin] };
            for &channel in occupation_channels {
                if focc[channel].len() != coeff_channel.ncols() {
                    return Err(Error::InvalidInput(format!(
                        "block SCF projector occupation channel {channel} has length {}, expected {}",
                        focc[channel].len(),
                        coeff_channel.ncols()
                    )));
                }
            }
            if energy_weighted && emo[ispin].len() != coeff_channel.ncols() {
                return Err(Error::InvalidInput(format!(
                    "block SCF projector orbital-energy channel {ispin} has length {}, expected {}",
                    emo[ispin].len(),
                    coeff_channel.ncols()
                )));
            }
            ensure_projector_target(&mut targets[ispin], nao, &mut clean[ispin]);
            let target = &mut targets[ispin];

            for (block_idx, block) in self.blocks.iter().enumerate() {
                zero_projector_block(target, &block.indices);
                for column in &columns_by_block[block_idx] {
                    if column.global_col >= coeff_channel.ncols() {
                        return Err(Error::InvalidInput(format!(
                            "block SCF projector orbital column {} is out of range for {} columns",
                            column.global_col,
                            coeff_channel.ncols()
                        )));
                    }
                    let scale = projector_scale(
                        *nspin,
                        ispin,
                        column.global_col,
                        focc,
                        emo.get(ispin),
                        energy_weighted,
                    );
                    if !scale.is_finite() {
                        return Err(Error::Numerical(format!(
                            "block SCF projector scale is non-finite for spin {ispin}, orbital {}",
                            column.global_col
                        )));
                    }
                    if scale != 0.0 {
                        for &mu in &block.indices {
                            let left = scale * coeff_channel[[mu, column.global_col]];
                            if left == 0.0 {
                                continue;
                            }
                            for &nu in &block.indices {
                                target[[mu, nu]] += left * coeff_channel[[nu, column.global_col]];
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_block_diagonal_fock(&self, fock: &Array2<f64>) -> Result<()> {
        let n = fock.nrows();
        if fock.ncols() != n || self.ao_to_block.len() != n {
            return Err(Error::InvalidInput(
                "block SCF eigensolver: incompatible block validation dimensions".to_string(),
            ));
        }
        for row in 0..n {
            for col in row + 1..n {
                if self.ao_to_block[row] != self.ao_to_block[col] && fock[[row, col]] != 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "block SCF eigensolver: off-block Fock entry at ({row}, {col}) = {:.3e}",
                        fock[[row, col]]
                    )));
                }
            }
        }
        Ok(())
    }
}

fn eigenpair_order(a: &(f64, usize, usize), b: &(f64, usize, usize)) -> Ordering {
    a.0.total_cmp(&b.0)
        .then_with(|| a.1.cmp(&b.1))
        .then_with(|| a.2.cmp(&b.2))
}

fn ensure_projector_target(target: &mut Array2<f64>, nao: usize, clean: &mut bool) {
    if target.dim() != (nao, nao) {
        *target = Array2::zeros((nao, nao));
        *clean = true;
    } else if !*clean {
        target.fill(0.0);
        *clean = true;
    }
}

fn zero_projector_block(target: &mut Array2<f64>, indices: &[usize]) {
    for &mu in indices {
        for &nu in indices {
            target[[mu, nu]] = 0.0;
        }
    }
}

fn projector_scale(
    nspin: usize,
    ispin: usize,
    col: usize,
    focc: &[Array1<f64>],
    emo: Option<&Array1<f64>>,
    energy_weighted: bool,
) -> f64 {
    let occ = if nspin == 1 {
        let alpha = focc
            .first()
            .expect("restricted projector needs alpha occupations")[col];
        let beta = focc
            .get(1)
            .expect("restricted projector needs beta occupations")[col];
        alpha + beta
    } else {
        focc.get(ispin)
            .expect("unrestricted projector is missing an occupation channel")[col]
    };
    if !energy_weighted || occ == 0.0 {
        return occ;
    }
    occ * emo.expect("energy-weighted projector needs orbital energies")[col]
}

fn symmetrize_array1_channels(channels: &mut [Array1<f64>], blocks: &[Vec<usize>]) {
    if blocks.len() <= 1 {
        return;
    }
    let nlocal = blocks[0].len();
    for channel in channels {
        for local in 0..nlocal {
            let mut sum = 0.0;
            let mut count = 0usize;
            for block in blocks {
                if let Some(&idx) = block.get(local) {
                    if idx < channel.len() {
                        sum += channel[idx];
                        count += 1;
                    }
                }
            }
            if count == 0 {
                continue;
            }
            let avg = sum / count as f64;
            for block in blocks {
                if let Some(&idx) = block.get(local) {
                    if idx < channel.len() {
                        channel[idx] = avg;
                    }
                }
            }
        }
    }
}

fn symmetrize_moment_channels(
    channels: &mut [Array2<f64>],
    atom_blocks: &[Vec<usize>],
    ncomp: usize,
) {
    if atom_blocks.len() <= 1 {
        return;
    }
    let nlocal = atom_blocks[0].len();
    for channel in channels {
        let ncomp_eff = ncomp.min(channel.nrows());
        for local in 0..nlocal {
            for comp in 0..ncomp_eff {
                let mut sum = 0.0;
                let mut count = 0usize;
                for block in atom_blocks {
                    if let Some(&atom) = block.get(local) {
                        if atom < channel.ncols() {
                            sum += channel[[comp, atom]];
                            count += 1;
                        }
                    }
                }
                if count == 0 {
                    continue;
                }
                let avg = sum / count as f64;
                for block in atom_blocks {
                    if let Some(&atom) = block.get(local) {
                        if atom < channel.ncols() {
                            channel[[comp, atom]] = avg;
                        }
                    }
                }
            }
        }
    }
}

fn matrix_max_abs_delta(lhs: &Array2<f64>, rhs: &Array2<f64>) -> Option<f64> {
    if lhs.dim() != rhs.dim() {
        return None;
    }
    Some(
        (lhs - rhs)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max),
    )
}

fn gather_square_block(matrix: &Array2<f64>, indices: &[usize]) -> Array2<f64> {
    let mut block = Array2::zeros((indices.len(), indices.len()));
    gather_square_block_into(matrix, indices, &mut block);
    block
}

fn gather_square_block_into(matrix: &Array2<f64>, indices: &[usize], block: &mut Array2<f64>) {
    debug_assert_eq!(block.dim(), (indices.len(), indices.len()));
    for (local_row, &global_row) in indices.iter().enumerate() {
        for (local_col, &global_col) in indices.iter().enumerate() {
            block[[local_row, local_col]] = if global_row <= global_col {
                matrix[[global_row, global_col]]
            } else {
                matrix[[global_col, global_row]]
            };
        }
    }
}

fn ao_to_block_map(n: usize, blocks: &[Vec<usize>]) -> Result<Vec<usize>> {
    let mut ao_to_block = vec![usize::MAX; n];
    for (block_idx, block) in blocks.iter().enumerate() {
        for &ao in block {
            if ao >= n {
                return Err(Error::InvalidInput(
                    "block SCF eigensolver: AO block index out of range".to_string(),
                ));
            }
            if ao_to_block[ao] != usize::MAX {
                return Err(Error::InvalidInput(
                    "block SCF eigensolver: AO appears in multiple blocks".to_string(),
                ));
            }
            ao_to_block[ao] = block_idx;
        }
    }
    if ao_to_block.iter().any(|&block| block == usize::MAX) {
        return Err(Error::InvalidInput(
            "block SCF eigensolver: AO block partition is incomplete".to_string(),
        ));
    }
    Ok(ao_to_block)
}

fn exact_scf_ao_blocks(
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    h0_matrix: &Array2<f64>,
) -> Result<Vec<Vec<usize>>> {
    let n = basis.nao();
    if integrals.overlap.dim() != (n, n) || h0_matrix.dim() != (n, n) {
        return Err(Error::InvalidInput(
            "block SCF eigensolver: integral/H0 dimension mismatch".to_string(),
        ));
    }

    let mut uf = UnionFind::new(n);
    union_atom_local_aos(basis, &mut uf)?;
    union_overlap_blocks(n, integrals, &mut uf)?;
    union_multipole_fock_blocks(n, integrals, &mut uf)?;
    union_nonzero_dense_symmetric(h0_matrix, &mut uf);

    let mut root_for_ao = Vec::with_capacity(n);
    for ao in 0..n {
        root_for_ao.push(uf.find(ao));
    }

    let mut root_to_block = vec![usize::MAX; n];
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for (ao, &root) in root_for_ao.iter().enumerate() {
        let block_idx = if root_to_block[root] == usize::MAX {
            let idx = blocks.len();
            root_to_block[root] = idx;
            blocks.push(Vec::new());
            idx
        } else {
            root_to_block[root]
        };
        blocks[block_idx].push(ao);
    }

    blocks.retain(|block| !block.is_empty());
    blocks.sort_by_key(|block| block[0]);
    Ok(blocks)
}

fn union_atom_local_aos(basis: &BasisSet, uf: &mut UnionFind) -> Result<()> {
    let n = basis.nao();
    for atom in 0..basis.nsh_at.len() {
        let start_shell = basis.ish_at[atom];
        let end_shell = start_shell + basis.nsh_at[atom];
        let mut first_ao = None;
        for shell in start_shell..end_shell {
            let shell_start = basis.iao_sh[shell];
            let shell_len = basis.nao_sh[shell];
            if shell_start + shell_len > n {
                return Err(Error::InvalidInput(
                    "block SCF eigensolver: shell AO span out of range".to_string(),
                ));
            }
            for ao in shell_start..shell_start + shell_len {
                if let Some(first) = first_ao {
                    uf.union(first, ao);
                } else {
                    first_ao = Some(ao);
                }
            }
        }
    }
    Ok(())
}

fn union_overlap_blocks(
    n: usize,
    integrals: &HamiltonianIntegrals,
    uf: &mut UnionFind,
) -> Result<()> {
    for col_shell in 0..integrals.overlap_shells.len() {
        for span in integrals.overlap_blocks(col_shell) {
            union_shell_span(
                span.row_start,
                span.nrows,
                span.col_start,
                span.ncols,
                n,
                uf,
            )?;
        }
    }
    Ok(())
}

fn union_multipole_fock_blocks(
    n: usize,
    integrals: &HamiltonianIntegrals,
    uf: &mut UnionFind,
) -> Result<()> {
    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let Some(descriptor) = integrals.multipole_fock_descriptor(*fock_ref) else {
                continue;
            };
            union_shell_span(
                descriptor.row_start,
                descriptor.row_len,
                descriptor.col_start,
                descriptor.col_len,
                n,
                uf,
            )?;
        }
    }
    Ok(())
}

fn union_shell_span(
    row_start: usize,
    nrows: usize,
    col_start: usize,
    ncols: usize,
    n: usize,
    uf: &mut UnionFind,
) -> Result<()> {
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let row_end = row_start.checked_add(nrows).ok_or_else(|| {
        Error::InvalidInput("block SCF eigensolver: row shell span overflow".to_string())
    })?;
    let col_end = col_start.checked_add(ncols).ok_or_else(|| {
        Error::InvalidInput("block SCF eigensolver: column shell span overflow".to_string())
    })?;
    if row_end > n || col_end > n {
        return Err(Error::InvalidInput(
            "block SCF eigensolver: shell span out of range".to_string(),
        ));
    }
    let anchor = row_start;
    for row in row_start..row_end {
        uf.union(anchor, row);
    }
    for col in col_start..col_end {
        uf.union(anchor, col);
    }
    Ok(())
}

fn union_nonzero_dense_symmetric(matrix: &Array2<f64>, uf: &mut UnionFind) {
    let n = matrix.nrows().min(matrix.ncols());
    for row in 0..n {
        for col in 0..row {
            if matrix[[row, col]] != 0.0 || matrix[[col, row]] != 0.0 {
                uf.union(row, col);
            }
        }
    }
}

/// Core + halo partition for one local subproblem in [`ScfSubmatrixSolver`].
pub(crate) struct ScfCoreHaloSubproblem {
    /// Global AO indices belonging to the core of this partition (disjoint across partitions).
    pub(crate) core_indices: Vec<usize>,
    /// Combined core + halo global AO indices (sorted), with `core_local_positions`
    /// mapping each core AO to its position inside `sub_indices`.
    pub(crate) sub_indices: Vec<usize>,
    pub(crate) core_local_positions: Vec<usize>,
    solver: GeneralizedEigenSolver,
    overlap: Array2<f64>,
    fock: Array2<f64>,
    eigenvalues: Array1<f64>,
}

/// Opt-in linear-scaling Core–Halo Submatrix Method (SMM) solver for large sparse systems.
///
/// Partitions the atoms into spatial core blocks and augments each core with a
/// `halo_hops`-hop AO neighborhood on the exact `overlap_shells` graph. Each
/// core+halo subproblem `(F_sub, S_sub)` is solved with the prepared dense
/// generalized eigensolver (`Sygvd`/`Sygvr`), and the core rows of each
/// submatrix density are assembled into the global density.
///
/// When `halo_hops` covers the connected component of a core block (e.g.
/// separated fragments or full halo), `ScfSubmatrixSolver` reproduces the exact
/// dense projector and density matrix to machine precision.
pub struct ScfSubmatrixSolver {
    nao: usize,
    subproblems: Vec<ScfCoreHaloSubproblem>,
}

impl ScfSubmatrixSolver {
    pub fn from_core_atom_partitions(
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        core_atom_blocks: &[Vec<usize>],
        halo_hops: usize,
        algorithm: ScfEigensolver,
    ) -> Result<Self> {
        let nao = basis.nao();
        let natoms = basis.nsh_at.len();
        if integrals.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(
                "submatrix SCF solver: overlap dimension mismatch".to_string(),
            ));
        }

        // Build atom adjacency from overlap_shells.
        let mut atom_adj = vec![Vec::<usize>::new(); natoms];
        for col_shell in 0..integrals.overlap_shells.len() {
            let col_atom = basis.sh2at[col_shell];
            for span in integrals.overlap_blocks(col_shell) {
                let row_atom = basis.ao2at[span.row_start];
                if row_atom != col_atom {
                    atom_adj[col_atom].push(row_atom);
                    atom_adj[row_atom].push(col_atom);
                }
            }
        }
        for neighbors in &mut atom_adj {
            neighbors.sort_unstable();
            neighbors.dedup();
        }

        let mut seen_core_ao = vec![false; nao];
        let mut subproblems = Vec::with_capacity(core_atom_blocks.len());

        for core_atoms in core_atom_blocks {
            if core_atoms.is_empty() {
                continue;
            }
            let mut core_indices = Vec::new();
            let mut visited_atoms = vec![false; natoms];
            let mut frontier = Vec::new();
            for &atom in core_atoms {
                if atom >= natoms {
                    return Err(Error::InvalidInput(
                        "submatrix SCF solver: core atom index out of range".to_string(),
                    ));
                }
                if !visited_atoms[atom] {
                    visited_atoms[atom] = true;
                    frontier.push(atom);
                }
                let start_sh = basis.ish_at[atom];
                let end_sh = start_sh + basis.nsh_at[atom];
                for sh in start_sh..end_sh {
                    let ao0 = basis.iao_sh[sh];
                    let nao_sh = basis.nao_sh[sh];
                    for ao in ao0..ao0 + nao_sh {
                        if seen_core_ao[ao] {
                            return Err(Error::InvalidInput(
                                "submatrix SCF solver: overlapping core AO partitions".to_string(),
                            ));
                        }
                        seen_core_ao[ao] = true;
                        core_indices.push(ao);
                    }
                }
            }
            core_indices.sort_unstable();

            // Expand by `halo_hops` hops on the atom overlap graph.
            let mut sub_atoms = frontier.clone();
            for _ in 0..halo_hops {
                let mut next_frontier = Vec::new();
                for &u in &frontier {
                    for &v in &atom_adj[u] {
                        if !visited_atoms[v] {
                            visited_atoms[v] = true;
                            sub_atoms.push(v);
                            next_frontier.push(v);
                        }
                    }
                }
                if next_frontier.is_empty() {
                    break;
                }
                frontier = next_frontier;
            }
            sub_atoms.sort_unstable();

            let mut sub_indices = Vec::new();
            for &atom in &sub_atoms {
                let start_sh = basis.ish_at[atom];
                let end_sh = start_sh + basis.nsh_at[atom];
                for sh in start_sh..end_sh {
                    let ao0 = basis.iao_sh[sh];
                    let nao_sh = basis.nao_sh[sh];
                    sub_indices.extend(ao0..ao0 + nao_sh);
                }
            }
            sub_indices.sort_unstable();

            let mut core_local_positions = Vec::with_capacity(core_indices.len());
            for &core_ao in &core_indices {
                let local_pos = sub_indices.binary_search(&core_ao).map_err(|_| {
                    Error::InvalidInput(
                        "submatrix SCF solver: core AO missing from submatrix".to_string(),
                    )
                })?;
                core_local_positions.push(local_pos);
            }

            let n_sub = sub_indices.len();
            let overlap = gather_square_block(&integrals.overlap, &sub_indices);
            let mut solver = GeneralizedEigenSolver::with_algorithm(n_sub, algorithm)?;
            solver.prepare_overlap(&overlap)?;
            subproblems.push(ScfCoreHaloSubproblem {
                core_indices,
                sub_indices,
                core_local_positions,
                solver,
                overlap,
                fock: Array2::zeros((n_sub, n_sub)),
                eigenvalues: Array1::zeros(n_sub),
            });
        }

        if seen_core_ao.iter().any(|&seen| !seen) {
            return Err(Error::InvalidInput(
                "submatrix SCF solver: core partitions do not cover all AOs".to_string(),
            ));
        }

        Ok(Self { nao, subproblems })
    }

    pub fn subproblem_count(&self) -> usize {
        self.subproblems.len()
    }

    pub fn max_submatrix_size(&self) -> usize {
        self.subproblems
            .iter()
            .map(|sub| sub.sub_indices.len())
            .max()
            .unwrap_or(0)
    }

    /// Solve all core+halo subproblems for `fock`, determine global chemical
    /// potential / occupations for `nel` electrons at `kt`, and assemble the
    /// symmetrized core-projected density matrix into `density_out`.
    pub fn solve_density_into(
        &mut self,
        fock: &Array2<f64>,
        nel: f64,
        kt: f64,
        max_occ: f64,
        density_out: &mut Array2<f64>,
    ) -> Result<f64> {
        if fock.dim() != (self.nao, self.nao) || density_out.dim() != (self.nao, self.nao) {
            return Err(Error::InvalidInput(
                "submatrix SCF solver: Fock/density dimension mismatch".to_string(),
            ));
        }

        // 1. Diagonalize each core+halo submatrix and compute core Mulliken weights
        //    w_p = sum_{mu in core, nu in sub} C_{mu, p} S_{mu, nu} C_{nu, p}.
        let mut weighted_levels = Vec::<(f64, f64)>::new();
        let mut sub_core_weights = Vec::<Vec<f64>>::with_capacity(self.subproblems.len());

        for sub in &mut self.subproblems {
            let n_sub = sub.sub_indices.len();
            gather_square_block_into(fock, &sub.sub_indices, &mut sub.fock);
            sub.solver.solve_values_into_prepared_in_place(
                &mut sub.fock,
                &sub.overlap,
                &mut sub.eigenvalues,
            )?;

            let mut weights = vec![0.0_f64; n_sub];
            for p in 0..n_sub {
                let mut w_p = 0.0;
                for &local_mu in &sub.core_local_positions {
                    let c_mu = sub.fock[[local_mu, p]];
                    if c_mu == 0.0 {
                        continue;
                    }
                    let mut s_c = 0.0;
                    for local_nu in 0..n_sub {
                        s_c += sub.overlap[[local_mu, local_nu]] * sub.fock[[local_nu, p]];
                    }
                    w_p += c_mu * s_c;
                }
                weights[p] = w_p;
                weighted_levels.push((sub.eigenvalues[p], w_p));
            }
            sub_core_weights.push(weights);
        }

        // 2. Find Fermi level mu such that sum_k max_occ * w_k * f((eps_k - mu)/kt) = nel.
        let fermi = solve_weighted_fermi_level(&weighted_levels, nel, kt, max_occ);

        // 3. Assemble core rows of each subproblem's density matrix into `density_out`,
        //    then symmetrize `0.5 * (P + P^T)`.
        density_out.fill(0.0);
        for (sub, _weights) in self.subproblems.iter().zip(sub_core_weights.iter()) {
            let n_sub = sub.sub_indices.len();
            let mut occ = vec![0.0_f64; n_sub];
            for p in 0..n_sub {
                occ[p] = max_occ * fermi_occupation(sub.eigenvalues[p], fermi, kt);
            }
            for (&global_mu, &local_mu) in sub
                .core_indices
                .iter()
                .zip(sub.core_local_positions.iter())
            {
                for (local_nu, &global_nu) in sub.sub_indices.iter().enumerate() {
                    let mut p_munu = 0.0;
                    for p in 0..n_sub {
                        let f_p = occ[p];
                        if f_p != 0.0 {
                            p_munu += f_p * sub.fock[[local_mu, p]] * sub.fock[[local_nu, p]];
                        }
                    }
                    density_out[[global_mu, global_nu]] = p_munu;
                }
            }
        }

        for row in 0..self.nao {
            for col in 0..row {
                let sym = 0.5 * (density_out[[row, col]] + density_out[[col, row]]);
                density_out[[row, col]] = sym;
                density_out[[col, row]] = sym;
            }
        }

        Ok(fermi)
    }
}

fn fermi_occupation(eps: f64, mu: f64, kt: f64) -> f64 {
    let kt_eff = kt.max(1.0e-12);
    let x = (eps - mu) / kt_eff;
    if x > 50.0 {
        0.0
    } else if x < -50.0 {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

fn solve_weighted_fermi_level(
    levels: &[(f64, f64)],
    target_electrons: f64,
    kt: f64,
    max_occ: f64,
) -> f64 {
    if levels.is_empty() || target_electrons <= 0.0 {
        return 0.0;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &(eps, _) in levels {
        lo = lo.min(eps);
        hi = hi.max(eps);
    }
    lo -= 2.0 + 50.0 * kt.max(1.0e-6);
    hi += 2.0 + 50.0 * kt.max(1.0e-6);

    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let mut n_mid = 0.0;
        for &(eps, w) in levels {
            n_mid += max_occ * w * fermi_occupation(eps, mid, kt);
        }
        if n_mid < target_electrons {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo).abs() <= 1.0e-14 {
            break;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::geometry::build_scf_geometry_cache;
    use crate::scf::test_env::benchmark_water_structure;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::io::Structure;

    fn two_water_structure(distance_bohr: f64) -> Structure {
        let single = benchmark_water_structure();
        let mut elements = single.elements.clone();
        elements.extend(single.elements.iter().copied());
        let mut positions = single.positions.clone();
        for position in &single.positions {
            let mut shifted = *position;
            shifted.x += distance_bohr;
            positions.push(shifted);
        }
        Structure::new(elements, positions).expect("two-water structure")
    }

    fn distorted_second_water_structure(distance_bohr: f64) -> Structure {
        let base = two_water_structure(distance_bohr);
        let mut positions = base.positions.clone();
        positions[4].x += 0.25;
        Structure::new(base.elements.clone(), positions).expect("distorted two-water structure")
    }

    #[test]
    fn exact_scf_graph_splits_only_disconnected_waters() {
        {
            let structure = two_water_structure(120.0);
            let basis = BasisSet::new_gfn2(&structure).expect("basis");
            let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
            let geometry =
                build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
            let geometry = geometry.as_problem();
            let blocks =
                exact_scf_ao_blocks(&basis, &geometry.integrals, &geometry.h0_matrix).expect("blocks");
            assert_eq!(blocks.len(), 2);
            assert_eq!(blocks.iter().map(Vec::len).collect::<Vec<_>>(), vec![6, 6]);
        }
        {
            let structure = two_water_structure(4.0);
            let basis = BasisSet::new_gfn2(&structure).expect("basis");
            let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
            let geometry =
                build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
            let geometry = geometry.as_problem();
            let blocks =
                exact_scf_ao_blocks(&basis, &geometry.integrals, &geometry.h0_matrix).expect("blocks");
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0].len(), basis.nao());
        }
    }

    #[test]
    fn block_eigensolver_matches_dense_separated_water_problem() {
        let structure = two_water_structure(120.0);
        let basis = BasisSet::new_gfn2(&structure).expect("basis");
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
        let geometry =
            build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
        let geometry = geometry.as_problem();
        let mut block_solver = ScfBlockEigensolver::from_exact_scf_graph(
            &basis,
            &geometry.integrals,
            &geometry.h0_matrix,
            ScfEigensolver::Sygvd,
        )
        .expect("block solver")
        .expect("separated water blocks");
        let mut dense_solver =
            GeneralizedEigenSolver::with_algorithm(basis.nao(), ScfEigensolver::Sygvd)
                .expect("dense solver");
        dense_solver
            .prepare_overlap(&geometry.integrals.overlap)
            .expect("prepare overlap");

        let mut block_coeff = (*geometry.h0_matrix).clone();
        let mut block_eval = Array1::zeros(basis.nao());
        block_solver
            .solve_into(&mut block_coeff, &mut block_eval)
            .expect("block solve");

        let mut dense_coeff = (*geometry.h0_matrix).clone();
        let mut dense_eval = Array1::zeros(basis.nao());
        dense_solver
            .solve_values_into_prepared_in_place(
                &mut dense_coeff,
                &geometry.integrals.overlap,
                &mut dense_eval,
            )
            .expect("dense solve");

        for idx in 0..basis.nao() {
            assert!((block_eval[idx] - dense_eval[idx]).abs() < 1.0e-11);
        }
        let block_projector = block_coeff.dot(&block_coeff.t());
        let dense_projector = dense_coeff.dot(&dense_coeff.t());
        let projector_delta = (&block_projector - &dense_projector)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            projector_delta < 1.0e-10,
            "projector_delta={projector_delta:e}"
        );
    }

    #[test]
    fn block_eigensolver_validation_rejects_off_block_upper_entries_only() {
        {
            let structure = two_water_structure(120.0);
            let basis = BasisSet::new_gfn2(&structure).expect("basis");
            let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
            let geometry =
                build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
            let geometry = geometry.as_problem();
            let mut block_solver = ScfBlockEigensolver::from_exact_scf_graph(
                &basis,
                &geometry.integrals,
                &geometry.h0_matrix,
                ScfEigensolver::Sygvd,
            )
            .expect("block solver")
            .expect("separated water blocks");
            block_solver.validate_fock_blocks = true;

            let first_second_block_ao = block_solver.blocks[1].indices[0];
            let mut fock = (*geometry.h0_matrix).clone();
            fock[[0, first_second_block_ao]] = 1.0e-6;
            let mut eigenvalues = Array1::zeros(basis.nao());
            let err = block_solver
                .solve_into(&mut fock, &mut eigenvalues)
                .expect_err("off-block entry must be rejected");
            assert!(
                err.to_string().contains("off-block Fock entry"),
                "unexpected error: {err}"
            );
        }
        {
            let structure = two_water_structure(120.0);
            let basis = BasisSet::new_gfn2(&structure).expect("basis");
            let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
            let geometry =
                build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
            let geometry = geometry.as_problem();
            let mut block_solver = ScfBlockEigensolver::from_exact_scf_graph(
                &basis,
                &geometry.integrals,
                &geometry.h0_matrix,
                ScfEigensolver::Sygvd,
            )
            .expect("block solver")
            .expect("separated water blocks");
            block_solver.validate_fock_blocks = true;

            let first_second_block_ao = block_solver.blocks[1].indices[0];
            let mut fock = (*geometry.h0_matrix).clone();
            fock[[first_second_block_ao, 0]] = 1.0;
            let mut eigenvalues = Array1::zeros(basis.nao());
            block_solver
                .solve_into(&mut fock, &mut eigenvalues)
                .expect("lower triangle scratch should not affect upper-triangle solve contract");
        }
    }

    #[test]
    fn block_projector_build_matches_dense_density_and_xmat() {
        let structure = two_water_structure(120.0);
        let basis = BasisSet::new_gfn2(&structure).expect("basis");
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
        let geometry =
            build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
        let geometry = geometry.as_problem();
        let mut block_solver = ScfBlockEigensolver::from_exact_scf_graph(
            &basis,
            &geometry.integrals,
            &geometry.h0_matrix,
            ScfEigensolver::Sygvd,
        )
        .expect("block solver")
        .expect("separated water blocks");
        let mut dense_solver =
            GeneralizedEigenSolver::with_algorithm(basis.nao(), ScfEigensolver::Sygvd)
                .expect("dense solver");
        dense_solver
            .prepare_overlap(&geometry.integrals.overlap)
            .expect("prepare overlap");

        let mut block_coeff = (*geometry.h0_matrix).clone();
        let mut block_eval = Array1::zeros(basis.nao());
        block_solver
            .solve_into(&mut block_coeff, &mut block_eval)
            .expect("block solve");

        let mut dense_coeff = (*geometry.h0_matrix).clone();
        let mut dense_eval = Array1::zeros(basis.nao());
        dense_solver
            .solve_values_into_prepared_in_place(
                &mut dense_coeff,
                &geometry.integrals.overlap,
                &mut dense_eval,
            )
            .expect("dense solve");

        let mut block_wfn = ElectronicState::new(&basis, &structure).expect("block wfn");
        let mut dense_wfn = ElectronicState::new(&basis, &structure).expect("dense wfn");
        for wfn in [&mut block_wfn, &mut dense_wfn] {
            for col in 0..basis.nao() {
                wfn.focc[0][col] = 0.75;
                wfn.focc[1][col] = 0.25;
            }
        }
        block_wfn.coeff[0].assign(&block_coeff);
        block_wfn.emo[0].assign(&block_eval);
        dense_wfn.coeff[0].assign(&dense_coeff);
        dense_wfn.emo[0].assign(&dense_eval);

        block_solver
            .update_wavefunction_density(&mut block_wfn)
            .expect("block density");
        dense_wfn.update_density();
        assert_matrix_close(&block_wfn.density[0], &dense_wfn.density[0], 1.0e-10);

        block_solver
            .update_wavefunction_energy_weighted_density(&mut block_wfn)
            .expect("block xmat");
        dense_wfn.update_energy_weighted_density();
        assert_matrix_close(&block_wfn.xmat[0], &dense_wfn.xmat[0], 1.0e-10);
    }

    #[test]
    fn equivalent_block_symmetrization_averages_only_matching_blocks() {
        {
            let structure = two_water_structure(120.0);
            let basis = BasisSet::new_gfn2(&structure).expect("basis");
            let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
            let geometry =
                build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
            let geometry = geometry.as_problem();
            let block_solver = ScfBlockEigensolver::from_exact_scf_graph(
                &basis,
                &geometry.integrals,
                &geometry.h0_matrix,
                ScfEigensolver::Sygvd,
            )
            .expect("block solver")
            .expect("separated water blocks");
            let (atom_blocks, shell_blocks) = block_solver
                .equivalent_atom_shell_blocks(&basis, &structure)
                .expect("equivalent blocks");

            let mut wfn = ElectronicState::new(&basis, &structure).expect("wfn");
            for (block_idx, atoms) in atom_blocks.iter().enumerate() {
                for (local, &atom) in atoms.iter().enumerate() {
                    wfn.qat[0][atom] = 10.0 * block_idx as f64 + local as f64;
                    for comp in 0..3 {
                        wfn.dpat[0][[comp, atom]] =
                            100.0 * comp as f64 + 10.0 * block_idx as f64 + local as f64;
                    }
                    for comp in 0..6 {
                        wfn.qpat[0][[comp, atom]] =
                            200.0 * comp as f64 + 10.0 * block_idx as f64 + local as f64;
                    }
                }
            }
            for (block_idx, shells) in shell_blocks.iter().enumerate() {
                for (local, &shell) in shells.iter().enumerate() {
                    wfn.qsh[0][shell] = 10.0 * block_idx as f64 + local as f64;
                }
            }

            assert!(block_solver
                .symmetrize_equivalent_block_state(&mut wfn, &basis, &structure)
                .expect("symmetrize"));

            for (local, _) in atom_blocks[0].iter().enumerate() {
                let expected = 5.0 + local as f64;
                for atoms in &atom_blocks {
                    let atom = atoms[local];
                    assert!((wfn.qat[0][atom] - expected).abs() < 1.0e-12);
                    for comp in 0..3 {
                        assert!(
                            (wfn.dpat[0][[comp, atom]] - (100.0 * comp as f64 + expected)).abs()
                                < 1.0e-12
                        );
                    }
                    for comp in 0..6 {
                        assert!(
                            (wfn.qpat[0][[comp, atom]] - (200.0 * comp as f64 + expected)).abs()
                                < 1.0e-12
                        );
                    }
                }
            }
            for (local, _) in shell_blocks[0].iter().enumerate() {
                let expected = 5.0 + local as f64;
                for shells in &shell_blocks {
                    assert!((wfn.qsh[0][shells[local]] - expected).abs() < 1.0e-12);
                }
            }
        }
        {
            let structure = distorted_second_water_structure(120.0);
            let basis = BasisSet::new_gfn2(&structure).expect("basis");
            let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
            let geometry =
                build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
            let geometry = geometry.as_problem();
            let block_solver = ScfBlockEigensolver::from_exact_scf_graph(
                &basis,
                &geometry.integrals,
                &geometry.h0_matrix,
                ScfEigensolver::Sygvd,
            )
            .expect("block solver")
            .expect("separated water blocks");
            let mut wfn = ElectronicState::new(&basis, &structure).expect("wfn");

            assert!(block_solver
                .equivalent_atom_shell_blocks(&basis, &structure)
                .is_none());
            assert!(!block_solver
                .symmetrize_equivalent_block_state(&mut wfn, &basis, &structure)
                .expect("symmetrize"));
        }
    }

    #[test]
    fn submatrix_solver_matches_dense_density_for_separated_waters() {
        let structure = two_water_structure(120.0);
        let basis = BasisSet::new_gfn2(&structure).expect("basis");
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).expect("h0");
        let geometry =
            build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).expect("geometry");
        let geometry = geometry.as_problem();

        // Partition each atom into its own 1-atom core and use 2 halo hops on
        // the overlap graph (which spans each 3-atom water molecule without
        // coupling the two separated waters).
        let core_partitions: Vec<Vec<usize>> = (0..structure.natoms).map(|a| vec![a]).collect();
        let mut sub_solver = ScfSubmatrixSolver::from_core_atom_partitions(
            &basis,
            &geometry.integrals,
            &core_partitions,
            2,
            ScfEigensolver::Sygvd,
        )
        .expect("submatrix solver");
        assert_eq!(sub_solver.subproblem_count(), 6);
        assert_eq!(sub_solver.max_submatrix_size(), 6);

        let mut sub_density = Array2::zeros((basis.nao(), basis.nao()));
        let kt = 1.0e-3;
        let nel = 16.0;
        sub_solver
            .solve_density_into(&geometry.h0_matrix, nel, kt, 2.0, &mut sub_density)
            .expect("submatrix density");

        // Compare against exact block solver density at the same Fermi occupation.
        let mut dense_solver =
            GeneralizedEigenSolver::with_algorithm(basis.nao(), ScfEigensolver::Sygvd)
                .expect("dense solver");
        dense_solver
            .prepare_overlap(&geometry.integrals.overlap)
            .expect("prepare overlap");
        let mut dense_coeff = (*geometry.h0_matrix).clone();
        let mut dense_eval = Array1::zeros(basis.nao());
        dense_solver
            .solve_values_into_prepared_in_place(
                &mut dense_coeff,
                &geometry.integrals.overlap,
                &mut dense_eval,
            )
            .expect("dense solve");
        let levels: Vec<(f64, f64)> = dense_eval.iter().map(|&e| (e, 1.0)).collect();
        let fermi = solve_weighted_fermi_level(&levels, nel, kt, 2.0);
        let mut dense_wfn = ElectronicState::new(&basis, &structure).expect("dense wfn");
        dense_wfn.coeff[0].assign(&dense_coeff);
        for (col, &eps) in dense_eval.iter().enumerate() {
            dense_wfn.focc[0][col] = 2.0 * fermi_occupation(eps, fermi, kt);
        }
        dense_wfn.update_density();

        assert_matrix_close(&sub_density, &dense_wfn.density[0], 1.0e-10);
    }

    fn assert_matrix_close(actual: &Array2<f64>, expected: &Array2<f64>, tolerance: f64) {
        assert_eq!(actual.dim(), expected.dim());
        let max_abs = (actual - expected)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_abs <= tolerance,
            "max_abs={max_abs:e} tolerance={tolerance:e}"
        );
    }
}

