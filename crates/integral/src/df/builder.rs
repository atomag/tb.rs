use super::replay::RiReplayCache;
use super::topology::{RiStreamingTopology, RI_TOPOLOGY_MASK_BITS};
use super::{
    claim_row, replay_builder_identity, unit_s, Bra3cFill, DensityFittingPassDiagnostics,
    DensityFittingScreeningStats, Eri3cBuilder, OccupiedRijTransform, PackedBra3cFill,
    PackedPairRow,
};
use crate::integrals::{
    canonical_shell_pairs, effective_coeffs, quartet_into_scratch, quartet_into_scratch_pair_store,
    Engine, QuartetScratch,
};
use crate::shell::{Basis, Shell};
use crate::spherical::shell_transform;
use crate::IntegralError;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::ops::Range;
use std::sync::OnceLock;

impl<'b> Eri3cBuilder<'b> {
    /// Build a plan for `(ij|P)` over `main` × `aux` with the default
    /// [`Engine::Auto`] dispatch.
    #[must_use]
    pub fn new(main: &'b Basis, aux: &'b Basis) -> Self {
        Self::with_engine(main, aux, Engine::Auto)
    }

    /// Build a plan that forces a specific [`Engine`] (or [`Engine::Auto`]).
    #[must_use]
    pub fn with_engine(main: &'b Basis, aux: &'b Basis, engine: Engine) -> Self {
        let shells = main.shells();
        let aux_shells = aux.shells();
        let replay_identity = replay_builder_identity(shells, aux_shells, engine);
        let mut aux_cart_offs = Vec::with_capacity(aux_shells.len());
        let mut naux_cart = 0usize;
        for shell in aux_shells {
            aux_cart_offs.push(naux_cart);
            naux_cart = naux_cart.saturating_add(shell.n_cart());
        }
        let aux_eff = aux_shells.iter().map(effective_coeffs).collect::<Vec<_>>();
        let dummies = aux_shells
            .iter()
            .map(|shell| unit_s(shell.center()))
            .collect::<Vec<_>>();
        Eri3cBuilder {
            main: shells,
            aux: aux_shells,
            engine,
            offs: main.offsets(),
            nfunc: shells.iter().map(Shell::n_func).collect(),
            nao: main.nao(),
            aux_offs: aux.offsets(),
            naux: aux.nao(),
            aux_cart_offs,
            naux_cart,
            eff: shells.iter().map(effective_coeffs).collect(),
            aux_eff,
            c2s: shells.iter().map(shell_transform).collect(),
            aux_c2s: aux_shells.iter().map(shell_transform).collect(),
            dummies,
            pairs: canonical_shell_pairs(shells.len()),
            aux_dummy_pair_data: OnceLock::new(),
            replay_identity,
        }
    }

    /// The canonical bra shell-pairs `(i, j)` with `i ≥ j`, in build order —
    /// the **external parallel grain**, aligned index-for-index with the tasks
    /// returned by [`Eri3cBuilder::partition`].
    #[must_use]
    pub fn bra_pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    /// Stream the three-center integrals once and contract their second AO
    /// index with the occupied coefficients.
    ///
    /// `occupied` is row-major `[nao,nocc]`.  Canonical off-diagonal shell
    /// pairs update both AO orderings from the one evaluated shell triple;
    /// diagonal shell pairs already contain every `(mu,nu)` ordering in their
    /// rectangular block.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] when `occupied` does not
    /// have the requested `[nao,nocc]` shape.
    pub fn transform_occupied(
        &self,
        occupied: &[f64],
        nocc: usize,
    ) -> Result<OccupiedRijTransform, IntegralError> {
        let expected = self.nao.saturating_mul(nocc);
        if occupied.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: occupied.len(),
            });
        }

        let mut values = vec![0.0; self.naux.saturating_mul(expected)];
        let mut scratch = QuartetScratch::default();
        for &(i, j) in &self.pairs {
            let (si, sj) = (&self.main[i], &self.main[j]);
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let (oi, oj) = (self.offs[i], self.offs[j]);
            for (p, sp) in self.aux.iter().enumerate() {
                let len = quartet_into_scratch(
                    &mut scratch,
                    self.engine,
                    [si, sj, sp, &self.dummies[p]],
                    [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
                    [
                        self.c2s[i].as_deref(),
                        self.c2s[j].as_deref(),
                        self.aux_c2s[p].as_deref(),
                        None,
                    ],
                );
                let np = sp.n_func();
                debug_assert_eq!(len, ni * nj * np);
                let op = self.aux_offs[p];
                let block = &scratch.block[..len];
                for a in 0..ni {
                    let mu = oi + a;
                    for b in 0..nj {
                        let nu = oj + b;
                        for c in 0..np {
                            let integral = block[(a * nj + b) * np + c];
                            let aux = op + c;
                            let target = (aux * self.nao + mu) * nocc;
                            let source = nu * nocc;
                            for occ in 0..nocc {
                                values[target + occ] += integral * occupied[source + occ];
                            }
                            if i != j {
                                let target = (aux * self.nao + nu) * nocc;
                                let source = mu * nocc;
                                for occ in 0..nocc {
                                    values[target + occ] += integral * occupied[source + occ];
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(OccupiedRijTransform {
            values,
            nao: self.nao,
            naux: self.naux,
            nocc,
        })
    }

    /// Length of the dense output buffer, `nao² · naux`. Allocate
    /// `vec![0.0; output_len()]` before [`Eri3cBuilder::partition`].
    #[must_use]
    pub fn output_len(&self) -> usize {
        self.nao * self.nao * self.naux
    }

    /// Length of the lower-triangular AO-pair tensor, `nao(nao+1)/2 · naux`.
    #[must_use]
    pub fn packed_len(&self) -> usize {
        self.nao * (self.nao + 1) / 2 * self.naux
    }

    fn partition_packed<'o>(&self, out: &'o mut [f64]) -> Vec<PackedBra3cFill<'o>> {
        assert_eq!(
            out.len(),
            self.packed_len(),
            "packed 3c output buffer must contain {} elements",
            self.packed_len()
        );
        let pair_count = self.nao * (self.nao + 1) / 2;
        let mut slabs = out
            .chunks_exact_mut(self.naux)
            .map(Some)
            .collect::<Vec<_>>();
        debug_assert_eq!(slabs.len(), pair_count);

        let mut tasks = Vec::with_capacity(self.pairs.len());
        for &(i, j) in &self.pairs {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let (oi, oj) = (self.offs[i], self.offs[j]);
            let mut rows = Vec::with_capacity(if i == j { ni * (ni + 1) / 2 } else { ni * nj });
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let row = oi + a;
                    let col = oj + b;
                    debug_assert!(row >= col);
                    rows.push(claim_row(&mut slabs, row * (row + 1) / 2 + col));
                }
            }
            tasks.push(PackedBra3cFill { bra: (i, j), rows });
        }
        debug_assert!(slabs.iter().all(Option::is_none));
        tasks
    }

    /// Partition a freshly-zeroed `nao²·naux` output buffer into one
    /// [`Bra3cFill`] task per canonical bra-pair (aligned with
    /// [`Eri3cBuilder::bra_pairs`]). Each task borrows **only** the `(μ, ν)`
    /// row slabs it owns; the borrows are mutually disjoint, so the tasks may
    /// be filled concurrently into the same buffer.
    ///
    /// # Panics
    /// If `out.len() != output_len()`.
    #[must_use]
    pub fn partition<'o>(&self, out: &'o mut [f64]) -> Vec<Bra3cFill<'o>> {
        let nao = self.nao;
        assert_eq!(
            out.len(),
            nao * nao * self.naux,
            "3c output buffer must be nao²·naux = {} elements",
            nao * nao * self.naux
        );

        // One mutable slab of naux elements per (μ, ν) AO row, row = μ·nao + ν.
        let mut slabs: Vec<Option<&'o mut [f64]>> =
            out.chunks_exact_mut(self.naux).map(Some).collect();
        debug_assert_eq!(slabs.len(), nao * nao);

        let mut tasks = Vec::with_capacity(self.pairs.len());
        for &(i, j) in &self.pairs {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let (oi, oj) = (self.offs[i], self.offs[j]);

            // (i, j) band: rows (μ∈i, ν∈j), row-major (a, b).
            let mut ij_band = Vec::with_capacity(ni * nj);
            for a in 0..ni {
                for b in 0..nj {
                    ij_band.push(claim_row(&mut slabs, (oi + a) * nao + (oj + b)));
                }
            }

            // (j, i) band: rows (μ∈j, ν∈i), row-major (b, a). Empty when i == j.
            let mut ji_band = Vec::new();
            if i != j {
                ji_band.reserve(nj * ni);
                for b in 0..nj {
                    for a in 0..ni {
                        ji_band.push(claim_row(&mut slabs, (oj + b) * nao + (oi + a)));
                    }
                }
            }

            tasks.push(Bra3cFill {
                bra: (i, j),
                ij_band,
                ji_band,
            });
        }

        debug_assert!(
            slabs.iter().all(Option::is_none),
            "partition left {} output rows unclaimed",
            slabs.iter().filter(|s| s.is_some()).count()
        );

        tasks
    }

    /// Fill the auxiliary-major, packed-pair three-centre tensor
    /// `b[P · npair + pair]` in binary32 — the exact layout the device RI-J
    /// matvecs (`rij_density_to_aux` / `rij_aux_to_j`) bind.
    ///
    /// The auxiliary index is the outer one, so every auxiliary shell owns a
    /// contiguous `n_func · npair` span of `out`. The work is partitioned on
    /// that boundary, which makes the concurrent writes disjoint without any
    /// interior mutability.
    ///
    /// `pair_bounds` are the main-basis Schwarz pair bounds packed over shells
    /// `i ≥ j` as `i(i+1)/2 + j`, `aux_bounds` one bound per auxiliary shell;
    /// a `(ij|P)` shell block whose product bound is below `tau` is left at
    /// zero, the same Cauchy-Schwarz screening the streamed RI-J route applies.
    ///
    /// # Panics
    /// If `out.len() != naux · nao(nao+1)/2`, or a bound slice is short.
    pub fn fill_auxiliary_major_f32(
        &self,
        out: &mut [f32],
        pair_bounds: &[f64],
        aux_bounds: &[f64],
        tau: f64,
    ) {
        let npair = self.nao * (self.nao + 1) / 2;
        let nsh = self.main.len();
        assert_eq!(
            pair_bounds.len(),
            nsh * (nsh + 1) / 2,
            "one Schwarz bound per shell pair"
        );
        assert_eq!(
            aux_bounds.len(),
            self.aux.len(),
            "one Schwarz bound per auxiliary shell"
        );
        assert_eq!(
            out.len(),
            self.naux * npair,
            "auxiliary-major 3c buffer must be naux·npair = {} elements",
            self.naux * npair
        );

        let bra_pair_data = self
            .pairs
            .iter()
            .map(|&(i, j)| self.shell_pair_data(i, j))
            .collect::<Vec<_>>();
        let mut remaining = out;
        let mut shells = Vec::with_capacity(self.aux.len());
        for (p, shell) in self.aux.iter().enumerate() {
            let (head, tail) = remaining.split_at_mut(shell.n_func() * npair);
            shells.push((p, head));
            remaining = tail;
        }
        debug_assert!(remaining.is_empty());

        shells.into_par_iter().for_each(|(p, block)| {
            let sp = &self.aux[p];
            let np = sp.n_func();
            let mut scratch = QuartetScratch::default();
            for (pair_index, &(i, j)) in self.pairs.iter().enumerate() {
                if pair_bounds[i * (i + 1) / 2 + j] * aux_bounds[p] < tau {
                    continue;
                }
                let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
                let (oi, oj) = (self.offs[i], self.offs[j]);
                let len = self.evaluate_shell_triple_with_pairs(
                    &mut scratch,
                    i,
                    j,
                    p,
                    &bra_pair_data[pair_index],
                );
                debug_assert_eq!(len, ni * nj * np);
                let values = &scratch.block[..len];
                for a in 0..ni {
                    let b_end = if i == j { a + 1 } else { nj };
                    for b in 0..b_end {
                        let row = oi + a;
                        let column = oj + b;
                        let pair = row * (row + 1) / 2 + column;
                        let source = (a * nj + b) * np;
                        for column_index in 0..np {
                            block[column_index * npair + pair] =
                                values[source + column_index] as f32;
                        }
                    }
                }
            }
        });
    }

    /// Fill one bra-pair's owned rows: evaluate `(ij|P)` once per aux shell and
    /// write the block into the `(i, j)` band and (when `i ≠ j`) the bra-swapped
    /// `(j, i)` band. Writes touch only `task`'s rows, so this may run
    /// concurrently with [`Eri3cBuilder::fill`] on every *other* task.
    pub fn fill(&self, task: &mut Bra3cFill<'_>) {
        self.fill_filtered(task, |_| true);
    }

    /// Generate a packed AO-pair interval directly into destination storage.
    /// Layout is `[local_pair, auxiliary]`, binary64, without screening.
    /// No complete three-centre tensor is constructed. Shell triples that
    /// intersect a shard boundary may be evaluated by both owners.
    pub fn fill_pair_range(
        &self,
        pairs: Range<usize>,
        out: &mut [f64],
    ) -> Result<(), IntegralError> {
        let npair = self.packed_pair_count();
        if pairs.start > pairs.end || pairs.end > npair {
            return Err(IntegralError::GammaLengthMismatch {
                expected: npair,
                got: pairs.end,
            });
        }
        let expected =
            pairs
                .len()
                .checked_mul(self.naux)
                .ok_or(IntegralError::CoulombS8SizeOverflow {
                    what: "RI pair shard",
                    value: pairs.len(),
                })?;
        if out.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: out.len(),
            });
        }
        out.fill(0.0);
        if pairs.is_empty() {
            return Ok(());
        }
        // A contiguous packed interval spans a contiguous range of outer shells.
        let triangle = |n: usize| n * (n + 1) / 2;
        let first = self.offs.partition_point(|&o| triangle(o) <= pairs.start) - 1;
        let end = self.offs.partition_point(|&o| triangle(o) < pairs.end);
        let mut scratch = QuartetScratch::default();
        for &(i, j) in &self.pairs[triangle(first)..triangle(end)] {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let (oi, oj) = (self.offs[i], self.offs[j]);
            let intersects = (0..ni).any(|a| {
                let mu = oi + a;
                let first = mu * (mu + 1) / 2 + oj;
                let count = if i == j { a + 1 } else { nj };
                first < pairs.end && first + count > pairs.start
            });
            if !intersects {
                continue;
            }
            for (p, sp) in self.aux.iter().enumerate() {
                let len = quartet_into_scratch(
                    &mut scratch,
                    self.engine,
                    [&self.main[i], &self.main[j], sp, &self.dummies[p]],
                    [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
                    [
                        self.c2s[i].as_deref(),
                        self.c2s[j].as_deref(),
                        self.aux_c2s[p].as_deref(),
                        None,
                    ],
                );
                let np = sp.n_func();
                let op = self.aux_offs[p];
                let block = &scratch.block[..len];
                for a in 0..ni {
                    let mu = oi + a;
                    let b_end = if i == j { a + 1 } else { nj };
                    for b in 0..b_end {
                        let pair = mu * (mu + 1) / 2 + oj + b;
                        if !pairs.contains(&pair) {
                            continue;
                        }
                        let dest = (pair - pairs.start) * self.naux + op;
                        let src = (a * nj + b) * np;
                        out[dest..dest + np].copy_from_slice(&block[src..src + np]);
                    }
                }
            }
        }
        Ok(())
    }

    fn fill_packed(&self, task: &mut PackedBra3cFill<'_>) {
        let (i, j) = task.bra;
        let (si, sj) = (&self.main[i], &self.main[j]);
        let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
        let mut scratch = QuartetScratch::default();
        for (p, sp) in self.aux.iter().enumerate() {
            let len = quartet_into_scratch(
                &mut scratch,
                self.engine,
                [si, sj, sp, &self.dummies[p]],
                [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
                [
                    self.c2s[i].as_deref(),
                    self.c2s[j].as_deref(),
                    self.aux_c2s[p].as_deref(),
                    None,
                ],
            );
            let np = sp.n_func();
            debug_assert_eq!(len, ni * nj * np);
            let op = self.aux_offs[p];
            let block = &scratch.block[..len];
            let mut pair = 0;
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let start = (a * nj + b) * np;
                    task.rows[pair][op..op + np].copy_from_slice(&block[start..start + np]);
                    pair += 1;
                }
            }
            debug_assert_eq!(pair, task.rows.len());
        }
    }

    /// Like [`Eri3cBuilder::fill`] but evaluates only the aux shells `p` for
    /// which `keep(p)` is true, skipping the rest entirely — the hook for
    /// per-aux-shell Schwarz screening (`Q[ij]·QP[p] < τ`) *inside* a bra-pair
    /// task. Skipped shells' output slots are left untouched, i.e. zero in the
    /// freshly-zeroed buffer [`Eri3cBuilder::partition`] requires.
    ///
    /// With `keep = |_| true` this is the identical code path to
    /// [`Eri3cBuilder::fill`] (bitwise-equal output).
    pub fn fill_filtered(&self, task: &mut Bra3cFill<'_>, keep: impl Fn(usize) -> bool) {
        let (i, j) = task.bra;
        let (si, sj) = (&self.main[i], &self.main[j]);
        let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
        let mut scratch = QuartetScratch::default();
        for (p, sp) in self.aux.iter().enumerate() {
            if !keep(p) {
                continue;
            }
            let len = quartet_into_scratch(
                &mut scratch,
                self.engine,
                [si, sj, sp, &self.dummies[p]],
                [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
                [
                    self.c2s[i].as_deref(),
                    self.c2s[j].as_deref(),
                    self.aux_c2s[p].as_deref(),
                    None,
                ],
            );
            let np = sp.n_func();
            debug_assert_eq!(len, ni * nj * np);
            let op = self.aux_offs[p];
            let block = &scratch.block[..len];
            for a in 0..ni {
                for b in 0..nj {
                    let row = &block[(a * nj + b) * np..(a * nj + b + 1) * np];
                    task.ij_band[a * nj + b][op..op + np].copy_from_slice(row);
                    if i != j {
                        task.ji_band[b * ni + a][op..op + np].copy_from_slice(row);
                    }
                }
            }
        }
    }

    /// Contract the 3-center tensor with a row-major AO density without
    /// materializing the dense `nao²·naux` tensor.
    ///
    /// Returns `rhs[P] = Σ_μν density[μν] (μν|P)`, length `naux`.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `density.len() != nao²`.
    pub fn contract_density(&self, density: &[f64]) -> Result<Vec<f64>, IntegralError> {
        let expected = self.nao * self.nao;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }

        let mut rhs = vec![0.0; self.naux];
        let mut scratch = QuartetScratch::default();
        for &(i, j) in &self.pairs {
            let (si, sj) = (&self.main[i], &self.main[j]);
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let (oi, oj) = (self.offs[i], self.offs[j]);
            for (p, sp) in self.aux.iter().enumerate() {
                let len = quartet_into_scratch(
                    &mut scratch,
                    self.engine,
                    [si, sj, sp, &self.dummies[p]],
                    [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
                    [
                        self.c2s[i].as_deref(),
                        self.c2s[j].as_deref(),
                        self.aux_c2s[p].as_deref(),
                        None,
                    ],
                );
                let np = sp.n_func();
                debug_assert_eq!(len, ni * nj * np);
                let op = self.aux_offs[p];
                let block = &scratch.block[..len];
                for a in 0..ni {
                    for b in 0..nj {
                        let values = &block[(a * nj + b) * np..(a * nj + b + 1) * np];
                        let scale_ij = density[(oi + a) * self.nao + (oj + b)];
                        if scale_ij != 0.0 {
                            for c in 0..np {
                                rhs[op + c] += scale_ij * values[c];
                            }
                        }
                        if i != j {
                            let scale_ji = density[(oj + b) * self.nao + (oi + a)];
                            if scale_ji != 0.0 {
                                for c in 0..np {
                                    rhs[op + c] += scale_ji * values[c];
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(rhs)
    }

    /// Like [`Eri3cBuilder::contract_density`], but skips 3-center shell triples
    /// whose Schwarz bound `Q[i,j] * QP[p]` is below `tau`.
    ///
    /// `schwarz_bounds` must be the row-major `n_main_shell²` array from
    /// [`Basis::schwarz_bounds`]. `aux_schwarz_bounds` must be the per-aux-shell
    /// array from [`Basis::schwarz_aux_bounds`].
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`,
    /// `schwarz_bounds.len() != n_main_shell²`, or
    /// `aux_schwarz_bounds.len() != n_aux_shell`.
    pub fn contract_density_screened(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, DensityFittingScreeningStats), IntegralError> {
        self.contract_density_screened_range(
            density,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            0..self.pairs.len(),
        )
    }

    /// Range-limited variant of [`Eri3cBuilder::contract_density_screened`].
    ///
    /// `task_range` indexes [`Eri3cBuilder::bra_pairs`]. The returned RHS is a
    /// partial auxiliary vector for that bra-pair range; callers can run disjoint
    /// ranges concurrently and reduce them by addition.
    ///
    /// # Panics
    /// Panics if `task_range` is not within `0..self.bra_pairs().len()`.
    pub fn contract_density_screened_range(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        task_range: Range<usize>,
    ) -> Result<(Vec<f64>, DensityFittingScreeningStats), IntegralError> {
        let expected = self.nao * self.nao;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;
        assert!(
            task_range.start <= task_range.end && task_range.end <= self.pairs.len(),
            "screened 3-center task range {:?} is outside 0..{}",
            task_range,
            self.pairs.len()
        );

        let mut rhs = vec![0.0; self.naux];
        let mut stats = DensityFittingScreeningStats {
            shell_triples_total: 0,
            shell_triples_skipped: 0,
            tau,
        };
        let nsh = self.main.len();
        let mut scratch = QuartetScratch::default();
        for &(i, j) in &self.pairs[task_range] {
            let (si, sj) = (&self.main[i], &self.main[j]);
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let (oi, oj) = (self.offs[i], self.offs[j]);
            let qij = schwarz_bounds[i * nsh + j];
            for (p, sp) in self.aux.iter().enumerate() {
                stats.shell_triples_total += 1;
                if qij * aux_schwarz_bounds[p] < tau {
                    stats.shell_triples_skipped += 1;
                    continue;
                }
                let len = quartet_into_scratch(
                    &mut scratch,
                    self.engine,
                    [si, sj, sp, &self.dummies[p]],
                    [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
                    [
                        self.c2s[i].as_deref(),
                        self.c2s[j].as_deref(),
                        self.aux_c2s[p].as_deref(),
                        None,
                    ],
                );
                let np = sp.n_func();
                debug_assert_eq!(len, ni * nj * np);
                let op = self.aux_offs[p];
                let block = &scratch.block[..len];
                for a in 0..ni {
                    for b in 0..nj {
                        let values = &block[(a * nj + b) * np..(a * nj + b + 1) * np];
                        let scale_ij = density[(oi + a) * self.nao + (oj + b)];
                        if scale_ij != 0.0 {
                            for c in 0..np {
                                rhs[op + c] += scale_ij * values[c];
                            }
                        }
                        if i != j {
                            let scale_ji = density[(oj + b) * self.nao + (oi + a)];
                            if scale_ji != 0.0 {
                                for c in 0..np {
                                    rhs[op + c] += scale_ji * values[c];
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok((rhs, stats))
    }

    /// Project auxiliary coefficients back to a row-major AO Coulomb-like
    /// matrix without materializing the dense `nao²·naux` tensor.
    ///
    /// Returns `out[μν] = Σ_P (μν|P) coefficients[P]`, length `nao²`.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `coefficients.len() != naux`.
    pub fn project_coefficients(&self, coefficients: &[f64]) -> Result<Vec<f64>, IntegralError> {
        if coefficients.len() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: coefficients.len(),
            });
        }

        let mut out = vec![0.0; self.nao * self.nao];
        let mut scratch = QuartetScratch::default();
        for &(i, j) in &self.pairs {
            let (si, sj) = (&self.main[i], &self.main[j]);
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let (oi, oj) = (self.offs[i], self.offs[j]);
            for (p, sp) in self.aux.iter().enumerate() {
                let len = quartet_into_scratch(
                    &mut scratch,
                    self.engine,
                    [si, sj, sp, &self.dummies[p]],
                    [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
                    [
                        self.c2s[i].as_deref(),
                        self.c2s[j].as_deref(),
                        self.aux_c2s[p].as_deref(),
                        None,
                    ],
                );
                let np = sp.n_func();
                debug_assert_eq!(len, ni * nj * np);
                let op = self.aux_offs[p];
                let block = &scratch.block[..len];
                let coeff = &coefficients[op..op + np];
                for a in 0..ni {
                    for b in 0..nj {
                        let values = &block[(a * nj + b) * np..(a * nj + b + 1) * np];
                        let mut projected = 0.0;
                        for c in 0..np {
                            projected += values[c] * coeff[c];
                        }
                        out[(oi + a) * self.nao + (oj + b)] += projected;
                        if i != j {
                            out[(oj + b) * self.nao + (oi + a)] += projected;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Like [`Eri3cBuilder::project_coefficients`], but skips 3-center shell
    /// triples whose Schwarz bound `Q[i,j] * QP[p]` is below `tau`.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `coefficients.len() != naux`, `schwarz_bounds.len() != n_main_shell²`, or
    /// `aux_schwarz_bounds.len() != n_aux_shell`.
    pub fn project_coefficients_screened(
        &self,
        coefficients: &[f64],
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, DensityFittingScreeningStats), IntegralError> {
        self.project_coefficients_screened_range(
            coefficients,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            0..self.pairs.len(),
        )
    }

    /// Range-limited variant of [`Eri3cBuilder::project_coefficients_screened`].
    ///
    /// `task_range` indexes [`Eri3cBuilder::bra_pairs`]. The returned AO matrix
    /// contains only rows owned by that bra-pair range; callers can run disjoint
    /// ranges concurrently and reduce them by addition.
    ///
    /// # Panics
    /// Panics if `task_range` is not within `0..self.bra_pairs().len()`.
    pub fn project_coefficients_screened_range(
        &self,
        coefficients: &[f64],
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        task_range: Range<usize>,
    ) -> Result<(Vec<f64>, DensityFittingScreeningStats), IntegralError> {
        if coefficients.len() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: coefficients.len(),
            });
        }
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;
        assert!(
            task_range.start <= task_range.end && task_range.end <= self.pairs.len(),
            "screened 3-center task range {:?} is outside 0..{}",
            task_range,
            self.pairs.len()
        );

        let mut out = vec![0.0; self.nao * self.nao];
        let mut stats = DensityFittingScreeningStats {
            shell_triples_total: 0,
            shell_triples_skipped: 0,
            tau,
        };
        let nsh = self.main.len();
        let mut scratch = QuartetScratch::default();
        for &(i, j) in &self.pairs[task_range] {
            let (si, sj) = (&self.main[i], &self.main[j]);
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let (oi, oj) = (self.offs[i], self.offs[j]);
            let qij = schwarz_bounds[i * nsh + j];
            for (p, sp) in self.aux.iter().enumerate() {
                stats.shell_triples_total += 1;
                if qij * aux_schwarz_bounds[p] < tau {
                    stats.shell_triples_skipped += 1;
                    continue;
                }
                let len = quartet_into_scratch(
                    &mut scratch,
                    self.engine,
                    [si, sj, sp, &self.dummies[p]],
                    [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
                    [
                        self.c2s[i].as_deref(),
                        self.c2s[j].as_deref(),
                        self.aux_c2s[p].as_deref(),
                        None,
                    ],
                );
                let np = sp.n_func();
                debug_assert_eq!(len, ni * nj * np);
                let op = self.aux_offs[p];
                let block = &scratch.block[..len];
                let coeff = &coefficients[op..op + np];
                for a in 0..ni {
                    for b in 0..nj {
                        let values = &block[(a * nj + b) * np..(a * nj + b + 1) * np];
                        let mut projected = 0.0;
                        for c in 0..np {
                            projected += values[c] * coeff[c];
                        }
                        out[(oi + a) * self.nao + (oj + b)] += projected;
                        if i != j {
                            out[(oj + b) * self.nao + (oi + a)] += projected;
                        }
                    }
                }
            }
        }
        Ok((out, stats))
    }

    #[inline]
    pub(super) fn packed_pair_count(&self) -> usize {
        self.nao * (self.nao + 1) / 2
    }

    #[inline]
    pub(super) fn packed_pair_batch_capacity(&self, byte_budget: usize) -> usize {
        let row_bytes = self.naux.saturating_mul(std::mem::size_of::<f64>());
        if row_bytes == 0 {
            0
        } else {
            self.packed_pair_count().min(byte_budget / row_bytes)
        }
    }

    #[inline]
    pub(super) fn packed_pair_index(&self, i: usize, j: usize, a: usize, b: usize) -> usize {
        let row = self.offs[i] + a;
        let col = self.offs[j] + b;
        debug_assert!(row >= col);
        row * (row + 1) / 2 + col
    }

    pub(super) fn packed_density_shell_pair_maxima(
        &self,
        packed_density: &[f64],
        nset: usize,
    ) -> Vec<f64> {
        let mut maxima = vec![0.0_f64; self.pairs.len()];
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let packed_pair = self.packed_pair_index(i, j, a, b);
                    for &value in &packed_density[packed_pair * nset..packed_pair * nset + nset] {
                        maxima[pair_task] = maxima[pair_task].max(value.abs());
                    }
                }
            }
        }
        maxima
    }

    pub(super) fn aux_shell_maxima(&self, coefficients: &[f64], nset: usize) -> Vec<f64> {
        self.aux
            .iter()
            .enumerate()
            .map(|(p, shell)| {
                let start = self.aux_offs[p] * nset;
                let end = (self.aux_offs[p] + shell.n_func()) * nset;
                coefficients[start..end]
                    .iter()
                    .fold(0.0_f64, |maximum, value| maximum.max(value.abs()))
            })
            .collect()
    }

    pub(super) fn for_each_packed_batch(
        &self,
        topology: &RiStreamingTopology,
        pair_batch_capacity: usize,
        diagnostics: &mut DensityFittingPassDiagnostics,
        mut keep: impl FnMut(usize, usize, f64) -> bool,
        mut consume: impl FnMut(&[PackedPairRow], &[f64]),
    ) {
        debug_assert!(pair_batch_capacity > 0);
        let mut rows = Vec::with_capacity(pair_batch_capacity);
        let mut integrals = vec![0.0; pair_batch_capacity.saturating_mul(self.naux)];
        let mut scratch = QuartetScratch::default();

        for &(i, j) in &self.pairs {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let shell_pair_rows = if i == j {
                ni.saturating_mul(ni + 1) / 2
            } else {
                ni.saturating_mul(nj)
            };
            if shell_pair_rows <= pair_batch_capacity
                && !rows.is_empty()
                && rows.len().saturating_add(shell_pair_rows) > pair_batch_capacity
            {
                self.evaluate_packed_batch(
                    topology,
                    &rows,
                    &mut integrals,
                    &mut scratch,
                    diagnostics,
                    &mut keep,
                    &mut consume,
                );
                rows.clear();
            }
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    rows.push(PackedPairRow {
                        packed_pair: self.packed_pair_index(i, j, a, b),
                        i,
                        j,
                        a,
                        b,
                    });
                    if rows.len() == pair_batch_capacity {
                        self.evaluate_packed_batch(
                            topology,
                            &rows,
                            &mut integrals,
                            &mut scratch,
                            diagnostics,
                            &mut keep,
                            &mut consume,
                        );
                        rows.clear();
                    }
                }
            }
        }
        if !rows.is_empty() {
            self.evaluate_packed_batch(
                topology,
                &rows,
                &mut integrals,
                &mut scratch,
                diagnostics,
                &mut keep,
                &mut consume,
            );
        }
    }

    fn evaluate_packed_batch(
        &self,
        topology: &RiStreamingTopology,
        rows: &[PackedPairRow],
        integrals: &mut [f64],
        scratch: &mut QuartetScratch,
        diagnostics: &mut DensityFittingPassDiagnostics,
        keep: &mut impl FnMut(usize, usize, f64) -> bool,
        consume: &mut impl FnMut(&[PackedPairRow], &[f64]),
    ) {
        let active_len = rows.len() * self.naux;
        let integrals = &mut integrals[..active_len];
        integrals.fill(0.0);
        diagnostics.batches += 1;
        diagnostics.max_batch_pairs = diagnostics.max_batch_pairs.max(rows.len());
        diagnostics.max_batch_bytes = diagnostics
            .max_batch_bytes
            .max(active_len.saturating_mul(std::mem::size_of::<f64>()));

        let mut begin = 0;
        while begin < rows.len() {
            let i = rows[begin].i;
            let j = rows[begin].j;
            let mut end = begin + 1;
            while end < rows.len() && rows[end].i == i && rows[end].j == j {
                end += 1;
            }
            let nj = self.nfunc[j];
            let pair_task = i * (i + 1) / 2 + j;
            let reverse_bra = self.main[j].l() > self.main[i].l();
            let (bra_i, bra_j) = if reverse_bra { (j, i) } else { (i, j) };
            let count_diagnostics = rows[begin].a == 0 && rows[begin].b == 0;
            if count_diagnostics {
                diagnostics.blocks_skipped += self.aux.len() - topology.pair_admitted(pair_task);
            }
            for p in topology.pair_auxiliary_shells(pair_task) {
                let admitted = keep(pair_task, p, topology.q_product(i, j, p));
                if count_diagnostics {
                    if admitted {
                        diagnostics.blocks_evaluated += 1;
                    } else {
                        diagnostics.blocks_skipped += 1;
                    }
                }
                if !admitted {
                    continue;
                }
                let sp = &self.aux[p];
                let len = quartet_into_scratch_pair_store(
                    scratch,
                    self.engine,
                    [
                        &self.main[bra_i],
                        &self.main[bra_j],
                        &self.aux[p],
                        &self.dummies[p],
                    ],
                    [&self.eff[bra_i], &self.eff[bra_j], &self.aux_eff[p], &[1.0]],
                    [
                        self.c2s[bra_i].as_deref(),
                        self.c2s[bra_j].as_deref(),
                        self.aux_c2s[p].as_deref(),
                        None,
                    ],
                    &topology.primitive_pairs.orbital,
                    pair_task,
                    &topology.primitive_pairs.auxiliary,
                    p,
                );
                let np = sp.n_func();
                debug_assert_eq!(len, self.nfunc[i] * nj * np);
                let op = self.aux_offs[p];
                let block = &scratch.block[..len];
                for batch_pair in begin..end {
                    let row = rows[batch_pair];
                    let source = if reverse_bra {
                        (row.b * self.nfunc[i] + row.a) * np
                    } else {
                        (row.a * nj + row.b) * np
                    };
                    let target = batch_pair * self.naux + op;
                    integrals[target..target + np].copy_from_slice(&block[source..source + np]);
                }
            }
            begin = end;
        }
        consume(rows, integrals);
    }

    pub(super) fn validate_schwarz_bounds(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
    ) -> Result<(), IntegralError> {
        let expected_main = self.main.len() * self.main.len();
        if schwarz_bounds.len() != expected_main {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_main,
                got: schwarz_bounds.len(),
            });
        }
        let expected_aux = self.aux.len();
        if aux_schwarz_bounds.len() != expected_aux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_aux,
                got: aux_schwarz_bounds.len(),
            });
        }
        Ok(())
    }

    pub(super) fn validate_streaming_topology(
        &self,
        topology: &RiStreamingTopology,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(), IntegralError> {
        if topology.builder_identity != self.replay_identity {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "three-center builder",
            });
        }
        let shape_matches = topology.pair_auxiliary_offsets.len() == self.pairs.len() + 1
            && topology.main_shell_count == self.main.len()
            && topology.mask_words == self.aux.len().div_ceil(RI_TOPOLOGY_MASK_BITS)
            && topology.pair_auxiliary_mask.len() == self.pairs.len() * topology.mask_words
            && topology.pair_auxiliary_offsets.last().copied().unwrap_or(0)
                == topology
                    .pair_auxiliary_mask
                    .iter()
                    .map(|word| word.count_ones() as usize)
                    .sum::<usize>();
        let inputs_match = topology.tau.to_bits() == tau.to_bits()
            && topology.schwarz_bounds.len() == schwarz_bounds.len()
            && topology.aux_schwarz_bounds.len() == aux_schwarz_bounds.len()
            && topology
                .schwarz_bounds
                .iter()
                .zip(schwarz_bounds)
                .all(|(&cached, &current)| cached.to_bits() == current.to_bits())
            && topology
                .aux_schwarz_bounds
                .iter()
                .zip(aux_schwarz_bounds)
                .all(|(&cached, &current)| cached.to_bits() == current.to_bits());
        if shape_matches && inputs_match {
            return Ok(());
        }
        Err(IntegralError::GammaLengthMismatch {
            expected: self.pairs.len().saturating_add(1),
            got: topology.pair_auxiliary_offsets.len(),
        })
    }

    pub(super) fn validate_replay_cache(
        &self,
        topology: &RiStreamingTopology,
        cache: &RiReplayCache,
    ) -> Result<(), IntegralError> {
        if cache.builder_identity != self.replay_identity {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "three-center builder",
            });
        }
        let pair_count = self.pairs.len();
        let shape_matches = cache.pair_value_offsets.len() == pair_count + 1
            && cache.mask_words == topology.mask_words
            && cache.selected_mask.len() == pair_count.saturating_mul(cache.mask_words)
            && cache.ready_mask.len() == pair_count.saturating_mul(cache.mask_words)
            && cache.pair_value_offsets.first().copied() == Some(0)
            && cache.pair_value_offsets.last().copied() == Some(cache.values.len())
            && cache
                .pair_value_offsets
                .windows(2)
                .all(|offsets| offsets[0] <= offsets[1]);
        if shape_matches {
            return Ok(());
        }
        Err(IntegralError::RijReplayIdentityMismatch {
            what: "cache layout",
        })
    }

    /// Assemble the whole dense `(ij|P)` tensor on the current thread by
    /// filling every bra-pair in sequence — the identical code path a parallel
    /// driver runs, just serially.
    #[must_use]
    pub fn build(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.output_len()];
        let mut tasks = self.partition(&mut out);
        for task in &mut tasks {
            self.fill(task);
        }
        out
    }

    /// Assemble only the unique lower-triangular AO pairs.
    #[must_use]
    pub fn build_packed(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.packed_len()];
        let mut tasks = self.partition_packed(&mut out);
        for task in &mut tasks {
            self.fill_packed(task);
        }
        out
    }

    /// Build the 3c tensor in parallel using rayon.
    ///
    /// Each bra-pair task fills a disjoint set of `(μ,ν)` output rows, so no
    /// synchronisation is needed beyond the rayon work-stealing scheduler.
    #[must_use]
    pub fn build_parallel(&self) -> Vec<f64> {
        use rayon::prelude::*;
        let mut out = vec![0.0; self.output_len()];
        let mut tasks = self.partition(&mut out);
        tasks.par_iter_mut().for_each(|task| {
            self.fill(task);
        });
        out
    }

    /// Parallel lower-triangular 3-center build.
    #[must_use]
    pub fn build_packed_parallel(&self) -> Vec<f64> {
        use rayon::prelude::*;
        let mut out = vec![0.0; self.packed_len()];
        let mut tasks = self.partition_packed(&mut out);
        tasks.par_iter_mut().for_each(|task| self.fill_packed(task));
        out
    }
}
