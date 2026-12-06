use super::{
    quantize_whitened_predictor_batch, DensityFittingPassDiagnostics, Eri3cBuilder,
    F32PredictorBra3cFill, F32PredictorPairFill, IntegralError, MetricFactor, PackedPairRow,
    QuartetScratch, RijPredictorSnapshot, RI_MICROTILE_COLUMNS, RI_MICROTILE_ROWS,
    RI_PREDICTOR_F32_OFFSET_FLAG, RI_PREDICTOR_OFFSET_MASK, RI_PREDICTOR_RESIDUAL_VALUES_PER_WORD,
};

impl<'b> Eri3cBuilder<'b> {
    /// Visit every statically admitted `(pair, auxiliary, value)` of the
    /// packed `s2ij` tensor in canonical shell-triple order.
    fn for_each_screened_value(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        mut consume: impl FnMut(usize, usize, f64),
    ) {
        let nsh = self.main.len();
        let mut scratch = QuartetScratch::default();
        for &(i, j) in &self.pairs {
            let bra_pair_data = self.shell_pair_data(i, j);
            let ni = self.nfunc[i];
            let nj = self.nfunc[j];
            for (p, sp) in self.aux.iter().enumerate() {
                if schwarz_bounds[i * nsh + j] * aux_schwarz_bounds[p] < tau {
                    continue;
                }
                let len =
                    self.evaluate_shell_triple_with_pairs(&mut scratch, i, j, p, &bra_pair_data);
                let np = sp.n_func();
                debug_assert_eq!(len, ni * nj * np);
                let block = &scratch.block[..len];
                let auxiliary_start = self.aux_offs[p];
                for a in 0..ni {
                    let b_end = if i == j { a + 1 } else { nj };
                    for b in 0..b_end {
                        let pair = self.packed_pair_index(i, j, a, b);
                        let source = (a * nj + b) * np;
                        for column in 0..np {
                            consume(pair, auxiliary_start + column, block[source + column]);
                        }
                    }
                }
            }
        }
    }

    fn partition_f32_predictor<'o>(
        &self,
        payload_words: &'o mut [u32],
        auxiliary_tile_count: usize,
    ) -> Vec<F32PredictorBra3cFill<'o>> {
        let npair = self.packed_pair_count();
        assert_eq!(
            payload_words.len(),
            npair.saturating_mul(self.naux),
            "f32 RI predictor payload must contain npair*naux words",
        );

        // The final device layout is pair-tile major, then auxiliary-tile
        // major, then row-major within each 32x16 tile. Split it into one
        // disjoint mutable slice per packed-pair and auxiliary tile. A bra
        // shell-pair task then owns every final destination it can write.
        let mut pair_rows = (0..npair)
            .map(|_| Vec::with_capacity(auxiliary_tile_count))
            .collect::<Vec<Vec<&'o mut [u32]>>>();
        let mut remaining = payload_words;
        for pair_tile in 0..npair.div_ceil(RI_MICROTILE_ROWS) {
            let pair_start = pair_tile * RI_MICROTILE_ROWS;
            let rows = (npair - pair_start).min(RI_MICROTILE_ROWS);
            let pair_tile_words = rows.saturating_mul(self.naux);
            let (pair_tile_payload, next) = remaining.split_at_mut(pair_tile_words);
            remaining = next;
            let mut tile_remaining = pair_tile_payload;
            for auxiliary_tile in 0..auxiliary_tile_count {
                let auxiliary_start = auxiliary_tile * RI_MICROTILE_COLUMNS;
                let columns = (self.naux - auxiliary_start).min(RI_MICROTILE_COLUMNS);
                let tile_words = rows.saturating_mul(columns);
                let (tile_payload, next_tile) = tile_remaining.split_at_mut(tile_words);
                tile_remaining = next_tile;
                for (row, row_payload) in tile_payload.chunks_exact_mut(columns).enumerate() {
                    pair_rows[pair_start + row].push(row_payload);
                }
            }
            debug_assert!(tile_remaining.is_empty());
        }
        debug_assert!(remaining.is_empty());

        let mut rows = pair_rows.into_iter().map(Some).collect::<Vec<_>>();
        let mut tasks = Vec::with_capacity(self.pairs.len());
        for &(i, j) in &self.pairs {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let mut task_rows =
                Vec::with_capacity(if i == j { ni * (ni + 1) / 2 } else { ni * nj });
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let pair = self.packed_pair_index(i, j, a, b);
                    task_rows.push(F32PredictorPairFill {
                        a,
                        b,
                        auxiliary_tiles: rows[pair]
                            .take()
                            .expect("each packed pair belongs to one canonical shell pair"),
                    });
                }
            }
            tasks.push(F32PredictorBra3cFill {
                bra: (i, j),
                rows: task_rows,
            });
        }
        debug_assert!(rows.iter().all(Option::is_none));
        tasks
    }

    fn fill_f32_predictor(
        &self,
        task: &mut F32PredictorBra3cFill<'_>,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) {
        let (i, j) = task.bra;
        let nsh = self.main.len();
        let nj = self.nfunc[j];
        let bra_pair_data = self.shell_pair_data(i, j);
        let mut scratch = QuartetScratch::default();
        for (p, shell) in self.aux.iter().enumerate() {
            if schwarz_bounds[i * nsh + j] * aux_schwarz_bounds[p] < screening_tau {
                continue;
            }
            let len = self.evaluate_shell_triple_with_pairs(&mut scratch, i, j, p, &bra_pair_data);
            let np = shell.n_func();
            debug_assert_eq!(len, self.nfunc[i] * nj * np);
            let auxiliary_start = self.aux_offs[p];
            let block = &scratch.block[..len];
            for row in &mut task.rows {
                let source = (row.a * nj + row.b) * np;
                for column in 0..np {
                    let auxiliary = auxiliary_start + column;
                    row.auxiliary_tiles[auxiliary / RI_MICROTILE_COLUMNS]
                        [auxiliary % RI_MICROTILE_COLUMNS] =
                        (block[source + column] as f32).to_bits();
                }
            }
        }
    }

    /// Build the prediction-only PySCF `aosym='s2ij'` tensor directly in its
    /// final binary32 device layout.
    ///
    /// This path does not classify formats or construct an a-posteriori
    /// storage certificate. Prediction is
    /// followed by an authoritative binary64 host polish, so every statically
    /// admitted three-center integral is evaluated exactly once, cast once,
    /// and written directly to the final pair-major payload. No binary64
    /// tensor, metric contraction, residual sweep, or arena-repacking copy is
    /// created.
    ///
    /// This preserves the two contractions in `pyscf/df/df_jk.py::get_j` while
    /// minimizing cold-start work for the bounded predictor phase.
    pub fn build_f32_predictor_snapshot(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) -> Result<RijPredictorSnapshot, IntegralError> {
        self.build_f32_predictor_snapshot_with_workers(
            schwarz_bounds,
            aux_schwarz_bounds,
            screening_tau,
            1,
        )
    }

    /// Bounded parallel variant of [`Self::build_f32_predictor_snapshot`].
    ///
    /// Workers evaluate independent canonical bra shell-pairs and write
    /// directly into disjoint slices of the final device payload. The method
    /// adds only one recurrence scratch arena per worker: it does not allocate
    /// an f64 tensor, a staging carrier, or a repacking copy. WebAssembly keeps
    /// the serial path because portable wasm targets do not guarantee threads.
    pub fn build_f32_predictor_snapshot_with_workers(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
        workers: usize,
    ) -> Result<RijPredictorSnapshot, IntegralError> {
        assert!(
            screening_tau.is_finite() && screening_tau >= 0.0,
            "RI screening threshold must be finite and non-negative"
        );
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;

        let npair = self.packed_pair_count();
        let pair_tile_count = npair.div_ceil(RI_MICROTILE_ROWS);
        let auxiliary_tile_count = self.naux.div_ceil(RI_MICROTILE_COLUMNS);
        let tile_count = pair_tile_count.saturating_mul(auxiliary_tile_count);
        let mut tile_payload_word_offsets = Vec::with_capacity(tile_count);
        let mut payload_word_count = 0usize;
        for pair_tile in 0..pair_tile_count {
            let pair_start = pair_tile * RI_MICROTILE_ROWS;
            let rows = (npair - pair_start).min(RI_MICROTILE_ROWS);
            for auxiliary_tile in 0..auxiliary_tile_count {
                let auxiliary_start = auxiliary_tile * RI_MICROTILE_COLUMNS;
                let columns = (self.naux - auxiliary_start).min(RI_MICROTILE_COLUMNS);
                if payload_word_count > RI_PREDICTOR_OFFSET_MASK as usize {
                    return Err(IntegralError::RijPredictorSizeOverflow {
                        what: "payload word offset",
                        value: payload_word_count,
                    });
                }
                tile_payload_word_offsets.push(
                    u32::try_from(payload_word_count).expect("31-bit predictor offset fits u32")
                        | RI_PREDICTOR_F32_OFFSET_FLAG,
                );
                payload_word_count = payload_word_count
                    .checked_add(rows.saturating_mul(columns))
                    .ok_or(IntegralError::RijPredictorSizeOverflow {
                        what: "payload word count",
                        value: usize::MAX,
                    })?;
            }
        }
        if payload_word_count > RI_PREDICTOR_OFFSET_MASK as usize {
            return Err(IntegralError::RijPredictorSizeOverflow {
                what: "payload word count",
                value: payload_word_count,
            });
        }

        let mut payload_words = vec![0_u32; payload_word_count];
        let mut tasks = self.partition_f32_predictor(&mut payload_words, auxiliary_tile_count);
        let worker_count = workers.max(1).min(tasks.len().max(1));
        #[cfg(not(target_family = "wasm"))]
        if worker_count > 1 {
            let chunk_size = tasks.len().div_ceil(worker_count);
            std::thread::scope(|scope| {
                for chunk in tasks.chunks_mut(chunk_size) {
                    scope.spawn(move || {
                        for task in chunk {
                            self.fill_f32_predictor(
                                task,
                                schwarz_bounds,
                                aux_schwarz_bounds,
                                screening_tau,
                            );
                        }
                    });
                }
            });
        } else {
            for task in &mut tasks {
                self.fill_f32_predictor(task, schwarz_bounds, aux_schwarz_bounds, screening_tau);
            }
        }
        #[cfg(target_family = "wasm")]
        for task in &mut tasks {
            self.fill_f32_predictor(task, schwarz_bounds, aux_schwarz_bounds, screening_tau);
        }

        Ok(RijPredictorSnapshot {
            npair,
            naux: self.naux,
            pair_tile_count,
            auxiliary_tile_count,
            tile_payload_word_offsets,
            scale_row_block_size: RI_MICROTILE_ROWS,
            scale_column_block_size: RI_MICROTILE_COLUMNS,
            tile_scales: vec![0.0; tile_count],
            payload_words,
            tile_residual_word_offsets: vec![u32::MAX; tile_count],
            tile_residual_scales: Vec::new(),
            residual_payload_words: Vec::new(),
            metric_whitened: false,
            f32_tile_count: tile_count,
        })
    }

    /// Build a bounded metric-whitened RI-J predictor with a 16-bit leading
    /// value and a signed 8-bit residual per one-row by 16-column block.
    ///
    /// This is the Cholesky form of PySCF `df_jk.get_j`: for
    /// `V = L L^T`, the pair-major carrier is `C = B L^-T` and the device
    /// evaluates `J = C C^T D`. Pair batches are whitened and quantized
    /// immediately, so neither `B` nor `C` is ever retained at
    /// `npair * naux` width. The same first pass accumulates the exact anchor
    /// RHS; one bounded projection pass then returns its authoritative J.
    pub fn build_whitened_i16_residual8_predictor_snapshot(
        &self,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) -> Result<RijPredictorSnapshot, IntegralError> {
        self.build_whitened_i16_residual8_predictor_snapshot_inner(
            None,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            screening_tau,
        )
        .map(|(snapshot, _)| snapshot)
    }

    pub fn build_whitened_i16_residual8_predictor_snapshot_with_anchor(
        &self,
        packed_anchor_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) -> Result<(RijPredictorSnapshot, Vec<f64>), IntegralError> {
        let (snapshot, anchor_j) = self.build_whitened_i16_residual8_predictor_snapshot_inner(
            Some(packed_anchor_density),
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            screening_tau,
        )?;
        Ok((
            snapshot,
            anchor_j.expect("requested whitened RI-J anchor is always returned"),
        ))
    }

    fn build_whitened_i16_residual8_predictor_snapshot_inner(
        &self,
        packed_anchor_density: Option<&[f64]>,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) -> Result<(RijPredictorSnapshot, Option<Vec<f64>>), IntegralError> {
        const SCALE_ROW_BLOCK_SIZE: usize = 1;
        const SCALE_COLUMN_BLOCK_SIZE: usize = 16;
        const LEADING_LIMIT: f64 = 32_767.0;
        const RESIDUAL_LIMIT: f64 = 127.0;
        let build_started = crate::time::Instant::now();
        let timing_diagnostics = false;

        assert!(
            screening_tau.is_finite() && screening_tau >= 0.0,
            "RI screening threshold must be finite and non-negative"
        );
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;
        let npair = self.packed_pair_count();
        let naux = self.naux;
        if packed_anchor_density.is_some_and(|density| density.len() != npair) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: npair,
                got: packed_anchor_density.map_or(0, <[f64]>::len),
            });
        }
        if metric_factor.naux() != naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: naux,
                got: metric_factor.naux(),
            });
        }

        let pair_tile_count = npair.div_ceil(RI_MICROTILE_ROWS);
        let auxiliary_tile_count = naux.div_ceil(RI_MICROTILE_COLUMNS);
        let tile_count = pair_tile_count.saturating_mul(auxiliary_tile_count);
        let scale_row_block_count = RI_MICROTILE_ROWS.div_ceil(SCALE_ROW_BLOCK_SIZE);
        let scale_column_block_count = RI_MICROTILE_COLUMNS.div_ceil(SCALE_COLUMN_BLOCK_SIZE);
        let scales_per_tile = scale_row_block_count * scale_column_block_count;
        let mut tile_payload_word_offsets = Vec::with_capacity(tile_count);
        let mut tile_residual_word_offsets = Vec::with_capacity(tile_count);
        let mut payload_word_count = 0usize;
        let mut residual_word_count = 0usize;
        for pair_tile in 0..pair_tile_count {
            let pair_start = pair_tile * RI_MICROTILE_ROWS;
            let rows = (npair - pair_start).min(RI_MICROTILE_ROWS);
            for auxiliary_tile in 0..auxiliary_tile_count {
                let auxiliary_start = auxiliary_tile * RI_MICROTILE_COLUMNS;
                let columns = (naux - auxiliary_start).min(RI_MICROTILE_COLUMNS);
                let values = rows.saturating_mul(columns);
                if payload_word_count > RI_PREDICTOR_OFFSET_MASK as usize
                    || residual_word_count > u32::MAX as usize
                {
                    return Err(IntegralError::RijPredictorSizeOverflow {
                        what: "whitened predictor payload offset",
                        value: payload_word_count.max(residual_word_count),
                    });
                }
                tile_payload_word_offsets.push(
                    u32::try_from(payload_word_count)
                        .expect("checked predictor payload offset fits u32"),
                );
                tile_residual_word_offsets.push(
                    u32::try_from(residual_word_count)
                        .expect("checked predictor residual offset fits u32"),
                );
                payload_word_count = payload_word_count.checked_add(values.div_ceil(2)).ok_or(
                    IntegralError::RijPredictorSizeOverflow {
                        what: "whitened predictor leading payload",
                        value: usize::MAX,
                    },
                )?;
                residual_word_count = residual_word_count
                    .checked_add(values.div_ceil(RI_PREDICTOR_RESIDUAL_VALUES_PER_WORD))
                    .ok_or(IntegralError::RijPredictorSizeOverflow {
                        what: "whitened predictor residual payload",
                        value: usize::MAX,
                    })?;
            }
        }
        if payload_word_count > RI_PREDICTOR_OFFSET_MASK as usize
            || residual_word_count > u32::MAX as usize
        {
            return Err(IntegralError::RijPredictorSizeOverflow {
                what: "whitened predictor payload",
                value: payload_word_count.max(residual_word_count),
            });
        }

        let mut tile_scales = vec![0.0_f32; tile_count.saturating_mul(scales_per_tile)];
        let mut tile_residual_scales = vec![0.0_f32; tile_count.saturating_mul(scales_per_tile)];
        let mut payload_words = vec![0_u32; payload_word_count];
        let mut residual_payload_words = vec![0_u32; residual_word_count];
        let mut anchor_rhs = packed_anchor_density.map(|_| vec![0.0_f64; naux]);
        let streaming_topology =
            self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, screening_tau)?;
        let batch_value_capacity = RI_MICROTILE_ROWS.saturating_mul(naux);
        let batch_bytes = batch_value_capacity.saturating_mul(std::mem::size_of::<f64>());
        let mut diagnostics =
            DensityFittingPassDiagnostics::new(screening_tau, batch_bytes, RI_MICROTILE_ROWS);
        let pass_started = crate::time::Instant::now();
        let mut layout_copy_elapsed = std::time::Duration::ZERO;
        let mut whitening_elapsed = std::time::Duration::ZERO;
        let mut quantization_elapsed = std::time::Duration::ZERO;
        let mut recurrence_elapsed = std::time::Duration::ZERO;
        let use_pipeline = !cfg!(target_family = "wasm")
            && std::thread::available_parallelism().is_ok_and(|count| count.get() > 1);
        if !use_pipeline {
            let serial_started = crate::time::Instant::now();
            let mut whitened_batch = vec![0.0_f64; batch_value_capacity];
            self.for_each_packed_batch(
                &streaming_topology,
                RI_MICROTILE_ROWS,
                &mut diagnostics,
                |_, _, _| true,
                |rows, integrals| {
                    let copy_started = crate::time::Instant::now();
                    let row_count = rows.len();
                    let active_len = naux * row_count;
                    whitened_batch[..active_len].copy_from_slice(&integrals[..active_len]);
                    if let (Some(density), Some(rhs)) = (packed_anchor_density, anchor_rhs.as_mut())
                    {
                        for (batch_pair, row) in rows.iter().enumerate() {
                            let pair = &integrals[batch_pair * naux..(batch_pair + 1) * naux];
                            for (rhs, &value) in rhs.iter_mut().zip(pair) {
                                *rhs += value * density[row.packed_pair];
                            }
                        }
                    }
                    layout_copy_elapsed += copy_started.elapsed();
                    let whitening_started = crate::time::Instant::now();
                    metric_factor
                        .forward_solve_pair_major_batch_in_place(
                            &mut whitened_batch[..active_len],
                            row_count,
                        )
                        .expect("validated metric and pair-batch shape");
                    whitening_elapsed += whitening_started.elapsed();
                    let quantization_started = crate::time::Instant::now();
                    quantize_whitened_predictor_batch(
                        rows,
                        &whitened_batch[..active_len],
                        naux,
                        auxiliary_tile_count,
                        scales_per_tile,
                        LEADING_LIMIT,
                        RESIDUAL_LIMIT,
                        &tile_payload_word_offsets,
                        &tile_residual_word_offsets,
                        &mut tile_scales,
                        &mut tile_residual_scales,
                        &mut payload_words,
                        &mut residual_payload_words,
                    );
                    quantization_elapsed += quantization_started.elapsed();
                },
            );
            recurrence_elapsed = serial_started
                .elapsed()
                .saturating_sub(layout_copy_elapsed + whitening_elapsed + quantization_elapsed);
        } else {
            struct RawWhiteningBatch {
                rows: Vec<PackedPairRow>,
                integrals: Vec<f64>,
            }
            struct WhitenedBatch {
                rows: Vec<PackedPairRow>,
                values: Vec<f64>,
            }
            let producer_topology = &streaming_topology;
            std::thread::scope(|scope| {
                // Two batches bound the pipeline to less than one MiB of transient
                // f64 storage for the representative caffeine/def2-SVP case.
                let (raw_sender, raw_receiver) =
                    std::sync::mpsc::sync_channel::<RawWhiteningBatch>(2);
                let (whitened_sender, whitened_receiver) =
                    std::sync::mpsc::sync_channel::<WhitenedBatch>(2);
                let mut producer_anchor_rhs = anchor_rhs.take();
                let mut producer_diagnostics = diagnostics;
                let producer = scope.spawn(move || {
                    let producer_started = crate::time::Instant::now();
                    self.for_each_packed_batch(
                        producer_topology,
                        RI_MICROTILE_ROWS,
                        &mut producer_diagnostics,
                        |_, _, _| true,
                        |rows, integrals| {
                            if let (Some(density), Some(rhs)) =
                                (packed_anchor_density, producer_anchor_rhs.as_mut())
                            {
                                for (batch_pair, row) in rows.iter().enumerate() {
                                    for auxiliary in 0..naux {
                                        rhs[auxiliary] += integrals[batch_pair * naux + auxiliary]
                                            * density[row.packed_pair];
                                    }
                                }
                            }
                            let active_len = rows.len() * naux;
                            raw_sender
                                .send(RawWhiteningBatch {
                                    rows: rows.to_vec(),
                                    integrals: integrals[..active_len].to_vec(),
                                })
                                .expect("whitening worker remains live until producer completion");
                        },
                    );
                    (
                        producer_started.elapsed(),
                        producer_anchor_rhs,
                        producer_diagnostics,
                    )
                });
                let whitening_worker = scope.spawn(move || {
                    let mut whitening_elapsed = std::time::Duration::ZERO;
                    for mut batch in raw_receiver {
                        let row_count = batch.rows.len();
                        let whitening_started = crate::time::Instant::now();
                        metric_factor
                            .forward_solve_pair_major_batch_in_place(
                                &mut batch.integrals,
                                row_count,
                            )
                            .expect("validated metric and pair-batch shape");
                        whitening_elapsed += whitening_started.elapsed();
                        whitened_sender
                            .send(WhitenedBatch {
                                rows: batch.rows,
                                values: batch.integrals,
                            })
                            .expect(
                                "quantization consumer remains live until whitening completion",
                            );
                    }
                    whitening_elapsed
                });

                for batch in whitened_receiver {
                    let quantization_started = crate::time::Instant::now();
                    quantize_whitened_predictor_batch(
                        &batch.rows,
                        &batch.values,
                        naux,
                        auxiliary_tile_count,
                        scales_per_tile,
                        LEADING_LIMIT,
                        RESIDUAL_LIMIT,
                        &tile_payload_word_offsets,
                        &tile_residual_word_offsets,
                        &mut tile_scales,
                        &mut tile_residual_scales,
                        &mut payload_words,
                        &mut residual_payload_words,
                    );
                    quantization_elapsed += quantization_started.elapsed();
                }

                let (elapsed, returned_anchor_rhs, returned_diagnostics) = producer
                    .join()
                    .expect("three-center recurrence producer did not panic");
                recurrence_elapsed = elapsed;
                anchor_rhs = returned_anchor_rhs;
                diagnostics = returned_diagnostics;
                whitening_elapsed = whitening_worker
                    .join()
                    .expect("metric-whitening worker did not panic");
            });
        }
        let pass_elapsed = pass_started.elapsed();

        let anchor_j = if let Some(anchor_rhs) = anchor_rhs {
            let anchor_coefficients = metric_factor.solve(&anchor_rhs)?;
            let mut anchor_j = vec![0.0_f64; npair];
            let mut projection_diagnostics =
                DensityFittingPassDiagnostics::new(screening_tau, batch_bytes, RI_MICROTILE_ROWS);
            self.for_each_packed_batch(
                &streaming_topology,
                RI_MICROTILE_ROWS,
                &mut projection_diagnostics,
                |_, _, _| true,
                |rows, integrals| {
                    for (batch_pair, row) in rows.iter().enumerate() {
                        for auxiliary in 0..naux {
                            anchor_j[row.packed_pair] += integrals[batch_pair * naux + auxiliary]
                                * anchor_coefficients[auxiliary];
                        }
                    }
                },
            );
            Some(anchor_j)
        } else {
            None
        };
        if timing_diagnostics {
            eprintln!(
                "rij_whitened_build_timing total_s={:.6} setup_s={:.6} pipeline_s={:.6} \
                 producer_s={:.6} layout_copy_s={:.6} whiten_s={:.6} quantize_s={:.6} batches={}",
                build_started.elapsed().as_secs_f64(),
                pass_started
                    .saturating_duration_since(build_started)
                    .as_secs_f64(),
                pass_elapsed.as_secs_f64(),
                recurrence_elapsed.as_secs_f64(),
                layout_copy_elapsed.as_secs_f64(),
                whitening_elapsed.as_secs_f64(),
                quantization_elapsed.as_secs_f64(),
                diagnostics.batches,
            );
        }

        Ok((
            RijPredictorSnapshot {
                npair,
                naux,
                pair_tile_count,
                auxiliary_tile_count,
                tile_payload_word_offsets,
                scale_row_block_size: SCALE_ROW_BLOCK_SIZE,
                scale_column_block_size: SCALE_COLUMN_BLOCK_SIZE,
                tile_scales,
                payload_words,
                tile_residual_word_offsets,
                tile_residual_scales,
                residual_payload_words,
                metric_whitened: true,
                f32_tile_count: 0,
            },
            anchor_j,
        ))
    }

    /// Build the prediction-only PySCF `aosym='s2ij'` carrier with one
    /// binary32 scale per 4 by 4 subblock and signed 16-bit values.
    ///
    /// The first screened recurrence sweep records only one maximum per scale
    /// block. The second writes quantized values directly into the final word
    /// stream. No binary32 or binary64 `npair * naux` tensor is allocated, so
    /// host construction cannot overlap a full-width carrier with the device
    /// upload.
    pub fn build_block_i16_predictor_snapshot(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) -> Result<RijPredictorSnapshot, IntegralError> {
        self.build_block_i16_predictor_snapshot_inner(
            schwarz_bounds,
            aux_schwarz_bounds,
            screening_tau,
            None,
        )
        .map(|(snapshot, _)| snapshot)
    }

    /// Build the bounded block-i16 carrier while evaluating the exact
    /// PySCF `get_j` contractions for one fixed anchor density in the same two
    /// recurrence sweeps.
    ///
    /// Pass one accumulates both scale maxima and `B^T D_anchor`; after the
    /// metric solve, pass two writes the compressed carrier and accumulates
    /// `B c_anchor`. The returned J therefore costs no additional
    /// three-center recurrence and can anchor all later compressed deltas.
    pub fn build_block_i16_predictor_snapshot_with_anchor(
        &self,
        packed_anchor_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) -> Result<(RijPredictorSnapshot, Vec<f64>), IntegralError> {
        let npair = self.packed_pair_count();
        if packed_anchor_density.len() != npair {
            return Err(IntegralError::GammaLengthMismatch {
                expected: npair,
                got: packed_anchor_density.len(),
            });
        }
        if metric_factor.naux() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: metric_factor.naux(),
            });
        }
        let (snapshot, anchor_j) = self.build_block_i16_predictor_snapshot_inner(
            schwarz_bounds,
            aux_schwarz_bounds,
            screening_tau,
            Some((packed_anchor_density, metric_factor)),
        )?;
        Ok((
            snapshot,
            anchor_j.expect("requested RI-J anchor is always returned"),
        ))
    }

    fn build_block_i16_predictor_snapshot_inner(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
        anchor: Option<(&[f64], &MetricFactor)>,
    ) -> Result<(RijPredictorSnapshot, Option<Vec<f64>>), IntegralError> {
        const SCALE_ROW_BLOCK_SIZE: usize = 4;
        const SCALE_COLUMN_BLOCK_SIZE: usize = 4;
        const QUANTIZED_LIMIT: f32 = 32_767.0;

        assert!(
            screening_tau.is_finite() && screening_tau >= 0.0,
            "RI screening threshold must be finite and non-negative"
        );
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;

        let npair = self.packed_pair_count();
        let naux = self.naux;
        let pair_tile_count = npair.div_ceil(RI_MICROTILE_ROWS);
        let auxiliary_tile_count = naux.div_ceil(RI_MICROTILE_COLUMNS);
        let tile_count = pair_tile_count.saturating_mul(auxiliary_tile_count);
        let scale_row_block_count = RI_MICROTILE_ROWS.div_ceil(SCALE_ROW_BLOCK_SIZE);
        let scale_column_block_count = RI_MICROTILE_COLUMNS.div_ceil(SCALE_COLUMN_BLOCK_SIZE);
        let scales_per_tile = scale_row_block_count * scale_column_block_count;
        let mut tile_payload_word_offsets = Vec::with_capacity(tile_count);
        let mut tile_scales = vec![0.0_f32; tile_count.saturating_mul(scales_per_tile)];

        let mut payload_word_count = 0usize;
        for pair_tile in 0..pair_tile_count {
            let pair_start = pair_tile * RI_MICROTILE_ROWS;
            let rows = (npair - pair_start).min(RI_MICROTILE_ROWS);
            for auxiliary_tile in 0..auxiliary_tile_count {
                let auxiliary_start = auxiliary_tile * RI_MICROTILE_COLUMNS;
                let columns = (naux - auxiliary_start).min(RI_MICROTILE_COLUMNS);
                if payload_word_count > RI_PREDICTOR_OFFSET_MASK as usize {
                    return Err(IntegralError::RijPredictorSizeOverflow {
                        what: "block-i16 payload word offset",
                        value: payload_word_count,
                    });
                }
                tile_payload_word_offsets.push(
                    u32::try_from(payload_word_count).expect("31-bit predictor offset fits u32"),
                );
                payload_word_count = payload_word_count
                    .checked_add(rows.saturating_mul(columns).div_ceil(2))
                    .ok_or(IntegralError::RijPredictorSizeOverflow {
                        what: "block-i16 payload word count",
                        value: usize::MAX,
                    })?;
            }
        }
        if payload_word_count > RI_PREDICTOR_OFFSET_MASK as usize {
            return Err(IntegralError::RijPredictorSizeOverflow {
                what: "block-i16 payload word count",
                value: payload_word_count,
            });
        }

        let mut anchor_rhs = anchor.map(|_| vec![0.0_f64; naux]);
        self.for_each_screened_value(
            schwarz_bounds,
            aux_schwarz_bounds,
            screening_tau,
            |pair, auxiliary, value| {
                let pair_tile = pair / RI_MICROTILE_ROWS;
                let auxiliary_tile = auxiliary / RI_MICROTILE_COLUMNS;
                let tile = pair_tile * auxiliary_tile_count + auxiliary_tile;
                let row = pair % RI_MICROTILE_ROWS;
                let column = auxiliary % RI_MICROTILE_COLUMNS;
                let scale_index = tile * scales_per_tile
                    + row / SCALE_ROW_BLOCK_SIZE * scale_column_block_count
                    + column / SCALE_COLUMN_BLOCK_SIZE;
                tile_scales[scale_index] = tile_scales[scale_index].max((value as f32).abs());
                if let (Some((packed_density, _)), Some(rhs)) = (anchor, anchor_rhs.as_mut()) {
                    rhs[auxiliary] += value * packed_density[pair];
                }
            },
        );
        for maximum in &mut tile_scales {
            *maximum = if *maximum == 0.0 {
                0.0
            } else {
                *maximum / QUANTIZED_LIMIT
            };
        }

        let anchor_coefficients = match (anchor, anchor_rhs.as_ref()) {
            (Some((_, factor)), Some(rhs)) => Some(factor.solve(rhs)?),
            _ => None,
        };
        let mut anchor_j = anchor_coefficients.as_ref().map(|_| vec![0.0_f64; npair]);
        let mut payload_words = vec![0_u32; payload_word_count];
        self.for_each_screened_value(
            schwarz_bounds,
            aux_schwarz_bounds,
            screening_tau,
            |pair, auxiliary, value| {
                let pair_tile = pair / RI_MICROTILE_ROWS;
                let auxiliary_tile = auxiliary / RI_MICROTILE_COLUMNS;
                let tile = pair_tile * auxiliary_tile_count + auxiliary_tile;
                let auxiliary_start = auxiliary_tile * RI_MICROTILE_COLUMNS;
                let columns = (naux - auxiliary_start).min(RI_MICROTILE_COLUMNS);
                let row = pair % RI_MICROTILE_ROWS;
                let column = auxiliary - auxiliary_start;
                let linear = row * columns + column;
                let scale_index = tile * scales_per_tile
                    + row / SCALE_ROW_BLOCK_SIZE * scale_column_block_count
                    + column / SCALE_COLUMN_BLOCK_SIZE;
                let scale = tile_scales[scale_index];
                let quantized = if scale == 0.0 {
                    0
                } else {
                    ((value as f32) / scale)
                        .round()
                        .clamp(-QUANTIZED_LIMIT, QUANTIZED_LIMIT) as i16
                };
                let payload_start = tile_payload_word_offsets[tile] as usize;
                let word = &mut payload_words[payload_start + linear / 2];
                if linear & 1 == 0 {
                    *word = (*word & 0xffff_0000) | u32::from(quantized as u16);
                } else {
                    *word = (*word & 0x0000_ffff) | (u32::from(quantized as u16) << 16);
                }
                if let (Some(coefficients), Some(packed_j)) =
                    (anchor_coefficients.as_ref(), anchor_j.as_mut())
                {
                    packed_j[pair] += value * coefficients[auxiliary];
                }
            },
        );

        Ok((
            RijPredictorSnapshot {
                npair,
                naux,
                pair_tile_count,
                auxiliary_tile_count,
                tile_payload_word_offsets,
                scale_row_block_size: SCALE_ROW_BLOCK_SIZE,
                scale_column_block_size: SCALE_COLUMN_BLOCK_SIZE,
                tile_scales,
                payload_words,
                tile_residual_word_offsets: vec![u32::MAX; tile_count],
                tile_residual_scales: Vec::new(),
                residual_payload_words: Vec::new(),
                metric_whitened: false,
                f32_tile_count: 0,
            },
            anchor_j,
        ))
    }
}
