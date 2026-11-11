use super::*;
use ndarray::ArrayViewMut2;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjectionMethod {
    Full,
    Restricted,
    Batched,
}

impl ProjectionMethod {
    fn configured() -> Result<Self> {
        match diagnostic_env_var!("TB_DEBUG_ACP_PROJECTION") {
            Ok(value) => match value.as_str() {
                "full" => Ok(Self::Full),
                "restricted" => Ok(Self::Restricted),
                "batched" => Ok(Self::Batched),
                _ => Err(Error::InvalidInput(format!(
                    "invalid ACP projection method: {value}"
                ))),
            },
            Err(std::env::VarError::NotPresent) => Ok(Self::Batched),
            Err(error) => Err(Error::InvalidInput(format!(
                "invalid ACP projection method: {error}"
            ))),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Restricted => "restricted",
            Self::Batched => "batched",
        }
    }
}

struct ProjectionAtom {
    blocks: Range<usize>,
    auxiliary: Range<usize>,
    output: Range<usize>,
    rows: Vec<usize>,
}

impl AcpProjectorSource {
    fn projection_atoms(&self, auxiliary_atom_counts: &[usize]) -> Result<Vec<ProjectionAtom>> {
        let mut atoms = Vec::with_capacity(auxiliary_atom_counts.len());
        let mut first_block = 0;
        let mut first_auxiliary = 0;
        let mut first_output = 0;
        for &auxiliary_count in auxiliary_atom_counts {
            let last_auxiliary = first_auxiliary + auxiliary_count;
            let mut last_block = first_block;
            let mut last_output = first_output;
            let mut rows = Vec::new();
            while let Some(block) = self.overlap_blocks.get(last_block) {
                if block.aux_offset >= last_auxiliary {
                    break;
                }
                if block.aux_offset < first_auxiliary
                    || block.aux_offset + block.values.nrows() > last_auxiliary
                    || block.ao_offset + block.values.ncols() > self.nao
                {
                    return Err(Error::InvalidInput(
                        "ACP projection blocks do not match auxiliary atom groups".to_string(),
                    ));
                }
                rows.extend(block.ao_offset..block.ao_offset + block.values.ncols());
                last_output += block.values.len();
                last_block += 1;
            }
            rows.sort_unstable();
            rows.dedup();
            atoms.push(ProjectionAtom {
                blocks: first_block..last_block,
                auxiliary: first_auxiliary..last_auxiliary,
                output: first_output..last_output,
                rows,
            });
            first_block = last_block;
            first_auxiliary = last_auxiliary;
            first_output = last_output;
        }
        if first_auxiliary != self.naux
            || first_block != self.overlap_blocks.len()
            || first_output != self.projection_terms_per_target
        {
            return Err(Error::InvalidInput(
                "ACP projection blocks do not match auxiliary atom groups".to_string(),
            ));
        }
        Ok(atoms)
    }

    fn restricted_projection_terms(&self) -> usize {
        let mut terms = 0;
        let mut first = 0;
        while first < self.overlap_blocks.len() {
            let first_block = &self.overlap_blocks[first];
            let mut last = first + 1;
            while last < self.overlap_blocks.len()
                && self.overlap_blocks[last].aux_offset == first_block.aux_offset
            {
                last += 1;
            }
            let rows: usize = self.overlap_blocks[first..last]
                .iter()
                .map(|block| block.values.ncols())
                .sum();
            terms += first_block.values.nrows() * rows * rows;
            first = last;
        }
        terms
    }

    pub(super) fn project_density_on_support(
        &self,
        density: ArrayView2<'_, Real>,
        auxiliary_atom_counts: &[usize],
    ) -> Result<Vec<Real>> {
        self.project_density_on_support_with_method(
            density,
            auxiliary_atom_counts,
            ProjectionMethod::configured()?,
        )
    }

    fn project_density_on_support_with_method(
        &self,
        density: ArrayView2<'_, Real>,
        auxiliary_atom_counts: &[usize],
        method: ProjectionMethod,
    ) -> Result<Vec<Real>> {
        let started =
            diagnostic_env_var_os!("TB_DEBUG_GRAD_STAGE").map(|_| crate::time::Instant::now());
        if density.dim() != (self.nao, self.nao) {
            return Err(Error::InvalidInput(format!(
                "ACP supported projection needs density shape ({}, {}), got {:?}",
                self.nao,
                self.nao,
                density.dim()
            )));
        }
        if !density.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "ACP supported projection density contains non-finite values".to_string(),
            ));
        }
        let atoms = self.projection_atoms(auxiliary_atom_counts)?;
        let full_terms = self.nao * self.projection_terms_per_target;
        let restricted_terms = self.restricted_projection_terms();
        let batched_terms: usize = atoms
            .iter()
            .map(|atom| atom.auxiliary.len() * atom.rows.len() * atom.rows.len())
            .sum();
        let executed_terms = match method {
            ProjectionMethod::Full => full_terms,
            ProjectionMethod::Restricted => restricted_terms,
            ProjectionMethod::Batched => batched_terms,
        };
        let mut projected = vec![0.0; self.projection_terms_per_target];
        let workers = crate::parallel::thread_count(
            atoms.len(),
            executed_terms,
            ACP_PROJECT_MIN_TERMS_PER_WORKER,
        );
        if method == ProjectionMethod::Full {
            let full = self.project_density(density)?;
            let mut offset = 0;
            for block in &self.overlap_blocks {
                for auxiliary in 0..block.values.nrows() {
                    for local_ao in 0..block.values.ncols() {
                        projected[offset] =
                            full[[block.ao_offset + local_ao, block.aux_offset + auxiliary]];
                        offset += 1;
                    }
                }
            }
        } else if workers == 1 {
            self.project_density_atoms(density, &atoms, &mut projected, method)?;
        } else {
            self.project_density_atoms_parallel(density, &atoms, &mut projected, method, workers)?;
        }
        if !projected.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "ACP supported projection contains non-finite values".to_string(),
            ));
        }
        if let Some(started) = started {
            let gather_entries: usize = if method == ProjectionMethod::Batched {
                atoms.iter().map(|atom| atom.rows.len().pow(2)).sum()
            } else {
                0
            };
            eprintln!(
                "DBG_ACP_PROJECTION method={} full_terms={} restricted_terms={} executed_terms={} output_bytes={} density_gather_bytes={} workers={} total_ms={:.3}",
                method.name(),
                full_terms,
                restricted_terms,
                executed_terms,
                projected.len() * size_of::<Real>(),
                gather_entries * size_of::<Real>(),
                workers,
                1.0e3 * started.elapsed().as_secs_f64(),
            );
        }
        Ok(projected)
    }

    fn project_density_atoms_parallel(
        &self,
        density: ArrayView2<'_, Real>,
        atoms: &[ProjectionAtom],
        projected: &mut [Real],
        method: ProjectionMethod,
        workers: usize,
    ) -> Result<()> {
        let chunk_size = atoms.len().div_ceil(workers);
        let chunk_count = atoms.len().div_ceil(chunk_size);
        std::thread::scope(|scope| {
            let mut remaining = projected;
            let mut handles = Vec::with_capacity(chunk_count - 1);
            let mut caller_result = Ok(());
            for (index, chunk) in atoms.chunks(chunk_size).enumerate() {
                let count = chunk.last().unwrap().output.end - chunk[0].output.start;
                let (output, rest) = remaining.split_at_mut(count);
                remaining = rest;
                if index + 1 == chunk_count {
                    caller_result = algebra::threading::with_parallel_region(|| {
                        self.project_density_atoms(density, chunk, output, method)
                    });
                } else {
                    handles.push(scope.spawn(move || {
                        algebra::threading::with_parallel_region(|| {
                            self.project_density_atoms(density, chunk, output, method)
                        })
                    }));
                }
            }
            for handle in handles {
                handle.join().expect("ACP projection worker panicked")?;
            }
            caller_result
        })
    }

    fn project_density_atoms(
        &self,
        density: ArrayView2<'_, Real>,
        atoms: &[ProjectionAtom],
        projected: &mut [Real],
        method: ProjectionMethod,
    ) -> Result<()> {
        let first_output = atoms.first().map_or(0, |atom| atom.output.start);
        let mut density_gather = Vec::new();
        let mut overlap_gather = Vec::new();
        let mut product = Vec::new();
        let mut row_lookup = vec![0; self.nao];
        for atom in atoms {
            let output =
                &mut projected[atom.output.start - first_output..atom.output.end - first_output];
            if atom.rows.is_empty() {
                continue;
            }
            match method {
                ProjectionMethod::Restricted => {
                    self.project_density_restricted(density, atom, output);
                }
                ProjectionMethod::Batched => {
                    let row_count = atom.rows.len();
                    let auxiliary_count = atom.auxiliary.len();
                    density_gather.resize(row_count * row_count, 0.0);
                    overlap_gather.resize(row_count * auxiliary_count, 0.0);
                    overlap_gather.fill(0.0);
                    product.resize(row_count * auxiliary_count, 0.0);
                    for (local_row, &global_row) in atom.rows.iter().enumerate() {
                        row_lookup[global_row] = local_row;
                        let density_row = density.row(global_row);
                        let gathered_row =
                            &mut density_gather[local_row * row_count..(local_row + 1) * row_count];
                        for (value, &global_col) in gathered_row.iter_mut().zip(&atom.rows) {
                            *value = density_row[global_col];
                        }
                    }
                    for block in &self.overlap_blocks[atom.blocks.clone()] {
                        let first_auxiliary = block.aux_offset - atom.auxiliary.start;
                        for local_ao in 0..block.values.ncols() {
                            let row = row_lookup[block.ao_offset + local_ao];
                            for auxiliary in 0..block.values.nrows() {
                                overlap_gather
                                    [row * auxiliary_count + first_auxiliary + auxiliary] =
                                    block.values[[auxiliary, local_ao]];
                            }
                        }
                    }
                    crate::blas::gemm_into(
                        ArrayView2::from_shape((row_count, row_count), &density_gather).unwrap(),
                        ArrayView2::from_shape((row_count, auxiliary_count), &overlap_gather)
                            .unwrap(),
                        ArrayViewMut2::from_shape((row_count, auxiliary_count), &mut product)
                            .unwrap(),
                    )
                    .map_err(|error| {
                        Error::InvalidInput(format!(
                            "ACP supported projection GEMM failed: {error}"
                        ))
                    })?;
                    let mut offset = 0;
                    for block in &self.overlap_blocks[atom.blocks.clone()] {
                        let first_auxiliary = block.aux_offset - atom.auxiliary.start;
                        for auxiliary in 0..block.values.nrows() {
                            for local_ao in 0..block.values.ncols() {
                                let row = row_lookup[block.ao_offset + local_ao];
                                output[offset] =
                                    product[row * auxiliary_count + first_auxiliary + auxiliary];
                                offset += 1;
                            }
                        }
                    }
                }
                ProjectionMethod::Full => unreachable!(),
            }
        }
        Ok(())
    }

    fn project_density_restricted(
        &self,
        density: ArrayView2<'_, Real>,
        atom: &ProjectionAtom,
        projected: &mut [Real],
    ) {
        let mut first = atom.blocks.start;
        let mut output_offset = 0;
        while first < atom.blocks.end {
            let first_block = &self.overlap_blocks[first];
            let mut last = first + 1;
            while last < atom.blocks.end
                && self.overlap_blocks[last].aux_offset == first_block.aux_offset
            {
                last += 1;
            }
            for target in &self.overlap_blocks[first..last] {
                let target_output =
                    &mut projected[output_offset..output_offset + target.values.len()];
                for source in &self.overlap_blocks[first..last] {
                    for target_ao in 0..target.values.ncols() {
                        let density_row = density.row(target.ao_offset + target_ao);
                        for auxiliary in 0..source.values.nrows() {
                            let mut contribution = 0.0;
                            for source_ao in 0..source.values.ncols() {
                                contribution += density_row[source.ao_offset + source_ao]
                                    * source.values[[auxiliary, source_ao]];
                            }
                            target_output[auxiliary * target.values.ncols() + target_ao] +=
                                contribution;
                        }
                    }
                }
                output_offset += target.values.len();
            }
            first = last;
        }
    }

    pub(super) fn energy_cn_derivative_from_supported_projection(
        &self,
        projected: &[Real],
        weight_derivatives: ArrayView2<'_, Real>,
    ) -> Result<Array1<Real>> {
        if projected.len() != self.projection_terms_per_target
            || weight_derivatives.ncols() != self.naux
            || !projected.iter().all(|value| value.is_finite())
            || !weight_derivatives.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "ACP supported CN derivative needs finite, compatible inputs".to_string(),
            ));
        }
        let mut populations = Array1::<Real>::zeros(self.naux);
        let mut offset = 0;
        for block in &self.overlap_blocks {
            for auxiliary in 0..block.values.nrows() {
                for local_ao in 0..block.values.ncols() {
                    populations[block.aux_offset + auxiliary] +=
                        block.values[[auxiliary, local_ao]] * projected[offset];
                    offset += 1;
                }
            }
        }
        let mut derivative = Array1::<Real>::zeros(weight_derivatives.nrows());
        for auxiliary in 0..self.naux {
            let population = populations[auxiliary];
            if population == 0.0 {
                continue;
            }
            for atom in 0..weight_derivatives.nrows() {
                derivative[atom] += weight_derivatives[[atom, auxiliary]] * population;
            }
        }
        if !populations.iter().all(|value| value.is_finite())
            || !derivative.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "ACP supported CN derivative contains non-finite values".to_string(),
            ));
        }
        Ok(derivative)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, s};

    fn projector() -> AcpProjectorSource {
        let overlap_blocks = vec![
            AcpProjectorOverlapBlock {
                ao_offset: 0,
                aux_offset: 0,
                values: array![[0.0, -0.25], [0.125, 0.375]],
            },
            AcpProjectorOverlapBlock {
                ao_offset: 5,
                aux_offset: 0,
                values: array![[0.3, -0.4, 0.7], [-0.3, 0.6, 0.1]],
            },
            AcpProjectorOverlapBlock {
                ao_offset: 2,
                aux_offset: 2,
                values: array![[0.2, -0.5]],
            },
            AcpProjectorOverlapBlock {
                ao_offset: 5,
                aux_offset: 2,
                values: array![[0.8, 0.1]],
            },
            AcpProjectorOverlapBlock {
                ao_offset: 4,
                aux_offset: 4,
                values: array![[0.3, 0.0], [-0.1, 0.2], [0.5, -0.4]],
            },
            AcpProjectorOverlapBlock {
                ao_offset: 9,
                aux_offset: 4,
                values: array![[0.6, -0.2], [-0.5, 0.7], [0.1, 0.3]],
            },
        ];
        AcpProjectorSource {
            nao: 11,
            naux: 7,
            projection_terms_per_target: overlap_blocks
                .iter()
                .map(|block| block.values.len())
                .sum(),
            overlap_blocks,
            weights: array![0.4, -0.3, 0.2, -0.5, 0.7, -0.1, 0.6],
            periodic_images: None,
        }
    }

    fn density() -> Array2<Real> {
        Array2::from_shape_fn((11, 11), |(row, col)| {
            ((row * 37 + col * 19 + 11) as Real).sin() * 0.25
        })
    }

    #[test]
    fn restricted_matches_full_bits() {
        let source = projector();
        let storage = density();
        for density in [storage.view(), storage.t(), storage.slice(s![..;-1, ..;-1])] {
            let mut expected = Array2::zeros((source.nao, source.naux));
            source.project_density_generic_serial(density, &mut expected);
            for method in [ProjectionMethod::Full, ProjectionMethod::Restricted] {
                let actual = source
                    .project_density_on_support_with_method(density, &[4, 3], method)
                    .unwrap();
                assert_eq!(actual.len(), source.projection_terms_per_target);
                assert!(actual.len() < source.nao * source.naux);
                let mut offset = 0;
                for block in &source.overlap_blocks {
                    for auxiliary in 0..block.values.nrows() {
                        for local_ao in 0..block.values.ncols() {
                            assert_eq!(
                                actual[offset].to_bits(),
                                expected
                                    [[block.ao_offset + local_ao, block.aux_offset + auxiliary]]
                                .to_bits()
                            );
                            offset += 1;
                        }
                    }
                }
                assert_eq!(source.overlap_blocks[0].values[[0, 0]], 0.0);
                assert!(actual[0].abs() > 0.01);
            }
        }
    }

    #[test]
    fn batched_matches_dense_contractions() {
        let source = projector();
        let storage = density();
        let overlap = source.materialize_overlap();
        let weight_derivatives = array![
            [0.2, -0.1, 0.0, 0.3, -0.4, 0.5, 0.1],
            [0.0, 0.3, -0.2, 0.1, 0.2, -0.1, 0.4],
        ];
        for density in [storage.view(), storage.t(), storage.slice(s![..;-1, ..;-1])] {
            let mut dense = Array2::zeros((source.nao, source.naux));
            source.project_density_generic_serial(density, &mut dense);
            let projected = source
                .project_density_on_support_with_method(density, &[4, 3], ProjectionMethod::Batched)
                .unwrap();
            let mut offset = 0;
            let mut energy = 0.0;
            for block in &source.overlap_blocks {
                for auxiliary in 0..block.values.nrows() {
                    let col = block.aux_offset + auxiliary;
                    for local_ao in 0..block.values.ncols() {
                        let row = block.ao_offset + local_ao;
                        let absolute_sum: Real = (0..source.nao)
                            .map(|source_row| {
                                (density[[row, source_row]] * overlap[[source_row, col]]).abs()
                            })
                            .sum();
                        let tolerance =
                            8.0 * Real::EPSILON * source.nao as Real * absolute_sum + 1.0e-15;
                        assert!(
                            (projected[offset] - dense[[row, col]]).abs() <= tolerance,
                            "projection differs at ({row}, {col})"
                        );
                        energy += source.weights[col]
                            * block.values[[auxiliary, local_ao]]
                            * projected[offset];
                        offset += 1;
                    }
                }
            }
            let hamiltonian = source.hamiltonian().unwrap();
            let reference_energy = super::super::acp_energy(hamiltonian.view(), density).unwrap();
            assert!((energy - reference_energy).abs() < 1.0e-13);
            let expected_cn = source
                .energy_cn_derivative_from_projected(dense.view(), weight_derivatives.view())
                .unwrap();
            let actual_cn = source
                .energy_cn_derivative_from_supported_projection(
                    &projected,
                    weight_derivatives.view(),
                )
                .unwrap();
            for (actual, expected) in actual_cn.iter().zip(expected_cn.iter()) {
                assert!((actual - expected).abs() < 1.0e-13);
            }
        }
    }

    #[test]
    fn parallel_matches_serial() {
        let mut source = projector();
        source.naux = 9;
        source.weights = Array1::zeros(9);
        let density = density();
        let atoms = source.projection_atoms(&[2, 1, 1, 3, 1, 1]).unwrap();
        for method in [ProjectionMethod::Restricted, ProjectionMethod::Batched] {
            let mut expected = vec![0.0; source.projection_terms_per_target];
            source
                .project_density_atoms(density.view(), &atoms, &mut expected, method)
                .unwrap();
            for workers in [2, 3, 4] {
                let mut actual = vec![0.0; expected.len()];
                source
                    .project_density_atoms_parallel(
                        density.view(),
                        &atoms,
                        &mut actual,
                        method,
                        workers,
                    )
                    .unwrap();
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn invalid_inputs_fail() {
        let source = projector();
        for method in [
            ProjectionMethod::Full,
            ProjectionMethod::Restricted,
            ProjectionMethod::Batched,
        ] {
            let wrong_shape = Array2::zeros((10, 11));
            assert!(source
                .project_density_on_support_with_method(wrong_shape.view(), &[4, 3], method)
                .is_err());
            for invalid in [Real::NAN, Real::INFINITY, Real::NEG_INFINITY] {
                let mut density = density();
                density[[0, 0]] = invalid;
                assert!(source
                    .project_density_on_support_with_method(density.view(), &[4, 3], method)
                    .is_err());
            }
            assert!(source
                .project_density_on_support_with_method(density().view(), &[4, 2], method)
                .is_err());
            assert!(source
                .project_density_on_support_with_method(density().view(), &[1, 6], method)
                .is_err());
            let mut overflowing_source = projector();
            for block in &mut overflowing_source.overlap_blocks {
                block.values.fill(Real::MAX);
            }
            assert!(overflowing_source
                .project_density_on_support_with_method(
                    Array2::from_elem((11, 11), 2.0).view(),
                    &[4, 3],
                    method,
                )
                .is_err());
        }
        let projected = vec![Real::NAN; source.projection_terms_per_target];
        assert!(source
            .energy_cn_derivative_from_supported_projection(
                &projected,
                Array2::zeros((2, 7)).view()
            )
            .is_err());
    }

    #[test]
    fn empty_support_is_zero() {
        let source = AcpProjectorSource {
            nao: 2,
            naux: 3,
            overlap_blocks: Vec::new(),
            projection_terms_per_target: 0,
            weights: array![0.5, -0.2, 0.3],
            periodic_images: None,
        };
        for method in [
            ProjectionMethod::Full,
            ProjectionMethod::Restricted,
            ProjectionMethod::Batched,
        ] {
            let projected = source
                .project_density_on_support_with_method(
                    array![[0.8, -0.1], [0.2, 0.45]].view(),
                    &[2, 1],
                    method,
                )
                .unwrap();
            assert!(projected.is_empty());
            let cn = source
                .energy_cn_derivative_from_supported_projection(
                    &projected,
                    Array2::ones((2, 3)).view(),
                )
                .unwrap();
            assert_eq!(cn, Array1::<Real>::zeros(2));
        }
    }

    #[test]
    fn stale_screening_support_fails() {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::origin(), Point3::new(3.0, 0.0, 0.0)],
        )
        .unwrap();
        let shell = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![0.8],
            coefficients: vec![1.0],
            gamma: 0.0,
        };
        let basis =
            BasisSet::from_atom_cgtos(&structure, vec![vec![shell.clone()], vec![shell]]).unwrap();
        let model = AcpModel::new(AcpParameters::from_gxtb_tables()).unwrap();
        let mut moved = structure.clone();
        moved.positions[1][0] = 25.0;
        let source = model.projector_source(&moved, &basis, &[0.0, 0.0]).unwrap();
        assert!(model
            .fixed_density_gradient_components_from_projector_source(
                &structure,
                &basis,
                &[0.0, 0.0],
                &source,
                array![[0.8, -0.1], [-0.1, 0.45]].view(),
                ndarray::Array3::zeros((3, 2, 2)).view(),
            )
            .is_err());
    }

    #[test]
    fn cn_overflow_fails() {
        let source = AcpProjectorSource {
            nao: 1,
            naux: 1,
            overlap_blocks: vec![AcpProjectorOverlapBlock {
                ao_offset: 0,
                aux_offset: 0,
                values: array![[1.0]],
            }],
            projection_terms_per_target: 1,
            weights: array![1.0],
            periodic_images: None,
        };
        assert!(source
            .energy_cn_derivative_from_supported_projection(&[Real::MAX], array![[2.0]].view())
            .is_err());
    }

    #[test]
    fn cancellation_matches_scalar_projection() {
        let mut blocks = Vec::new();
        for auxiliary in 0..2 {
            for ao_offset in (0..96).step_by(3) {
                blocks.push(AcpProjectorOverlapBlock {
                    ao_offset,
                    aux_offset: auxiliary,
                    values: Array2::from_shape_fn((1, 3), |(_, col)| {
                        if (ao_offset + col) % 2 == 0 {
                            0.5
                        } else {
                            -0.5
                        }
                    }),
                });
            }
        }
        let source = AcpProjectorSource {
            nao: 96,
            naux: 2,
            overlap_blocks: blocks,
            projection_terms_per_target: 192,
            weights: array![0.5, -0.2],
            periodic_images: None,
        };
        let density = Array2::from_shape_fn((96, 96), |(row, col)| {
            1.0e8 + ((row * 17 + col * 3) as Real).sin()
        });
        let mut scalar = Array2::zeros((96, 2));
        source.project_density_generic_serial(density.view(), &mut scalar);
        let actual = source
            .project_density_on_support_with_method(density.view(), &[2], ProjectionMethod::Batched)
            .unwrap();
        let mut offset = 0;
        for block in &source.overlap_blocks {
            for local_ao in 0..3 {
                let row = block.ao_offset + local_ao;
                let absolute_sum: Real =
                    density.row(row).iter().map(|value| 0.5 * value.abs()).sum();
                let bound = 8.0 * Real::EPSILON * 96.0 * absolute_sum;
                assert!((actual[offset] - scalar[[row, block.aux_offset]]).abs() <= bound);
                offset += 1;
            }
        }
    }

    #[test]
    fn screened_derivatives_match_differences() {
        use crate::xtb::gxtb::environment::gxtb_internal_coordination_numbers_with_derivatives;
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen; 3],
            vec![
                Point3::origin(),
                Point3::new(1.2, 0.4, 0.2),
                Point3::new(12.0, 0.3, -0.1),
            ],
        )
        .unwrap();
        let shell = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![0.8],
            coefficients: vec![1.0],
            gamma: 0.0,
        };
        let atom_shells = vec![vec![shell]; 3];
        let basis = BasisSet::from_atom_cgtos(&structure, atom_shells.clone()).unwrap();
        let model = AcpModel::new(AcpParameters {
            global: AcpGlobalParameters {
                coefficient_cn_scale: 0.15,
            },
            elements: vec![AcpElementParameters {
                atomic_number: 1,
                average_coordination_number: 1.0,
                channels: vec![
                    AcpChannelParameters {
                        angular: 0,
                        coefficient: 0.4,
                        exponent: 0.2,
                    },
                    AcpChannelParameters {
                        angular: 1,
                        coefficient: -0.3,
                        exponent: 2.0,
                    },
                    AcpChannelParameters {
                        angular: 2,
                        coefficient: 0.2,
                        exponent: 0.5,
                    },
                ],
            }],
        })
        .unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let (cn, dcndr, _) =
            gxtb_internal_coordination_numbers_with_derivatives(&structure, translations.view())
                .unwrap();
        let source = model.projector_source(&structure, &basis, &cn).unwrap();
        let mut supports = vec![0; source.naux];
        for block in &source.overlap_blocks {
            for auxiliary in block.aux_offset..block.aux_offset + block.values.nrows() {
                supports[auxiliary] += block.values.ncols();
            }
        }
        assert!(supports.iter().max() > supports.iter().min());
        let density = array![[0.8, 0.03, -0.02], [0.03, 0.6, 0.04], [-0.02, 0.04, 0.5]];
        let derivative_shells: Vec<_> = atom_shells
            .iter()
            .enumerate()
            .map(|(atom, shells)| {
                let mut shells = shells.clone();
                shells[0].coefficients[0] = 0.2 + 0.03 * atom as Real;
                shells
            })
            .collect();
        let actual = model
            .fixed_density_gradient_components_and_basis_derivative_impl(
                &structure,
                &basis,
                &cn,
                &source,
                density.view(),
                dcndr.view(),
                Some(&derivative_shells),
            )
            .unwrap();
        let full_projection = source.project_density(density.view()).unwrap();
        let weight_derivatives = model.auxiliary_weight_cn_derivatives(&structure).unwrap();
        let cn_response = source
            .energy_cn_derivative_from_projected(full_projection.view(), weight_derivatives.view())
            .unwrap();
        let mut largest_cn: Real = 0.0;
        for atom in 0..3 {
            for axis in 0..3 {
                let expected: Real = (0..3)
                    .map(|cn_atom| cn_response[cn_atom] * dcndr[[axis, atom, cn_atom]])
                    .sum();
                largest_cn = largest_cn.max(expected.abs());
                assert!(
                    (actual.fixed_density.cn_coefficient[[atom, axis]] - expected).abs() < 1e-13
                );
            }
        }
        assert!(largest_cn > 1.0e-8);
        let energy_at = |structure: &Structure, basis: &BasisSet| {
            let (cn, _, _) =
                gxtb_internal_coordination_numbers_with_derivatives(structure, translations.view())
                    .unwrap();
            let hamiltonian = model.hamiltonian(structure, basis, &cn).unwrap();
            super::super::acp_energy(hamiltonian.view(), density.view()).unwrap()
        };
        let total = actual.fixed_density.total();
        let step = 1.0e-5;
        for atom in 0..3 {
            for axis in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][axis] += step;
                minus.positions[atom][axis] -= step;
                let numeric = (energy_at(&plus, &basis) - energy_at(&minus, &basis)) / (2.0 * step);
                assert!((total[[atom, axis]] - numeric).abs() < 2.0e-8);
            }
            let mut plus = atom_shells.clone();
            let mut minus = atom_shells.clone();
            plus[atom][0].coefficients[0] += step * derivative_shells[atom][0].coefficients[0];
            minus[atom][0].coefficients[0] -= step * derivative_shells[atom][0].coefficients[0];
            let plus = BasisSet::from_atom_cgtos(&structure, plus).unwrap();
            let minus = BasisSet::from_atom_cgtos(&structure, minus).unwrap();
            let numeric =
                (energy_at(&structure, &plus) - energy_at(&structure, &minus)) / (2.0 * step);
            assert!((actual.projected_overlap_basis_derivative[atom] - numeric).abs() < 2.0e-8);
        }
    }
}
