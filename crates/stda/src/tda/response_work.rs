//! Lifetime-separated storage for the established packed linear-response algorithm.
use super::*;

/// Only completed 3x3 tensors are cached; memory stays bounded independently
/// of the requested frequency count. Keys match the actual f32 shifted operator.
#[derive(Debug, Default)]
struct DynamicTensorCache {
    entries: [Option<(u32, [[Real; 3]; 3])>; 8],
    next: usize,
}

impl DynamicTensorCache {
    fn get(&self, omega2: f32) -> Option<[[Real; 3]; 3]> {
        self.entries
            .iter()
            .flatten()
            .find_map(|(key, tensor)| (*key == omega2.to_bits()).then_some(*tensor))
    }

    fn insert(&mut self, omega2: f32, tensor: [[Real; 3]; 3]) {
        self.entries[self.next] = Some((omega2.to_bits(), tensor));
        self.next = (self.next + 1) % self.entries.len();
    }
}

#[derive(Debug)]
pub(crate) struct LinearResponseProblem {
    matrices: ResponseMatrices,
    dipoles: Vec<[Real; 3]>,
    inverse_amb: Option<Vec<f32>>,
    static_tensor: Option<[[Real; 3]; 3]>,
    dynamic_tensors: DynamicTensorCache,
}

#[derive(Debug, Default)]
pub(crate) struct LinearResponseWorkspace {
    factors: Vec<f32>,
    pivot: Vec<i32>,
    solution: Array2<f32>,
    solution_capacity: usize,
    pub(crate) allocations: u64,
    pub(crate) factorizations: u64,
    pub(crate) inversions: u64,
}

impl LinearResponseWorkspace {
    fn prepare(&mut self, n: usize) {
        let packed = packed_upper_len(n);
        if self.factors.capacity() < packed {
            self.allocations += 1;
        }
        self.factors.resize(packed, 0.0);
        if self.pivot.capacity() < n {
            self.allocations += 1;
        }
        self.pivot.resize(n, 0);
        if self.solution.dim() != (n, 3) {
            let (mut data, offset) = std::mem::take(&mut self.solution).into_raw_vec_and_offset();
            debug_assert!(offset.is_none_or(|value| value == 0));
            if data.capacity() < n * 3 {
                self.allocations += 1;
            }
            data.resize(n * 3, 0.0);
            self.solution_capacity = data.capacity();
            self.solution = Array2::from_shape_vec((n, 3), data)
                .expect("workspace shape matches its contiguous backing storage");
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.factors.capacity() * size_of::<f32>()
            + self.pivot.capacity() * size_of::<i32>()
            + self.solution_capacity * size_of::<f32>()
    }
}

impl LinearResponseProblem {
    pub(crate) fn packed_matrix_bytes(&self) -> usize {
        (self.matrices.apb.capacity()
            + self.matrices.amb.capacity()
            + self.inverse_amb.as_ref().map_or(0, Vec::capacity))
            * size_of::<f32>()
    }

    pub(crate) fn new(
        structure: &Structure,
        ground: &StdaGroundState,
        nstates: usize,
        geometry: &ResponseGeometry,
    ) -> Result<Self> {
        let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
            return Err(Error::UnsupportedProperty(
                "sTDA linear response is closed-shell only; unrestricted parity is not mapped"
                    .into(),
            ));
        };
        let orbitals = std2_response_orbitals(orbitals);
        let problem = closed_space(structure, ground, &orbitals, nstates, geometry)?;
        let matrices = closed_response_matrices(
            &problem.transitions,
            &problem.atom_charges,
            &geometry.gamma_j,
            &geometry.gamma_k,
        );
        let dipoles = closed_transition_dipoles(&problem.transitions, &orbitals, &ground.dipole);
        if matrices
            .apb
            .iter()
            .chain(&matrices.amb)
            .any(|v| !v.is_finite())
            || dipoles.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Numerical(
                "nonfinite prepared linear-response matrix or dipole".into(),
            ));
        }
        Ok(Self {
            matrices,
            dipoles,
            inverse_amb: None,
            static_tensor: None,
            dynamic_tensors: DynamicTensorCache::default(),
        })
    }

    pub(crate) fn tensors(
        &mut self,
        frequencies: &[Real],
        work: &mut LinearResponseWorkspace,
    ) -> Result<Vec<FrequencyPolarizability>> {
        let n = self.matrices.n;
        if frequencies.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(Error::InvalidInput(
                "response frequencies must be finite and nonnegative".into(),
            ));
        }
        if frequencies.iter().any(|&f| {
            let omega = std2_response_omega_ha(f);
            !(omega * omega).is_finite()
        }) {
            return Err(Error::InvalidInput(
                "response frequency exceeds the f32 solver range".into(),
            ));
        }
        if self.inverse_amb.is_none() && frequencies.iter().any(|&v| v != 0.0) {
            let inverse =
                invert_packed_upper_f32(&self.matrices.amb, n, "sTDA linear response A-B")?;
            if inverse.iter().any(|v| !v.is_finite()) {
                return Err(Error::Numerical("nonfinite sTDA A-B inverse".into()));
            }
            self.inverse_amb = Some(inverse);
            // Every subsequent solve uses the inverse. Retaining both packed
            // matrices would duplicate O(n^2) state without a remaining reader.
            self.matrices.amb = Vec::new();
            work.inversions += 1;
        }
        let mut tensors = Vec::with_capacity(frequencies.len());
        for &frequency_ev in frequencies {
            if frequency_ev == 0.0 {
                if let Some(tensor) = self.static_tensor {
                    tensors.push(FrequencyPolarizability::from_tensor(frequency_ev, tensor));
                    continue;
                }
            }
            let omega = std2_response_omega_ha(frequency_ev);
            let omega2 = omega * omega;
            if let Some(tensor) = self.dynamic_tensors.get(omega2) {
                tensors.push(FrequencyPolarizability::from_tensor(frequency_ev, tensor));
                continue;
            }
            work.prepare(n);
            if omega2 == 0.0 {
                work.factors.copy_from_slice(&self.matrices.apb);
            } else {
                let inverse = self
                    .inverse_amb
                    .as_ref()
                    .expect("nonzero frequencies prepared A-B inverse");
                // Assemble (A+B)-omega^2*(A-B)^-1 directly into factor storage.
                // Keep multiplication and subtraction separate for source f32 parity.
                for ((value, &apb), &inverse) in
                    work.factors.iter_mut().zip(&self.matrices.apb).zip(inverse)
                {
                    *value = apb - omega2 * inverse;
                }
            }
            for (idx, dipole) in self.dipoles.iter().enumerate() {
                work.solution[[idx, 0]] = (-2.0 * dipole[0]) as f32;
                work.solution[[idx, 1]] = (-2.0 * dipole[1]) as f32;
                work.solution[[idx, 2]] = (-2.0 * dipole[2]) as f32;
            }
            ssptrf_upper_f32_in_place(&mut work.factors, n, &mut work.pivot)?;
            work.factorizations += 1;
            ssptrs_upper_f32_in_place(&work.factors, n, &work.pivot, &mut work.solution)?;
            let mut tensor = [[0.0_f32; 3]; 3];
            for idx in 0..n {
                let dipole = self.dipoles[idx];
                for row in 0..3 {
                    for col in row..3 {
                        tensor[row][col] = (tensor[row][col] as Real
                            - 2.0 * dipole[row] * work.solution[[idx, col]] as Real)
                            as f32;
                    }
                }
            }
            for row in 1..3 {
                for col in 0..row {
                    tensor[row][col] = tensor[col][row];
                }
            }
            if tensor.iter().flatten().any(|v| !v.is_finite()) {
                return Err(Error::Numerical("nonfinite sTDA response tensor".into()));
            }
            let tensor = tensor.map(|row| row.map(|v| v as Real));
            if frequency_ev == 0.0 {
                self.static_tensor = Some(tensor);
            } else {
                self.dynamic_tensors.insert(omega2, tensor);
            }
            tensors.push(FrequencyPolarizability::from_tensor(frequency_ev, tensor));
        }
        Ok(tensors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_capacity_survives_active_space_shape_changes() {
        let mut work = LinearResponseWorkspace::default();
        work.prepare(7);
        let pointers = (
            work.factors.as_ptr(),
            work.pivot.as_ptr(),
            work.solution.as_ptr(),
        );
        let retained = work.retained_bytes();
        for n in [3, 6, 2, 7] {
            work.prepare(n);
            assert_eq!(work.solution.dim(), (n, 3));
            assert_eq!(work.allocations, 3);
            assert_eq!(work.retained_bytes(), retained);
            assert_eq!(
                (
                    work.factors.as_ptr(),
                    work.pivot.as_ptr(),
                    work.solution.as_ptr()
                ),
                pointers
            );
        }
    }

    #[test]
    fn cached_in_place_response_is_bit_identical_to_the_original_packed_algorithm() {
        let matrices = ResponseMatrices {
            apb: vec![0.8, 0.04, 1.1, -0.02, 0.03, 1.4],
            amb: vec![0.6, -0.01, 0.9, 0.02, 0.015, 1.2],
            n: 3,
        };
        let dipoles = vec![[0.7, -0.3, 0.2], [0.1, 0.4, -0.2], [-0.5, 0.2, 0.6]];
        let mut cached = LinearResponseProblem {
            matrices: ResponseMatrices {
                apb: matrices.apb.clone(),
                amb: matrices.amb.clone(),
                n: 3,
            },
            dipoles: dipoles.clone(),
            inverse_amb: None,
            static_tensor: None,
            dynamic_tensors: DynamicTensorCache::default(),
        };
        let mut work = LinearResponseWorkspace::default();
        for index in 0..8 {
            let frequencies = [0.0, 0.4 + index as f64 * 0.01, 1.16];
            assert_eq!(
                cached.tensors(&frequencies, &mut work).unwrap(),
                linear_response_tensors(&matrices, &dipoles, &frequencies).unwrap()
            );
            assert_eq!(work.allocations, 3);
            assert_eq!(work.inversions, 1);
        }
        assert_eq!(work.factorizations, 10);
        let count = work.factorizations;
        cached.tensors(&[0.0, 1.16, 0.47, 1.16], &mut work).unwrap();
        assert_eq!(work.factorizations, count);
        // More distinct operators than cache slots must evict without changing results.
        for index in 0..20 {
            let frequency = 2.0 + index as f64 * 0.03;
            assert_eq!(
                cached.tensors(&[frequency], &mut work).unwrap(),
                linear_response_tensors(&matrices, &dipoles, &[frequency]).unwrap()
            );
        }
        assert_eq!(cached.dynamic_tensors.entries.len(), 8);
        let count = work.factorizations;
        assert!(cached.tensors(&[f64::MAX], &mut work).is_err());
        assert_eq!(work.factorizations, count);
        assert_eq!(cached.matrices.amb.capacity(), 0);
        assert_eq!(cached.packed_matrix_bytes(), 2 * 6 * size_of::<f32>());
        assert!(cached.tensors(&[f64::INFINITY], &mut work).is_err());
    }
}
