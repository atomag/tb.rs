//! Finite device preparation and the public basis handoff.
use super::*;
use crate::basis::r#type::Cgto;
use crate::scf::f32_native::WebGpuContext;
use crate::xtb::gxtb_param_data as constants;

// The element tables contain positive normal offsets. Round their geometric
// mean once at compile time, with the same binary64 product as the CPU.
const fn offset_root(product: f64) -> f64 {
    if product == 0.0 {
        return 0.0;
    }
    let bits = product.to_bits();
    let exponent = (bits >> 52) as i32 - 1023;
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    let scaled = (mantissa as u128) << (52 + (exponent & 1));
    let root = scaled.isqrt();
    // The midpoint squared is root^2 + root + 1/4.
    let rounded = root + ((scaled - root * root > root) as u128);
    f64::from_bits(((((exponent >> 1) + 1022) as u64) << 52) + rounded as u64)
}

static PAIR_CONSTANTS: [[Real; 4]; constants::MAX_ELEM_PAIR] = {
    let mut rows = [[0.0; 4]; constants::MAX_ELEM_PAIR];
    let mut i = 0;
    while i < constants::MAX_ELEM {
        let mut j = 0;
        while j <= i {
            let index = i * (i + 1) / 2 + j;
            let a = if i < 2 { REPULSION_SECOND_ORDER_LIGHT } else { REPULSION_SECOND_ORDER_HEAVY };
            let b = if j < 2 { REPULSION_SECOND_ORDER_LIGHT } else { REPULSION_SECOND_ORDER_HEAVY };
            rows[index] = [
                offset_root(constants::REP_ROFFSET[i] * constants::REP_ROFFSET[j]),
                0.5 * (constants::REP_K1[i] + constants::REP_K1[j]),
                constants::VDW_RAD_PAIR[index] * 0.5
                    * (constants::REP_RVDW_SCALE[i] + constants::REP_RVDW_SCALE[j]),
                0.5 * (a + b),
            ];
            j += 1;
        }
        i += 1;
    }
    rows
};

// Each atom owns a basis type because its contraction depends on its environment.
// The device needs the shell layout before it can produce the primitive values.
fn topology(numbers: &[usize]) -> Result<BasisSet> {
    let table = shared_gxtb_basis_table();
    let nat = numbers.len();
    let mut basis = BasisSet {
        intcut: 25.0,
        min_alpha: Real::INFINITY,
        atomic_numbers: numbers.to_vec(),
        atom_types: (0..nat).collect(),
        ..BasisSet::default()
    };
    for (atom, &z) in numbers.iter().enumerate() {
        let element = table.element(z)
            .ok_or_else(|| Error::InvalidInput("missing molecular basis template".into()))?;
        let count = element.shells.len();
        basis.ish_at.push(basis.nsh);
        basis.nsh_at.push(count);
        basis.nsh_id.push(count);
        for shell in &element.shells {
            let l = shell.angular;
            let size = 2 * l + 1;
            basis.maxl = basis.maxl.max(l);
            basis.iao_sh.push(basis.nao);
            basis.nao_sh.push(size);
            basis.sh2at.push(atom);
            basis.sh2type.push(atom);
            basis.nao += size;
            basis.ao2at.resize(basis.nao, atom);
            basis.ao2sh.resize(basis.nao, basis.nsh);
            basis.nsh += 1;
        }
    }
    Ok(basis)
}

fn unpack(hi: f32, lo: f32) -> Real {
    Real::from(hi) + Real::from(lo)
}

fn install_primitives(basis: &mut BasisSet, values: &[[f32; 4]]) -> Result<()> {
    let table = shared_gxtb_basis_table();
    let nat = basis.nsh_at.len();
    let mut shells = vec![Vec::new(); nat * (basis.maxl + 1)];
    let mut offset = 0;
    for (atom, &z) in basis.atomic_numbers.iter().enumerate() {
        let element = table.element(z)
            .ok_or_else(|| Error::InvalidInput("missing molecular basis template".into()))?;
        for (local, shell) in element.shells.iter().enumerate() {
            let nprim = shell.primitives.len();
            let end = offset + nprim;
            let primitives = values.get(offset..end)
                .ok_or_else(|| Error::InvalidInput("incomplete device primitive data".into()))?;
            let mut exponents = Vec::with_capacity(nprim);
            let mut coefficients = Vec::with_capacity(nprim);
            for &[a, c, da, dc] in primitives {
                let exponent = unpack(a, da);
                let coefficient = unpack(c, dc);
                if !exponent.is_finite() || exponent <= 0.0 || !coefficient.is_finite() {
                    return Err(Error::Numerical("invalid normalized device primitive".into()));
                }
                basis.min_alpha = basis.min_alpha.min(exponent);
                exponents.push(exponent);
                coefficients.push(coefficient);
            }
            shells[local * nat + atom] = vec![Cgto {
                angular: shell.angular, nprim, exponents, coefficients, gamma: 0.0,
            }];
            offset = end;
        }
    }
    if offset != values.len() {
        return Err(Error::InvalidInput("unexpected device primitive count".into()));
    }
    basis.cgtos = shells;
    Ok(())
}

impl Model {
    pub(crate) fn molecular_device_tables(structure: &Structure) -> Result<Self> {
        let atom_map = AtomMap::from_structure(structure)?;
        let species = atom_map.unique_atomic_numbers();
        let element = ElementRepulsionParameters::from_gxtb_tables();
        element.validate_pair_atomic_numbers(species)?;
        let pairs = Array2::from_shape_fn((species.len(), species.len()), |(i, j)| {
            let index = vdw_pair_table_index(species[i], species[j]).expect("validated species");
            let [r_offset, first_order, scale, second_order] = PAIR_CONSTANTS[index];
            GxtbRepulsionPairParameters {
                r_offset,
                inverse: GxtbRepulsionInverseKernel {
                    first_order, scale, second_order,
                    third_order: REPULSION_THIRD_ORDER,
                    fourth_order: REPULSION_FOURTH_ORDER,
                },
                damping: GxtbRepulsionDamping {
                    primary_exponent: REPULSION_PRIMARY_EXPONENT,
                    secondary_exponent: REPULSION_SECONDARY_EXPONENT,
                    secondary_alpha_scale: REPULSION_SECONDARY_ALPHA_SCALE,
                    secondary_weight: REPULSION_SECONDARY_WEIGHT,
                },
            }
        });
        let repulsion = RepulsionModel::new(element, GxtbRepulsionParameters {
            pairs, cutoff: DEFAULT_REPULSION_CUTOFF,
        });
        repulsion.validate_atom_map(&atom_map)?;
        Ok(Self {
            atom_map,
            eeqbc2025: Eeqbc2025Model::from_structure(structure)?,
            eeqbc2025_parameters: Eeqbc2025Parameters::gxtb_2025(),
            eeqbc_fragment: None,
            local_response: None,
            gamma_exchange_truncation: None,
            repulsion,
        })
    }

    pub(super) fn prepare_finite_device(
        &self,
        structure: &Structure,
        derivative_capability: ResponseLevel,
        context: &WebGpuContext,
    ) -> Result<PreparedSystem> {
        self.atom_map.validate_structure(structure)?;
        let numbers = self.atomic_numbers();
        if numbers.is_empty() || !structure.total_charge.is_finite()
            || numbers.iter().any(|&z| !(1..=D4S_REV_CN_MAX_ATOMIC_NUMBER).contains(&z))
        {
            return Err(Error::InvalidInput("invalid resident molecular topology or charge".into()));
        }
        let basis = topology(numbers)?;
        let device = context.prepare_periodic_one_electron_f32(self, structure, &basis, &basis)?;
        let translations = Array2::zeros((1, 3));
        let source = Arc::new((structure.clone(), translations.clone()));
        // Keep host numerical views empty until the public calculation requests them.
        let state = AtomicEnvironment {
            atomic_numbers: numbers.to_vec(),
            positions: self.positions_from_structure(structure)?,
            translations,
            coordination_numbers: CoordinationChannels {
                eeqbc: Array1::zeros(0),
                qvszp: Array1::zeros(0),
                internal: Arc::new(Array1::zeros(0)),
                d4s_rev: D4Coordination::Deferred { source, values: Default::default() },
            },
            qvszp_charges: Array1::zeros(0),
            eeqbc_charges: Array1::zeros(0),
            qvszp_effective_charges: Array1::zeros(0),
            h0_qvszp_effective_charges: Array1::zeros(0),
        };
        Ok(PreparedSystem {
            eeqbc_fragment_spec: None,
            local_response_table: self.local_response.clone(),
            gamma_exchange_truncation: self.gamma_exchange_truncation,
            derivative_capability,
            internal_coordination_derivatives: None,
            state,
            h0_basis: basis.clone(),
            acp_basis: basis,
            integrals: HamiltonianIntegrals::empty(),
            scf_integrals: HamiltonianIntegrals::empty(),
            acp_source: None,
            one_electron: Hamiltonian {
                h_eht: Array2::zeros((0, 0)),
                h_h1_anisotropy: Array2::zeros((0, 0)),
                h_acp: Array2::zeros((0, 0)),
                hamiltonian: Array2::zeros((0, 0)),
            },
            device_one_electron: Some(device),
            molecular_basis_derivatives: None,
            atomic_increment_energies: self.atomic_increment_energies()?,
            atomic_increment_energy: 0.0,
            repulsion_energies: None,
            repulsion_energy: None,
        })
    }
}

impl PreparedSystem {
    pub(crate) fn stage_finite_update(
        &self,
        context: &WebGpuContext,
        structure: &Structure,
    ) -> Result<Self> {
        let previous = self.device_one_electron.as_ref()
            .ok_or_else(|| Error::InvalidInput("missing finite one-electron graph".into()))?;
        let device = context.stage_finite_one_electron_update(previous, structure)?;
        let mut next = self.clone();
        next.device_one_electron = Some(device);
        let state = &mut next.state;
        for (mut row, point) in state.positions.outer_iter_mut().zip(structure.positions.iter()) {
            row[0] = point.x;
            row[1] = point.y;
            row[2] = point.z;
        }
        state.coordination_numbers.d4s_rev = D4Coordination::Deferred {
            source: Arc::new((structure.clone(), state.translations.clone())),
            values: Default::default(),
        };
        Ok(next)
    }

    pub(crate) fn install_finite_integrals(
        &mut self,
        context: &WebGpuContext,
        requested: ResponseLevel,
    ) -> Result<()> {
        let device = self.device_one_electron.as_ref()
            .ok_or_else(|| Error::InvalidInput("missing molecular one-electron buffers".into()))?;
        (self.one_electron, self.scf_integrals) =
            context.materialize_gxtb_one_electron(&self.acp_basis, device)?;
        if requested == ResponseLevel::Gradient {
            let channels = &self.state.coordination_numbers;
            let D4Coordination::Deferred { source, .. } = &channels.d4s_rev else {
                return Err(Error::InvalidInput("missing molecular descriptor source".into()));
            };
            self.internal_coordination_derivatives = Some(CoordinationDerivatives {
                coordination_numbers: Arc::clone(&channels.internal),
                source: Some(Arc::clone(source)),
                derivatives: Default::default(),
            });
            self.acp_source = Some(AcpModel::new(AcpParameters::from_gxtb_tables())?
                .projector_source(&source.0, &self.acp_basis, channels.internal())?);
        }
        self.derivative_capability = requested;
        // Explicit host response uses its own derivative representation.
        self.device_one_electron = None;
        Ok(())
    }

    // The public API exposes normalized primitives before the first SCF cycle.
    // Read persistent descriptor fields in the same ticket, even after reverse.
    pub(crate) fn install_finite_basis(&mut self, context: &WebGpuContext) -> Result<()> {
        let device = self.device_one_electron.as_ref()
            .ok_or_else(|| Error::InvalidInput("missing molecular one-electron buffers".into()))?;
        let nat = self.state.atomic_numbers.len();
        let increments = self.atomic_increment_energies.as_slice()
            .ok_or_else(|| Error::InvalidInput("noncontiguous increment constants".into()))?;
        context.read_finite_basis(device, increments, |atoms, normal, h0, increment| {
            if atoms.len() != nat || !increment.is_finite()
                || atoms.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(Error::Numerical("invalid device descriptor packet".into()));
            }
            install_primitives(&mut self.acp_basis, normal)?;
            install_primitives(&mut self.h0_basis, h0)?;
            let state = &mut self.state;
            let channel = |word: usize| Array1::from_iter(atoms.iter().map(|a| Real::from(a[word])));
            let pair = |word: usize| Array1::from_iter(atoms.iter().map(|a| unpack(a[word], a[word + 1])));
            state.coordination_numbers.internal = Arc::new(pair(0));
            state.coordination_numbers.qvszp = pair(2);
            state.coordination_numbers.eeqbc = channel(4);
            state.eeqbc_charges = channel(5);
            state.qvszp_charges = state.eeqbc_charges.clone();
            state.qvszp_effective_charges = channel(6);
            state.h0_qvszp_effective_charges = channel(7);
            self.atomic_increment_energy = increment;
            Ok(())
        })
    }
}
