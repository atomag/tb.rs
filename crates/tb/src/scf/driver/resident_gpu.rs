use crate::error::{Error, Result};
use crate::scf::types::{ScfSettings, ScfTranslationBlockPolicy};
use mctc::io::{PeriodicBoundary, Structure};

pub(super) const RESIDENT_SCF_MAX_NAO: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ResidentScfEligibilityInput {
    pub(super) periodic: PeriodicBoundary,
    pub(super) nao: usize,
    pub(super) total_electrons: usize,
    pub(super) requested_unpaired: usize,
    pub(super) generic_spin_polarized: bool,
    pub(super) temperature: f64,
    pub(super) kdiis: bool,
    pub(super) auto_trah: bool,
    pub(super) trah: bool,
    pub(super) translation_blocks: ScfTranslationBlockPolicy,
    pub(super) external_field: bool,
    pub(super) symmetrize_blocks: bool,
    pub(super) macrocycle_traces: bool,
    pub(super) dense_exchange_owner: bool,
    pub(super) webgpu_context: bool,
}

impl ResidentScfEligibilityInput {
    pub(super) fn from_runtime(
        structure: &Structure,
        nao: usize,
        total_electrons: usize,
        generic_spin_polarized: bool,
        settings: &ScfSettings,
        dense_exchange_owner: bool,
        webgpu_context: bool,
    ) -> Self {
        Self {
            periodic: structure.periodic,
            nao,
            total_electrons,
            requested_unpaired: structure.num_unpaired,
            generic_spin_polarized,
            temperature: settings.temperature,
            kdiis: settings.kdiis.enabled,
            auto_trah: settings.auto_trah.enabled,
            trah: settings.trah.enabled,
            translation_blocks: settings.execution.translation_blocks,
            external_field: settings.external_electric_field.is_some(),
            symmetrize_blocks: settings.symmetrize_blocks,
            macrocycle_traces: settings.collect_macrocycle_traces,
            dense_exchange_owner,
            webgpu_context,
        }
    }
}

pub(super) fn validate_resident_scf_eligibility(input: ResidentScfEligibilityInput) -> Result<()> {
    if input.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF currently requires a finite structure".to_string(),
        ));
    }
    if input.nao == 0 || input.nao > RESIDENT_SCF_MAX_NAO {
        return Err(Error::InvalidInput(format!(
            "resident g-xTB WebGPU SCF requires 1..={RESIDENT_SCF_MAX_NAO} AOs, got {}",
            input.nao
        )));
    }
    if input.requested_unpaired != 0 || input.generic_spin_polarized {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF currently requires a restricted closed-shell state"
                .to_string(),
        ));
    }
    if input.total_electrons % 2 != 0 {
        return Err(Error::InvalidInput(format!(
            "resident g-xTB WebGPU SCF requires an even integer electron count, got {}",
            input.total_electrons
        )));
    }
    if !input.temperature.is_finite() || input.temperature.abs() > f64::EPSILON {
        return Err(Error::InvalidInput(format!(
            "resident g-xTB WebGPU SCF requires zero-temperature integer occupations, got {}",
            input.temperature
        )));
    }
    if input.kdiis || input.auto_trah || input.trah {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF is incompatible with host KDIIS/AutoTRAH/TRAH".to_string(),
        ));
    }
    if matches!(
        input.translation_blocks,
        ScfTranslationBlockPolicy::Enabled | ScfTranslationBlockPolicy::ForcedDiagnostic
    ) {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not support periodic translation-block solvers"
                .to_string(),
        ));
    }
    if input.external_field {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not yet support an external electric field".to_string(),
        ));
    }
    if input.symmetrize_blocks || input.macrocycle_traces {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not support host block projection or macrocycle traces"
                .to_string(),
        ));
    }
    if !input.dense_exchange_owner {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF requires the released dense KFOCK owner".to_string(),
        ));
    }
    if !input.webgpu_context {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF requires a calculation-owned WebGPU context".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eligible() -> ResidentScfEligibilityInput {
        ResidentScfEligibilityInput {
            periodic: PeriodicBoundary::None,
            nao: 66,
            total_electrons: 72,
            requested_unpaired: 0,
            generic_spin_polarized: false,
            temperature: 0.0,
            kdiis: false,
            auto_trah: false,
            trah: false,
            translation_blocks: ScfTranslationBlockPolicy::Automatic,
            external_field: false,
            symmetrize_blocks: false,
            macrocycle_traces: false,
            dense_exchange_owner: true,
            webgpu_context: true,
        }
    }

    #[test]
    fn finite_restricted_integer_compact_request_is_eligible() {
        validate_resident_scf_eligibility(eligible()).expect("eligible resident request");
    }

    #[test]
    fn resident_request_rejects_each_unsupported_boundary() {
        let mutations: [fn(&mut ResidentScfEligibilityInput); 10] = [
            |x| x.periodic = PeriodicBoundary::Bulk,
            |x| x.nao = RESIDENT_SCF_MAX_NAO + 1,
            |x| x.total_electrons += 1,
            |x| x.requested_unpaired = 2,
            |x| x.temperature = 1.0e-6,
            |x| x.kdiis = true,
            |x| x.translation_blocks = ScfTranslationBlockPolicy::Enabled,
            |x| x.external_field = true,
            |x| x.dense_exchange_owner = false,
            |x| x.webgpu_context = false,
        ];
        for mutate in mutations {
            let mut input = eligible();
            mutate(&mut input);
            assert!(validate_resident_scf_eligibility(input).is_err());
        }
    }
}
