use crate::xtb::singlepoint::SinglepointOutput;
use crate::error::{Error, Result};
use crate::electronic::ElectronicState;
use crate::xtb::common::PreparedXtbSystem;
use crate::xtb::singlepoint::{xtb_singlepoint, ScfOptions};
use mctc::io::Structure;

/// Execute a GFN2 or g-xTB single point and retain the accepted final
/// wavefunction for all downstream artifact writers.
pub fn execute_xtb_singlepoint(
    calculator: &impl PreparedXtbSystem,
    structure: &Structure,
    initial_wavefunction: Option<ElectronicState>,
    settings: ScfOptions,
) -> Result<SinglepointOutput> {
    ensure_shared_xtb_method(calculator)?;

    let mut wavefunction = match initial_wavefunction {
        Some(wavefunction) => wavefunction,
        None => ElectronicState::new(&calculator.basis, structure)?,
    };
    let mut result = xtb_singlepoint(structure, calculator, &mut wavefunction, settings)?;
    result.electronic_state = Some(wavefunction);
    Ok(result)
}

pub fn ensure_shared_xtb_method(calculator: &impl PreparedXtbSystem) -> Result<()> {
    if calculator.h0.is_gfn2() || calculator.h0.is_gxtb() {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "shared xTB execution currently supports GFN2-xTB and g-xTB, not {}",
        calculator.method()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::common::PreparedXtbSystem;
    use crate::xtb::singlepoint::ScfOptions;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    fn water() -> Structure {
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap()
    }

    #[test]
    fn shared_execution_returns_final_state_for_gfn2_and_gxtb() {
        let structure = water();
        for calculator in [
            crate::xtb::gfn2::Gfn2System::new(&structure).unwrap(),
            crate::xtb::gxtb::GxtbSystem::new(&structure, crate::xtb::gxtb::ResponseLevel::Gradient).unwrap(),
        ] {
            let output =
                execute_xtb_singlepoint(&calculator, &structure, None, ScfOptions::default())
                    .unwrap();

            assert!(output.converged);
            assert_eq!(
                output
                    .electronic_state
                    .as_ref()
                    .expect("retained electronic state")
                    .density[0]
                    .dim(),
                (calculator.basis.nao(), calculator.basis.nao())
            );
            assert_eq!(
                output
                    .electronic_state
                    .as_ref()
                    .expect("retained electronic state")
                    .coeff[0]
                    .dim(),
                (calculator.basis.nao(), calculator.basis.nao())
            );
        }
    }
}
