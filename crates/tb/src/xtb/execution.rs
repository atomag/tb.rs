use crate::error::{Error, Result};
use crate::wavefunction::Wavefunction;
use crate::xtb::calculator::XtbCalculator;
use crate::xtb::singlepoint::{xtb_singlepoint, AccuracySettings, SinglepointResult};
use mctc::io::Structure;

/// Completed shared GFN2/g-xTB calculation state.
#[derive(Debug)]
pub struct XtbRunOutput {
    pub result: SinglepointResult,
    pub wavefunction: Wavefunction,
}

/// Execute a GFN2 or g-xTB single point and retain the accepted final
/// wavefunction for all downstream artifact writers.
pub fn execute_xtb_singlepoint(
    calculator: &XtbCalculator,
    structure: &Structure,
    initial_wavefunction: Option<Wavefunction>,
    settings: AccuracySettings,
) -> Result<XtbRunOutput> {
    ensure_shared_xtb_method(calculator)?;

    let mut wavefunction = match initial_wavefunction {
        Some(wavefunction) => wavefunction,
        None => Wavefunction::new(&calculator.basis, structure)?,
    };
    let result = xtb_singlepoint(structure, calculator, &mut wavefunction, settings)?;
    Ok(XtbRunOutput {
        result,
        wavefunction,
    })
}

pub fn ensure_shared_xtb_method(calculator: &XtbCalculator) -> Result<()> {
    if calculator.h0.is_gfn2() || calculator.h0.is_gxtb() {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "shared xTB execution currently supports GFN2-xTB and g-xTB, not {}",
        calculator.method
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::calculator::XtbCalculator;
    use crate::xtb::singlepoint::AccuracySettings;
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
            XtbCalculator::new_gfn2(&structure).unwrap(),
            XtbCalculator::gxtb(&structure).unwrap(),
        ] {
            let output =
                execute_xtb_singlepoint(&calculator, &structure, None, AccuracySettings::default())
                    .unwrap();

            assert!(output.result.converged);
            assert_eq!(
                output.wavefunction.density[0].dim(),
                (calculator.basis.nao(), calculator.basis.nao())
            );
            assert_eq!(
                output.wavefunction.coeff[0].dim(),
                (calculator.basis.nao(), calculator.basis.nao())
            );
        }
    }

    #[test]
    fn shared_execution_rejects_unmigrated_xtb_methods() {
        let structure = water();
        let calculator = XtbCalculator::new_gfn1(&structure).unwrap();
        let error =
            execute_xtb_singlepoint(&calculator, &structure, None, AccuracySettings::default())
                .unwrap_err();

        assert!(error.to_string().contains("GFN2-xTB and g-xTB"));
    }
}
