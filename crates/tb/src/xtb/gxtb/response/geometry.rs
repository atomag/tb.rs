//! Geometry-owned response layouts. All physical response contractions run on device.
use super::resident::{Rows, Sources};
#[cfg(test)]
use super::resident::Builder;
use crate::error::{Error, Result};
#[cfg(test)]
use crate::multicharge::eeqbc2025::Eeqbc2025PeriodicSolveInput;
#[cfg(test)]
use crate::xtb::gxtb::model::{gxtb_lattice_matrix, gxtb_periodic_flags};
use crate::xtb::gxtb::{Model, PreparedSystem};
#[cfg(test)]
use crate::xtb::qvszp::{gxtb_h0_qvszp_effective_charge_parameters,
    gxtb_qvszp_effective_charge_parameters, qvszp_coordination_numbers_with_derivatives,
    qvszp_effective_charge_derivatives};
use mctc::io::{PeriodicBoundary, Structure};
#[cfg(test)]
use ndarray::ArrayView3;

#[derive(Debug)]
pub(crate) struct GeometryResponse {
    pub sources: Sources,
    pub rows: Rows,
}

impl GeometryResponse {
    pub(crate) fn prepare(
        model: &Model, components: &PreparedSystem, structure: &Structure,
        integral_cutoff: f64,
    ) -> Result<Self> {
        if structure.periodic != PeriodicBoundary::Bulk || !integral_cutoff.is_finite()
            || integral_cutoff <= 0.0 || integral_cutoff >= 1.0
        {
            return Err(Error::InvalidInput("resident nuclear response requires bulk Gamma-point geometry and a valid integral cutoff".into()));
        }
        let nat = structure.natoms;
        let normal = &components.acp_basis;
        let sources = Sources::new(normal.nao(), normal.nsh, nat, nat)?;
        let rows = Rows::new(nat)?;
        if model.atomic_numbers().len() != nat {
            return Err(Error::InvalidInput("resident response atom ownership mismatch".into()));
        }
        Ok(Self { sources, rows })
    }
}

#[cfg(test)]
fn add_coordination_jacobian(
    builder: &mut Builder, rows: Rows, source_base: usize,
    cartesian: ArrayView3<'_, f64>, lattice: ArrayView3<'_, f64>, before_exchange: bool,
) -> Result<()> {
    let nat = rows.nat;
    if cartesian.dim() != (3, nat, nat) || lattice.dim() != (3, 3, nat) {
        return Err(Error::InvalidInput("resident response CN Jacobian has invalid dimensions".into()));
    }
    for source in 0..nat {
        for moved in 0..nat {
            for axis in 0..3 {
                let coefficient = cartesian[[axis, moved, source]];
                builder.linear(1 + 3 * moved + axis, source_base + source, coefficient)?;
                // This is a compatibility assignment, not an energy-derived
                // virial: the released exchange worker replaces presigma with
                // the first three pre-exchange Cartesian-gradient rows.
                if before_exchange && moved < 3 {
                    builder.linear(1 + 3 * nat + 3 * axis + moved, source_base + source, coefficient)?;
                }
            }
        }
        if !before_exchange {
            for axis in 0..3 { for other in 0..3 {
                builder.linear(1 + 3 * nat + 3 * axis + other, source_base + source,
                    lattice[[axis, other, source]])?;
            }}
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn add_basis_descriptor_jacobian(
    model: &Model, components: &PreparedSystem, structure: &Structure,
    rows: Rows, builder: &mut Builder,
) -> Result<()> {
    let nat = structure.natoms;
    let (_, cn_cartesian, cn_lattice) = qvszp_coordination_numbers_with_derivatives(
        structure, components.state.translations(),
    )?;
    let lattice = gxtb_lattice_matrix(structure)?;
    let mut cache = model.eeqbc2025().new_cache();
    let charge = model.eeqbc2025().solve_charges_periodic_with_derivatives(
        Eeqbc2025PeriodicSolveInput { positions: components.state.positions(),
            lattice: lattice.view(), periodic: gxtb_periodic_flags(structure.periodic),
            external_potential: None, total_charge: structure.total_charge },
        model.eeqbc2025_parameters(), &mut cache,
    )?;
    let parameters = gxtb_qvszp_effective_charge_parameters();
    let charges = components.state.eeqbc_charges();
    let cn = components.state.coordination_numbers().qvszp();
    for atom in 0..nat {
        let z = structure.elements[atom].atomic_number() as usize;
        let normal = *parameters.get(z - 1).ok_or_else(|| Error::InvalidInput("missing q-vSZP response parameters".into()))?;
        let h0 = gxtb_h0_qvszp_effective_charge_parameters(z, normal)?;
        for (source, parameters) in [(rows.normal_qeff + atom, normal), (rows.h0_qeff + atom, h0)] {
            let derivative = qvszp_effective_charge_derivatives(charges[atom], cn[atom], charges[atom], parameters)?;
            let charge_weight = derivative.charge + derivative.eeqbc_charge;
            let cn_weight = derivative.coordination_number;
            for moved in 0..nat { for axis in 0..3 {
                builder.linear(1 + 3 * moved + axis, source,
                    charge_weight * charge.dqdr[[axis, moved, atom]]
                        + cn_weight * cn_cartesian[[axis, moved, atom]])?;
            }}
            for axis in 0..3 { for other in 0..3 {
                builder.linear(1 + 3 * nat + 3 * axis + other, source,
                    charge_weight * charge.dqd_l[[axis, other, atom]]
                        + cn_weight * cn_lattice[[axis, other, atom]])?;
            }}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn resident_response_jacobian_preserves_exchange_assignment_and_short_atom_tail() {
        for nat in [1, 2, 4] {
            let rows = Rows::new(nat).unwrap();
            let cartesian = Array3::from_shape_fn((3, nat, nat), |(a, b, c)| 0.03 * (1 + a + 3 * b + c) as f64);
            let lattice = Array3::from_shape_fn((3, 3, nat), |(a, b, c)| 0.02 * (1 + a + 3 * b + c) as f64);
            for before_exchange in [false, true] {
                let mut builder = Builder::new(rows.len, rows.final_len()).unwrap();
                add_coordination_jacobian(&mut builder, rows, rows.pre_cn,
                    cartesian.view(), lattice.view(), before_exchange).unwrap();
                let program = builder.finish().unwrap();
                let mut sources = vec![0.0; rows.len];
                sources[0] = 1.0;
                for atom in 0..nat { sources[rows.pre_cn + atom] = -0.07 * (1 + atom) as f64; }
                let result = program.evaluate(&sources);
                for a in 0..3 { for b in 0..3 {
                    let expected = (0..nat).map(|source| {
                        sources[rows.pre_cn + source] * if before_exchange {
                            if b < nat { cartesian[[a, b, source]] } else { 0.0 }
                        } else { lattice[[a, b, source]] }
                    }).sum::<f64>();
                    assert!((result[1 + 3 * nat + 3 * a + b] - expected).abs() < 1.0e-15);
                }}
            }
        }
    }
}
