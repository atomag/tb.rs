use crate::error::{Error, Result};

/// Geometry data for one directed atom pair, stored entirely in `f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PairGeometryF32 {
    pub displacement: [f32; 3],
    pub distance: f32,
    pub inverse_distance: f32,
    pub direction: [f32; 3],
}

/// Build directed pair geometry with a finite distance floor.
pub(crate) fn pair_geometry_f32(
    positions: &[[f32; 3]],
    pairs: &[[u32; 2]],
    distance_floor: f32,
) -> Result<Vec<PairGeometryF32>> {
    if !distance_floor.is_finite() || distance_floor <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "native-f32 pair distance floor must be finite and positive, got {distance_floor}"
        )));
    }

    pairs
        .iter()
        .enumerate()
        .map(|(pair_index, &[left, right])| {
            let left = usize::try_from(left).map_err(|_| {
                Error::InvalidInput(format!(
                    "native-f32 pair {pair_index} left atom index does not fit usize"
                ))
            })?;
            let right = usize::try_from(right).map_err(|_| {
                Error::InvalidInput(format!(
                    "native-f32 pair {pair_index} right atom index does not fit usize"
                ))
            })?;
            let a = positions.get(left).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "native-f32 pair {pair_index} left atom {left} exceeds {} positions",
                    positions.len()
                ))
            })?;
            let b = positions.get(right).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "native-f32 pair {pair_index} right atom {right} exceeds {} positions",
                    positions.len()
                ))
            })?;
            if !a.iter().chain(b.iter()).all(|value| value.is_finite()) {
                return Err(Error::InvalidInput(format!(
                    "native-f32 pair {pair_index} contains a non-finite coordinate"
                )));
            }

            let displacement = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let distance_squared = displacement
                .iter()
                .map(|component| component * component)
                .sum::<f32>();
            if !distance_squared.is_finite() {
                return Err(Error::Numerical(format!(
                    "native-f32 pair {pair_index} squared distance is invalid"
                )));
            }
            let distance = distance_squared.sqrt().max(distance_floor);
            let inverse_distance = distance.recip();
            Ok(PairGeometryF32 {
                displacement,
                distance,
                inverse_distance,
                direction: [
                    displacement[0] * inverse_distance,
                    displacement[1] * inverse_distance,
                    displacement[2] * inverse_distance,
                ],
            })
        })
        .collect()
}

/// Evaluate the g-xTB q-vSZP effective charge descriptor in native `f32`.
///
/// Parameter order is `(k0, k1, k2, k3)` and the expression follows the
/// q-vSZP descriptor
/// `k0 * (q + k1*q^2) + k2*sqrt(CN) + k3*CN*q_eeqbc`.
pub(crate) fn qvszp_effective_charge_f32(
    charge: f32,
    eeqbc_charge: f32,
    coordination_number: f32,
    parameters: [f32; 4],
) -> Result<f32> {
    if !charge.is_finite()
        || !eeqbc_charge.is_finite()
        || !coordination_number.is_finite()
        || coordination_number < 0.0
        || !parameters.iter().all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 q-vSZP descriptor needs finite charges/CN/parameters, got q={charge}, q_eeqbc={eeqbc_charge}, CN={coordination_number}, k={parameters:?}"
        )));
    }
    let [k0, k1, k2, k3] = parameters;
    let value = k0 * charge.mul_add(k1 * charge, charge)
        + k2 * coordination_number.sqrt()
        + k3 * coordination_number * eeqbc_charge;
    if !value.is_finite() {
        return Err(Error::Numerical(
            "native-f32 q-vSZP effective charge overflowed".to_string(),
        ));
    }
    Ok(value)
}

/// Form environment-adapted q-vSZP contraction coefficients in native `f32`.
pub(crate) fn qvszp_contraction_coefficients_f32(
    base: &[f32],
    response: &[f32],
    effective_charge: f32,
    output: &mut [f32],
) -> Result<()> {
    if base.len() != response.len() || base.len() != output.len() {
        return Err(Error::InvalidInput(format!(
            "native-f32 q-vSZP coefficient lengths differ: base={}, response={}, output={}",
            base.len(),
            response.len(),
            output.len()
        )));
    }
    if !effective_charge.is_finite()
        || !base
            .iter()
            .chain(response.iter())
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "native-f32 q-vSZP coefficients contain non-finite input".to_string(),
        ));
    }
    for ((out, &c0), &c1) in output.iter_mut().zip(base).zip(response) {
        *out = c1.mul_add(effective_charge, c0);
    }
    Ok(())
}
