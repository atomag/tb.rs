use crate::CellInput;

/// Cartesian site tolerance in angstrom for analytical and displacement response.
pub const RESPONSE_SYMPREC_ANGSTROM: f64 = 1e-5;

pub fn atom_permutation(
    input: &CellInput,
    rotation: &[[i32; 3]; 3],
    translation: &[f64; 3],
    symprec: f64,
) -> Option<Vec<usize>> {
    atom_permutation_between(input, input, rotation, translation, symprec)
}

pub fn atom_permutation_between(
    source: &CellInput,
    target: &CellInput,
    rotation: &[[i32; 3]; 3],
    translation: &[f64; 3],
    symprec: f64,
) -> Option<Vec<usize>> {
    if source.positions.len() != target.positions.len() {
        return None;
    }
    let mut permutation = Vec::with_capacity(source.positions.len());
    let mut used = vec![false; target.positions.len()];
    for (iat, position) in source.positions.iter().enumerate() {
        let rotated = rotated_fractional(position, rotation, translation);
        let mut mapped = None;
        for (jat, candidate) in target.positions.iter().enumerate() {
            if used[jat] || source.types[iat] != target.types[jat] {
                continue;
            }
            let distance = fractional_distance(target.lattice, rotated, *candidate);
            if distance <= symprec {
                mapped = Some(jat);
                break;
            }
        }
        let jat = mapped?;
        used[jat] = true;
        permutation.push(jat);
    }
    Some(permutation)
}

pub(crate) fn rotated_fractional(
    position: &[f64; 3],
    rotation: &[[i32; 3]; 3],
    translation: &[f64; 3],
) -> [f64; 3] {
    let mut rotated = [0.0; 3];
    for row in 0..3 {
        rotated[row] = translation[row]
            + (0..3)
                .map(|col| rotation[row][col] as f64 * position[col])
                .sum::<f64>();
        rotated[row] = rotated[row].rem_euclid(1.0);
    }
    rotated
}

fn fractional_distance(lattice: [[f64; 3]; 3], left: [f64; 3], right: [f64; 3]) -> f64 {
    let delta: [f64; 3] = std::array::from_fn(|i| {
        let v = left[i] - right[i];
        v - v.round()
    });
    lattice
        .iter()
        .map(|row| {
            row.iter()
                .zip(delta)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .powi(2)
        })
        .sum::<f64>()
        .sqrt()
}
