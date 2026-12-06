//! Calculated results use explicit shapes, atomic units, and analysis methods.

use crate::{invalid, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    pub method: String,
}

pub type Results = BTreeMap<String, Array>;

pub fn definitions(n: usize) -> Vec<(&'static str, Vec<usize>, &'static str)> {
    vec![
        ("energy", vec![], "hartree"),
        ("free_energy", vec![], "hartree"),
        ("forces", vec![n, 3], "hartree/bohr"),
        ("stress", vec![3, 3], "hartree/bohr^3"),
        ("charges", vec![n], "electron_charge"),
        ("dipole", vec![3], "electron_charge*bohr"),
        ("magmom", vec![], "bohr_magneton"),
        ("magmoms", vec![n], "bohr_magneton"),
        ("magmoms_vector", vec![n, 3], "bohr_magneton"),
        ("energies", vec![n], "hartree"),
        ("stresses", vec![n, 3, 3], "hartree/bohr^3"),
        ("dielectric_tensor", vec![3, 3], "dimensionless"),
        ("born_effective_charges", vec![n, 3, 3], "electron_charge"),
        ("polarization", vec![3], "unspecified"),
    ]
}

pub fn validate(results: &Results, n: usize) -> Result<()> {
    let definitions = definitions(n);
    for (name, array) in results {
        let (_, shape, _) = definitions
            .iter()
            .find(|(key, _, _)| key == name)
            .ok_or_else(|| invalid(format!("unsupported result {name}")))?;
        let count = shape.iter().try_fold(1usize, |n, &m| n.checked_mul(m));
        if array.shape != *shape
            || count != Some(array.values.len())
            || array.values.iter().any(|x| !x.is_finite())
            || array.method.is_empty()
        {
            return Err(invalid(format!(
                "invalid {name} result dimensions, values, or method"
            )));
        }
    }
    Ok(())
}

pub fn stage(edit: &mut crate::hdf5::EditSession, results: &Results, n: usize) -> Result<()> {
    validate(results, n)?;
    edit.create_group("results");
    for (name, array) in results {
        let (_, _, unit) = definitions(n)
            .into_iter()
            .find(|(key, _, _)| key == name)
            .unwrap();
        let prefix = format!("results/{name}");
        edit.create_group(&prefix);
        edit.create_dataset(&format!("{prefix}/values"))
            .with_f64_data(&array.values)
            .with_shape(&array.shape.iter().map(|&n| n as u64).collect::<Vec<_>>());
        for (key, text) in [("unit", unit), ("method", array.method.as_str())] {
            edit.create_dataset(&format!("{prefix}/{key}"))
                .with_vlen_strings(&[text])
                .with_shape(&[]);
        }
    }
    Ok(())
}

pub fn read(file: &crate::hdf5::File, n: usize) -> Result<Results> {
    let mut results = Results::new();
    if file.group("results").is_err() {
        return Ok(results);
    }
    for (name, shape, unit) in definitions(n) {
        let prefix = format!("results/{name}");
        if file.group(&prefix).is_err() {
            continue;
        }
        if crate::string(file, &format!("{prefix}/unit"))? != unit {
            return Err(invalid(format!("unsupported {name} units")));
        }
        let values = crate::f64_values(
            file,
            &format!("{prefix}/values"),
            &shape.iter().map(|&x| x as u64).collect::<Vec<_>>(),
        )?;
        results.insert(
            name.into(),
            Array {
                shape,
                values,
                method: crate::string(file, &format!("{prefix}/method"))?,
            },
        );
    }
    validate(&results, n)?;
    Ok(results)
}
