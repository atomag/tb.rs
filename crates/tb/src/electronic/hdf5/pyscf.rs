//! Molecular AO metadata for PySCF analysis of valence TB wavefunctions.

use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use mctc::io::Structure;
use serde_json::{json, Map};

pub(super) fn ao_order(basis: &BasisSet) -> Result<Vec<usize>> {
    let mut order = Vec::with_capacity(basis.nao());
    for shell in 0..basis.nsh() {
        let cgto = basis.shell_cgto(shell)?;
        let offset = basis.iao_sh[shell];
        let count = 2 * cgto.angular + 1;
        if cgto.angular > 4 || basis.nao_sh[shell] != count || offset + count > basis.nao() {
            return Err(Error::InvalidInput(
                "PySCF TB export requires spherical shells through g".into(),
            ));
        }
        if cgto.angular == 1 {
            // TB uses y,z,x. PySCF uses x,y,z for p shells.
            order.extend([offset + 2, offset, offset + 1]);
        } else {
            order.extend(offset..offset + count);
        }
    }
    if order.len() != basis.nao() {
        return Err(Error::InvalidInput(
            "TB AO mapping does not match the basis size".into(),
        ));
    }
    Ok(order)
}

pub(super) fn molecule_data(
    structure: &Structure,
    basis: &BasisSet,
    state: &ElectronicState,
) -> Result<String> {
    if !state.nuhf.is_finite() || (state.nuhf - state.nuhf.round()).abs() > 1.0e-10 {
        return Err(Error::InvalidInput(
            "PySCF TB metadata requires integer resolved spin".into(),
        ));
    }
    let mut env = vec![0.0; 20];
    let mut atoms = Vec::new();
    let mut atom_records = Vec::new();
    let mut shells = Vec::new();
    let mut basis_data = Map::new();
    for (i, (element, position)) in structure
        .elements
        .iter()
        .zip(&structure.positions)
        .enumerate()
    {
        let label = format!("{}{i}", element.symbol());
        let coordinate = [position.x, position.y, position.z];
        atoms.push(json!([label, coordinate]));
        let offset = env.len();
        env.extend(coordinate);
        env.push(0.0);
        // Keep the physical element and charge. Valence occupations are separate metadata.
        atom_records.push(vec![
            element.atomic_number() as usize,
            offset,
            1,
            offset + 3,
            0,
            0,
        ]);
        basis_data.insert(label, json!([]));
    }
    for shell in 0..basis.nsh() {
        let cgto = basis.shell_cgto(shell)?;
        let atom = basis.sh2at[shell];
        let n = cgto.nprim;
        if atom >= structure.natoms
            || n == 0
            || n > cgto.exponents.len()
            || n > cgto.coefficients.len()
            || cgto.exponents[..n]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || cgto.coefficients[..n].iter().any(|x| !x.is_finite())
        {
            return Err(Error::InvalidInput(
                "invalid TB basis primitives for PySCF export".into(),
            ));
        }
        let exponent_offset = env.len();
        env.extend_from_slice(&cgto.exponents[..n]);
        let coefficient_offset = env.len();
        let angular = (4.0 * std::f64::consts::PI / (2 * cgto.angular + 1) as f64).sqrt();
        // libcint uses normalized angular harmonics and radial contraction coefficients.
        env.extend(
            cgto.coefficients[..n]
                .iter()
                .map(|coefficient| coefficient * angular),
        );
        shells.push(vec![
            atom,
            cgto.angular,
            n,
            1,
            0,
            exponent_offset,
            coefficient_offset,
            0,
        ]);
        let mut rows = vec![json!(cgto.angular)];
        for primitive in 0..n {
            rows.push(json!([
                cgto.exponents[primitive],
                crate::io::molden::molden_primitive(
                    cgto.exponents[primitive],
                    cgto.angular,
                    cgto.coefficients[primitive]
                )
            ]));
        }
        let label = format!("{}{atom}", structure.elements[atom].symbol());
        basis_data
            .get_mut(&label)
            .and_then(serde_json::Value::as_array_mut)
            .ok_or_else(|| Error::InvalidInput("TB shell has no atom metadata".into()))?
            .push(json!(rows));
    }
    let encode = |value: &serde_json::Value| {
        serde_json::to_string(value).map_err(|e| Error::InvalidInput(e.to_string()))
    };
    Ok(json!({
        "atom": encode(&json!(atoms))?, "_atom": atoms,
        "basis": encode(&json!(basis_data))?, "_basis": basis_data,
        "_atm": atom_records, "_bas": shells, "_env": env, "_ecpbas": [],
        "ecp": "{}", "_ecp": {}, "pseudo": "{}", "_pseudo": {},
        "unit": "Bohr", "charge": structure.total_charge,
        "spin": state.nuhf.round() as i64, "cart": false, "symmetry": false, "_built": true,
        "atomli_engine": "tb", "atomli_density_representation": "valence_only",
        "atomli_electron_count": state.nocc, "atomli_effective_nuclear_charges": state.n0at,
    })
    .to_string())
}
