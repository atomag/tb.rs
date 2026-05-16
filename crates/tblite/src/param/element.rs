//! Element-specific parameter records
//!
//! Reference: tblite/src/tblite/param/element.f90
//!
//! This module provides records for element-specific parameters used in
//! extended tight-binding (xTB) Hamiltonians.

use mctc::data::pauling_en;
use mctc::env::{Error, Real, Result};
use mctc::io::symbol_to_number;

/// The conversion factor from eV to Hartree is used for compatibility with older
/// versions of xtb
const EVTOAU: Real = 1.0 / 27.21138505;

const NGAUSS_DEFAULT: i32 = 6;
const KCN_DEFAULT: Real = 0.0;
const LGAM_DEFAULT: Real = 0.0;
const MPRAD_DEFAULT: Real = 5.0;
const XBOND_DEFAULT: Real = 0.0;

const K_SHELLS: &str = "shells";
const K_LEVELS: &str = "levels";
const K_SHPOLY: &str = "shpoly";
const K_SLATER: &str = "slater";
const K_REFOCC: &str = "refocc";
const K_NGAUSS: &str = "ngauss";
const K_GAM: &str = "gam";
const K_LGAM: &str = "lgam";
const K_GAM3: &str = "gam3";
const K_KCN: &str = "kcn";
const K_ZEFF: &str = "zeff";
const K_AREP: &str = "arep";
const K_DKERNEL: &str = "dkernel";
const K_QKERNEL: &str = "qkernel";
const K_MPRAD: &str = "mprad";
const K_MPVCN: &str = "mpvcn";
const K_XBOND: &str = "xbond";
const K_EN: &str = "en";

/// Shell quantum numbers (1-6)
const PQN_CHARS: &[char] = &['1', '2', '3', '4', '5', '6'];

/// Shell angular momentum characters
const LSH_CHARS: &[char] = &['s', 'p', 'd', 'f', 'g'];

/// Representation of the element specific parameters
#[derive(Debug, Clone)]
pub struct ElementRecord {
    /// Element symbol of specie represented by this record
    pub sym: String,
    /// Atomic number of the specie represented by this record
    pub num: u8,

    /// Effective nuclear charge used in repulsion
    pub zeff: Real,
    /// Repulsion exponent
    pub alpha: Real,

    /// Halogen bonding strength
    pub xbond: Real,

    /// Number of valence and polarization shells
    pub nsh: usize,
    /// Angular momentum for each shell
    pub lsh: Vec<i32>,
    /// Principal quantum number for each shell
    pub pqn: Vec<i32>,
    /// Number of primitive Gaussian functions used in the STO-NG expansion for each shell
    pub ngauss: Vec<i32>,
    /// Atomic level energies for each shell
    pub levels: Vec<Real>,
    /// Slater exponents of the STO-NG functions for each shell
    pub slater: Vec<Real>,
    /// Reference occupation for each shell
    pub refocc: Vec<Real>,
    /// CN dependent shift of the self energy for each shell
    pub kcn: Vec<Real>,
    /// Polynomial enhancement for Hamiltonian elements
    pub shpoly: Vec<Real>,

    /// Chemical hardness / Hubbard parameter
    pub gam: Real,
    /// Relative chemical hardness for each shell
    pub lgam: Vec<Real>,

    /// Atomic Hubbard derivative
    pub gam3: Real,

    /// Dipolar exchange-correlation kernel
    pub dkernel: Real,
    /// Quadrupolar exchange-correlation kernel
    pub qkernel: Real,
    /// Multipole radius
    pub mprad: Real,
    /// Multipole valence CN
    pub mpvcn: Real,

    /// Electronegativity
    pub en: Real,
}

impl Default for ElementRecord {
    fn default() -> Self {
        Self {
            sym: String::new(),
            num: 0,
            zeff: 0.0,
            alpha: 0.0,
            xbond: XBOND_DEFAULT,
            nsh: 0,
            lsh: Vec::new(),
            pqn: Vec::new(),
            ngauss: Vec::new(),
            levels: Vec::new(),
            slater: Vec::new(),
            refocc: Vec::new(),
            kcn: Vec::new(),
            shpoly: Vec::new(),
            gam: 0.0,
            lgam: Vec::new(),
            gam3: 0.0,
            dkernel: 0.0,
            qkernel: 0.0,
            mprad: MPRAD_DEFAULT,
            mpvcn: 0.0,
            en: 0.0,
        }
    }
}

impl ElementRecord {
    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let sym = table
            .get("symbol")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::InvalidInput("Missing 'symbol' in element record".to_string()))?;

        self.sym = mctc::io::normalize_symbol(sym);
        self.num = symbol_to_number(&self.sym).ok_or_else(|| {
            Error::UnknownElement(format!("Unknown element symbol: {}", self.sym))
        })?;

        // Parse shells
        let shells = table
            .get(K_SHELLS)
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::InvalidInput(format!("No shells specified for {}", self.sym)))?;

        self.nsh = shells.len();
        if self.nsh == 0 {
            return Err(Error::InvalidInput(format!("No entries for {}", self.sym)));
        }

        self.lsh = Vec::with_capacity(self.nsh);
        self.pqn = Vec::with_capacity(self.nsh);

        for shell_str in shells.iter().filter_map(|v| v.as_str()) {
            if shell_str.len() < 2 {
                return Err(Error::InvalidInput(format!(
                    "Invalid shell specification '{}' for {}",
                    shell_str, self.sym
                )));
            }
            let pqn_char = shell_str.chars().next().unwrap();
            let lsh_char = shell_str.chars().nth(1).unwrap();

            self.pqn.push(get_pqn(pqn_char));
            self.lsh.push(get_lsh(lsh_char));
        }

        if self.lsh.iter().any(|&l| l < 0) {
            return Err(Error::InvalidInput(format!(
                "Invalid angular momentum for {}",
                self.sym
            )));
        }

        if self.pqn.iter().any(|&p| p < 1) {
            return Err(Error::InvalidInput(format!(
                "Invalid principal quantum number for {}",
                self.sym
            )));
        }

        // Parse levels (atomic level energies)
        let levels_array = table
            .get(K_LEVELS)
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                Error::InvalidInput(format!("No atomic levels specified for {}", self.sym))
            })?;

        if levels_array.len() < self.nsh {
            return Err(Error::InvalidInput(format!(
                "Insufficient atomic level energies for {}",
                self.sym
            )));
        }

        self.levels = Vec::with_capacity(self.nsh);
        for (i, val) in levels_array.iter().enumerate().take(self.nsh) {
            let tmp = val.as_float().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Invalid level energy at index {} for {}",
                    i, self.sym
                ))
            })?;
            self.levels.push(tmp * EVTOAU);
        }

        // Parse slater exponents
        let slater_array = table
            .get(K_SLATER)
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                Error::InvalidInput(format!("No slater exponents specified for {}", self.sym))
            })?;

        if slater_array.len() < self.nsh {
            return Err(Error::InvalidInput(format!(
                "Insufficient slater exponents for {}",
                self.sym
            )));
        }

        self.slater = Vec::with_capacity(self.nsh);
        let eps = Real::EPSILON;
        for (i, val) in slater_array.iter().enumerate().take(self.nsh) {
            let tmp = val.as_float().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Invalid slater exponent at index {} for {}",
                    i, self.sym
                ))
            })?;
            if tmp < eps {
                return Err(Error::InvalidInput(format!(
                    "Invalid slater exponents for {}",
                    self.sym
                )));
            }
            self.slater.push(tmp);
        }

        // Parse refocc (reference occupation)
        let refocc_array = table
            .get(K_REFOCC)
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "No reference occupation specified for {}",
                    self.sym
                ))
            })?;

        if refocc_array.len() < self.nsh {
            return Err(Error::InvalidInput(format!(
                "Insufficient reference occupations for {}",
                self.sym
            )));
        }

        self.refocc = Vec::with_capacity(self.nsh);
        for (i, val) in refocc_array.iter().enumerate().take(self.nsh) {
            let tmp = val.as_float().ok_or_else(|| {
                Error::InvalidInput(format!("Invalid refocc at index {} for {}", i, self.sym))
            })?;
            self.refocc.push(tmp);
        }

        // Parse ngauss (optional, defaults to 6)
        let ngauss_array = table.get(K_NGAUSS).and_then(|v| v.as_array());

        if let Some(arr) = ngauss_array {
            if arr.len() < self.nsh {
                return Err(Error::InvalidInput(format!(
                    "Insufficient primitive gaussians for {}",
                    self.sym
                )));
            }
            self.ngauss = Vec::with_capacity(self.nsh);
            for (i, val) in arr.iter().enumerate().take(self.nsh) {
                let tmp = val.as_integer().ok_or_else(|| {
                    Error::InvalidInput(format!("Invalid ngauss at index {} for {}", i, self.sym))
                })?;
                self.ngauss.push(tmp as i32);
            }
            if self.ngauss.iter().any(|&n| n < 1 || n > 6) {
                return Err(Error::InvalidInput(format!(
                    "Invalid number of primitive gaussian for {}",
                    self.sym
                )));
            }
        } else {
            self.ngauss = vec![NGAUSS_DEFAULT; self.nsh];
        }

        // Parse shpoly (shell-polynomials)
        let shpoly_array = table
            .get(K_SHPOLY)
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                Error::InvalidInput(format!("No shell-polynomials specified for {}", self.sym))
            })?;

        if shpoly_array.len() < self.nsh {
            return Err(Error::InvalidInput(format!(
                "Insufficient shell-polynomials for {}",
                self.sym
            )));
        }

        self.shpoly = Vec::with_capacity(self.nsh);
        for (i, val) in shpoly_array.iter().enumerate().take(self.nsh) {
            let tmp = val.as_float().ok_or_else(|| {
                Error::InvalidInput(format!("Invalid shpoly at index {} for {}", i, self.sym))
            })?;
            self.shpoly.push(tmp);
        }

        // Parse kcn (optional, defaults to 0.0)
        let kcn_array = table.get(K_KCN).and_then(|v| v.as_array());

        if let Some(arr) = kcn_array {
            if arr.len() < self.nsh {
                return Err(Error::InvalidInput(format!(
                    "Insufficient CN shift parameters for {}",
                    self.sym
                )));
            }
            self.kcn = Vec::with_capacity(self.nsh);
            for (i, val) in arr.iter().enumerate().take(self.nsh) {
                let tmp = val.as_float().ok_or_else(|| {
                    Error::InvalidInput(format!("Invalid kcn at index {} for {}", i, self.sym))
                })?;
                self.kcn.push(tmp * EVTOAU);
            }
        } else {
            self.kcn = vec![KCN_DEFAULT; self.nsh];
        }

        // Parse gam (Hubbard parameter)
        self.gam = table.get(K_GAM).and_then(|v| v.as_float()).ok_or_else(|| {
            Error::InvalidInput(format!("Invalid atomic Hubbard parameter for {}", self.sym))
        })?;

        // Parse lgam (optional, defaults to 0.0)
        let lgam_array = table.get(K_LGAM).and_then(|v| v.as_array());

        if let Some(arr) = lgam_array {
            if arr.len() < self.nsh {
                return Err(Error::InvalidInput(format!(
                    "Insufficient shell hardnesses for {}",
                    self.sym
                )));
            }
            self.lgam = Vec::with_capacity(self.nsh);
            for (i, val) in arr.iter().enumerate().take(self.nsh) {
                let tmp = val.as_float().ok_or_else(|| {
                    Error::InvalidInput(format!("Invalid lgam at index {} for {}", i, self.sym))
                })?;
                self.lgam.push(tmp);
            }
        } else {
            self.lgam = vec![LGAM_DEFAULT; self.nsh];
        }

        // Parse gam3 (atomic Hubbard derivative)
        self.gam3 = table
            .get(K_GAM3)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Invalid atomic Hubbard derivative for {}",
                    self.sym
                ))
            })?;

        // Parse repulsion parameters (zeff and alpha)
        self.zeff = table
            .get(K_ZEFF)
            .and_then(|v| v.as_float())
            .unwrap_or(self.num as Real);

        self.alpha = table
            .get(K_AREP)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput(format!("Invalid repulsion exponent for {}", self.sym))
            })?;

        // Parse multipole parameters
        self.dkernel = table
            .get(K_DKERNEL)
            .and_then(|v| v.as_float())
            .unwrap_or(0.0);

        self.qkernel = table
            .get(K_QKERNEL)
            .and_then(|v| v.as_float())
            .unwrap_or(0.0);

        self.mprad = table
            .get(K_MPRAD)
            .and_then(|v| v.as_float())
            .unwrap_or(MPRAD_DEFAULT);

        self.mpvcn = table.get(K_MPVCN).and_then(|v| v.as_float()).unwrap_or(0.0);

        // Parse xbond (halogen bonding strength, optional)
        self.xbond = table
            .get(K_XBOND)
            .and_then(|v| v.as_float())
            .unwrap_or(XBOND_DEFAULT);

        // Parse en (electronegativity, defaults to Pauling EN)
        self.en = table
            .get(K_EN)
            .and_then(|v| v.as_float())
            .unwrap_or(pauling_en(self.num as usize));

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();

        // Include symbol for round-trip serialization
        table.insert("symbol".to_string(), toml::Value::String(self.sym.clone()));

        // Shells: combine pqn and lsh into strings like "2s", "2p", etc.
        let shells: Vec<String> = (0..self.nsh)
            .map(|i| {
                format!(
                    "{}{}",
                    PQN_CHARS[self.pqn[i] as usize - 1],
                    LSH_CHARS[self.lsh[i] as usize]
                )
            })
            .collect();
        table.insert(
            K_SHELLS.to_string(),
            toml::Value::Array(shells.into_iter().map(toml::Value::String).collect()),
        );

        // Levels (convert from Hartree to eV)
        let levels_e_v: Vec<Real> = self.levels.iter().map(|&l| l / EVTOAU).collect();
        table.insert(
            K_LEVELS.to_string(),
            toml::Value::Array(levels_e_v.into_iter().map(toml::Value::Float).collect()),
        );

        // Slater exponents
        table.insert(
            K_SLATER.to_string(),
            toml::Value::Array(self.slater.iter().map(|&v| toml::Value::Float(v)).collect()),
        );

        // Number of primitive gaussians
        table.insert(
            K_NGAUSS.to_string(),
            toml::Value::Array(
                self.ngauss
                    .iter()
                    .map(|&v| toml::Value::Integer(v as i64))
                    .collect(),
            ),
        );

        // Reference occupation
        table.insert(
            K_REFOCC.to_string(),
            toml::Value::Array(self.refocc.iter().map(|&v| toml::Value::Float(v)).collect()),
        );

        // Shell-polynomials
        table.insert(
            K_SHPOLY.to_string(),
            toml::Value::Array(self.shpoly.iter().map(|&v| toml::Value::Float(v)).collect()),
        );

        // CN shifts (convert from Hartree to eV)
        let kcn_e_v: Vec<Real> = self.kcn.iter().map(|&k| k / EVTOAU).collect();
        table.insert(
            K_KCN.to_string(),
            toml::Value::Array(kcn_e_v.into_iter().map(toml::Value::Float).collect()),
        );

        // Hubbard parameters
        table.insert(K_GAM.to_string(), toml::Value::Float(self.gam));
        table.insert(
            K_LGAM.to_string(),
            toml::Value::Array(self.lgam.iter().map(|&v| toml::Value::Float(v)).collect()),
        );
        table.insert(K_GAM3.to_string(), toml::Value::Float(self.gam3));

        // Repulsion parameters
        table.insert(K_ZEFF.to_string(), toml::Value::Float(self.zeff));
        table.insert(K_AREP.to_string(), toml::Value::Float(self.alpha));

        // Halogen bonding
        table.insert(K_XBOND.to_string(), toml::Value::Float(self.xbond));

        // Electronegativity
        table.insert(K_EN.to_string(), toml::Value::Float(self.en));

        // Multipole parameters
        table.insert(K_DKERNEL.to_string(), toml::Value::Float(self.dkernel));
        table.insert(K_QKERNEL.to_string(), toml::Value::Float(self.qkernel));
        table.insert(K_MPRAD.to_string(), toml::Value::Float(self.mprad));
        table.insert(K_MPVCN.to_string(), toml::Value::Float(self.mpvcn));

        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        array: &[Real],
        offset: &mut usize,
        base: &ElementRecord,
        mask: &ElementMask,
    ) {
        // Start with base values
        *self = base.clone();

        load_atom_par(&mut self.zeff, mask.zeff, array, offset, 1.0);
        load_atom_par(&mut self.alpha, mask.alpha, array, offset, 1.0);

        load_atom_par(&mut self.xbond, mask.xbond, array, offset, 1.0);

        load_shell_par(&mut self.levels, &mask.levels, array, offset, EVTOAU);
        load_shell_par(&mut self.slater, &mask.slater, array, offset, 1.0);
        load_shell_par(&mut self.kcn, &mask.kcn, array, offset, EVTOAU);
        load_shell_par(&mut self.shpoly, &mask.shpoly, array, offset, 0.01);

        load_atom_par(&mut self.gam, mask.gam, array, offset, 1.0);
        load_shell_par(&mut self.lgam, &mask.lgam, array, offset, 1.0);

        load_atom_par(&mut self.gam3, mask.gam3, array, offset, 0.1);

        load_atom_par(&mut self.dkernel, mask.dkernel, array, offset, 0.01);
        load_atom_par(&mut self.qkernel, mask.qkernel, array, offset, 0.01);
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, array: &mut [Real], offset: &mut usize, mask: &ElementMask) {
        dump_atom_par(self.zeff, mask.zeff, array, offset, 1.0);
        dump_atom_par(self.alpha, mask.alpha, array, offset, 1.0);

        dump_atom_par(self.xbond, mask.xbond, array, offset, 1.0);

        dump_shell_par(&self.levels, &mask.levels, array, offset, EVTOAU);
        dump_shell_par(&self.slater, &mask.slater, array, offset, 1.0);
        dump_shell_par(&self.kcn, &mask.kcn, array, offset, EVTOAU);
        dump_shell_par(&self.shpoly, &mask.shpoly, array, offset, 0.01);

        dump_atom_par(self.gam, mask.gam, array, offset, 1.0);
        dump_shell_par(&self.lgam, &mask.lgam, array, offset, 1.0);

        dump_atom_par(self.gam3, mask.gam3, array, offset, 0.1);

        dump_atom_par(self.dkernel, mask.dkernel, array, offset, 0.01);
        dump_atom_par(self.qkernel, mask.qkernel, array, offset, 0.01);
    }
}

/// Masking for the element record
#[derive(Debug, Clone)]
pub struct ElementMask {
    /// Element symbol of specie represented by this record
    pub sym: bool,
    /// Atomic number of the specie represented by this record
    pub num: bool,

    /// Effective nuclear charge used in repulsion
    pub zeff: bool,
    /// Repulsion exponent
    pub alpha: bool,

    /// Halogen bonding strength
    pub xbond: bool,

    /// Number of valence and polarization shells
    pub nsh: bool,
    /// Angular momentum for each shell
    pub lsh: bool,
    /// Principal quantum number for each shell
    pub pqn: bool,
    /// Number of primitive gaussians for each shell
    pub ngauss: bool,
    /// Atomic level energies for each shell
    pub levels: Vec<bool>,
    /// Slater exponents of the STO-NG functions for each shell
    pub slater: Vec<bool>,
    /// CN dependent shift of the self energy for each shell
    pub kcn: Vec<bool>,
    /// Polynomial enhancement for Hamiltonian elements
    pub shpoly: Vec<bool>,

    /// Chemical hardness / Hubbard parameter
    pub gam: bool,
    /// Relative chemical hardness for each shell
    pub lgam: Vec<bool>,

    /// Atomic Hubbard derivative
    pub gam3: bool,

    /// Dipolar exchange-correlation kernel
    pub dkernel: bool,
    /// Quadrupolar exchange-correlation kernel
    pub qkernel: bool,
}

impl Default for ElementMask {
    fn default() -> Self {
        Self {
            sym: false,
            num: false,
            zeff: false,
            alpha: false,
            xbond: false,
            nsh: false,
            lsh: false,
            pqn: false,
            ngauss: false,
            levels: Vec::new(),
            slater: Vec::new(),
            kcn: Vec::new(),
            shpoly: Vec::new(),
            gam: false,
            lgam: Vec::new(),
            gam3: false,
            dkernel: false,
            qkernel: false,
        }
    }
}

/// Count the number of true values in the mask
pub fn count_mask(mask: &ElementMask) -> usize {
    let mut n = 0;
    if mask.zeff {
        n += 1;
    }
    if mask.alpha {
        n += 1;
    }
    if mask.xbond {
        n += 1;
    }
    n += mask.levels.iter().filter(|&&b| b).count();
    n += mask.slater.iter().filter(|&&b| b).count();
    n += mask.kcn.iter().filter(|&&b| b).count();
    n += mask.shpoly.iter().filter(|&&b| b).count();
    if mask.gam {
        n += 1;
    }
    n += mask.lgam.iter().filter(|&&b| b).count();
    if mask.gam3 {
        n += 1;
    }
    if mask.dkernel {
        n += 1;
    }
    if mask.qkernel {
        n += 1;
    }
    n
}

// Helper functions

fn get_pqn(c: char) -> i32 {
    match c {
        '1' => 1,
        '2' => 2,
        '3' => 3,
        '4' => 4,
        '5' => 5,
        '6' => 6,
        _ => 0,
    }
}

fn get_lsh(c: char) -> i32 {
    match c.to_ascii_lowercase() {
        's' => 0,
        'p' => 1,
        'd' => 2,
        'f' => 3,
        'g' => 4,
        _ => -1,
    }
}

fn load_atom_par(par: &mut Real, mask: bool, array: &[Real], offset: &mut usize, scale: Real) {
    if mask {
        *offset += 1;
        *par = array[*offset - 1] * scale;
    }
}

fn load_shell_par(
    par: &mut [Real],
    mask: &[bool],
    array: &[Real],
    offset: &mut usize,
    scale: Real,
) {
    for (_ish, (p, &m)) in par.iter_mut().zip(mask.iter()).enumerate() {
        if m {
            *offset += 1;
            *p = array[*offset - 1] * scale;
        }
    }
}

fn dump_atom_par(par: Real, mask: bool, array: &mut [Real], offset: &mut usize, scale: Real) {
    if mask {
        *offset += 1;
        array[*offset - 1] = par / scale;
    }
}

fn dump_shell_par(
    par: &[Real],
    mask: &[bool],
    array: &mut [Real],
    offset: &mut usize,
    scale: Real,
) {
    for (_ish, (&p, &m)) in par.iter().zip(mask.iter()).enumerate() {
        if m {
            *offset += 1;
            array[*offset - 1] = p / scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_pqn() {
        assert_eq!(get_pqn('1'), 1);
        assert_eq!(get_pqn('2'), 2);
        assert_eq!(get_pqn('6'), 6);
        assert_eq!(get_pqn('7'), 0); // invalid
    }

    #[test]
    fn test_get_lsh() {
        assert_eq!(get_lsh('s'), 0);
        assert_eq!(get_lsh('S'), 0);
        assert_eq!(get_lsh('p'), 1);
        assert_eq!(get_lsh('d'), 2);
        assert_eq!(get_lsh('f'), 3);
        assert_eq!(get_lsh('g'), 4);
        assert_eq!(get_lsh('h'), -1); // invalid
    }

    #[test]
    fn test_element_record_default() {
        let record = ElementRecord::default();
        assert_eq!(record.sym, "");
        assert_eq!(record.num, 0);
        assert_eq!(record.nsh, 0);
        assert_eq!(record.xbond, XBOND_DEFAULT);
        assert_eq!(record.mprad, MPRAD_DEFAULT);
    }

    #[test]
    fn test_element_mask_default() {
        let mask = ElementMask::default();
        assert!(!mask.zeff);
        assert!(!mask.alpha);
        assert_eq!(mask.levels.len(), 0);
    }

    #[test]
    fn test_count_mask() {
        let mut mask = ElementMask::default();
        mask.zeff = true;
        mask.alpha = true;
        mask.gam = true;
        mask.gam3 = true;
        mask.dkernel = true;
        mask.qkernel = true;
        assert_eq!(count_mask(&mask), 6);
    }

    #[test]
    fn test_load_dump_atom_par() {
        let mut array = [0.0; 10];
        let mut offset = 0;

        // Test loading
        let mut par: Real = 5.0;
        load_atom_par(&mut par, true, &[10.0], &mut offset, 2.0);
        assert_eq!(offset, 1);
        assert_eq!(par, 20.0);

        // Test dumping
        offset = 0;
        dump_atom_par(20.0, true, &mut array, &mut offset, 2.0);
        assert_eq!(offset, 1);
        assert_eq!(array[0], 10.0);

        // Test with mask=false
        offset = 0;
        par = 5.0;
        load_atom_par(&mut par, false, &[10.0], &mut offset, 2.0);
        assert_eq!(offset, 0);
        assert_eq!(par, 5.0); // unchanged
    }

    #[test]
    fn test_evtoau_constant() {
        // Check that conversion is correct
        let energy_ev: Real = 27.21138505;
        let energy_hartree = energy_ev * EVTOAU;
        assert!((energy_hartree - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_element_record_toml_roundtrip() {
        // Create a minimal element record
        let mut record = ElementRecord::default();
        record.sym = "H".to_string();
        record.num = 1;
        record.nsh = 1;
        record.lsh = vec![0];
        record.pqn = vec![1];
        record.ngauss = vec![6];
        record.levels = vec![-0.5 * EVTOAU]; // -0.5 eV in Hartree
        record.slater = vec![1.0];
        record.refocc = vec![1.0];
        record.kcn = vec![0.0];
        record.shpoly = vec![0.0];
        record.gam = 0.5;
        record.lgam = vec![0.5];
        record.gam3 = 0.1;
        record.zeff = 1.0;
        record.alpha = 2.5;
        record.en = 2.20;
        record.dkernel = 0.0;
        record.qkernel = 0.0;
        record.mprad = 5.0;
        record.mpvcn = 0.0;
        record.xbond = 0.0;

        // Dump to TOML
        let toml_value = record.dump_to_toml();

        // Check it has the expected keys
        assert!(toml_value.get(K_SHELLS).is_some());
        assert!(toml_value.get(K_LEVELS).is_some());
        assert!(toml_value.get(K_GAM).is_some());
        assert!(toml_value.get(K_ZEFF).is_some());

        // Parse back
        let mut parsed = ElementRecord::default();
        parsed.load_from_toml(&toml_value).unwrap();

        assert_eq!(parsed.sym, "H");
        assert_eq!(parsed.num, 1);
        assert_eq!(parsed.nsh, 1);
        assert_eq!(parsed.lsh[0], 0);
        assert_eq!(parsed.pqn[0], 1);
    }

    #[test]
    fn test_shell_parsing() {
        let mut record = ElementRecord::default();
        let toml_str = r#"
symbol = "C"
shells = ["2s", "2p"]
levels = [-0.5, -0.3]
slater = [1.0, 1.0]
refocc = [2.0, 2.0]
shpoly = [0.0, 0.0]
gam = 0.5
gam3 = 0.1
zeff = 6.0
arep = 3.0
"#;
        let toml_value: toml::Value = toml_str.parse().unwrap();
        record.load_from_toml(&toml_value).unwrap();

        assert_eq!(record.sym, "C");
        assert_eq!(record.num, 6);
        assert_eq!(record.nsh, 2);
        assert_eq!(record.pqn, vec![2, 2]);
        assert_eq!(record.lsh, vec![0, 1]); // s=0, p=1
    }
}
