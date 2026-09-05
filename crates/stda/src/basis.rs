use mctc::env::Real;
use mctc::io::Structure;

use mctc::lattice::lattice_translations_for_periodic_lattice;
use tb::basis::r#type::{BasisSet, Cgto};
use tb::basis::slater::slater_to_gaussian;
use tb::error::{Error, Result};
use tb::integral::{dipole, kinetic, overlap};

use super::parameters::{element, ElementParams, ShellKind, ShellParam, ShellType, StdaParams};

const INTCUT: Real = 25.0;
const CUTOFF: Real = 40.0;

/// Prepared spherical AO basis and index maps for sTDA response.
///
/// Construct once from a matching ground-state basis and borrow it across
/// response requests. Import copies shell metadata and contraction parameters;
/// it does not copy electronic-state matrices or recompute the ground state.
#[derive(Debug, Clone)]
pub struct StdaBasis {
    atomic_numbers: Vec<usize>,
    shells: Vec<StdaShell>,
    nsh_at: Vec<usize>,
    ish_at: Vec<usize>,
    iao_sh: Vec<usize>,
    ao_atom: Vec<usize>,
    ao_shell: Vec<usize>,
    nao: usize,
    intcut: Real,
    cutoff: Real,
}

#[derive(Debug, Clone)]
pub(crate) struct StdaShell {
    pub(crate) cgto: Cgto,
    pub(crate) atom: usize,
    pub(crate) angular: usize,
    pub(crate) shell_type: Option<ShellType>,
    pub(crate) level_ev: Option<Real>,
}

impl StdaBasis {
    pub(crate) fn new(
        structure: &Structure,
        params: &StdaParams,
        charges: &[Real],
        cn: &[Real],
    ) -> Result<Self> {
        if charges.len() != structure.natoms || cn.len() != structure.natoms {
            return Err(Error::InvalidInput(
                "sTDA basis needs one charge and coordination number per atom".to_string(),
            ));
        }

        let mut shells = Vec::new();
        let mut nsh_at = vec![0; structure.natoms];
        let mut ish_at = vec![0; structure.natoms];
        let mut iao_sh = Vec::new();
        let mut ao_atom = Vec::new();
        let mut ao_shell = Vec::new();
        let mut nao = 0;
        let keep_diffuse = !periodic_images_present(structure)?;

        for iat in 0..structure.natoms {
            ish_at[iat] = shells.len();
            let z = structure.elements[iat].atomic_number() as usize;
            let elem = element(params, z)?;
            let mut valence_s: Option<Cgto> = None;
            let mut valence_p: Option<Cgto> = None;

            for shell in &elem.shells {
                let created = build_shells_for_param(
                    elem,
                    shell,
                    iat,
                    charges[iat],
                    cn[iat],
                    params.global.zqf,
                    params.global.zcnf,
                    params.global.split,
                    &valence_s,
                    &valence_p,
                )?;
                for shell in created {
                    if shell.shell_type == Some(ShellType::Diffuse) && !keep_diffuse {
                        continue;
                    }
                    if shell.shell_type == Some(ShellType::Valence) {
                        if shell.angular == 0 {
                            valence_s = Some(shell.cgto.clone());
                        } else if shell.angular == 1 {
                            valence_p = Some(shell.cgto.clone());
                        }
                    }
                    let shell_index = shells.len();
                    iao_sh.push(nao);
                    let nfunc = overlap::MSAO[shell.angular];
                    ao_atom.extend(std::iter::repeat(iat).take(nfunc));
                    ao_shell.extend(std::iter::repeat(shell_index).take(nfunc));
                    nao += nfunc;
                    shells.push(shell);
                }
            }
            nsh_at[iat] = shells.len() - ish_at[iat];
        }

        Ok(Self {
            atomic_numbers: structure
                .elements
                .iter()
                .map(|e| e.atomic_number() as usize)
                .collect(),
            shells,
            nsh_at,
            ish_at,
            iao_sh,
            ao_atom,
            ao_shell,
            nao,
            intcut: INTCUT,
            cutoff: CUTOFF,
        })
    }

    /// Import the exact AO basis owned by a converged g-xTB calculator.
    ///
    /// The response model needs the calculator's q-vSZP AO ordering, not the
    /// parameterized sTDA-xTB ground-state basis. The imported shells therefore
    /// intentionally have no legacy shell energy or diffuse/valence tag.
    pub fn from_basis_set(basis: &BasisSet) -> Result<Self> {
        let natoms = basis.atomic_numbers.len();
        if natoms == 0 || basis.nsh == 0 || basis.nao == 0 {
            return Err(Error::InvalidInput(
                "g-xTB response basis must contain atoms, shells, and AOs".to_string(),
            ));
        }
        if basis.nsh_at.len() != natoms || basis.ish_at.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB response basis atom maps have lengths nsh_at={} and ish_at={}, expected {natoms}",
                basis.nsh_at.len(),
                basis.ish_at.len()
            )));
        }
        if basis.nao_sh.len() != basis.nsh
            || basis.iao_sh.len() != basis.nsh
            || basis.sh2at.len() != basis.nsh
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB response basis shell maps do not match nsh={}",
                basis.nsh
            )));
        }
        if basis.ao2at.len() != basis.nao || basis.ao2sh.len() != basis.nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB response basis AO maps do not match nao={}",
                basis.nao
            )));
        }

        let mut shells = Vec::with_capacity(basis.nsh);
        let mut expected_ao = 0usize;
        for ish in 0..basis.nsh {
            let atom = basis.sh2at[ish];
            if atom >= natoms {
                return Err(Error::InvalidInput(format!(
                    "g-xTB response shell {ish} maps to missing atom {atom}"
                )));
            }
            let cgto = basis.shell_cgto(ish)?.clone();
            if cgto.nprim == 0
                || cgto.nprim != cgto.exponents.len()
                || cgto.nprim != cgto.coefficients.len()
                || cgto.exponents.iter().any(|v| !v.is_finite() || *v <= 0.0)
                || cgto.coefficients.iter().any(|v| !v.is_finite())
            {
                return Err(Error::InvalidInput(format!(
                    "response shell {ish} has invalid primitives"
                )));
            }
            let angular = cgto.angular;
            let nfunc = overlap::MSAO.get(angular).copied().ok_or_else(|| {
                Error::UnsupportedProperty(format!(
                    "g-xTB response basis angular momentum l={angular} exceeds the integral kernel"
                ))
            })?;
            if basis.iao_sh[ish] != expected_ao || basis.nao_sh[ish] != nfunc {
                return Err(Error::InvalidInput(format!(
                    "g-xTB response shell {ish} has AO offset/count {}/{}, expected {expected_ao}/{nfunc}",
                    basis.iao_sh[ish], basis.nao_sh[ish]
                )));
            }
            let end_ao = expected_ao
                .checked_add(nfunc)
                .filter(|end| *end <= basis.nao)
                .ok_or_else(|| {
                    Error::InvalidInput(format!("response shell {ish} exceeds the AO maps"))
                })?;
            for iao in expected_ao..end_ao {
                if basis.ao2at[iao] != atom || basis.ao2sh[iao] != ish {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB response AO {iao} has inconsistent atom/shell ownership"
                    )));
                }
            }
            expected_ao += nfunc;
            shells.push(StdaShell {
                cgto,
                atom,
                angular,
                shell_type: None,
                level_ev: None,
            });
        }
        if expected_ao != basis.nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB response basis shell AO total {expected_ao} does not match nao={}",
                basis.nao
            )));
        }
        let mut expected_shell = 0usize;
        for atom in 0..natoms {
            let start = basis.ish_at[atom];
            let count = basis.nsh_at[atom];
            if start != expected_shell
                || start.checked_add(count).is_none_or(|end| end > basis.nsh)
                || (start..start + count).any(|ish| basis.sh2at[ish] != atom)
            {
                return Err(Error::InvalidInput(format!(
                    "g-xTB response basis has inconsistent shell range for atom {atom}"
                )));
            }
            expected_shell += count;
        }
        if expected_shell != basis.nsh || !basis.intcut.is_finite() || basis.intcut <= 0.0 {
            return Err(Error::InvalidInput(
                "response basis has incomplete shell maps or invalid cutoff".into(),
            ));
        }

        Ok(Self {
            atomic_numbers: basis.atomic_numbers.clone(),
            shells,
            nsh_at: basis.nsh_at.clone(),
            ish_at: basis.ish_at.clone(),
            iao_sh: basis.iao_sh.clone(),
            ao_atom: basis.ao2at.clone(),
            ao_shell: basis.ao2sh.clone(),
            nao: basis.nao,
            intcut: basis.intcut,
            cutoff: basis.realspace_cutoff(None),
        })
    }

    pub(crate) fn matches_elements(&self, structure: &Structure) -> bool {
        self.atomic_numbers.len() == structure.elements.len()
            && self
                .atomic_numbers
                .iter()
                .zip(&structure.elements)
                .all(|(&z, element)| z == element.atomic_number() as usize)
    }

    pub(crate) fn same_functions(&self, other: &Self) -> bool {
        self.atomic_numbers == other.atomic_numbers
            && self.nao == other.nao
            && self.intcut == other.intcut
            && self.cutoff == other.cutoff
            && self.nsh_at == other.nsh_at
            && self.ish_at == other.ish_at
            && self.iao_sh == other.iao_sh
            && self.ao_atom == other.ao_atom
            && self.ao_shell == other.ao_shell
            && self.shells.len() == other.shells.len()
            && self.shells.iter().zip(&other.shells).all(|(a, b)| {
                a.atom == b.atom
                    && a.angular == b.angular
                    && a.cgto.nprim == b.cgto.nprim
                    && a.cgto.exponents == b.cgto.exponents
                    && a.cgto.coefficients == b.cgto.coefficients
            })
    }

    pub(crate) fn shells(&self) -> &[StdaShell] {
        &self.shells
    }

    pub(crate) fn ao_atom(&self) -> &[usize] {
        &self.ao_atom
    }

    pub(crate) fn shell_for_ao(&self, ao: usize) -> &StdaShell {
        &self.shells[self.ao_shell[ao]]
    }

    /// Number of spherical atomic orbitals, preserving the imported ordering.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Number of atoms represented by the response basis.
    pub fn natoms(&self) -> usize {
        self.nsh_at.len()
    }
}

fn periodic_images_present(structure: &Structure) -> Result<bool> {
    let Some(lattice) = structure.lattice.as_ref() else {
        return Ok(false);
    };
    let translations =
        lattice_translations_for_periodic_lattice(lattice, structure.periodic, CUTOFF)?;
    Ok(translations.iter().any(|translation| {
        let r2 = translation.iter().map(|value| value * value).sum::<Real>();
        r2 > 1.0e-16 && r2.sqrt() <= CUTOFF
    }))
}

fn build_shells_for_param(
    elem: &ElementParams,
    param: &ShellParam,
    atom: usize,
    charge: Real,
    cn: Real,
    zqf: Real,
    zcnf: Real,
    split: Real,
    valence_s: &Option<Cgto>,
    valence_p: &Option<Cgto>,
) -> Result<Vec<StdaShell>> {
    let mut out = Vec::new();
    match param.kind {
        ShellKind::S | ShellKind::P | ShellKind::D | ShellKind::F | ShellKind::DiffuseS => {
            let angular = param.kind.angular();
            let exponent = scaled_exponent(param, charge, cn, zqf, zcnf);
            let cgto = sto_cgto(exponent, param.n, angular, normal_nprim(param.n, angular))?;
            let shell_type = if param.kind == ShellKind::DiffuseS {
                ShellType::Diffuse
            } else {
                param.shell_type
            };
            out.push(StdaShell {
                cgto,
                atom,
                angular,
                shell_type: Some(shell_type),
                level_ev: Some(param.level_ev),
            });
        }
        ShellKind::DiffuseSp | ShellKind::DiffuseSpd => {
            let s_ref = valence_s.as_ref().ok_or_else(|| {
                Error::Basis(format!(
                    "sTDA diffuse s shell for Z={} has no preceding valence s shell",
                    elem.z
                ))
            })?;
            let p_ref = valence_p.as_ref().ok_or_else(|| {
                Error::Basis(format!(
                    "sTDA diffuse p shell for Z={} has no preceding valence p shell",
                    elem.z
                ))
            });

            let s_raw = sto_cgto(param.exponent, param.n, 0, diffuse_nprim(param.n))?;
            let p_nprim = if elem.z <= 2 {
                4
            } else {
                diffuse_nprim(param.n)
            };
            let p_raw = sto_cgto(param.exponent, param.n.max(2), 1, p_nprim)?;
            let p_cgto = match p_ref {
                Ok(reference) => orthogonalized_diffuse(&p_raw, reference)?,
                Err(_) if elem.z <= 2 => p_raw,
                Err(err) => return Err(err),
            };
            let shell_split = if elem.z == 1 {
                0.0
            } else if elem.z == 2 {
                2.25
            } else {
                split
            };
            out.push(StdaShell {
                cgto: orthogonalized_diffuse(&s_raw, s_ref)?,
                atom,
                angular: 0,
                shell_type: Some(ShellType::Diffuse),
                level_ev: Some(param.level_ev - shell_split),
            });
            out.push(StdaShell {
                cgto: p_cgto,
                atom,
                angular: 1,
                shell_type: Some(ShellType::Diffuse),
                level_ev: Some(param.level_ev + shell_split),
            });
            if param.kind == ShellKind::DiffuseSpd {
                out.push(StdaShell {
                    cgto: sto_cgto(param.exponent, param.n.max(3), 2, 4)?,
                    atom,
                    angular: 2,
                    shell_type: Some(ShellType::Diffuse),
                    level_ev: Some(param.level_ev + 2.0 * shell_split),
                });
            }
        }
    }
    Ok(out)
}

fn scaled_exponent(param: &ShellParam, charge: Real, cn: Real, zqf: Real, zcnf: Real) -> Real {
    if param.shell_type == ShellType::Diffuse {
        param.exponent
    } else {
        param.exponent * (1.0 + zqf * charge) * (1.0 + 0.1 * zcnf * cn)
    }
}

fn normal_nprim(n: usize, angular: usize) -> usize {
    if angular >= 2 {
        4
    } else if n > 5 {
        6
    } else {
        4
    }
}

fn diffuse_nprim(n: usize) -> usize {
    if n > 5 {
        6
    } else {
        3
    }
}

fn sto_cgto(exponent: Real, n: usize, angular: usize, nprim: usize) -> Result<Cgto> {
    let (exponents, coefficients) = slater_to_gaussian(exponent, n, angular, nprim, true)
        .map_err(|err| Error::Basis(err.to_string()))?;
    Ok(Cgto {
        angular,
        nprim: exponents.len(),
        exponents,
        coefficients,
        gamma: 0.0,
    })
}

fn orthogonalized_diffuse(diffuse: &Cgto, reference: &Cgto) -> Result<Cgto> {
    if diffuse.angular != reference.angular {
        return Err(Error::Basis(
            "sTDA diffuse orthogonalization requires matching angular momentum".to_string(),
        ));
    }
    let overlap = same_center_overlap(diffuse, reference);
    let mut exponents = diffuse.exponents.clone();
    let mut coefficients = diffuse.coefficients.clone();
    exponents.extend(reference.exponents.iter().copied());
    coefficients.extend(reference.coefficients.iter().map(|value| -overlap * value));
    let mut cgto = Cgto {
        angular: diffuse.angular,
        nprim: exponents.len(),
        exponents,
        coefficients,
        gamma: 0.0,
    };
    normalize_with_overlap_kernel(&mut cgto)?;
    Ok(cgto)
}

fn same_center_overlap(left: &Cgto, right: &Cgto) -> Real {
    overlap::overlap_cgto(left, right, 0.0, &[0.0, 0.0, 0.0], INTCUT)[[0, 0]]
}

fn normalize_with_overlap_kernel(cgto: &mut Cgto) -> Result<()> {
    let norm = same_center_overlap(cgto, cgto);
    if norm <= 0.0 || !norm.is_finite() {
        return Err(Error::Basis(format!(
            "sTDA diffuse shell has invalid self-overlap {norm}"
        )));
    }
    let scale = 1.0 / norm.sqrt();
    for coefficient in &mut cgto.coefficients {
        *coefficient *= scale;
    }
    Ok(())
}

macro_rules! impl_integral_basis {
    ($trait:path) => {
        impl $trait for StdaBasis {
            fn nao(&self) -> usize {
                self.nao
            }

            fn nsh_at(&self, iat: usize) -> usize {
                self.nsh_at[iat]
            }

            fn nsh_id(&self, _izp: usize) -> usize {
                self.shells.len()
            }

            fn sh2type(&self, ish: usize) -> usize {
                ish
            }

            fn ish_at(&self, iat: usize) -> usize {
                self.ish_at[iat]
            }

            fn iao_sh(&self, ish: usize) -> usize {
                self.iao_sh[ish]
            }

            fn cgto(&self, _ish: usize, ishell: usize) -> &Cgto {
                &self.shells[ishell].cgto
            }

            fn intcut(&self) -> Real {
                self.intcut
            }

            fn cutoff(&self) -> Real {
                self.cutoff
            }
        }
    };
}

impl_integral_basis!(overlap::Basis);
impl_integral_basis!(kinetic::Basis);
impl_integral_basis!(dipole::Basis);

#[cfg(test)]
mod tests {
    use mctc::io::{Element, Structure};
    use tb::integral::overlap;
    use tb::xtb::Gxtb;

    use super::StdaBasis;

    fn water() -> Structure {
        Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.000000, 0.000000, 0.000000].into(),
                [0.000000, 1.432336, 1.107152].into(),
                [0.000000, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap()
    }

    fn uranyl_dichloride() -> Structure {
        Structure::new(
            vec![
                Element::Uranium,
                Element::Oxygen,
                Element::Oxygen,
                Element::Chlorine,
                Element::Chlorine,
            ],
            vec![
                [0.0, 0.0, 0.0].into(),
                [0.0, 0.0, 3.30].into(),
                [0.0, 0.0, -3.30].into(),
                [4.75, 0.0, 0.0].into(),
                [-4.75, 0.0, 0.0].into(),
            ],
        )
        .unwrap()
    }

    #[test]
    fn imports_gxtb_water_basis_without_changing_index_maps() {
        let calculator = Gxtb::default().prepare(water().clone()).unwrap();
        let imported = StdaBasis::from_basis_set(&calculator.basis()).unwrap();

        assert_eq!(imported.nao, calculator.basis().nao);
        assert_eq!(imported.shells.len(), calculator.basis().nsh);
        assert_eq!(imported.nsh_at, calculator.basis().nsh_at);
        assert_eq!(imported.ish_at, calculator.basis().ish_at);
        assert_eq!(imported.iao_sh, calculator.basis().iao_sh);
        assert_eq!(imported.ao_atom, calculator.basis().ao2at);
        assert_eq!(imported.ao_shell, calculator.basis().ao2sh);
        assert!(imported
            .shells
            .iter()
            .all(|shell| shell.shell_type.is_none() && shell.level_ev.is_none()));
    }

    #[test]
    fn imports_released_gxtb_f_shell_class_without_truncation() {
        let calculator = Gxtb::default()
            .prepare(uranyl_dichloride().clone())
            .unwrap();
        let imported = StdaBasis::from_basis_set(&calculator.basis()).unwrap();

        let uranium_shells = imported
            .shells
            .iter()
            .filter(|shell| shell.atom == 0)
            .collect::<Vec<_>>();
        assert!(uranium_shells.iter().any(|shell| shell.angular == 3));
        assert_eq!(
            uranium_shells
                .iter()
                .map(|shell| overlap::MSAO[shell.angular])
                .sum::<usize>(),
            calculator.basis().nsh_at[0..1]
                .iter()
                .enumerate()
                .flat_map(|(atom, &count)| {
                    let start = calculator.basis().ish_at[atom];
                    (start..start + count).map(|shell| calculator.basis().nao_sh[shell])
                })
                .sum::<usize>()
        );
    }
}
