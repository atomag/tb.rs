use mctc::env::Real;
use mctc::io::Structure;

use tblite::basis::r#type::Cgto;
use tblite::basis::slater::slater_to_gaussian;
use tblite::cutoff::lattice_translations_for_periodic_lattice;
use tblite::error::{Error, Result};
use tblite::integral::{dipole, kinetic, overlap};

use super::parameters::{element, ElementParams, ShellKind, ShellParam, ShellType, StdaParams};

const INTCUT: Real = 25.0;
const CUTOFF: Real = 40.0;

#[derive(Debug, Clone)]
pub(crate) struct StdaBasis {
    shells: Vec<StdaShell>,
    nsh_at: Vec<usize>,
    ish_at: Vec<usize>,
    iao_sh: Vec<usize>,
    ao_atom: Vec<usize>,
    ao_shell: Vec<usize>,
    nao: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct StdaShell {
    pub(crate) cgto: Cgto,
    pub(crate) atom: usize,
    pub(crate) angular: usize,
    pub(crate) shell_type: ShellType,
    pub(crate) level_ev: Real,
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
                    if shell.shell_type == ShellType::Diffuse && !keep_diffuse {
                        continue;
                    }
                    if shell.shell_type == ShellType::Valence {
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
            shells,
            nsh_at,
            ish_at,
            iao_sh,
            ao_atom,
            ao_shell,
            nao,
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

    pub(crate) fn nao(&self) -> usize {
        self.nao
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
                shell_type,
                level_ev: param.level_ev,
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
                shell_type: ShellType::Diffuse,
                level_ev: param.level_ev - shell_split,
            });
            out.push(StdaShell {
                cgto: p_cgto,
                atom,
                angular: 1,
                shell_type: ShellType::Diffuse,
                level_ev: param.level_ev + shell_split,
            });
            if param.kind == ShellKind::DiffuseSpd {
                out.push(StdaShell {
                    cgto: sto_cgto(param.exponent, param.n.max(3), 2, 4)?,
                    atom,
                    angular: 2,
                    shell_type: ShellType::Diffuse,
                    level_ev: param.level_ev + 2.0 * shell_split,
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
                INTCUT
            }

            fn cutoff(&self) -> Real {
                CUTOFF
            }
        }
    };
}

impl_integral_basis!(overlap::Basis);
impl_integral_basis!(kinetic::Basis);
impl_integral_basis!(dipole::Basis);
