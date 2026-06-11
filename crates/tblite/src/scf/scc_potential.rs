use crate::basis::BasisSet;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::coulomb::{
    shell_coulomb_potential_into as model_shell_coulomb_potential_into, EffectiveCoulomb,
    Multipole, ShellCoulombCache, ThirdOrderInteraction,
};
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::external::ElectricField;
use crate::scf::fock::prepare_shell_potential_for_fock;
use crate::scf::geometry::prepare_gfn2_scf_runtime;
use crate::scf::potential::{materialize_ao_overlap_potential, Potential, ScfPotentialScratch};
use crate::scf::runtime::{prepare_disp_vat_buffer, ScfScratch};
use crate::scf::shell_coulomb::shell_coulomb_potential as legacy_shell_coulomb_potential;
use crate::spin::SpinPolarization;
use crate::wavefunction::Wavefunction;
use crate::xtb::gxtb_shell_tb::GxtbShellTbRuntime;
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;

pub fn build_scc_potential(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    cn: Option<&[f64]>,
) -> Potential {
    let mut multipole_input = MultipoleInputScratch::default();
    build_scc_potential_with_scratch(hamiltonian, wfn, structure, basis, cn, &mut multipole_input)
}

pub fn build_scc_potential_with_scratch(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    cn: Option<&[f64]>,
    multipole_input: &mut MultipoleInputScratch,
) -> Potential {
    let mut potential = ScfPotentialScratch::new(structure, basis, wfn.nspin.max(1));
    let prepared_gfn2 = if hamiltonian.is_gfn2() {
        Some(
            prepare_gfn2_scf_runtime(structure, basis, hamiltonian, cn)
                .expect("GFN2 SCC potential preparation should not fail"),
        )
    } else {
        None
    };
    let (third_order, multipole) = match prepared_gfn2.as_ref() {
        Some(prepared) => (Some(&prepared.third_order), Some(&prepared.multipole)),
        None => (None, None),
    };
    build_scc_potential_with_coulomb(
        hamiltonian,
        wfn,
        structure,
        basis,
        None,
        None,
        None,
        cn,
        third_order,
        multipole,
        &mut potential,
        multipole_input,
    )
    .expect("legacy shell Coulomb path should not fail");
    prepare_shell_potential_for_fock(&mut potential, basis, structure);
    materialize_ao_overlap_potential(&potential, structure, basis)
}

pub fn build_scc_potential_with_coulomb(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<()> {
    potential.reset();

    match (coulomb, shell_cache) {
        (Some(_), Some(cache)) if hamiltonian.is_gfn2() => {
            model_shell_coulomb_potential_into(cache, wfn, potential.vsh.column_mut(0))?;
        }
        _ => {
            let vsh = legacy_shell_coulomb_potential(structure, basis, wfn);
            let ncopy = basis.nsh.min(vsh.len());
            for ish in 0..ncopy {
                potential.vsh[[ish, 0]] += vsh[ish];
            }
        }
    }

    if hamiltonian.is_gfn2() {
        let third_order = third_order.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 third-order interaction".to_string())
        })?;
        third_order.potential(wfn, structure, potential);
    } else {
        let max_z = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .max()
            .unwrap_or(0);
        if max_z > 0 {
            let mut hubbard_derivs = vec![vec![0.0_f64; hamiltonian.mshell]; max_z];
            let mut nshell_by_z = vec![0usize; max_z];

            for (iat, element) in structure.elements.iter().enumerate() {
                let z = element.atomic_number() as usize;
                if z == 0 || z > max_z {
                    continue;
                }
                let type_i = hamiltonian
                    .element_map
                    .iter()
                    .position(|&e| e == *element)
                    .unwrap_or(0);
                if type_i >= hamiltonian.kq2.ncols() {
                    continue;
                }

                let nsh_local = basis
                    .nsh_at
                    .get(iat)
                    .copied()
                    .unwrap_or(0)
                    .min(hamiltonian.mshell);
                if nsh_local > 0 {
                    nshell_by_z[z - 1] = nshell_by_z[z - 1].max(nsh_local);
                }
                for ish in 0..hamiltonian.mshell {
                    hubbard_derivs[z - 1][ish] = hamiltonian.kq2[[ish, type_i]];
                }
            }

            let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
                Some(nshell_by_z.as_slice())
            } else {
                None
            };
            let third_order = crate::coulomb::thirdorder::ThirdOrderInteraction::new(
                structure,
                hubbard_derivs,
                nshell_opt,
            );
            third_order.potential(wfn, structure, potential);
        }
    }

    if hamiltonian.is_gfn2() {
        let multipole = multipole.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 multipole model".to_string())
        })?;
        add_gfn2_multipole_potential_terms(
            wfn,
            structure,
            cn,
            Some(multipole),
            potential,
            multipole_input,
        );
    }
    if let Some(interaction) = spin_polarization {
        interaction.add_potential(structure, wfn, potential);
    }

    Ok(())
}

pub(crate) fn add_gfn2_multipole_potential_terms(
    wfn: &Wavefunction,
    structure: &Structure,
    _cn: Option<&[f64]>,
    model: Option<&Multipole>,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) {
    let ispin = 0usize;
    let nat = structure
        .natoms
        .min(potential.vat.nrows())
        .min(wfn.qat.get(ispin).map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return;
    }

    let Some(inputs) = multipole_input.prepare(wfn, nat, ispin) else {
        return;
    };
    let Some(model) = model else {
        return;
    };

    model.accumulate_potential_into(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
        potential,
        ispin,
    );
}

pub(crate) fn update_scc_potential_for_fock(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    shell_tb_runtime: Option<&mut GxtbShellTbRuntime>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    interactions: Option<&crate::container::InteractionList>,
    dispersion: Option<&dyn DispersionType>,
    external_electric_field: Option<[f64; 3]>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    scratch: &mut ScfScratch,
) -> Result<()> {
    scratch.ensure_scc_potential(structure, basis, wfn.nspin.max(1));
    let multipole = scratch.multipole.as_ref().or(multipole);
    let scc_potential = &mut scratch.scc_potential;
    let multipole_input = &mut scratch.multipole_input;
    let disp_vat = &mut scratch.disp_vat;
    build_scc_potential_with_coulomb(
        hamiltonian,
        wfn,
        structure,
        basis,
        coulomb,
        shell_cache,
        spin_polarization,
        cn,
        third_order,
        multipole,
        scc_potential,
        multipole_input,
    )?;
    if let Some(runtime) = shell_tb_runtime {
        runtime.add_potential_into(basis, wfn, scc_potential)?;
    }
    if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        let ctx = Context::default();
        prepare_disp_vat_buffer(disp_vat, structure.natoms);
        dispersion.get_potential_into(&ctx, structure, dcache, wfn, disp_vat)?;
        for (iat, v) in disp_vat.iter().copied().enumerate().take(structure.natoms) {
            scc_potential.vat[[iat, 0]] += v;
        }
    }
    if let (Some(interactions), Some(icache)) = (interactions, icache) {
        let ctx = Context::default();
        interactions.get_potential(&ctx, structure, icache, wfn, scc_potential)?;
    }
    if let Some(field) = external_electric_field {
        ElectricField::from_vector(field).apply_potential(structure, scc_potential)?;
    }
    prepare_shell_potential_for_fock(scc_potential, basis, structure);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::container::{ContainerCache, InteractionList, InteractionType};
    use crate::scf::fock::apply_prepared_density_dependent_potential_from_scratch_integrals;
    use crate::scf::geometry::{
        build_core_hamiltonian, build_integral_bundle_for_structure, prepare_gfn2_scf_runtime,
    };
    use crate::scf::info::PotentialInfo;
    use crate::scf::runtime::ScfScratch;
    use crate::wavefunction::Wavefunction;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::env::Real;
    use mctc::io::Element;
    use mctc::io::Structure;
    use nalgebra::Point3;
    use ndarray::Array1;

    struct MockAtomPotentialSolvation {
        vat: Array1<Real>,
    }

    impl MockAtomPotentialSolvation {
        fn new(vat: Vec<Real>) -> Self {
            Self {
                vat: Array1::from_vec(vat),
            }
        }
    }

    impl InteractionType for MockAtomPotentialSolvation {
        fn label(&self) -> &'static str {
            "mock atom potential interaction"
        }

        fn variable_info(&self) -> PotentialInfo {
            PotentialInfo::atom_resolved()
        }

        fn get_potential(
            &self,
            _ctx: &Context,
            structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &Wavefunction,
            potential: &mut ScfPotentialScratch,
        ) -> Result<()> {
            if self.vat.len() != structure.natoms {
                return Err(Error::InvalidInput(
                    "mock interaction vat dimension mismatch".to_string(),
                ));
            }
            for (iat, value) in self.vat.iter().copied().enumerate().take(structure.natoms) {
                potential.vat[[iat, 0]] += value;
            }
            Ok(())
        }
    }

    #[test]
    fn test_build_scc_potential_couples_effective_and_thirdorder_terms() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        wfn.qat[0][0] = 0.3;
        wfn.qat[0][1] = -0.3;
        wfn.qsh[0][0] = 0.3;
        wfn.qsh[0][1] = -0.3;
        wfn.dpat[0][(0, 1)] = 0.2;

        let pot = build_scc_potential(&h0, &wfn, &structure, &basis, None);
        let charge_only = crate::coulomb::charge::ChargeCoulomb::from_gfn2()
            .potential(&[0.3, -0.3], &structure.positions);

        assert!((pot.vat[[0, 0]] - charge_only[0]).abs() > 1e-6);
        assert!(pot.vsh[[basis.ish_at[0], 0]].abs() > 0.0);
    }

    #[test]
    fn test_build_fock_from_h0_injects_solvation_atom_potential() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.kcn.fill(0.0);
        h0.kcn_en.fill(0.0);
        h0.kq1.fill(0.0);
        h0.kq2.fill(0.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let h0_matrix =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.qat[0].fill(0.0);
        wfn.qsh[0].fill(0.0);
        wfn.dpat[0].fill(0.0);
        wfn.qpat[0].fill(0.0);

        let mut interactions = InteractionList::new();
        interactions.push(Box::new(MockAtomPotentialSolvation::new(vec![0.25, -0.10])));
        let mut interaction_cache = ContainerCache::new();
        let prepared_runtime = prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).unwrap();
        let mut scratch = ScfScratch::new(&structure, &basis, basis.nao(), wfn.nspin);
        update_scc_potential_for_fock(
            &h0,
            &wfn,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            Some(&prepared_runtime.third_order),
            Some(&prepared_runtime.multipole),
            Some(&interactions),
            None,
            None,
            None,
            Some(&mut interaction_cache),
            &mut scratch,
        )
        .unwrap();
        let potential = &scratch.scc_potential;
        let mut fock = h0_matrix.clone();
        apply_prepared_density_dependent_potential_from_scratch_integrals(
            &mut fock,
            &integrals.overlap,
            potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        assert!((potential.vat[[0, 0]] - 0.25).abs() < 1.0e-12);
        assert!((potential.vat[[1, 0]] + 0.10).abs() < 1.0e-12);

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");

        let delta00 = fock[[ao0, ao0]] - h0_matrix[[ao0, ao0]];
        let delta11 = fock[[ao1, ao1]] - h0_matrix[[ao1, ao1]];
        assert!(delta00 < -1.0e-8);
        assert!(delta11 > 1.0e-8);
    }

    #[test]
    fn test_build_scc_potential_with_coulomb_requires_prepared_gfn2_models() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let wfn = Wavefunction::new(&basis, &structure).unwrap();
        let mut potential = ScfPotentialScratch::new(&structure, &basis, wfn.nspin.max(1));
        let mut multipole_input = MultipoleInputScratch::default();

        let err = build_scc_potential_with_coulomb(
            &h0,
            &wfn,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            None,
            &mut potential,
            &mut multipole_input,
        )
        .expect_err("GFN2 SCC potential should require prepared models");

        assert!(
            err.to_string()
                .contains("prepared GFN2 third-order interaction"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_multipole_input_scratch_uses_fortran_quadrupole_order() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.qat[0][0] = 1.25;
        wfn.dpat[0][[0, 0]] = 2.0;
        wfn.dpat[0][[1, 0]] = 3.0;
        wfn.dpat[0][[2, 0]] = 4.0;
        wfn.qpat[0][[0, 0]] = 10.0;
        wfn.qpat[0][[1, 0]] = 11.0;
        wfn.qpat[0][[2, 0]] = 12.0;
        wfn.qpat[0][[3, 0]] = 13.0;
        wfn.qpat[0][[4, 0]] = 14.0;
        wfn.qpat[0][[5, 0]] = 15.0;

        let mut scratch = MultipoleInputScratch::default();
        let inputs = scratch
            .prepare(&wfn, structure.natoms, 0)
            .expect("valid multipole");

        assert_eq!(inputs.charges.as_ref(), &[1.25]);
        assert_eq!(inputs.dipoles[[0, 0]], 2.0);
        assert_eq!(inputs.dipoles[[1, 0]], 3.0);
        assert_eq!(inputs.dipoles[[2, 0]], 4.0);
        assert_eq!(inputs.quadrupoles_fortran[[0, 0]], 10.0);
        assert_eq!(inputs.quadrupoles_fortran[[1, 0]], 11.0);
        assert_eq!(inputs.quadrupoles_fortran[[2, 0]], 12.0);
        assert_eq!(inputs.quadrupoles_fortran[[3, 0]], 13.0);
        assert_eq!(inputs.quadrupoles_fortran[[4, 0]], 14.0);
        assert_eq!(inputs.quadrupoles_fortran[[5, 0]], 15.0);
    }
}
