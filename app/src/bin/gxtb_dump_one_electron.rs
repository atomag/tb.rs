use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit};
use ndarray::Array2;
use tblite::xtb::acp::GxtbPbcAcpContraction;
use tblite::xtb::h0::{
    apply_gxtb_h0_binary_anisotropy_field, gxtb_h0_binary_anisotropy_field,
    gxtb_h0_pair_block_contributions, CoreHamiltonian, GxtbH0PairBlockContribution,
};
use tblite::xtb::GxtbModel;

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 3 {
        eprintln!(
            "usage: {} <geometry> <out-dir> [charge=0] [unpaired=0]",
            args.get(0)
                .map(String::as_str)
                .unwrap_or("gxtb_dump_one_electron")
        );
        std::process::exit(2);
    }
    let input = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let charge = args
        .get(3)
        .map(|s| s.parse::<i32>())
        .transpose()?
        .unwrap_or(0);
    let unpaired = args
        .get(4)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);

    fs::create_dir_all(&out_dir)?;
    let mut structure = read_structure(&input, None, input_coordinate_unit(&input))
        .with_context(|| format!("failed to read {}", input.display()))?;
    structure.total_charge = charge as Real;
    structure.num_unpaired = unpaired;

    let model = GxtbModel::from_gxtb_tables(&structure)?;
    let prepared =
        model.prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)?;
    let translations = prepared.state.translations();

    write_matrix(
        &out_dir.join("rust_overlap.txt"),
        &prepared.integrals.overlap,
    )?;
    let dense_dipole = prepared
        .integrals
        .materialize_dipole_dense(prepared.one_electron.h_eht.nrows());
    write_matrix(&out_dir.join("rust_dipole_x.txt"), &dense_dipole[0])?;
    write_matrix(&out_dir.join("rust_dipole_y.txt"), &dense_dipole[1])?;
    write_matrix(&out_dir.join("rust_dipole_z.txt"), &dense_dipole[2])?;
    write_matrix(
        &out_dir.join("rust_h_eht.txt"),
        &prepared.one_electron.h_eht,
    )?;
    write_matrix(
        &out_dir.join("rust_h_h1_anisotropy_default.txt"),
        &prepared.one_electron.h_h1_anisotropy,
    )?;
    write_matrix(
        &out_dir.join("rust_h_acp_default.txt"),
        &prepared.one_electron.h_acp,
    )?;
    write_matrix(
        &out_dir.join("rust_h_total_default.txt"),
        &prepared.one_electron.hamiltonian,
    )?;

    let variants = [
        (
            "sum_overlap_then_contract",
            GxtbPbcAcpContraction::SumOverlapThenContract,
        ),
        (
            "sum_image_hamiltonians",
            GxtbPbcAcpContraction::SumImageHamiltonians,
        ),
        (
            "central_image_symmetric",
            GxtbPbcAcpContraction::CentralImageSymmetric,
        ),
        ("central_only", GxtbPbcAcpContraction::CentralOnly),
        (
            "binary_3d_stub_zero",
            GxtbPbcAcpContraction::Binary3dStubZero,
        ),
    ];

    for (label, contraction) in variants {
        let h_acp = model.acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
            &structure,
            &prepared.acp_basis,
            &prepared.state,
            translations,
            contraction,
        )?;
        let h_total =
            &(&prepared.one_electron.h_eht + &prepared.one_electron.h_h1_anisotropy) + &h_acp;
        write_matrix(&out_dir.join(format!("rust_h_acp_{label}.txt")), &h_acp)?;
        write_matrix(&out_dir.join(format!("rust_h_total_{label}.txt")), &h_total)?;
    }

    let anisotropy_field = gxtb_h0_binary_anisotropy_field(&structure, translations)?;
    write_matrix(
        &out_dir.join("rust_h0_binary_anisotropy_field.txt"),
        &anisotropy_field,
    )?;
    let mut h_eht_with_anisotropy = prepared.one_electron.h_eht.clone();
    apply_gxtb_h0_binary_anisotropy_field(
        &mut h_eht_with_anisotropy,
        &prepared.h0_basis,
        anisotropy_field.view(),
        &dense_dipole,
    )?;
    write_matrix(
        &out_dir.join("rust_h_eht_binary_anisotropy.txt"),
        &h_eht_with_anisotropy,
    )?;

    let mut shell_map = BufWriter::new(File::create(out_dir.join("shell_map.txt"))?);
    writeln!(
        shell_map,
        "atom shell global_shell sh2type angular nao iao atom_type atomic_number ao_start ao_end"
    )?;
    for atom in 0..structure.natoms {
        let shell_start = prepared.h0_basis.ish_at[atom];
        let nshell = prepared.h0_basis.nsh_at[atom];
        for local_shell in 0..nshell {
            let sh = shell_start + local_shell;
            let sh_type = prepared.h0_basis.sh2type[sh];
            let angular = prepared
                .h0_basis
                .cgtos
                .get(local_shell * prepared.h0_basis.nsh_id.len().max(1) + sh_type)
                .and_then(|shells| shells.first())
                .map(|cgto| cgto.angular)
                .unwrap_or(usize::MAX);
            let iao = prepared.h0_basis.iao_sh[sh];
            let nao = prepared.h0_basis.nao_sh[sh];
            writeln!(
                shell_map,
                "{} {} {} {} {} {} {} {} {} {} {}",
                atom,
                local_shell,
                sh,
                sh_type,
                angular,
                nao,
                iao,
                prepared.h0_basis.atom_types[atom],
                prepared.h0_basis.atomic_numbers[atom],
                iao,
                iao + nao
            )?;
        }
    }

    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis)?;
    let cn = prepared.state.coordination_numbers().internal();
    let mut shell_selfenergy = vec![0.0; prepared.h0_basis.nsh];
    for atom in 0..structure.natoms {
        let type_idx = prepared.h0_basis.atom_types[atom];
        let shell_start = prepared.h0_basis.ish_at[atom];
        let shell_count = prepared.h0_basis.nsh_at[atom];
        for local_shell in 0..shell_count {
            let shell = shell_start + local_shell;
            shell_selfenergy[shell] =
                h0.selfenergy[[local_shell, type_idx]] - h0.kcn[[local_shell, type_idx]] * cn[atom];
        }
    }
    let pair_blocks =
        gxtb_h0_pair_block_contributions(&h0, &structure, &prepared.h0_basis, &shell_selfenergy)?;
    write_pair_block_files(
        &out_dir,
        prepared.one_electron.h_eht.nrows(),
        &pair_blocks,
        &prepared.one_electron.h_eht,
    )?;

    let mut meta = BufWriter::new(File::create(out_dir.join("metadata.txt"))?);
    writeln!(meta, "input={}", input.display())?;
    writeln!(meta, "charge={charge}")?;
    writeln!(meta, "unpaired={unpaired}")?;
    writeln!(meta, "natoms={}", structure.natoms)?;
    writeln!(meta, "nao={}", prepared.one_electron.h_eht.nrows())?;
    writeln!(meta, "ntranslations={}", translations.nrows())?;
    writeln!(
        meta,
        "h0_cutoff={:.17e}",
        prepared.h0_basis.realspace_cutoff(None)
    )?;
    writeln!(meta, "h0_min_alpha={:.17e}", prepared.h0_basis.min_alpha)?;
    writeln!(meta, "h0_intcut={:.17e}", prepared.h0_basis.intcut)?;
    Ok(())
}

fn write_pair_block_files(
    out_dir: &Path,
    nao: usize,
    blocks: &[GxtbH0PairBlockContribution],
    h_eht: &Array2<Real>,
) -> Result<()> {
    let mut summary = BufWriter::new(File::create(
        out_dir.join("rust_h0_pair_block_summary.tsv"),
    )?);
    writeln!(
        summary,
        "block iat jat translation_index tx ty tz vx vy vz distance row_shell col_shell local_row_shell local_col_shell row_start col_start nrows ncols hfactor frob max_abs mirrors"
    )?;

    let mut triplets = BufWriter::new(File::create(
        out_dir.join("rust_h0_pair_block_triplets.tsv"),
    )?);
    writeln!(
        triplets,
        "block side iat jat translation_index row col row_local col_local value"
    )?;

    let mut reconstructed = Array2::<Real>::zeros((nao, nao));
    for (iblock, block) in blocks.iter().enumerate() {
        writeln!(
            summary,
            "{} {} {} {} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {} {} {} {} {} {} {} {} {:.17e} {:.17e} {:.17e} {}",
            iblock,
            block.iat,
            block.jat,
            block.translation_index,
            block.translation[0],
            block.translation[1],
            block.translation[2],
            block.vector[0],
            block.vector[1],
            block.vector[2],
            block.distance,
            block.row_shell,
            block.col_shell,
            block.local_row_shell,
            block.local_col_shell,
            block.row_start,
            block.col_start,
            block.nrows,
            block.ncols,
            block.hfactor,
            block.frobenius_norm(),
            block.max_abs(),
            block.mirrors_to_transpose(),
        )?;

        for row_local in 0..block.nrows {
            for col_local in 0..block.ncols {
                let value = block.value(row_local, col_local);
                if value == 0.0 {
                    continue;
                }
                let row = block.row_start + row_local;
                let col = block.col_start + col_local;
                reconstructed[[row, col]] += value;
                writeln!(
                    triplets,
                    "{} forward {} {} {} {} {} {} {} {:.17e}",
                    iblock,
                    block.iat,
                    block.jat,
                    block.translation_index,
                    row,
                    col,
                    row_local,
                    col_local,
                    value
                )?;
                if block.mirrors_to_transpose() {
                    reconstructed[[col, row]] += value;
                    writeln!(
                        triplets,
                        "{} mirror {} {} {} {} {} {} {} {:.17e}",
                        iblock,
                        block.iat,
                        block.jat,
                        block.translation_index,
                        col,
                        row,
                        col_local,
                        row_local,
                        value
                    )?;
                }
            }
        }
    }

    write_matrix(
        &out_dir.join("rust_h_eht_pair_block_reassembled_offdiag.txt"),
        &reconstructed,
    )?;
    let mut with_diagonal = reconstructed;
    for i in 0..nao {
        with_diagonal[[i, i]] = h_eht[[i, i]];
    }
    write_matrix(
        &out_dir.join("rust_h_eht_pair_block_reassembled_with_diagonal.txt"),
        &with_diagonal,
    )?;
    Ok(())
}

fn input_coordinate_unit(path: &Path) -> CoordinateUnit {
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
    {
        Some(ext) if ext == "coord" => CoordinateUnit::Bohr,
        _ => CoordinateUnit::Angstrom,
    }
}

fn write_matrix(path: &Path, matrix: &Array2<Real>) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(w, "{} {}", matrix.nrows(), matrix.ncols())?;
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            if j > 0 {
                write!(w, " ")?;
            }
            write!(w, "{:.17e}", matrix[[i, j]])?;
        }
        writeln!(w)?;
    }
    Ok(())
}
