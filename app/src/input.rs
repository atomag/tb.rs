use super::*;

pub(super) struct InputStructure {
    pub(super) structure: Structure,
    pub(super) comment: Option<String>,
}

pub(super) fn read_input_structure_with_comment(path: &Path) -> Result<InputStructure> {
    let file_type = FileType::from_path(path).map_err(|err| anyhow!("{err}"))?;
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read input file {}", path.display()))?;
    let comment = if matches!(file_type, FileType::Poscar) {
        content.lines().next().map(str::to_string)
    } else {
        None
    };
    let structure = read_structure_from_str(&content, file_type, input_coordinate_unit(file_type))
        .map_err(|err| anyhow!("{err}"))?;
    Ok(InputStructure { structure, comment })
}

pub(super) fn input_coordinate_unit(file_type: FileType) -> CoordinateUnit {
    match file_type {
        FileType::Turbomole => CoordinateUnit::Bohr,
        _ => CoordinateUnit::Angstrom,
    }
}

pub(super) fn parse_poscar_shell_localization_u_input(
    comment: Option<&str>,
) -> Result<ShellLocalizationUInput> {
    comment
        .map(parse_shell_localization_u_comment)
        .transpose()
        .map_err(|err| anyhow!("{err}"))
        .map(Option::unwrap_or_default)
}

pub(super) fn validate_poscar_shell_localization_u_for_singlepoint(
    input: &ShellLocalizationUInput,
    settings: &AccuracySettings,
) -> Result<()> {
    if input.has_stabilizer_terms() && settings.temperature_anneal.is_none() {
        return Err(anyhow!(
            "POSCAR {} terms require --temperature-anneal because they are only active in bootstrap SCF stages; use {} for final Hamiltonian terms",
            SHELL_LOCALIZATION_U_STABILIZER_KEY,
            SHELL_LOCALIZATION_U_HAMILTONIAN_KEY
        ));
    }
    Ok(())
}

pub(super) fn validate_poscar_shell_localization_u_for_gradient_workflow(
    input: &ShellLocalizationUInput,
    workflow: &str,
) -> Result<()> {
    if input.has_stabilizer_terms() {
        return Err(anyhow!(
            "POSCAR {} terms are SCF bootstrap-only and are not supported by {workflow} workflows; use {} for a final Hamiltonian term",
            SHELL_LOCALIZATION_U_STABILIZER_KEY,
            SHELL_LOCALIZATION_U_HAMILTONIAN_KEY
        ));
    }
    Ok(())
}

pub(super) fn apply_electronic_state(structure: &mut Structure, charge: i32, unpaired: usize) {
    structure.total_charge = charge as Real;
    structure.num_unpaired = unpaired;
}
