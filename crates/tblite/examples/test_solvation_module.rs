use tblite::solvation::{
    AlpbModel, CdsModel, CpcmModel, SolvationModel, SolvationModelType, SolvationState, Solvent,
};

fn main() {
    println!("Testing Solvation Module...\n");

    // Test Solvent creation
    println!("1. Testing Solvent creation:");
    let water = Solvent::water();
    println!("   - Water solvent created");
    println!("     Name: {}", water.name);
    println!("     Dielectric constant: {:.2}", water.epsilon);
    println!("     Refractive index: {:.4}", water.n);
    println!("     Density: {:.4} g/cm³", water.density);
    println!("     Temperature: {:.2} K", water.temperature);

    let methanol = Solvent::methanol();
    println!("   - Methanol solvent created");
    println!("     Name: {}", methanol.name);
    println!("     Dielectric constant: {:.2}", methanol.epsilon);

    println!("\n2. Testing SolvationState:");
    let state = SolvationState::new(3, water.clone());
    println!("   - SolvationState created for 3 atoms");
    println!("     Born radii length: {}", state.born_radii.len());
    println!("     Surface areas length: {}", state.surface_areas.len());
    println!("     CM5 charges length: {}", state.cm5_charges.len());

    println!("\n3. Testing SolvationModelType:");
    let alpb = SolvationModelType::Alpb;
    println!("   - ALPB model type:");
    println!("     Name: {}", alpb.name());
    println!("     Has electrostatic: {}", alpb.has_electrostatic());
    println!("     Has CDS: {}", alpb.has_cds());

    let cpcm_cds = SolvationModelType::CpcmCds;
    println!("   - C-PCM+CDS model type:");
    println!("     Name: {}", cpcm_cds.name());
    println!("     Has electrostatic: {}", cpcm_cds.has_electrostatic());
    println!("     Has CDS: {}", cpcm_cds.has_cds());

    println!("\n4. Testing SolvationModel implementations:");
    let alpb_model = AlpbModel::new(water.clone());
    println!("   - ALPB model created for water");
    println!("     Model type: {}", alpb_model.model_type().name());
    println!("     Solvent: {}", alpb_model.solvent().name);

    let cds_model = CdsModel::new(water.clone());
    println!("   - CDS model created for water");
    println!("     Model type: {}", cds_model.model_type().name());
    println!("     Solvent: {}", cds_model.solvent().name);

    let cpcm_model = CpcmModel::new(methanol.clone());
    println!("   - C-PCM model created for methanol");
    println!("     Model type: {}", cpcm_model.model_type().name());
    println!("     Solvent: {}", cpcm_model.solvent().name);

    println!("\n✅ Solvation module test completed successfully!");
}
