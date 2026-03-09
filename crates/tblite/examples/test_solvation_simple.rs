use tblite::solvation::{
    AlpbModel, CdsModel, CpcmModel, SolvationModel, SolvationModelType, SolvationState, Solvent,
};

fn main() {
    println!("Testing Solvation Module...\n");

    let water = Solvent::water();
    let methanol = Solvent::methanol();

    println!("1. Solvent creation:");
    println!("   - Water: {}", water.name);
    println!("   - Methanol: {}", methanol.name);

    println!("\n2. SolvationState creation:");
    let state = SolvationState::new(3, water.clone());
    println!("   - Born radii: {}", state.born_radii.len());
    println!("   - Surface areas: {}", state.surface_areas.len());
    println!("   - CM5 charges: {}", state.cm5_charges.len());

    println!("\n3. Solvation models:");
    let alpb = AlpbModel::new(water.clone());
    println!("   - ALPB: {:?}", alpb.model_type());

    let cds = CdsModel::new(water.clone());
    println!("   - CDS: {:?}", cds.model_type());

    let cpcm = CpcmModel::new(methanol.clone());
    println!("   - C-PCM: {:?}", cpcm.model_type());

    println!("\n✅ Solvation module is working!");
}
