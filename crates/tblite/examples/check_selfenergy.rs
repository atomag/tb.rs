use mctc::io::Element;
use tblite::xtb::gfn2::Gfn2Parameters;

fn main() {
    let params = Gfn2Parameters::default();

    println!("=== Gfn2Parameters Self-Energy Check ===");
    println!("params.selfenergy.len(): {}", params.selfenergy.len());

    let h1 = Element::Hydrogen;
    let z_h = h1.atomic_number() as usize;
    println!("H atomic_number(): {}", z_h);
    println!(
        "params.selfenergy[z_h].len(): {}",
        params.selfenergy[z_h].len()
    );
    println!("selfenergy[{}][0] = {}", z_h, params.selfenergy[z_h][0]);

    let o1 = Element::Oxygen;
    let z_o = o1.atomic_number() as usize;
    println!("\nO atomic_number(): {}", z_o);
    println!(
        "params.selfenergy[z_o].len(): {}",
        params.selfenergy[z_o].len()
    );
    for s in 0..params.selfenergy[z_o].len() {
        println!("selfenergy[{}][{}] = {}", z_o, s, params.selfenergy[z_o][s]);
    }
}
