fn main() {
    const MAXL: usize = 6;
    const MLAO: [usize; MAXL + 1] = [1, 3, 6, 10, 15, 21, 28];
    const LMAP: [usize; MAXL + 1] = [0, 1, 4, 10, 20, 35, 56];
    const LX_SIZE: usize = 84;
    
    println!("=== LX Array Analysis ===");
    println!("MAXL: {}", MAXL);
    println!("LX array size: {}", LX_SIZE);
    println!();
    
    println!("=== MLAO (Cartesian AOs per angular momentum):");
    for l in 0..=MAXL {
        println!("L={}: {}", l, MLAO[l]);
    }
    println!();
    
    println!("=== LMAP (Starting index for each L):");
    for l in 0..=MAXL {
        println!("L={}: {}", l, LMAP[l]);
    }
    println!();
    
    println!("=== Total required size:");
    let total = LMAP[MAXL] + MLAO[MAXL];
    println!("Total Cartesian AOs up to L={}: {}", MAXL, total);
    
    println!("\n=== Check if LX array is sufficient:");
    if total <= LX_SIZE {
        println!("✓ LX array size ({}) is sufficient", LX_SIZE);
    } else {
        println!("✗ LX array size ({}) is too small! Need at least {}", LX_SIZE, total);
    }
    
    println!("\n=== Index ranges for each angular momentum:");
    for l in 0..=MAXL {
        let start = LMAP[l];
        let end = start + MLAO[l];
        println!("L={}: {}..{} ({} elements)", l, start, end-1, MLAO[l]);
        if end > LX_SIZE {
            println!("  ❗️ Overflows LX array bounds!");
        }
    }
}
