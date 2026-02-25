use tblite::xtb::gfn2::Gfn2Parameters;
use mctc::io::Element;

fn main() {
    let params = Gfn2Parameters::default();
    
    // Check rep_zeff for H (Z=1), C (Z=6), N (Z=7), O (Z=8)
    println!("rep_zeff for H (Z=1): {}", params.rep_zeff[1]);
    println!("rep_zeff for C (Z=6): {}", params.rep_zeff[6]);
    println!("rep_zeff for N (Z=7): {}", params.rep_zeff[7]);
    println!("rep_zeff for O (Z=8): {}", params.rep_zeff[8]);
    
    // Check selfenergy for H (Z=1), shell 0
    println!("selfenergy for H (Z=1), shell 0: {}", params.selfenergy[1][0]);
    
    // Check rep_alpha for H (Z=1)
    println!("rep_alpha for H (Z=1): {}", params.rep_alpha[1]);
}
