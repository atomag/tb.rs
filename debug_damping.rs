use dftd4::damping::*;

fn main() {
    let r = 100.0;
    let r0 = 10.0;
    let a1 = 0.9448;
    let a2 = 8.9700;

    let f6 = bj_damping_factor(r, r0, a1, a2, 6);
    let f8 = bj_damping_factor(r, r0, a1, a2, 8);

    println!("r = {}", r);
    println!("r0 = {}", r0);
    println!("a1 = {}", a1);
    println!("a2 = {}", a2);
    println!("f6 = {}", f6);
    println!("f8 = {}", f8);
    println!("|f6 - 1.0| = {}", (f6 - 1.0).abs());
    println!("|f8 - 1.0| = {}", (f8 - 1.0).abs());
}
