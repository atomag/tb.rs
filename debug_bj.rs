fn bj_damping_factor(r: f64, r0: f64, a1: f64, a2: f64, order: u8) -> f64 {
    let r0_damp = a1 * r0 + a2;
    let r_n = r.powi(order.into());
    let r0_n = r0_damp.powi(order.into());
    r_n / (r_n + r0_n)
}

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
    println!("r0_damp = {}", a1 * r0 + a2);
    println!("f6 = {}", f6);
    println!("f8 = {}", f8);
    println!("|f6 - 1.0| = {}", (f6 - 1.0).abs());
    println!("|f8 - 1.0| = {}", (f8 - 1.0).abs());

    let r = 1000.0;
    let f6 = bj_damping_factor(r, r0, a1, a2, 6);
    println!("\nr = {}", r);
    println!("f6 = {}", f6);
    println!("|f6 - 1.0| = {}", (f6 - 1.0).abs());
}
