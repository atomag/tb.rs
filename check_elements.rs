
use mctc::io::Element;

fn main() {
    println!("Checking element atomic numbers and masses:");
    for z in 1..=10 {
        let elem = Element::from_atomic_number(z).unwrap();
        println!("Z={}: {:?}, atomic_number={}, mass={}", z, elem, elem.atomic_number(), elem.mass());
    }

    let h = Element::Hydrogen;
    let o = Element::Oxygen;
    println!("\nH: atomic_number={}, mass={}", h.atomic_number(), h.mass());
    println!("O: atomic_number={}, mass={}", o.atomic_number(), o.mass());
}
