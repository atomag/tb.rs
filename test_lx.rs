
extern crate tblite;

use tblite::integral;

fn main() {
    println!("Testing kinetic LX size");
    for i in 0..3 {
        for j in 0..84 {
            let _ = integral::kinetic::LX[i][j];
        }
    }

    println!("Testing nuclear LX size");
    for i in 0..3 {
        for j in 0..84 {
            let _ = integral::nuclear::LX[i][j];
        }
    }

    println!("Testing overlap LX size");
    for i in 0..3 {
        for j in 0..84 {
            let _ = integral::overlap::LX[i][j];
        }
    }

    println!("All LX arrays accessed successfully");
}
