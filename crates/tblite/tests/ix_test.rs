#[cfg(test)]
mod tests {
    use super::*;
    use tblite::integral;

    #[test]
    fn test_ix_arrays() {
        // Test that LX arrays in all modules have the same size
        let kinetic_lx = &integral::kinetic::LX;
        let overlap_lx = &integral::overlap::LX;

        assert_eq!(kinetic_lx.len(), 3);
        assert_eq!(overlap_lx.len(), 3);

        for i in 0..3 {
            println!("Testing row {} lengths:", i);
            println!("  Kinetic: {}", kinetic_lx[i].len());
            println!("  Overlap: {}", overlap_lx[i].len());

            assert_eq!(kinetic_lx[i].len(), overlap_lx[i].len());
        }
    }
}
