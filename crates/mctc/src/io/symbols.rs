//! Periodic table symbols and conversions
//!
//! Reference: mctc-lib/src/mctc/io/symbols.f90

/// Element symbols indexed by atomic number (1-118)
pub const SYMBOLS: &[&str] = &[
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Map of element symbols to atomic numbers
use std::collections::HashMap;
use std::sync::OnceLock;

/// Get the atomic numbers hash map
fn atomic_numbers_map() -> &'static HashMap<String, u8> {
    static MAP: OnceLock<HashMap<String, u8>> = OnceLock::new();
    MAP.get_or_init(|| {
        SYMBOLS.iter()
            .enumerate()
            .map(|(i, &sym)| (sym.to_ascii_lowercase(), (i + 1) as u8))
            .collect()
    })
}

/// Get atomic number from symbol
pub fn symbol_to_number(symbol: &str) -> Option<u8> {
    atomic_numbers_map().get(&symbol.to_ascii_lowercase()).copied()
}

/// Get symbol from atomic number
pub fn number_to_symbol(number: u8) -> Option<&'static str> {
    if number == 0 || number > 118 {
        None
    } else {
        Some(SYMBOLS[(number - 1) as usize])
    }
}

/// Normalize element symbol (capitalize first letter, lowercase rest)
pub fn normalize_symbol(symbol: &str) -> String {
    let mut chars = symbol.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            first.to_ascii_uppercase().to_string()
                + &chars.as_str().to_ascii_lowercase()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symbols_count() {
        assert_eq!(SYMBOLS.len(), 118);
    }

    #[test]
    fn test_symbol_to_number() {
        assert_eq!(symbol_to_number("H"), Some(1));
        assert_eq!(symbol_to_number("C"), Some(6));
        assert_eq!(symbol_to_number("O"), Some(8));
        assert_eq!(symbol_to_number("h"), Some(1));  // case insensitive
    }

    #[test]
    fn test_number_to_symbol() {
        assert_eq!(number_to_symbol(1), Some("H"));
        assert_eq!(number_to_symbol(6), Some("C"));
        assert_eq!(number_to_symbol(118), Some("Og"));
        assert_eq!(number_to_symbol(0), None);
        assert_eq!(number_to_symbol(119), None);
    }

    #[test]
    fn test_normalize_symbol() {
        assert_eq!(normalize_symbol("h"), "H");
        assert_eq!(normalize_symbol("HE"), "He");
        assert_eq!(normalize_symbol("c"), "C");
    }
}
