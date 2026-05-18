//! ILAENV: LAPACK environment query helper.
//!
//! Translated from the DSYTRD/DORMQL/DORMQR/DLARFT-relevant branches of
//! `ilaenv.f`.

/// Returns LAPACK tuning parameters for translated routines.
///
/// The current translation covers the values used by the translated `DSYTRD`
/// and orthogonal-reflector application path toward `DSYEVD`.
pub(crate) fn ilaenv(
    ispec: i32,
    name: &str,
    _opts: &str,
    _n1: i32,
    _n2: i32,
    _n3: i32,
    _n4: i32,
) -> i32 {
    if !(1..=17).contains(&ispec) {
        return -1;
    }

    if !(1..=3).contains(&ispec) {
        return match ispec {
            4 => 6,
            5 => 2,
            7 => 1,
            8 => 50,
            9 => 25,
            10 | 11 => 1,
            _ => 1,
        };
    }

    let subnam = name.to_ascii_uppercase();
    let bytes = subnam.as_bytes();
    if bytes.len() < 6 {
        return 1;
    }

    let c1 = bytes[0] as char;
    let sname = c1 == 'S' || c1 == 'D';
    let cname = c1 == 'C' || c1 == 'Z';
    if !(sname || cname) {
        return 1;
    }

    let c2 = &subnam[1..3];
    let c3 = &subnam[3..6];
    let c4 = &subnam[4..6];

    match ispec {
        1 => {
            let mut nb = 1;
            if c2 == "GE" {
                if c3 == "TRF" {
                    nb = 64;
                }
            } else if c2 == "SY" {
                if sname && c3 == "TRD" {
                    nb = 32;
                }
            } else if cname && c2 == "HE" && c3 == "TRD" {
                nb = 32;
            } else if sname && c2 == "OR" && (c3.starts_with('G') || c3.starts_with('M')) {
                if matches!(c4, "QR" | "RQ" | "LQ" | "QL" | "HR" | "TR" | "BR") {
                    nb = 32;
                }
            } else if cname && c2 == "UN" && (c3.starts_with('G') || c3.starts_with('M')) {
                if matches!(c4, "QR" | "RQ" | "LQ" | "QL" | "HR" | "TR" | "BR") {
                    nb = 32;
                }
            }
            nb
        }
        2 => {
            let mut nbmin = 2;
            if c2 == "SY" {
                if c3 == "TRF" {
                    nbmin = 8;
                } else if sname && c3 == "TRD" {
                    nbmin = 2;
                }
            } else if cname && c2 == "HE" && c3 == "TRD" {
                nbmin = 2;
            } else if sname && c2 == "OR" && (c3.starts_with('G') || c3.starts_with('M')) {
                if matches!(c4, "QR" | "RQ" | "LQ" | "QL" | "HR" | "TR" | "BR") {
                    nbmin = 2;
                }
            } else if cname && c2 == "UN" && (c3.starts_with('G') || c3.starts_with('M')) {
                if matches!(c4, "QR" | "RQ" | "LQ" | "QL" | "HR" | "TR" | "BR") {
                    nbmin = 2;
                }
            }
            nbmin
        }
        3 => {
            let mut nx = 0;
            if c2 == "SY" {
                if sname && c3 == "TRD" {
                    nx = 32;
                }
            } else if cname && c2 == "HE" && c3 == "TRD" {
                nx = 32;
            } else if sname && c2 == "OR" && c3.starts_with('G') {
                if matches!(c4, "QR" | "RQ" | "LQ" | "QL" | "HR" | "TR" | "BR") {
                    nx = 128;
                }
            } else if cname && c2 == "UN" && c3.starts_with('G') {
                if matches!(c4, "QR" | "RQ" | "LQ" | "QL" | "HR" | "TR" | "BR") {
                    nx = 128;
                }
            } else if c2 == "LA" && c3 == "RFT" {
                nx = 64;
            }
            nx
        }
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::ilaenv;

    #[test]
    fn ilaenv_dsytrd_values_match_reference_branches() {
        assert_eq!(ilaenv(1, "DSYTRD", "U", 64, -1, -1, -1), 32);
        assert_eq!(ilaenv(2, "DSYTRD", "U", 64, -1, -1, -1), 2);
        assert_eq!(ilaenv(3, "DSYTRD", "U", 64, -1, -1, -1), 32);
    }

    #[test]
    fn ilaenv_dormql_dormqr_values_match_reference_branches() {
        assert_eq!(ilaenv(1, "DORMQL", "LN", 64, 16, 63, -1), 32);
        assert_eq!(ilaenv(2, "DORMQL", "LN", 64, 16, 63, -1), 2);
        assert_eq!(ilaenv(1, "DORMQR", "RN", 16, 64, 63, -1), 32);
        assert_eq!(ilaenv(2, "DORMQR", "RN", 16, 64, 63, -1), 2);
    }

    #[test]
    fn ilaenv_dlarft_crossover_matches_reference_branch() {
        assert_eq!(ilaenv(3, "DLARFT", "FC", 128, 32, -1, -1), 64);
    }
}
