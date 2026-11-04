// SPDX-License-Identifier: LGPL-3.0-or-later
//! Compatibility adapter; the canonical q-vSZP values belong to `tb-gxtb`.
pub use tb_gxtb::data::qvszp_basis_data::{BASIS_PRIMITIVES, BASIS_SHELLS, MAX_ELEM};

pub fn gxtb_2025_basis_table() -> super::qvszp::QvszpBasisTable {
    super::qvszp::QvszpBasisTable {
        elements: tb_gxtb::data::qvszp_basis_data::basis_elements(),
    }
}
