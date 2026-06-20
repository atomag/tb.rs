// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB dense exchange helpers.
//!
//! References: g-xTB SI Secs. 1.15-1.16, especially Eqs. 150-159.
//!
//! When the paper/SI defines an exchange term that is not yet enabled by the
//! recovered binary control flow, keep the full equation-shaped Rust branch at
//! the eventual wiring point and gate its contribution with an explicit `0.0`
//! prefactor named for the inactive term. That preserves the theory shape for
//! debugging without silently changing binary-parity fixtures.

use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use crate::xtb::gxtb_onecxints_data;
use crate::xtb::gxtb_param_data;
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{
    s, Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, ArrayView3, ArrayView4,
    ArrayViewMut1, ArrayViewMut2, ShapeBuilder,
};

/// Recovered g-xTB base Fock exchange fraction `alpha`.
const GXTB_MFX_FOCK_EXCHANGE_FRACTION: Real = 0.15;
/// Recovered g-xTB range-separation steepness `omega`.
const GXTB_MFX_RANGE_SEPARATION: Real = 0.2;
/// Recovered g-xTB SI Eq. 149 screening constant `k_MFX,1`.
const GXTB_MFX_SCREENING_K1: Real = 0.018511538388678535;
/// Recovered g-xTB SI Eq. 149 screening constant `k_MFX,2`.
const GXTB_MFX_SCREENING_K2: Real = 1.0;
/// mctc-lib `aatoau` literal used by x64 `add_exchange` for MFX `R0_AB`.
const MCTC_BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
/// Recovered x64 `new_exchange_fock` slot `0x450` used in `get_gbocorr_0d`.
///
/// The constructor passes `__NLITPACK_46 = 1.8897261246204404`; the BO loop
/// multiplies this scalar into the erf argument for the finite-system
/// bond-order correction. The value is numerically the same `aatoau` literal
/// used while constructing `R0_AB`, but it is kept separately named here because
/// the decompiled BO branch consumes it as its own damping factor.
const GXTB_BOCORR_DAMPING_STEEPNESS: Real = MCTC_BOHR_PER_ANGSTROM;
/// Recovered `onsite_ri_hadamard_add` absolute-value skip threshold.
const GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD: Real = f64::EPSILON;
/// Recovered x64 `get_kfock` line-3283 scalar scatter-add literal.
const GXTB_KFOCK_LINE_3283_SCATTER_PREFACTOR: Real = 0.25;

/// Default runtime scale for recovered but not-yet-wired `get_kfock` Hadamard clusters.
///
/// SI Secs. 1.15-1.16 define the dense exchange Fock boundary through MFX
/// Eqs. 151-153 and OFX Eqs. 155-159. The closed x64 implementation adds
/// further `get_kfock` Hadamard helper clusters around onsite-FX/onsite-RI/BO
/// source fields in the same exchange object. Those helper clusters are
/// recovered and implemented below, but the full source-producer alias chain is
/// not wired into the default SCC runtime yet, so binary-compatible production
/// carries the term with an explicit zero multiplier instead of silently
/// omitting it.
pub const GXTB_KFOCK_HADAMARD_GATE: Real = 0.0;
/// Environment flag used by the parity probe to emit MFX/OFX scalar splits.
pub const GXTB_EXCHANGE_TRACE_ENV: &str = "TB_DEBUG_GXTB_EXCHANGE";

include!("cache.rs");
include!("mfx.rs");
include!("ofx.rs");
include!("source_field.rs");
include!("get_gons.rs");
include!("kfock/source_stage.rs");
include!("kfock/handoff.rs");
include!("kfock/contracts.rs");
include!("kfock/worker.rs");
include!("kfock/hadamard.rs");
include!("kfock/dense_fock.rs");
include!("dense_fock.rs");
include!("helpers.rs");
include!("tests.rs");
