// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB dense exchange helpers.
//!
//! References: g-xTB SI Secs. 1.15-1.16, especially Eqs. 150-159.
//!
//! Exchange terms recovered from the paper/SI and binary control flow are kept
//! at the dense-Fock boundary where the SCC driver can supply the live density
//! and shell-charge state consumed by the released implementation.

use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::integral::multipole_grad::multipole_grad_cgto;
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use crate::xtb::gxtb_onecxints_data;
use crate::xtb::gxtb_param_data;
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{
    s, Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, ArrayView3, ArrayView4,
    ArrayViewMut1, ArrayViewMut2, ShapeBuilder,
};

/// Recovered g-xTB base Fock exchange fraction `alpha`.
const GXTB_MFX_FOCK_EXCHANGE_FRACTION: Real = 0.15;
/// Recovered g-xTB range-separation steepness `omega`.
const GXTB_MFX_RANGE_SEPARATION: Real = 0.2;
/// Recovered `get_gmulliken_0d` screening intercept.
const GXTB_MFX_SCREENING_INTERCEPT: Real = -0.2960502355;
/// Recovered `get_gmulliken_0d` reference-distance slope.
const GXTB_MFX_SCREENING_REFERENCE_DISTANCE_SLOPE: Real = 0.018511538388678535;
/// Recovered generalized radial-norm power. The released constructor uses `p = 1`.
const GXTB_MFX_RADIAL_POWER: Real = 1.0;
/// Recovered same-atom/same-shell central-image hardness multiplier.
const GXTB_MFX_SAME_ATOM_SAME_SHELL_SCALE: Real = 1.3826597204;
/// Recovered angular hardness scales for local s, p, d, and f shells.
const GXTB_MFX_ANGULAR_HARDNESS_SCALE: [Real; 4] = [0.05, 2.5, 2.5, 2.5];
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

/// Environment override for the default MFX exchange weight.
pub const GXTB_EXCHANGE_WEIGHT_MFX_ENV: &str = "TB_GXTB_EXCHANGE_WEIGHT_MFX";
/// Environment override for the default OFX exchange weight.
pub const GXTB_EXCHANGE_WEIGHT_OFX_ENV: &str = "TB_GXTB_EXCHANGE_WEIGHT_OFX";
/// Environment override for the recovered KFOCK exchange weight.
pub const GXTB_EXCHANGE_WEIGHT_KFOCK_ENV: &str = "TB_GXTB_EXCHANGE_WEIGHT_KFOCK";
/// Environment override for the finite same-center MFX tensor replay scale.
pub const GXTB_EXCHANGE_SAME_CENTER_MFX_SCALE_ENV: &str = "TB_GXTB_EXCHANGE_SAME_CENTER_MFX_SCALE";
/// Environment override for the finite open-shell same-center MFX tensor replay scale.
pub const GXTB_EXCHANGE_OPEN_SHELL_SAME_CENTER_MFX_SCALE_ENV: &str =
    "TB_GXTB_EXCHANGE_OPEN_SHELL_SAME_CENTER_MFX_SCALE";
/// Environment selector for the recovered KFOCK one-center source.
pub const GXTB_KFOCK_SOURCE_ENV: &str = "TB_GXTB_KFOCK_SOURCE";

/// Default finite same-center MFX tensor replay scale.
///
/// The paper Eq.153 MFX matrix remains the low-level primitive.  The recovered
/// replay is element-generic: it can rescale every finite same-center AO block
/// through a single tensor-shape control, but the default remains neutral until
/// the remaining onsite tensor is source-local rather than fitted.
pub const GXTB_SAME_CENTER_MFX_SCALE_DEFAULT: Real = 1.0;
/// Default finite open-shell same-center MFX tensor replay scale.
///
/// The finite open-shell source now follows the paper same-spin derivative:
/// MFX Eq.153 and OFX Eq.159 are evaluated separately for alpha and beta
/// density channels.  This generic tensor replay remains opt-in until a
/// source-owned binary matrix establishes a non-neutral scale.
pub const GXTB_OPEN_SHELL_SAME_CENTER_MFX_SCALE_DEFAULT: Real = 1.0;

/// Default SCF scale for the released whole-exchange `get_kfock` owner.
///
/// The released dense cache is the final owner of the combined MFX/OFX exchange
/// surface. Paper MFX+OFX remains available as an exclusive diagnostic owner.
pub const GXTB_KFOCK_HADAMARD_GATE: Real = 1.0;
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
