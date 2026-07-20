//! Checked-in std2 `-wB97MV` XsTDA response on accepted g-xTB states.

use mctc::env::Real;

/// Exact response and configuration-screening constants selected by
/// `ref/stda/main.f` for `-wB97MV`.
///
/// These are response parameters. They are deliberately separate from the
/// accepted g-xTB ground-state MFX defaults, whose range separation is 0.20.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Std2Wb97MvParameters {
    pub(crate) alpha_sr: f32,
    pub(crate) omega: Real,
    pub(crate) beta_lr: f32,
    pub(crate) rsh_sub: bool,
    pub(crate) k_shift: bool,
    pub(crate) screening_ax: Real,
    pub(crate) screening_alpha: Real,
    pub(crate) screening_beta: Real,
}

pub(crate) const STD2_WB97MV: Std2Wb97MvParameters = Std2Wb97MvParameters {
    alpha_sr: 0.15,
    omega: 0.30,
    beta_lr: 0.85,
    rsh_sub: true,
    k_shift: false,
    screening_ax: 0.51,
    screening_alpha: 4.51,
    screening_beta: 8.0,
};
