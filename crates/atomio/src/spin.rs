//! Shared spin-expectation and broken-symmetry coupling utilities.
//!
//! All quantities in this module are dimensionless spin quantum numbers or
//! energies in atomic units (Hartree), unless caller-specified energy units
//! are used with the linear Yamaguchi scaling relations.

use serde::{Deserialize, Serialize};

/// Spin-expectation and broken-symmetry diagnostics for an electronic state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpinContamination {
    /// Expectation value $\langle S^2 \rangle = S_z(S_z + 1) + N_{\min} - \operatorname{Tr}(P^\alpha S P^\beta S)$.
    pub s_squared: f64,
    /// Ideal spin-eigenstate value $S(S + 1)$ with $S = |N_\alpha - N_\beta| / 2$.
    pub exact_s_squared: f64,
    /// Spin contamination $\Delta\langle S^2 \rangle = \langle S^2 \rangle - S(S + 1)$.
    pub contamination: f64,
    /// Total $\alpha$-spin electron population $N_\alpha = \operatorname{Tr}(P^\alpha S)$.
    pub nalpha: f64,
    /// Total $\beta$-spin electron population $N_\beta = \operatorname{Tr}(P^\beta S)$.
    pub nbeta: f64,
    /// Total spin projection $S_z = (N_\alpha - N_\beta) / 2$.
    pub sz: f64,
}

impl SpinContamination {
    /// Construct restricted closed-shell spin diagnostics ($S_z = 0, \langle S^2 \rangle = 0$)
    /// from the total electron count $N = N_\alpha + N_\beta$.
    pub fn restricted(n_electrons: f64) -> Option<Self> {
        if !n_electrons.is_finite() || n_electrons < 0.0 {
            return None;
        }
        let half = 0.5 * n_electrons;
        Some(Self {
            s_squared: 0.0,
            exact_s_squared: 0.0,
            contamination: 0.0,
            nalpha: half,
            nbeta: half,
            sz: 0.0,
        })
    }

    /// Construct unrestricted spin diagnostics from $\alpha$/$\beta$ populations and
    /// $\langle S^2 \rangle$ (clamped to $\ge 0$ against tiny negative floating-point roundoff).
    pub fn from_populations_and_s2(nalpha: f64, nbeta: f64, s_squared: f64) -> Option<Self> {
        if !nalpha.is_finite() || !nbeta.is_finite() || !s_squared.is_finite() {
            return None;
        }
        let sz = 0.5 * (nalpha - nbeta);
        let s_exact = sz.abs();
        let exact_s_squared = s_exact * (s_exact + 1.0);
        let s_squared = s_squared.max(0.0);
        let contamination = s_squared - exact_s_squared;
        Some(Self {
            s_squared,
            exact_s_squared,
            contamination,
            nalpha,
            nbeta,
            sz,
        })
    }

    /// Construct unrestricted spin diagnostics from $\alpha$/$\beta$ populations and the
    /// spatial overlap trace $\operatorname{Tr}(P^\alpha S P^\beta S)$.
    pub fn from_populations_and_overlap_trace(
        nalpha: f64,
        nbeta: f64,
        tr_pa_s_pb_s: f64,
    ) -> Option<Self> {
        if !nalpha.is_finite() || !nbeta.is_finite() || !tr_pa_s_pb_s.is_finite() {
            return None;
        }
        let sz = 0.5 * (nalpha - nbeta);
        let n_minority = nalpha.min(nbeta);
        let s_squared = (sz * (sz + 1.0) + n_minority - tr_pa_s_pb_s).max(0.0);
        Self::from_populations_and_s2(nalpha, nbeta, s_squared)
    }

    /// Compute Yamaguchi's spin-projected Heisenberg exchange coupling constant
    /// $J_{AB} = -(E_{\text{HS}} - E_{\text{BS}}) / (\langle S^2 \rangle_{\text{HS}} - \langle S^2 \rangle_{\text{BS}})$
    /// for $H = -2 J_{AB} \hat{S}_A \cdot \hat{S}_B$ between a high-spin state (`self`) and a
    /// broken-symmetry state (`broken_symmetry`).
    pub fn yamaguchi_exchange_coupling(
        &self,
        energy_high_spin: f64,
        broken_symmetry: &Self,
        energy_broken_symmetry: f64,
    ) -> Option<f64> {
        yamaguchi_exchange_coupling(
            energy_high_spin,
            self.s_squared,
            energy_broken_symmetry,
            broken_symmetry.s_squared,
        )
    }

    /// Compute Yamaguchi's approximate spin-projected pure low-spin energy
    /// $E_{\text{proj}}(S_{\text{LS}}) = E_{\text{BS}} + J_{AB}(\langle S^2 \rangle_{\text{BS}} - S_{\text{LS}}(S_{\text{LS}} + 1))$
    /// between a high-spin state (`self`) and a broken-symmetry state (`broken_symmetry`).
    pub fn yamaguchi_projected_energy(
        &self,
        energy_high_spin: f64,
        broken_symmetry: &Self,
        energy_broken_symmetry: f64,
    ) -> Option<f64> {
        yamaguchi_projected_energy(
            energy_high_spin,
            self.s_squared,
            energy_broken_symmetry,
            broken_symmetry.s_squared,
            broken_symmetry.exact_s_squared,
        )
    }
}

/// Compute Yamaguchi's spin-projected Heisenberg exchange coupling constant
/// $J_{AB} = -(E_{\text{HS}} - E_{\text{BS}}) / (\langle S^2 \rangle_{\text{HS}} - \langle S^2 \rangle_{\text{BS}})$
/// for the Hamiltonian $H = -2 J_{AB} \hat{S}_A \cdot \hat{S}_B$.
///
/// Reference: K. Yamaguchi, Y. Takahara, and T. Fueno, in *Applied Quantum Chemistry* (1986), p. 155.
///
/// Returns `None` if any input is non-finite or $|\langle S^2 \rangle_{\text{HS}} - \langle S^2 \rangle_{\text{BS}}| \le 10^{-12}$.
pub fn yamaguchi_exchange_coupling(
    energy_high_spin: f64,
    s2_high_spin: f64,
    energy_broken_symmetry: f64,
    s2_broken_symmetry: f64,
) -> Option<f64> {
    if !energy_high_spin.is_finite()
        || !s2_high_spin.is_finite()
        || !energy_broken_symmetry.is_finite()
        || !s2_broken_symmetry.is_finite()
    {
        return None;
    }
    let denom = s2_high_spin - s2_broken_symmetry;
    if denom.abs() <= 1.0e-12 {
        return None;
    }
    Some(-(energy_high_spin - energy_broken_symmetry) / denom)
}

/// Compute Yamaguchi's approximate spin-projected pure low-spin energy
/// $E_{\text{proj}}(S_{\text{LS}}) = E_{\text{BS}} + J_{AB}(\langle S^2 \rangle_{\text{BS}} - S_{\text{LS}}(S_{\text{LS}} + 1))$.
///
/// Returns `None` if any input is non-finite or $|\langle S^2 \rangle_{\text{HS}} - \langle S^2 \rangle_{\text{BS}}| \le 10^{-12}$.
pub fn yamaguchi_projected_energy(
    energy_high_spin: f64,
    s2_high_spin: f64,
    energy_broken_symmetry: f64,
    s2_broken_symmetry: f64,
    exact_s2_low_spin: f64,
) -> Option<f64> {
    if !exact_s2_low_spin.is_finite() {
        return None;
    }
    let j = yamaguchi_exchange_coupling(
        energy_high_spin,
        s2_high_spin,
        energy_broken_symmetry,
        s2_broken_symmetry,
    )?;
    Some(energy_broken_symmetry + j * (s2_broken_symmetry - exact_s2_low_spin))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yamaguchi_projection_recovers_pure_singlet_from_ideal_broken_symmetry() {
        // Ideal diradical: E_T = -1.0, <S^2>_T = 2.0; E_BS = -1.05, <S^2>_BS = 1.0, S_LS = 0
        let hs = SpinContamination::from_populations_and_s2(2.0, 0.0, 2.0).unwrap();
        let bs = SpinContamination::from_populations_and_s2(1.0, 1.0, 1.0).unwrap();
        let j = hs.yamaguchi_exchange_coupling(-1.0, &bs, -1.05).unwrap();
        assert!((j - (-0.05)).abs() < 1e-14);
        let e_singlet = hs.yamaguchi_projected_energy(-1.0, &bs, -1.05).unwrap();
        // E_S = E_BS + J * (1 - 0) = -1.10
        assert!((e_singlet - (-1.10)).abs() < 1e-14);
        assert!(yamaguchi_exchange_coupling(-1.0, 1.0, -1.0, 1.0).is_none());
        assert!(yamaguchi_exchange_coupling(f64::NAN, 2.0, -1.0, 1.0).is_none());
    }
}
