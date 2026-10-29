//! Translation-sector eigensolver for explicit periodic supercells.
//!
//! The molecular spatial-projector result does not transfer directly to a
//! primitive periodic cell: heterogeneous atoms have no natural integer local
//! occupation, and a folded Gamma matrix does not contain independent image
//! AO copies.  An explicit repeated supercell has a stronger structure.  If
//! the geometry admits a finite pure-translation group `G`, its AO action is a
//! permutation representation.  The Reynolds projection
//!
//! ```text
//! R_G(A) = |G|^{-1} sum_g P_g^T A P_g
//! ```
//!
//! commutes exactly with every translation.  For elementary two-groups
//! `G ~= (Z_2)^d`, all characters are real (`+1` or `-1`), so a Walsh-Hadamard
//! transform block-diagonalizes the generalized pencil without complex
//! arithmetic.
//!
//! Mathematical source: de Klerk and Sotirov, "Exploiting group symmetry in
//! semidefinite programming relaxations of the quadratic assignment problem",
//! rendered pp. 7 and 9 in
//! `ref/de-klerk-sotirov-2009-exploiting-group-symmetry.pdf`. Page 7 defines
//! `R_G(X) = |G|^-1 sum_P P X P^T` as the orthogonal projection onto the
//! commutant; page 9 gives the Boolean-group character matrix
//! `Q_ij = 2^(-n/2) (-1)^(i^T j)` and simultaneous block diagonalization.
//! Stable source URL: <https://optimization-online.org/wp-content/uploads/2007/06/1684.pdf>.
//! Averaging `P^T A P` below is the same group average because inversion
//! permutes the finite group.
//!
//! This module is evidence-gated:
//!
//! * Automatic/Enabled use sectors only while S, every spin Fock and every
//!   spin density commute at roundoff; symmetry breaking permanently releases
//!   the trajectory to the existing full canonical eigensolver;
//! * approximate Reynolds projection requires ForcedDiagnostic;
//! * it requires periodic zero-temperature g-xTB and the full SYGVD backend;
//! * automatic dispatch leaves cells without a nontrivial supported internal
//!   pure-translation group on the canonical path;
//! * it rejects non-free AO actions and groups outside `(Z_2)^d`;
//! * release is an explicit algebraic dispatch decision before either spin
//!   buffer is overwritten; numerical errors are never caught as fallbacks;
//! * one ordinary full canonical solve constructs the initial density before
//!   the constrained trajectory;
//! * after the symmetry-constrained trajectory satisfies the ordinary g-xTB
//!   convergence latch, the driver switches permanently to independent full
//!   canonical solves and requires the ordinary latch again.
//!
//! When the input Fock already commutes at roundoff, the sector solve is an
//! exact re-expression of the full generalized eigenproblem.  Otherwise the
//! only changed operation is the parameter-free Reynolds projection, whose
//! norm is reported on every cycle.

#[cfg(test)]
use crate::scf::types::ScfTranslationBlockPolicy;
use crate::{
    basis::BasisSet,
    error::{Error, Result},
    lapack::{
        GeneralizedEigenAlgorithm, GeneralizedEigenExecutionWorkspace, GeneralizedEigenSolver,
    },
};
use mctc::io::{PeriodicBoundary, Structure};
use mctc::lattice::periodic_flags;
use ndarray::{Array1, Array2};
use std::{
    collections::HashMap,
    time::Duration,
};
use crate::time::Instant;

const FRACTIONAL_MATCH_TOL: f64 = 1.0e-8;

#[derive(Debug, Clone)]
struct TranslationSymmetry {
    fractional: [f64; 3],
    atom_permutation: Vec<usize>,
    ao_permutation: Vec<usize>,
}

fn atom_ao_domains(basis: &BasisSet, structure: &Structure) -> Result<Vec<Vec<usize>>> {
    if basis.ao2at.len() != basis.nao() || structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "translation-block basis atom mapping is incomplete".to_string(),
        ));
    }
    let mut domains = vec![Vec::new(); structure.natoms];
    for (ao, &atom) in basis.ao2at.iter().enumerate() {
        let domain = domains.get_mut(atom).ok_or_else(|| {
            Error::InvalidInput("translation-block AO-to-atom index is out of range".to_string())
        })?;
        domain.push(ao);
    }
    for (atom, domain) in domains.iter().enumerate() {
        if domain.is_empty() {
            return Err(Error::InvalidInput(format!(
                "translation-block atom {atom} has no AO domain"
            )));
        }
    }
    Ok(domains)
}

fn discover_internal_translations(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Vec<TranslationSymmetry>> {
    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("translation-block structure has no lattice".to_string())
    })?;
    let inverse = lattice
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("translation-block lattice is singular".to_string()))?;
    let flags = periodic_flags(structure.periodic);
    let fractional = structure
        .positions
        .iter()
        .map(|position| {
            let vector = inverse * position.coords;
            [
                wrap_fractional(vector[0], flags[0]),
                wrap_fractional(vector[1], flags[1]),
                wrap_fractional(vector[2], flags[2]),
            ]
        })
        .collect::<Vec<_>>();

    let first_element = structure.elements.first().ok_or_else(|| {
        Error::InvalidInput("translation-block structure has no atoms".to_string())
    })?;
    let mut candidates = Vec::new();
    for (atom, element) in structure.elements.iter().enumerate() {
        if element == first_element {
            let mut candidate = [0.0; 3];
            for axis in 0..3 {
                candidate[axis] = if flags[axis] {
                    wrap_fractional(fractional[atom][axis] - fractional[0][axis], true)
                } else {
                    0.0
                };
            }
            if !candidates.iter().any(|existing: &[f64; 3]| {
                fractional_distance2(*existing, candidate, flags)
                    < FRACTIONAL_MATCH_TOL * FRACTIONAL_MATCH_TOL
            }) {
                candidates.push(candidate);
            }
        }
    }

    let domains = atom_ao_domains(basis, structure)?;
    let mut symmetries = Vec::new();
    for candidate in candidates {
        let mut permutation = vec![usize::MAX; structure.natoms];
        let mut used = vec![false; structure.natoms];
        let mut valid = true;
        for atom in 0..structure.natoms {
            let shifted = [
                wrap_fractional(fractional[atom][0] + candidate[0], flags[0]),
                wrap_fractional(fractional[atom][1] + candidate[1], flags[1]),
                wrap_fractional(fractional[atom][2] + candidate[2], flags[2]),
            ];
            let mut matched = None;
            for target in 0..structure.natoms {
                if used[target] || structure.elements[target] != structure.elements[atom] {
                    continue;
                }
                if fractional_distance2(shifted, fractional[target], flags)
                    <= FRACTIONAL_MATCH_TOL * FRACTIONAL_MATCH_TOL
                {
                    matched = Some(target);
                    break;
                }
            }
            let Some(target) = matched else {
                valid = false;
                break;
            };
            if domains[atom].len() != domains[target].len() {
                valid = false;
                break;
            }
            permutation[atom] = target;
            used[target] = true;
        }
        if !valid {
            continue;
        }
        let mut ao_permutation = vec![usize::MAX; basis.nao()];
        for atom in 0..structure.natoms {
            let target = permutation[atom];
            for (local, &ao) in domains[atom].iter().enumerate() {
                ao_permutation[ao] = domains[target][local];
            }
        }
        if ao_permutation.iter().any(|&value| value == usize::MAX) {
            return Err(Error::InvalidInput(
                "translation-block symmetry discovery failed to build an AO permutation"
                    .to_string(),
            ));
        }
        symmetries.push(TranslationSymmetry {
            fractional: candidate,
            atom_permutation: permutation,
            ao_permutation,
        });
    }
    symmetries.sort_by(|lhs, rhs| {
        lhs.fractional
            .partial_cmp(&rhs.fractional)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if symmetries.is_empty() {
        return Err(Error::InvalidInput(
            "translation-block symmetry discovery failed to retain the identity translation"
                .to_string(),
        ));
    }
    Ok(symmetries)
}

fn wrap_fractional(value: f64, periodic: bool) -> f64 {
    if periodic {
        value.rem_euclid(1.0)
    } else {
        value
    }
}

fn fractional_distance2(first: [f64; 3], second: [f64; 3], flags: [bool; 3]) -> f64 {
    let mut result = 0.0;
    for axis in 0..3 {
        let mut delta = first[axis] - second[axis];
        if flags[axis] {
            delta -= delta.round();
        }
        result += delta * delta;
    }
    result
}

/// Stable diagnostic label for the translation-sector route.
const POLICY_LABEL: &str = "g-xTB periodic translation blocks";
#[cfg(test)]
type ActivationPolicy = ScfTranslationBlockPolicy;

/// The current eigensolver branch.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum TranslationBlockCycle {
    /// Build the initial density through the ordinary full canonical path.
    ///
    /// This phase preserves the checked-in `tblite` initialization boundary:
    /// `ref/tblite/src/tblite/scf/iterator.f90::next_density` delegates to
    /// `solver%get_density`, while
    /// `ref/tblite/src/tblite/scf/diag.f90::get_density` performs the full
    /// generalized eigensolve and density construction.
    CanonicalSeed,
    /// Solve the Reynolds-projected generalized pencil in translation sectors.
    Constrained,
    /// Solve the original unsymmetrized full pencil through the ordinary path.
    CanonicalValidation,
}

impl TranslationBlockCycle {
    fn complete_canonical_seed(&mut self) {
        debug_assert_eq!(*self, Self::CanonicalSeed);
        *self = Self::Constrained;
    }
}

struct SectorWorkspace {
    solver: GeneralizedEigenSolver,
    eigenvalues: Array1<f64>,
}

#[derive(Debug, Default)]
struct TranslationBlockTiming {
    transforms: Duration,
    solves: Duration,
    reconstructs: Duration,
    density_reconstructs: Duration,
    calls: usize,
}

#[derive(Debug)]
struct ElementaryTwoGroup {
    /// Order of the complete pure-translation group discovered geometrically.
    discovered_order: usize,
    /// Order of the complete elementary two-torsion subgroup before any
    /// deterministic one-generator restriction used for the approximate path.
    available_two_torsion_order: usize,
    /// `permutations[mask][i]` is the translated AO index.
    permutations: Vec<Vec<usize>>,
    /// Fractional translations in the same group-mask ordering.
    fractional: Vec<[f64; 3]>,
    /// `orbits[a][mask]` is AO `a` translated by group element `mask`.
    orbits: Vec<Vec<usize>>,
    /// Real character table in `(character, group element)` order.
    characters: Vec<Vec<f64>>,
}

#[derive(Debug)]
struct ProjectionScratch {
    correlation: Vec<f64>,
    tile: Vec<f64>,
    commutator_squares: Vec<f64>,
}

impl ProjectionScratch {
    fn new(group_order: usize) -> Self {
        Self {
            correlation: vec![0.0; group_order],
            tile: vec![0.0; group_order * group_order],
            commutator_squares: vec![0.0; group_order],
        }
    }
}

impl ElementaryTwoGroup {
    fn from_translations(order: usize, translations: &[TranslationSymmetry]) -> Result<Self> {
        if translations.len() < 2 {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} requires a nontrivial internal pure-translation group"
            )));
        }
        for symmetry in translations {
            if symmetry.ao_permutation.len() != order {
                return Err(Error::InvalidInput(format!(
                    "{POLICY_LABEL} AO translation permutation has length {}, expected {order}",
                    symmetry.ao_permutation.len()
                )));
            }
            validate_permutation(&symmetry.ao_permutation, order)?;
        }

        let identity = (0..order).collect::<Vec<_>>();
        let identity_translation = translations
            .iter()
            .find(|symmetry| symmetry.ao_permutation == identity)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "{POLICY_LABEL} translation discovery did not retain the identity"
                ))
            })?;

        let mut permutation_to_mask: HashMap<Vec<usize>, usize> = HashMap::new();
        permutation_to_mask.insert(identity.clone(), 0);
        let mut generators: Vec<Vec<usize>> = Vec::new();

        for symmetry in translations {
            let candidate = &symmetry.ao_permutation;
            if permutation_to_mask.contains_key(candidate) {
                continue;
            }
            // Use the canonical two-torsion subgroup G[2] = {g : 2g = 0}.
            // Higher-order translations remain valid symmetries, but their
            // characters require complex or real sine/cosine sectors.  They
            // are not needed to obtain an exact real reduction here.
            if compose_permutations(candidate, candidate) != identity {
                continue;
            }
            for generator in &generators {
                if compose_permutations(candidate, generator)
                    != compose_permutations(generator, candidate)
                {
                    return Err(Error::InvalidInput(format!(
                        "{POLICY_LABEL} discovered noncommuting AO translations"
                    )));
                }
            }

            let new_bit = 1usize.checked_shl(generators.len() as u32).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "{POLICY_LABEL} has too many independent translations"
                ))
            })?;
            let existing = permutation_to_mask
                .iter()
                .map(|(permutation, &mask)| (permutation.clone(), mask))
                .collect::<Vec<_>>();
            for (permutation, mask) in existing {
                let product = compose_permutations(candidate, &permutation);
                if let Some(old_mask) = permutation_to_mask.get(&product) {
                    if *old_mask != (mask | new_bit) {
                        return Err(Error::InvalidInput(format!(
                            "{POLICY_LABEL} translation-generator masks are inconsistent"
                        )));
                    }
                } else {
                    permutation_to_mask.insert(product, mask | new_bit);
                }
            }
            generators.push(candidate.clone());
        }

        let group_order = permutation_to_mask.len();
        if group_order < 2 {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} discovered translation order {} but its real elementary                  two-torsion subgroup is trivial",
                translations.len()
            )));
        }
        if !group_order.is_power_of_two()
            || 1usize.checked_shl(generators.len() as u32).unwrap_or(0) != group_order
        {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} failed to construct the elementary two-torsion subgroup"
            )));
        }

        let mut permutations = vec![Vec::new(); group_order];
        let mut fractional = vec![[0.0; 3]; group_order];
        for symmetry in translations {
            if let Some(&mask) = permutation_to_mask.get(&symmetry.ao_permutation) {
                permutations[mask] = symmetry.ao_permutation.clone();
                fractional[mask] = symmetry.fractional;
            }
        }
        if permutations.iter().any(Vec::is_empty) {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} failed to map every two-torsion group element back to a                  discovered translation"
            )));
        }
        if permutations[0] != identity {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} group mask zero is not the identity"
            )));
        }
        // Preserve the exact fractional identity retained by discovery.  This
        // also consumes the atom-permutation metadata in the common path and
        // guards against an accidentally malformed identity action.
        if identity_translation
            .atom_permutation
            .iter()
            .enumerate()
            .any(|(i, &j)| i != j)
        {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} identity translation does not fix every atom"
            )));
        }

        // Verify the mask law p_a p_b = p_{a xor b}.
        for a in 0..group_order {
            for b in 0..group_order {
                if compose_permutations(&permutations[a], &permutations[b]) != permutations[a ^ b] {
                    return Err(Error::InvalidInput(format!(
                        "{POLICY_LABEL} AO translation representation violates the xor group law"
                    )));
                }
            }
        }

        // The character transform used below requires a free group action:
        // every AO orbit must contain exactly |G| distinct members.
        let mut visited = vec![false; order];
        let mut orbits = Vec::new();
        for representative in 0..order {
            if visited[representative] {
                continue;
            }
            let orbit = (0..group_order)
                .map(|mask| permutations[mask][representative])
                .collect::<Vec<_>>();
            let mut unique = orbit.clone();
            unique.sort_unstable();
            unique.dedup();
            if unique.len() != group_order {
                return Err(Error::InvalidInput(format!(
                    "{POLICY_LABEL} AO action is not free: representative {representative} has \
                     orbit size {}, expected {group_order}",
                    unique.len()
                )));
            }
            for &ao in &orbit {
                if visited[ao] {
                    return Err(Error::InvalidInput(format!(
                        "{POLICY_LABEL} AO translation orbits overlap"
                    )));
                }
                visited[ao] = true;
            }
            orbits.push(orbit);
        }
        if visited.iter().any(|value| !*value) || orbits.len() * group_order != order {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} AO translation orbits do not partition the basis"
            )));
        }

        Ok(Self {
            discovered_order: translations.len(),
            available_two_torsion_order: group_order,
            permutations,
            fractional,
            orbits,
            characters: character_table(group_order),
        })
    }

    fn order(&self) -> usize {
        self.permutations.len()
    }

    fn block_size(&self) -> usize {
        self.orbits.len()
    }

    /// Compute all character blocks of the Reynolds projection without
    /// materializing the projected `n x n` matrix.
    ///
    /// For orbit representatives `a,b`, first form the group correlation
    ///
    /// ```text
    /// c_t = |G|^{-1} sum_g A[g a, (g xor t) b].
    /// ```
    ///
    /// A Walsh-Hadamard transform then gives
    ///
    /// ```text
    /// A_q = sum_t (-1)^{popcount(q & t)} c_t
    ///     = V_q^T R_G(A) V_q.
    /// ```
    ///
    /// The complete transform is O(n^2), independent of the number of
    /// sectors in the leading order.
    fn project_blocks(&self, matrix: &Array2<f64>, blocks: &mut [Array2<f64>]) -> Result<()> {
        let n = self.orbits.len() * self.order();
        if matrix.dim() != (n, n) {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} matrix dimension {:?} is inconsistent with translation order {n}",
                matrix.dim()
            )));
        }
        if blocks.len() != self.order()
            || blocks
                .iter()
                .any(|block| block.dim() != (self.block_size(), self.block_size()))
        {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} sector block buffers have inconsistent dimensions"
            )));
        }

        let m = self.block_size();
        let group_order = self.order();
        let inv_order = 1.0 / group_order as f64;
        let mut correlation = vec![0.0; group_order];

        for a in 0..m {
            for b in a..m {
                for t in 0..group_order {
                    let mut sum = 0.0;
                    for g in 0..group_order {
                        sum += matrix[[self.orbits[a][g], self.orbits[b][g ^ t]]];
                    }
                    correlation[t] = sum * inv_order;
                }
                walsh_hadamard_in_place(&mut correlation);
                for q in 0..group_order {
                    let value = correlation[q];
                    blocks[q][[a, b]] = value;
                    blocks[q][[b, a]] = value;
                }
            }
        }
        Ok(())
    }

    /// Project into all real character sectors while measuring every
    /// translation commutator from the same matrix pass.
    ///
    /// The old runtime first scanned the complete `n x n` Fock once for every
    /// group element and then read it again for the sector transform.  For one
    /// pair of AO orbits, the `|G| x |G|` tile already contains every entry
    /// needed by both operations:
    ///
    /// ```text
    /// eta_p^2 ||A||_F^2
    ///   = sum_{g,h} |A_{p g,p h} - A_{g,h}|^2,
    ///
    /// c_t = |G|^{-1} sum_g A_{g,g xor t}.
    /// ```
    ///
    /// Holding that small tile in scratch therefore preserves the exact
    /// commutator and Reynolds-sector algebra while reducing global matrix
    /// traffic from `(|G|+1)n^2` reads to `n^2`.
    fn project_blocks_and_max_commutator(
        &self,
        matrix: &Array2<f64>,
        blocks: &mut [Array2<f64>],
        scratch: &mut ProjectionScratch,
    ) -> Result<f64> {
        let n = self.orbits.len() * self.order();
        if matrix.dim() != (n, n) {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} matrix dimension {:?} is inconsistent with translation order {n}",
                matrix.dim()
            )));
        }
        if blocks.len() != self.order()
            || blocks
                .iter()
                .any(|block| block.dim() != (self.block_size(), self.block_size()))
        {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} sector block buffers have inconsistent dimensions"
            )));
        }

        let m = self.block_size();
        let group_order = self.order();
        if scratch.correlation.len() != group_order
            || scratch.tile.len() != group_order * group_order
            || scratch.commutator_squares.len() != group_order
        {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} projection scratch is inconsistent with group order {group_order}"
            )));
        }

        scratch.commutator_squares.fill(0.0);
        let mut norm_square = 0.0;
        let inv_order = 1.0 / group_order as f64;

        for a in 0..m {
            for b in 0..m {
                for g in 0..group_order {
                    let row = self.orbits[a][g];
                    for h in 0..group_order {
                        let value = matrix[[row, self.orbits[b][h]]];
                        scratch.tile[g * group_order + h] = value;
                        norm_square += value * value;
                    }
                }

                for translation in 1..group_order {
                    let mut difference = 0.0;
                    for g in 0..group_order {
                        let translated_g = g ^ translation;
                        for h in 0..group_order {
                            let delta = scratch.tile
                                [translated_g * group_order + (h ^ translation)]
                                - scratch.tile[g * group_order + h];
                            difference += delta * delta;
                        }
                    }
                    scratch.commutator_squares[translation] += difference;
                }

                if a <= b {
                    for t in 0..group_order {
                        let mut sum = 0.0;
                        for g in 0..group_order {
                            sum += scratch.tile[g * group_order + (g ^ t)];
                        }
                        scratch.correlation[t] = sum * inv_order;
                    }
                    walsh_hadamard_in_place(&mut scratch.correlation);
                    for q in 0..group_order {
                        let value = scratch.correlation[q];
                        blocks[q][[a, b]] = value;
                        blocks[q][[b, a]] = value;
                    }
                }
            }
        }

        if norm_square == 0.0 {
            return Ok(0.0);
        }
        Ok(scratch
            .commutator_squares
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .sqrt()
            / norm_square.sqrt())
    }

    fn commutator_ratios(&self, matrix: &Array2<f64>) -> Vec<f64> {
        let norm = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
        if norm == 0.0 {
            return vec![0.0; self.order()];
        }
        self.permutations
            .iter()
            .map(|permutation| {
                let mut difference = 0.0;
                for row in 0..matrix.nrows() {
                    for col in 0..matrix.ncols() {
                        let delta =
                            matrix[[permutation[row], permutation[col]]] - matrix[[row, col]];
                        difference += delta * delta;
                    }
                }
                difference.sqrt() / norm
            })
            .collect()
    }

    fn maximum_commutator_ratio(&self, matrix: &Array2<f64>) -> f64 {
        self.commutator_ratios(matrix)
            .into_iter()
            .fold(0.0_f64, f64::max)
    }

    /// Build the subgroup generated by masks in the currently indexed
    /// elementary two-group. The returned subgroup is re-indexed by its own
    /// xor masks, preserving the real Walsh-Hadamard character convention.
    fn generated_subgroup(&self, generator_masks: &[usize]) -> Result<Self> {
        if generator_masks.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} cannot construct a trivial translation subgroup"
            )));
        }
        let subgroup_order = 1usize
            .checked_shl(generator_masks.len() as u32)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "{POLICY_LABEL} has too many selected translation generators"
                ))
            })?;
        let mut original_masks = Vec::with_capacity(subgroup_order);
        for local_mask in 0..subgroup_order {
            let mut original_mask = 0usize;
            for (bit, &generator_mask) in generator_masks.iter().enumerate() {
                if generator_mask == 0 || generator_mask >= self.order() {
                    return Err(Error::InvalidInput(format!(
                        "{POLICY_LABEL} invalid subgroup generator mask {generator_mask}"
                    )));
                }
                if (local_mask & (1usize << bit)) != 0 {
                    original_mask ^= generator_mask;
                }
            }
            original_masks.push(original_mask);
        }
        let mut unique = original_masks.clone();
        unique.sort_unstable();
        unique.dedup();
        if unique.len() != subgroup_order {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} selected translation generators are linearly dependent"
            )));
        }

        let permutations = original_masks
            .iter()
            .map(|&mask| self.permutations[mask].clone())
            .collect::<Vec<_>>();
        let fractional = original_masks
            .iter()
            .map(|&mask| self.fractional[mask])
            .collect::<Vec<_>>();
        let order = permutations[0].len();
        let identity = (0..order).collect::<Vec<_>>();
        if permutations[0] != identity {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} generated subgroup does not begin with the identity"
            )));
        }
        for lhs in 0..subgroup_order {
            for rhs in 0..subgroup_order {
                if compose_permutations(&permutations[lhs], &permutations[rhs])
                    != permutations[lhs ^ rhs]
                {
                    return Err(Error::InvalidInput(format!(
                        "{POLICY_LABEL} generated subgroup violates the xor law"
                    )));
                }
            }
        }

        let mut visited = vec![false; order];
        let mut orbits = Vec::with_capacity(order / subgroup_order);
        for representative in 0..order {
            if visited[representative] {
                continue;
            }
            let orbit = permutations
                .iter()
                .map(|permutation| permutation[representative])
                .collect::<Vec<_>>();
            let mut orbit_unique = orbit.clone();
            orbit_unique.sort_unstable();
            orbit_unique.dedup();
            if orbit_unique.len() != subgroup_order {
                return Err(Error::InvalidInput(format!(
                    "{POLICY_LABEL} selected subgroup does not act freely"
                )));
            }
            for &ao in &orbit {
                if visited[ao] {
                    return Err(Error::InvalidInput(format!(
                        "{POLICY_LABEL} selected subgroup orbits overlap"
                    )));
                }
                visited[ao] = true;
            }
            orbits.push(orbit);
        }
        if visited.iter().any(|value| !*value) || orbits.len() * subgroup_order != order {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} selected subgroup orbits do not partition the basis"
            )));
        }

        Ok(Self {
            discovered_order: self.discovered_order,
            available_two_torsion_order: self.available_two_torsion_order,
            permutations,
            fractional,
            orbits,
            characters: character_table(subgroup_order),
        })
    }

    /// Restrict an approximate Reynolds path to one non-identity involution.
    fn single_involution_subgroup(&self, mask: usize) -> Result<Self> {
        self.generated_subgroup(&[mask])
    }

    fn reconstruct(
        &self,
        sectors: &[SectorWorkspace],
        coefficient_blocks: &[Array2<f64>],
        ordering: &mut Vec<(f64, usize, usize)>,
        global_eigenvalues: &mut Array1<f64>,
        global_coefficients: &mut Array2<f64>,
    ) -> Result<()> {
        let n = self.block_size() * self.order();
        if global_eigenvalues.len() != n || global_coefficients.dim() != (n, n) {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} global eigensolution buffers have inconsistent dimensions"
            )));
        }
        if sectors.len() != self.order() || coefficient_blocks.len() != self.order() {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} sector count mismatch during reconstruction"
            )));
        }

        let m = self.block_size();
        ordering.clear();
        if ordering.capacity() < n {
            ordering.reserve(n - ordering.capacity());
        }
        for (q, sector) in sectors.iter().enumerate() {
            if sector.eigenvalues.len() != m || coefficient_blocks[q].dim() != (m, m) {
                return Err(Error::InvalidInput(format!(
                    "{POLICY_LABEL} sector eigensolution dimension mismatch"
                )));
            }
            for local in 0..m {
                ordering.push((sector.eigenvalues[local], q, local));
            }
        }
        ordering.sort_by(|lhs, rhs| {
            lhs.0
                .total_cmp(&rhs.0)
                .then_with(|| lhs.1.cmp(&rhs.1))
                .then_with(|| lhs.2.cmp(&rhs.2))
        });

        for (column, &(eigenvalue, _, _)) in ordering.iter().enumerate() {
            global_eigenvalues[column] = eigenvalue;
        }

        // ndarray stores rows contiguously.  Fill one translated AO row at a
        // time rather than walking a strided column for every eigenvector.
        // Every row/column entry is assigned exactly once, so no n^2 zero-fill
        // is required.
        let normalization = 1.0 / (self.order() as f64).sqrt();
        for a in 0..m {
            for g in 0..self.order() {
                let row = self.orbits[a][g];
                for (column, &(_, q, local)) in ordering.iter().enumerate() {
                    global_coefficients[[row, column]] =
                        self.characters[q][g] * coefficient_blocks[q][[a, local]] * normalization;
                }
            }
        }
        Ok(())
    }

    /// Construct the global density directly from independent sector
    /// eigensolutions.
    ///
    /// If `C_q` is the generalized-eigenvector matrix in character sector
    /// `q`, define the occupied sector projector
    ///
    /// ```text
    /// D_q = C_q diag(f_q) C_q^T.
    /// ```
    ///
    /// The inverse real character transform gives the AO density without a
    /// global `n x n_occ` matrix product,
    ///
    /// ```text
    /// P[(a,g),(b,h)] = |G|^-1 sum_q chi_q(g xor h) D_q[a,b].
    /// ```
    ///
    /// `coefficient_blocks` are no longer needed after the complete global
    /// coefficient matrix has been reconstructed, so this routine scales them
    /// in place instead of allocating a second copy.
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_density(
        &self,
        coefficient_blocks: &mut [Array2<f64>],
        ordering: &[(f64, usize, usize)],
        occupations: &[f64],
        local_occupations: &mut [Vec<f64>],
        sector_densities: &mut [Array2<f64>],
        correlation: &mut [f64],
        global_density: &mut Array2<f64>,
    ) -> Result<()> {
        let group_order = self.order();
        let m = self.block_size();
        let n = group_order * m;
        if coefficient_blocks.len() != group_order
            || local_occupations.len() != group_order
            || sector_densities.len() != group_order
            || correlation.len() != group_order
            || ordering.len() != n
            || occupations.len() != n
            || global_density.dim() != (n, n)
        {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} density-reconstruction buffers have inconsistent dimensions"
            )));
        }

        for local in local_occupations.iter_mut() {
            if local.len() != m {
                return Err(Error::InvalidInput(format!(
                    "{POLICY_LABEL} local occupation buffer has inconsistent length"
                )));
            }
            local.fill(0.0);
        }
        for (column, &(_, sector, local)) in ordering.iter().enumerate() {
            let occupation = occupations[column];
            if !occupation.is_finite() || occupation < 0.0 {
                return Err(Error::InvalidInput(format!(
                    "{POLICY_LABEL} requires finite nonnegative zero-temperature occupations, \
                     got {occupation:.16e} at column {column}"
                )));
            }
            local_occupations[sector][local] = occupation;
        }

        for sector in 0..group_order {
            let coefficients = &mut coefficient_blocks[sector];
            if coefficients.dim() != (m, m) || sector_densities[sector].dim() != (m, m) {
                return Err(Error::InvalidInput(format!(
                    "{POLICY_LABEL} sector density workspace has inconsistent dimensions"
                )));
            }
            for local in 0..m {
                let scale = local_occupations[sector][local].sqrt();
                for row in 0..m {
                    coefficients[[row, local]] *= scale;
                }
            }
            crate::blas::gemm_into(
                coefficients.view(),
                coefficients.t(),
                sector_densities[sector].view_mut(),
            )
            .map_err(|error| {
                Error::InvalidInput(format!(
                    "{POLICY_LABEL} sector density multiplication failed: {error}"
                ))
            })?;
        }

        // For fixed reduced AO indices (a,b), the inverse Walsh transform of
        // D_q[a,b] gives the density for each translation difference t=g xor h.
        // Every global matrix element is assigned exactly once.
        let normalization = 1.0 / group_order as f64;
        for a in 0..m {
            for b in 0..m {
                for sector in 0..group_order {
                    correlation[sector] = sector_densities[sector][[a, b]];
                }
                walsh_hadamard_in_place(correlation);
                for g in 0..group_order {
                    let row = self.orbits[a][g];
                    for h in 0..group_order {
                        let column = self.orbits[b][h];
                        global_density[[row, column]] = correlation[g ^ h] * normalization;
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct PeriodicTranslationBlockSolver {
    order: usize,
    diagnostics: bool,
    group: ElementaryTwoGroup,
    sectors: Vec<SectorWorkspace>,
    solve_workspace: GeneralizedEigenExecutionWorkspace,
    block_buffers: Vec<Array2<f64>>,
    projection_scratch: ProjectionScratch,
    ordering: Vec<(f64, usize, usize)>,
    global_occupations: Vec<f64>,
    local_occupations: Vec<Vec<f64>>,
    sector_densities: Vec<Array2<f64>>,
    density_correlation: Vec<f64>,
    cycle: TranslationBlockCycle,
    roundoff_tolerance: f64,
    eta_s: f64,
    max_eta_f: f64,
    canonical_seed_cycles: usize,
    projected_cycles: usize,
    roundoff_exact_cycles: usize,
    canonical_validation_cycles: usize,
    timing: TranslationBlockTiming,
}

impl PeriodicTranslationBlockSolver {
    /// Force construction and retain the historical diagnostic failure
    /// semantics. This is the explicit source-level probe boundary used by the
    /// validation harness.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<f64>,
        is_gxtb: bool,
        temperature: f64,
        nspin: usize,
    ) -> Result<Self> {
        Self::validate_runtime(structure, basis, overlap, is_gxtb, temperature, nspin)?;
        let translations = discover_internal_translations(structure, basis)?;
        Self::from_discovered_translations(basis, overlap, nspin, translations, true)
    }

    /// Construct the automatic/quiet solver when the runtime and geometry provide a
    /// supported nontrivial real translation group. `None` is a dispatch
    /// result. Every subsequent sector solve must pass the exact current
    /// Fock/density covariance guard. A non-invariant iterate permanently uses
    /// the full canonical pencil, with no projection of its physical state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_if_applicable(
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<f64>,
        is_gxtb: bool,
        temperature: f64,
        nspin: usize,
    ) -> Result<Option<Self>> {
        if !is_gxtb
            || structure.periodic == PeriodicBoundary::None
            || temperature != 0.0
            || (nspin != 1 && nspin != 2)
        {
            return Ok(None);
        }
        if overlap.dim() != (basis.nao(), basis.nao()) {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} overlap/basis dimensions are inconsistent"
            )));
        }
        let translations = discover_internal_translations(structure, basis)?;
        if !has_nontrivial_involution(basis.nao(), &translations) {
            return Ok(None);
        }
        let candidate=Self::from_discovered_translations(basis, overlap, nspin, translations, false)?;
        // Geometry alone does not authorize changing the overlap pencil.
        if candidate.eta_s>candidate.roundoff_tolerance {Ok(None)}else{Ok(Some(candidate))}
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_runtime(
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<f64>,
        is_gxtb: bool,
        temperature: f64,
        nspin: usize,
    ) -> Result<()> {
        if !is_gxtb {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} requires g-xTB"
            )));
        }
        if structure.periodic == PeriodicBoundary::None {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} requires a periodic structure"
            )));
        }
        if temperature != 0.0 {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} requires exactly zero electronic temperature"
            )));
        }
        if nspin != 1 && nspin != 2 {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} supports one or two spin channels, got {nspin}"
            )));
        }

        let order = basis.nao();
        if overlap.dim() != (order, order) {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} overlap/basis dimensions are inconsistent"
            )));
        }
        Ok(())
    }

    fn from_discovered_translations(
        basis: &BasisSet,
        overlap: &Array2<f64>,
        nspin: usize,
        translations: Vec<TranslationSymmetry>,
        diagnostics: bool,
    ) -> Result<Self> {
        let order = basis.nao();
        let maximal_group = ElementaryTwoGroup::from_translations(order, &translations)?;
        let roundoff_tolerance = 64.0 * order as f64 * f64::EPSILON;
        let maximal_eta_s = maximal_group.commutator_ratios(overlap);
        let maximal_eta_s_max = maximal_eta_s.iter().copied().fold(0.0_f64, f64::max);
        let maximal_eta_text = maximal_eta_s
            .iter()
            .enumerate()
            .map(|(mask, eta)| {
                let shift = maximal_group.fractional[mask];
                format!(
                    "{mask}:[{:.12e},{:.12e},{:.12e}]:{eta:.16e}",
                    shift[0], shift[1], shift[2]
                )
            })
            .collect::<Vec<_>>()
            .join(",");

        let mut roundoff_candidates = (1..maximal_group.order())
            .filter(|&mask| maximal_eta_s[mask] <= roundoff_tolerance)
            .collect::<Vec<_>>();
        roundoff_candidates.sort_by(|&lhs, &rhs| {
            maximal_eta_s[lhs]
                .total_cmp(&maximal_eta_s[rhs])
                .then_with(|| lhs.cmp(&rhs))
        });
        let mut roundoff_generators = Vec::new();
        let mut roundoff_span = vec![0usize];
        for mask in roundoff_candidates {
            if roundoff_span.contains(&mask) {
                continue;
            }
            let mut expanded = roundoff_span.clone();
            expanded.extend(roundoff_span.iter().map(|&member| member ^ mask));
            expanded.sort_unstable();
            expanded.dedup();
            if expanded
                .iter()
                .all(|&member| maximal_eta_s[member] <= roundoff_tolerance)
            {
                roundoff_generators.push(mask);
                roundoff_span = expanded;
            }
        }

        let group = if !roundoff_generators.is_empty() {
            let selected = maximal_group.generated_subgroup(&roundoff_generators)?;
            if diagnostics {
                eprintln!(
                    "DBG_GXTB_PBC_TRANSLATION_SUBGROUP_POLICY                  policy=maximal_roundoff_overlap_subgroup                  available_two_torsion_order={} selected_order={} selected_generators={:?}                  maximal_eta_s={:.16e} all_eta_s={}",
                    maximal_group.order(),
                    selected.order(),
                    roundoff_generators,
                    maximal_eta_s_max,
                    maximal_eta_text,
                );
            }
            selected
        } else {
            let best_mask = (1..maximal_group.order())
                .min_by(|&lhs, &rhs| maximal_eta_s[lhs].total_cmp(&maximal_eta_s[rhs]))
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "{POLICY_LABEL} has no non-identity two-torsion translation"
                    ))
                })?;
            if diagnostics {
                eprintln!(
                    "DBG_GXTB_PBC_TRANSLATION_SUBGROUP_POLICY                  policy=minimum_overlap_commutator_approximate_involution                  available_two_torsion_order={} selected_mask={} selected_eta_s={:.16e}                  maximal_eta_s={:.16e} all_eta_s={}",
                    maximal_group.order(),
                    best_mask,
                    maximal_eta_s[best_mask],
                    maximal_eta_s_max,
                    maximal_eta_text,
                );
            }
            maximal_group.single_involution_subgroup(best_mask)?
        };
        let eta_s = group.maximum_commutator_ratio(overlap);

        let m = group.block_size();
        let mut overlap_blocks = (0..group.order())
            .map(|_| Array2::zeros((m, m)))
            .collect::<Vec<_>>();
        group.project_blocks(overlap, &mut overlap_blocks)?;

        let mut sectors = Vec::with_capacity(group.order());
        for overlap_block in &overlap_blocks {
            let mut solver = GeneralizedEigenSolver::new(m, GeneralizedEigenAlgorithm::Sygvd)?;
            solver.prepare_overlap(overlap_block)?;
            solver.release_preparation_storage()?;
            sectors.push(SectorWorkspace {
                solver,
                eigenvalues: Array1::zeros(m),
            });
        }
        let solve_workspace =
            GeneralizedEigenExecutionWorkspace::new(m, GeneralizedEigenAlgorithm::Sygvd)?;
        let block_buffers = (0..group.order())
            .map(|_| Array2::zeros((m, m)))
            .collect::<Vec<_>>();

        let translations_text = group
            .fractional
            .iter()
            .enumerate()
            .map(|(mask, shift)| {
                format!(
                    "{mask}:[{:.12e},{:.12e},{:.12e}]",
                    shift[0], shift[1], shift[2]
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let cubic_ratio = group.order() as f64 * (m as f64).powi(3) / (order as f64).powi(3);
        if diagnostics {
            eprintln!(
                "DBG_GXTB_PBC_TRANSLATION_INIT nao={} nspin={} discovered_translation_order={} \
                 available_two_torsion_order={} selected_translation_order={} block_size={} \
                 sectors={} translations={} eta_s={:.16e} \
                 overlap_classification={} roundoff_gate={:.16e} leading_cubic_ratio={:.16e} \
                 mode=canonical_seed_then_reynolds_translation_blocks_with_final_canonical_audit",
                order,
                nspin,
                group.discovered_order,
                group.available_two_torsion_order,
                group.order(),
                m,
                group.order(),
                translations_text,
                eta_s,
                if eta_s <= roundoff_tolerance {
                    "roundoff_exact"
                } else {
                    "reynolds_projected"
                },
                roundoff_tolerance,
                cubic_ratio,
            );
        }

        let selected_group_order = group.order();
        Ok(Self {
            order,
            diagnostics,
            group,
            sectors,
            solve_workspace,
            block_buffers,
            projection_scratch: ProjectionScratch::new(selected_group_order),
            ordering: Vec::with_capacity(order),
            global_occupations: vec![0.0; order],
            local_occupations: vec![vec![0.0; m]; selected_group_order],
            sector_densities: (0..selected_group_order)
                .map(|_| Array2::zeros((m, m)))
                .collect(),
            density_correlation: vec![0.0; selected_group_order],
            cycle: TranslationBlockCycle::CanonicalSeed,
            roundoff_tolerance,
            eta_s,
            max_eta_f: 0.0,
            canonical_seed_cycles: 0,
            projected_cycles: 0,
            roundoff_exact_cycles: 0,
            canonical_validation_cycles: 0,
            timing: TranslationBlockTiming::default(),
        })
    }

    pub(crate) fn cycle(&self) -> TranslationBlockCycle {
        self.cycle
    }

    pub(crate) fn finish_canonical_seed_cycle(&mut self) {
        self.canonical_seed_cycles += 1;
        self.cycle.complete_canonical_seed();
        if self.diagnostics {
            eprintln!(
                "DBG_GXTB_PBC_TRANSLATION_SWITCH mode=constrained \
                 canonical_seed_cycles={}",
                self.canonical_seed_cycles
            );
        }
    }

    /// Validate both spin channels before a destructive sector solve.
    /// This read-only O(|G| N^2) gate performs no matrix multiplication. Once
    /// released, a broken-symmetry seed can never be projected back by this
    /// solver instance. The full eigensolver is already prepared by the driver.
    pub(crate) fn release_noninvariant_iterate(
        &mut self, focks:&[Array2<f64>], densities:&[Array2<f64>],
    ) -> Result<bool> {
        if self.cycle!=TranslationBlockCycle::Constrained || self.diagnostics {
            return Ok(false);
        }
        let invariant=exact_iterate_invariant(&self.group,self.order,
            self.roundoff_tolerance,focks,densities)?;
        if !invariant {
            self.begin_canonical_validation();
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn begin_canonical_validation(&mut self) {
        self.cycle = TranslationBlockCycle::CanonicalValidation;
        if self.diagnostics {
            eprintln!(
                "DBG_GXTB_PBC_TRANSLATION_SWITCH mode=canonical_validation \
                 constrained_cycles={} max_eta_f={:.16e}",
                self.projected_cycles, self.max_eta_f
            );
        }
    }

    pub(crate) fn begin_iteration_limit_audit(&mut self) {
        if self.cycle == TranslationBlockCycle::Constrained {
            self.cycle = TranslationBlockCycle::CanonicalValidation;
            if self.diagnostics {
                eprintln!(
                    "DBG_GXTB_PBC_TRANSLATION_SWITCH mode=canonical_validation reason=iteration_limit \
                     constrained_cycles={} max_eta_f={:.16e}",
                    self.projected_cycles, self.max_eta_f
                );
            }
        }
    }

    pub(crate) fn record_canonical_validation_cycle(&mut self) {
        self.canonical_validation_cycles += 1;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_into(
        &mut self,
        iteration: usize,
        spin: usize,
        fock: &mut Array2<f64>,
        eigenvalues: &mut Array1<f64>,
        occupations: &Array1<f64>,
        paired_occupations: Option<&Array1<f64>>,
        density: &mut Array2<f64>,
    ) -> Result<()> {
        if self.cycle != TranslationBlockCycle::Constrained {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} sector solve requested outside the constrained phase"
            )));
        }
        if fock.dim() != (self.order, self.order)
            || eigenvalues.len() != self.order
            || occupations.len() != self.order
            || paired_occupations.is_some_and(|paired| paired.len() != self.order)
            || density.dim() != (self.order, self.order)
        {
            return Err(Error::InvalidInput(format!(
                "{POLICY_LABEL} Fock/eigenvalue/occupation/density buffers have inconsistent dimensions"
            )));
        }
        for column in 0..self.order {
            self.global_occupations[column] =
                occupations[column] + paired_occupations.map_or(0.0, |paired| paired[column]);
        }

        let transform_started = Instant::now();
        let eta_f = self.group.project_blocks_and_max_commutator(
            fock,
            &mut self.block_buffers,
            &mut self.projection_scratch,
        )?;
        let transform_elapsed = transform_started.elapsed();
        self.max_eta_f = self.max_eta_f.max(eta_f);
        if !self.diagnostics && eta_f>self.roundoff_tolerance {
            return Err(Error::Numerical("automatic translation solve requires an invariant Fock; canonical release guard was bypassed".into()));
        }
        if eta_f <= self.roundoff_tolerance {
            self.roundoff_exact_cycles += 1;
        }

        let solve_started = Instant::now();
        for (sector, block) in self.sectors.iter_mut().zip(self.block_buffers.iter_mut()) {
            sector
                .solver
                .solve_values_up_to_prepared_in_place_with_workspace(
                    block,
                    &mut sector.eigenvalues,
                    block.nrows(),
                    &mut self.solve_workspace,
                )?;
        }
        let solve_elapsed = solve_started.elapsed();

        let reconstruct_started = Instant::now();
        self.group.reconstruct(
            &self.sectors,
            &self.block_buffers,
            &mut self.ordering,
            eigenvalues,
            fock,
        )?;
        let reconstruct_elapsed = reconstruct_started.elapsed();

        let density_started = Instant::now();
        self.group.reconstruct_density(
            &mut self.block_buffers,
            &self.ordering,
            &self.global_occupations,
            &mut self.local_occupations,
            &mut self.sector_densities,
            &mut self.density_correlation,
            density,
        )?;
        let density_elapsed = density_started.elapsed();

        #[cfg(feature = "runtime-diagnostics")]
        if diagnostic_env_var_os!("TB_DEBUG_GXTB_PBC_DENSITY_COMPARE").is_some() {
            let mut scaled_coefficients = fock.clone();
            for column in 0..self.order {
                let scale = self.global_occupations[column].sqrt();
                for row in 0..self.order {
                    scaled_coefficients[[row, column]] *= scale;
                }
            }
            let mut reference_density = Array2::zeros((self.order, self.order));
            crate::blas::gemm_into(
                scaled_coefficients.view(),
                scaled_coefficients.t(),
                reference_density.view_mut(),
            )
            .map_err(|error| {
                Error::InvalidInput(format!(
                    "{POLICY_LABEL} diagnostic full density multiplication failed: {error}"
                ))
            })?;
            let mut max_abs = 0.0_f64;
            let mut diff_sq = 0.0_f64;
            let mut reference_sq = 0.0_f64;
            for (&direct, &reference) in density.iter().zip(reference_density.iter()) {
                let difference = direct - reference;
                max_abs = max_abs.max(difference.abs());
                diff_sq += difference * difference;
                reference_sq += reference * reference;
            }
            let relative_frobenius = if reference_sq > 0.0 {
                (diff_sq / reference_sq).sqrt()
            } else {
                diff_sq.sqrt()
            };
            eprintln!(
                "DBG_GXTB_PBC_DENSITY_COMPARE iter={} spin={} max_abs={:.16e} rel_fro={:.16e}",
                iteration, spin, max_abs, relative_frobenius,
            );
        }

        self.timing.transforms += transform_elapsed;
        self.timing.solves += solve_elapsed;
        self.timing.reconstructs += reconstruct_elapsed;
        self.timing.density_reconstructs += density_elapsed;
        self.timing.calls += 1;
        // Count one constrained macrocycle, not one spin channel.
        if spin == 0 {
            self.projected_cycles += 1;
        }

        if self.diagnostics {
            eprintln!(
                "DBG_GXTB_PBC_TRANSLATION_CYCLE iter={} spin={} eta_f={:.16e} \
                 classification={} transform_ms={:.6} solve_ms={:.6} reconstruct_ms={:.6} \
                 density_ms={:.6}",
                iteration,
                spin,
                eta_f,
                if eta_f <= self.roundoff_tolerance {
                    "roundoff_exact"
                } else {
                    "reynolds_projected"
                },
                1.0e3 * transform_elapsed.as_secs_f64(),
                1.0e3 * solve_elapsed.as_secs_f64(),
                1.0e3 * reconstruct_elapsed.as_secs_f64(),
                1.0e3 * density_elapsed.as_secs_f64(),
            );
        }
        Ok(())
    }

    pub(crate) fn emit_summary(&self, converged: bool) {
        if !self.diagnostics {
            return;
        }
        eprintln!(
            "DBG_GXTB_PBC_TRANSLATION_SUMMARY converged={} nao={} discovered_translation_order={} \
             available_two_torsion_order={} selected_translation_order={} block_size={} \
             eta_s={:.16e} roundoff_gate={:.16e} \
             max_eta_f={:.16e} canonical_seed_cycles={} constrained_cycles={} \
             roundoff_exact_spin_solves={} canonical_validation_cycles={} solve_calls={} \
             transform_ms={:.6} sector_solve_ms={:.6} reconstruct_ms={:.6} \
             density_ms={:.6} no_silent_fallback=true",
            converged,
            self.order,
            self.group.discovered_order,
            self.group.available_two_torsion_order,
            self.group.order(),
            self.group.block_size(),
            self.eta_s,
            self.roundoff_tolerance,
            self.max_eta_f,
            self.canonical_seed_cycles,
            self.projected_cycles,
            self.roundoff_exact_cycles,
            self.canonical_validation_cycles,
            self.timing.calls,
            1.0e3 * self.timing.transforms.as_secs_f64(),
            1.0e3 * self.timing.solves.as_secs_f64(),
            1.0e3 * self.timing.reconstructs.as_secs_f64(),
            1.0e3 * self.timing.density_reconstructs.as_secs_f64(),
        );
    }
}

fn exact_iterate_invariant(group:&ElementaryTwoGroup,order:usize,tolerance:f64,
    focks:&[Array2<f64>],densities:&[Array2<f64>]) -> Result<bool> {
    if !matches!(focks.len(),1|2) || focks.len()!=densities.len()
        || !tolerance.is_finite() || tolerance<=0.0 {
        return Err(Error::InvalidInput("invalid translation-invariance guard layout".into()));
    }
    // Validate all channels first. A malformed beta channel must not leave
    // alpha partially transformed or alter the solver trajectory.
    for a in focks.iter().chain(densities) {
        if a.dim()!=(order,order) || a.iter().any(|x|!x.is_finite()) {
            return Err(Error::Numerical("translation-invariance guard requires finite full Fock/density matrices".into()));
        }
    }
    let mut invariant=true;
    for a in focks.iter().chain(densities) {
        let eta=group.maximum_commutator_ratio(a);
        if !eta.is_finite() {return Err(Error::Numerical("nonfinite translation commutator".into()));}
        invariant &= eta<=tolerance;
    }
    Ok(invariant)
}

fn validate_permutation(permutation: &[usize], order: usize) -> Result<()> {
    let mut values = permutation.to_vec();
    values.sort_unstable();
    if values != (0..order).collect::<Vec<_>>() {
        return Err(Error::InvalidInput(format!(
            "{POLICY_LABEL} discovered a malformed AO permutation"
        )));
    }
    Ok(())
}

fn compose_permutations(first: &[usize], second: &[usize]) -> Vec<usize> {
    second.iter().map(|&index| first[index]).collect()
}

fn has_nontrivial_involution(order: usize, translations: &[TranslationSymmetry]) -> bool {
    let identity = (0..order).collect::<Vec<_>>();
    translations.iter().any(|translation| {
        translation.ao_permutation.len() == order
            && translation.ao_permutation != identity
            && compose_permutations(&translation.ao_permutation, &translation.ao_permutation)
                == identity
    })
}

fn character_sign(character: usize, element: usize) -> f64 {
    if (character & element).count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn character_table(order: usize) -> Vec<Vec<f64>> {
    (0..order)
        .map(|character| {
            (0..order)
                .map(|element| character_sign(character, element))
                .collect()
        })
        .collect()
}

fn walsh_hadamard_in_place(values: &mut [f64]) {
    debug_assert!(values.len().is_power_of_two());
    let mut stride = 1usize;
    while stride < values.len() {
        for start in (0..values.len()).step_by(2 * stride) {
            for offset in 0..stride {
                let lhs = values[start + offset];
                let rhs = values[start + stride + offset];
                values[start + offset] = lhs + rhs;
                values[start + stride + offset] = lhs - rhs;
            }
        }
        stride *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn z2_group() -> ElementaryTwoGroup {
        let translations = vec![
            TranslationSymmetry {
                fractional: [0.0, 0.0, 0.0],
                atom_permutation: vec![0, 1],
                ao_permutation: vec![0, 1, 2, 3],
            },
            TranslationSymmetry {
                fractional: [0.5, 0.0, 0.0],
                atom_permutation: vec![1, 0],
                ao_permutation: vec![2, 3, 0, 1],
            },
        ];
        ElementaryTwoGroup::from_translations(4, &translations).expect("Z2 group")
    }

    #[test]
    fn exact_sector_policy_defaults_to_automatic_and_projection_is_diagnostic() {
        assert_eq!(ActivationPolicy::default(), ActivationPolicy::Automatic);
        assert_ne!(ActivationPolicy::Enabled, ActivationPolicy::Disabled);
        assert_ne!(
            ActivationPolicy::ForcedDiagnostic,
            ActivationPolicy::Automatic
        );
    }

    #[test]
    fn exact_guard_detects_operator_changes_and_broken_density_seeds() {
        let group=z2_group();let s=Array2::<f64>::eye(4);
        let mut f=array![[-0.5,0.02,-0.1,0.01],[0.02,0.3,0.01,-0.05],
            [-0.1,0.01,-0.5,0.02],[0.01,-0.05,0.02,0.3]];
        let p=Array2::<f64>::eye(4);
        assert!(exact_iterate_invariant(&group,4,1e-12,&[f.clone()],&[p.clone()]).unwrap());
        f[[0,0]]+=0.2;
        let original=f.clone();
        assert!(!exact_iterate_invariant(&group,4,1e-12,&[f.clone()],&[p.clone()]).unwrap());
        assert_eq!(f,original);
        // Old automatic projection changes the physical eigenproblem.
        let perm=&group.permutations[1];
        let projected=Array2::from_shape_fn((4,4),|(i,j)|0.5*(f[[i,j]]+f[[perm[i],perm[j]]]));
        let mut eigen=GeneralizedEigenSolver::new(4,GeneralizedEigenAlgorithm::Sygvd).unwrap();
        let (before,_)=eigen.solve(&f,&s).unwrap();let (after,_)=eigen.solve(&projected,&s).unwrap();
        assert!(before.iter().zip(after).any(|(a,b)|(a-b).abs()>1e-3));
        let mut broken=p.clone();broken[[0,0]]+=0.1;broken[[2,2]]-=0.1;
        assert!(!exact_iterate_invariant(&group,4,1e-12,&[projected.clone()],&[broken.clone()]).unwrap());
        // Opposite alpha/beta order is invisible in their summed density.
        assert!(!exact_iterate_invariant(&group,4,1e-12,&vec![projected.clone();2],
            &[broken.clone(),&p*2.0-&broken]).unwrap());
        let mut invalid=broken;invalid[[0,0]]=f64::NAN;
        assert!(exact_iterate_invariant(&group,4,1e-12,&vec![projected;2],&[p,invalid]).is_err());
    }

    #[test]
    fn automatic_release_is_permanent_and_preserves_both_spin_buffers() {
        use mctc::io::{Element,Lattice};
        use nalgebra::{Matrix3,Point3};
        let s=Structure::new(vec![Element::H;2],vec![Point3::origin(),Point3::new(4.0,0.0,0.0)]).unwrap()
            .with_lattice(Lattice::new(Matrix3::identity()*8.0),PeriodicBoundary::Bulk);
        let b=BasisSet::new_gfn2(&s).unwrap();let overlap=Array2::<f64>::eye(b.nao());
        let mut solver=PeriodicTranslationBlockSolver::new_if_applicable(&s,&b,&overlap,true,0.0,2).unwrap().unwrap();
        solver.finish_canonical_seed_cycle();
        let exact=Array2::from_diag(&ndarray::array![-0.5,-0.5]);
        let mut beta=exact.clone();beta[[0,0]]+=0.1;
        let focks=vec![exact.clone(),beta];let densities=vec![overlap.clone();2];let before=focks.clone();
        assert!(solver.release_noninvariant_iterate(&focks,&densities).unwrap());
        assert_eq!(solver.cycle(),TranslationBlockCycle::CanonicalValidation);
        assert_eq!(focks,before);
        assert!(!solver.release_noninvariant_iterate(&vec![exact.clone();2],&densities).unwrap());
        assert_eq!(solver.cycle(),TranslationBlockCycle::CanonicalValidation);
        let mut bad_s=overlap.clone();bad_s[[0,0]]=1.01;
        assert!(PeriodicTranslationBlockSolver::new_if_applicable(&s,&b,&bad_s,true,0.0,1).unwrap().is_none());
        let mut explicit=PeriodicTranslationBlockSolver::new(&s,&b,&bad_s,true,0.0,2).unwrap();
        explicit.finish_canonical_seed_cycle();
        assert!(!explicit.release_noninvariant_iterate(&focks,&densities).unwrap());
        assert_eq!(explicit.cycle(),TranslationBlockCycle::Constrained);
    }

    #[test]
    fn translation_schedule_starts_with_one_canonical_seed() {
        let mut cycle = TranslationBlockCycle::CanonicalSeed;
        cycle.complete_canonical_seed();
        assert_eq!(cycle, TranslationBlockCycle::Constrained);
    }

    #[test]
    fn walsh_hadamard_matches_characters() {
        let mut values = vec![1.0, 2.0, 3.0, 4.0];
        walsh_hadamard_in_place(&mut values);
        assert_eq!(values, vec![10.0, -2.0, -4.0, 0.0]);
    }

    #[test]
    fn fused_projection_matches_separate_projection_and_commutator_scan() {
        let group = z2_group();
        let matrix = array![
            [0.7, -0.2, 0.11, 0.03],
            [-0.2, 1.3, -0.07, 0.19],
            [0.11, -0.07, 0.65, -0.17],
            [0.03, 0.19, -0.17, 1.1],
        ];
        let mut reference = vec![Array2::zeros((2, 2)); 2];
        group.project_blocks(&matrix, &mut reference).unwrap();
        let reference_eta = group.maximum_commutator_ratio(&matrix);

        let mut fused = vec![Array2::zeros((2, 2)); 2];
        let mut scratch = ProjectionScratch::new(group.order());
        let fused_eta = group
            .project_blocks_and_max_commutator(&matrix, &mut fused, &mut scratch)
            .unwrap();

        for (lhs, rhs) in fused.iter().zip(reference.iter()) {
            for (lhs, rhs) in lhs.iter().zip(rhs.iter()) {
                assert!((lhs - rhs).abs() < 1.0e-15, "{lhs} != {rhs}");
            }
        }
        assert!(
            (fused_eta - reference_eta).abs() < 1.0e-15,
            "{fused_eta} != {reference_eta}"
        );
    }

    #[test]
    fn reynolds_sector_spectrum_matches_full_generalized_solve() {
        let group = z2_group();
        // Non-vacuous pin for the cited pp. 7 and 9 equations: deliberately
        // break symmetry, form the Reynolds projection independently, and
        // compare its full generalized spectrum with the character sectors.
        let fock = array![
            [-0.50, 0.04, -0.08, 0.01],
            [0.04, 0.20, 0.02, -0.03],
            [-0.08, 0.02, -0.48, 0.05],
            [0.01, -0.03, 0.05, 0.18],
        ];
        let overlap = array![
            [1.0, 0.05, 0.12, 0.01],
            [0.05, 1.0, 0.02, 0.08],
            [0.12, 0.02, 1.0, 0.05],
            [0.01, 0.08, 0.05, 1.0],
        ];

        let mut f_blocks = vec![Array2::zeros((2, 2)); 2];
        let mut s_blocks = vec![Array2::zeros((2, 2)); 2];
        group
            .project_blocks(&fock, &mut f_blocks)
            .expect("F blocks");
        group
            .project_blocks(&overlap, &mut s_blocks)
            .expect("S blocks");

        let mut sector_values = Vec::new();
        for q in 0..2 {
            let mut solver = GeneralizedEigenSolver::new(2, GeneralizedEigenAlgorithm::Sygvd)
                .expect("sector solver");
            let (values, _) = solver
                .solve(&f_blocks[q], &s_blocks[q])
                .expect("sector solve");
            sector_values.extend(values.iter().copied());
        }
        sector_values.sort_by(f64::total_cmp);

        let permutation = &group.permutations[1];
        let mut f_reynolds = Array2::zeros((4, 4));
        let mut s_reynolds = Array2::zeros((4, 4));
        for i in 0..4 {
            for j in 0..4 {
                f_reynolds[[i, j]] = 0.5 * (fock[[i, j]] + fock[[permutation[i], permutation[j]]]);
                s_reynolds[[i, j]] =
                    0.5 * (overlap[[i, j]] + overlap[[permutation[i], permutation[j]]]);
            }
        }
        let mut solver =
            GeneralizedEigenSolver::new(4, GeneralizedEigenAlgorithm::Sygvd).expect("full solver");
        let (full_values, _) = solver.solve(&f_reynolds, &s_reynolds).expect("full solve");
        for (lhs, rhs) in sector_values.iter().zip(full_values.iter()) {
            assert!((lhs - rhs).abs() < 2.0e-12, "{lhs} != {rhs}");
        }
    }

    #[test]
    fn reconstructed_vectors_solve_translation_invariant_pencil() {
        let group = z2_group();
        let fock = array![
            [-0.50, 0.04, -0.08, 0.01],
            [0.04, 0.20, 0.01, -0.03],
            [-0.08, 0.01, -0.50, 0.04],
            [0.01, -0.03, 0.04, 0.20],
        ];
        let overlap = array![
            [1.0, 0.05, 0.12, 0.01],
            [0.05, 1.0, 0.01, 0.08],
            [0.12, 0.01, 1.0, 0.05],
            [0.01, 0.08, 0.05, 1.0],
        ];
        let mut f_blocks = vec![Array2::zeros((2, 2)); 2];
        let mut s_blocks = vec![Array2::zeros((2, 2)); 2];
        group.project_blocks(&fock, &mut f_blocks).unwrap();
        group.project_blocks(&overlap, &mut s_blocks).unwrap();

        let mut sectors = Vec::new();
        for q in 0..2 {
            let mut solver =
                GeneralizedEigenSolver::new(2, GeneralizedEigenAlgorithm::Sygvd).unwrap();
            solver.prepare_overlap(&s_blocks[q]).unwrap();
            let mut block = f_blocks[q].clone();
            let mut values = Array1::zeros(2);
            solver
                .solve_values_into_prepared_in_place(&mut block, &mut values)
                .unwrap();
            sectors.push(SectorWorkspace {
                solver,
                eigenvalues: values,
            });
            f_blocks[q] = block;
        }
        let mut values = Array1::zeros(4);
        let mut vectors = Array2::zeros((4, 4));
        let mut ordering = Vec::new();
        group
            .reconstruct(
                &sectors,
                &f_blocks,
                &mut ordering,
                &mut values,
                &mut vectors,
            )
            .unwrap();

        let occupations = vec![2.0, 1.0, 0.0, 0.0];
        let mut direct_density: Array2<f64> = Array2::zeros((4, 4));
        let mut local_occupations = vec![vec![0.0; 2]; 2];
        let mut sector_densities = vec![Array2::zeros((2, 2)); 2];
        let mut correlation = vec![0.0; 2];
        group
            .reconstruct_density(
                &mut f_blocks,
                &ordering,
                &occupations,
                &mut local_occupations,
                &mut sector_densities,
                &mut correlation,
                &mut direct_density,
            )
            .unwrap();
        let mut coefficient_density: Array2<f64> = Array2::zeros((4, 4));
        for mu in 0..4 {
            for nu in 0..4 {
                for column in 0..4 {
                    coefficient_density[[mu, nu]] +=
                        occupations[column] * vectors[[mu, column]] * vectors[[nu, column]];
                }
                assert!(
                    (direct_density[[mu, nu]] - coefficient_density[[mu, nu]]).abs() < 2.0e-12,
                    "density mismatch at ({mu},{nu}): direct={} coefficient={}",
                    direct_density[[mu, nu]],
                    coefficient_density[[mu, nu]],
                );
            }
        }

        let mut max_residual = 0.0_f64;
        let mut max_orthogonality = 0.0_f64;
        for col in 0..4 {
            for row in 0..4 {
                let mut hc = 0.0;
                let mut sc = 0.0;
                for k in 0..4 {
                    hc += fock[[row, k]] * vectors[[k, col]];
                    sc += overlap[[row, k]] * vectors[[k, col]];
                }
                max_residual = max_residual.max((hc - values[col] * sc).abs());
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                let mut value = 0.0;
                for a in 0..4 {
                    for b in 0..4 {
                        value += vectors[[a, i]] * overlap[[a, b]] * vectors[[b, j]];
                    }
                }
                let target = if i == j { 1.0 } else { 0.0 };
                max_orthogonality = max_orthogonality.max((value - target).abs());
            }
        }
        assert!(max_residual < 2.0e-12, "residual={max_residual}");
        assert!(
            max_orthogonality < 2.0e-12,
            "orthogonality={max_orthogonality}"
        );
    }
}
