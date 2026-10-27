# State-first work-reduction loop, 2026-10-20

## Fixed gates

Keep the R3 WB97M-V/def2-TZVP DF numerical target and the 5 meV reaction gate.
The fresh-geometry preparation plus independent solve must be below 0.150 s.
Keep the existing full-target gradient requirement 1e-6, electron error 1e-8,
and energy-change requirement 1e-9 Ha. No relaxed tolerance or saved target
state may be used to manufacture a timing pass. Production and frozen results
remain untouched. Record validation, setup, and solver costs separately.

## First verified state diagnosis

For algebra80-v5, independent target evaluation gives full orbital gradient
0.1153854548, in-support gradient 0.0022357931 and outside-support gradient
0.1153637916. Spin electron numbers are 23 and 22, idempotency errors below
2.4e-13, and S^2=0.750050466. The state is a valid near-doublet determinant but
fails target stationarity. More than 99.96% of squared residual is outside the
frozen support. The minimum possible reference projector distance in this
support is 0.03801 (alpha), 0.03693 (beta). Tightening small-space SCF cannot
remove this representability error. The old audit passed active=I, forcing its
external residual field to zero; correct future audits to use the actual lift.

## Mathematical optimization problem

Minimize W_total=W_prepare+sum_k W_operator(k)+W_certification subject to state,
reaction and numerical constraints. Let U=S^(1/2)L and P=CC^T in orthogonal AO
coordinates. The target orbital residual r=(I-P)F C splits orthogonally into
UU^T r and (I-UU^T)r. Both terms must be controlled. A scalar energy fit or a
zero projected gradient alone cannot pass state acceptance.

A fixed support has an irreducible occupied-subspace floor:
min_{C_hat in range(U)} ||C_hat C_hat^T-C_* C_*^T||_F^2
=2 sum_i (1-sigma_i(U^T C_*)^2).
Moving support can avoid that floor while keeping dimension bounded, provided
it contains the current occupied state and independently generated residual
response directions. Each accepted minimization of one consistent scalar then
cannot raise the energy. It still needs a cheap, accurate residual action.

For XC, a small orbital rank alone does not reduce the real-space quadrature
rank. Dense assembly costs G*m^2; occupied-gradient action costs G*m*n_occ.
With derivative-aware local blocks replace G*m^2 by sum_b G_b*m_b^2. The v5
support is global; its tested cell masks removed no columns. First reduce the
actual descriptor/adjoint work, then choose layouts. Grid point reduction needs
uniform scalar, derivative and important curvature control, not a fixed number.

Parent integral generation and parent Fock seed steps remain independent setup
costs after projection. Genuine fresh-geometry reduction requires direct small-
space assembly or transferable atom/pair operators with bounded error. A fast
warm solve does not eliminate setup. No arbitrary offline relabeling is allowed.

## Execution sequence

1. Independent occupied-subspace, spin, charge and split-residual audit of v5.
   Relax the same state with the full target in a validation-only experiment to
   distinguish a missing response from an alternative stable electronic branch.
2. Use the split residual and work count to choose the next coherent code change.
   Prefer occupied-action XC/response kernels and exact algebraic simplifications
   before changing physical tolerances. Check the changed scalar/adjoint on LiH.
3. Introduce derivative-aware quadrature/response hyper-reduction only with an
   explicit remainder and offline/online boundary. Evaluate one contact before
   extending a panel. Reject constant-rank or coarse-grid hypotheses on failure.
4. Recompute end-to-end work and state gates after each material revision. Stop
   only with truthful delivered results; retain all failed attempts and never
   call a one-reaction cancellation a state certificate.

## Sources consulted

PySCF official scf.uhf get_grad/spin_square and SCF stability documentation;
PySCF numint eval_xc_eff and DF provider interfaces. Repository source and R6
operator conventions are the primary target definition.
