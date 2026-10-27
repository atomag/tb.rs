# EEQBC-Fragment: continuous charge-sector prototype

Date: 2026-10-13 (Asia/Tokyo)

## Scope and provenance

EEQBC-Fragment is a separately selected model. The released EEQBC2025 model
remains available as the compatibility baseline. The new model addresses
charge exchange between specified asymptotic fragments and the global
charge offset in the local descriptor. All downstream g-xTB quantities must
be rebuilt from the resulting pre-SCF charge source.

The source contract is the checked-in
[EEQBC2025 assembly](../crates/tb/src/multicharge/eeqbc2025.rs), its fitted
[g-xTB parameter table](../crates/tb/src/multicharge/eeqbc2025_gxtb_param.rs),
and the released-binary comparisons recorded in
[the diagnosis](gxtb-molecular-periodic-model-diagnosis-2026-10-12.md).
The finite capacity routine explicitly records agreement with the
multicharge get_cpair routine and the rendered EEQBC supporting-information
Equation 30, including its factor of one half. The new charge-sector closure
below is a proposed extension. It is not a claim of published EEQBC parity.

The primary literature establishes the general dissociation failure of
unrestricted charge equilibration and the use of bond-charge penalties to
limit distant transfer. Relevant references are
[Mathieu, J. Chem. Phys. 127, 224103 (2007)](https://doi.org/10.1063/1.2803060)
and
[Chen and Martínez, Chem. Phys. Lett. 438, 315–320 (2007)](https://doi.org/10.1016/j.cplett.2007.02.065).
The original EEQBC model is described by
[Froitzheim et al., J. Chem. Phys. 162, 214109 (2025)](https://doi.org/10.1063/5.0268978).
These papers motivate a distance-dependent transfer model; they do not
supply the specific fragment equations introduced here.

## Fixed asymptotic sectors and a continuous graph

Each atom belongs to one immutable charge sector. The membership matrix
\(F\in\{0,1\}^{n_f\times N}\) has one unit entry per column. Every sector is
nonempty. The specified sector charges \(Q_f^0\) are finite integers, and
their sum must match the total charge of the structure and solve input.
A sector is an asymptotic charge reference. Its instantaneous charge is
allowed to change when it couples to another sector.

Let \(N_f\) be the number of atoms in sector \(f\), and define
\(D=\operatorname{diag}(N_f)\). The existing atomic capacity matrix is
retained. For distinct sectors, define

\[
w_{fg}=
\frac{1}{C_{\mathrm{au}}}
\sum_{i\in f}\sum_{j\in g}c_{ij},
\qquad
L_{ff}=\sum_{g\ne f}w_{fg},
\qquad
L_{fg}=-w_{fg},
\]

where \(c_{ij}=-C_{ij}\ge0\), and \(C_{\mathrm{au}}\) is exactly one atomic
unit of capacitance. Thus the stored numerical capacity values enter as
dimensionless graph weights. This is a fixed normalization convention,
with no fitted scale or voltage correction.

The source finite capacity is

\[
c_{ij}(R)=
\frac{\sqrt{c_i c_j}}{2}
\operatorname{erfc}\!\left[
k_{\mathrm{bc}}\left(\frac{R_{ij}}{R_{ij}^{\mathrm{vdW}}}-1\right)
\right].
\]

Consequently the mathematical capacity kernel is smooth and tends to zero
on separation. The fragment graph uses this kernel directly. It has no
extra bond-distance threshold or geometry-based change of membership.
The finite source implementation evaluates an equivalent erf expression
and rounds sufficiently small tails to zero.

Under periodic boundary conditions, \(c_{ij}\) is the actual image-summed,
Wigner–Seitz-weighted off-diagonal capacity from the existing periodic
assembly. A minimum-image estimate would define a different graph and
would give inconsistent cell derivatives. Same-atom periodic images do
not create net charge flow between different sector labels; their original
contributions to the atomic EEQBC matrices remain present.

## Local charge descriptor

The global \(Q/N\) shift is replaced by a graph-smoothed source:

\[
(D+L)u=Q^0,
\qquad
q_{\mathrm{local}}=
q_{\mathrm{EN/CN}}+F^{\mathsf T}u.
\]

This equation is uniquely solvable because \(D\) is positive definite and
\(L\) is positive semidefinite. Summing its rows gives
\(\sum_f N_f u_f=\sum_f Q_f^0\). For a disconnected sector, it gives exactly
\(u_f=Q_f^0/N_f\). Thus a remote Li\(^{+}\) reference places no global-charge
offset on a neutral aromatic sector.

For two sectors of sizes \(n_0,n_1\), connected by capacity \(w\), the
closed-form descriptor is

\[
u_0=
\frac{(n_1+w)Q_0^0+wQ_1^0}
     {n_0 n_1+w(n_0+n_1)},
\qquad
u_1=
\frac{wQ_0^0+(n_0+w)Q_1^0}
     {n_0 n_1+w(n_0+n_1)}.
\]

This closed form provides an independent test oracle.

## Charge solve and auxiliary variational definition

The original atomic EEQBC block \(A\) and right-hand side \(b\) are assembled
using the new local descriptor. The capacity, Coulomb, radius, CN,
electronegativity and hardness equations retain their original forms.
The new solve is

\[
K
\begin{pmatrix}q\\ \lambda\end{pmatrix}
=
\begin{pmatrix}b\\ Q^0\end{pmatrix},
\qquad
K=
\begin{pmatrix}
A & F^{\mathsf T}\\
F & -L
\end{pmatrix}.
\]

The compatibility cache retains the original \((N+1)\)-sized atomic-source
matrices in its amat and xvec fields, with the corrected local descriptor.
Its charges solve the private \((N+n_f)\)-sized saddle system above. External
diagnostics must combine the atomic block, sector specification and
capacity graph to reconstruct that full system; the cached legacy charge
border alone does not define the selected fragment solve.

There is no redundant additional total-charge row. Since
\(\mathbf 1^{\mathsf T}L=0\), the lower block already gives
\(\mathbf 1^{\mathsf T}q=\mathbf 1^{\mathsf T}Q^0\).

Put \(\Delta Q=Fq-Q^0\). This solve is the stationary condition of

\[
\Phi(q;R)=
\frac12 q^{\mathsf T}Aq-b^{\mathsf T}q
+\frac12\Delta Q^{\mathsf T}L^{+}\Delta Q,
\qquad
\Delta Q\in\operatorname{range}(L),
\]

where \(L^{+}\) is the Moore–Penrose inverse. The range condition conserves
the total reference charge within each disconnected graph component.
The implementation uses the nonsingular saddle solve directly and never
forms \(L^{+}\).

For two sectors, \(\Delta Q=(x,-x)\) and the transfer term becomes
\(x^2/(2w)\). The additional charge-transfer cost therefore diverges as
\(w\to0\), which recovers the specified isolated sector charges. At finite
capacity the transfer remains a variational degree of freedom.

The atomic source matrix has the form
\(A=I+C\mathbin{\circ}J\), with its source-specific diagonal terms.
It is dimensionless, and \(b\) has charge units. Therefore \(\Phi\) has
charge-squared units. It is an auxiliary objective that defines a charge
descriptor. Its numerical value is never added to the g-xTB energy in
Hartree. The physical energy is

\[
E(P,R)=E_{\mathrm{g\text{-}xTB}}
       \bigl(P,R;q^{*}(R)\bigr).
\]

There is no independent fitted energy offset. Contact predictions change
through the resulting basis, one-electron Hamiltonian and existing
charge-dependent terms.

If \(A\) is positive definite, the Schur matrix
\(FA^{-1}F^{\mathsf T}+L\) is positive definite because all sectors are
nonempty and disjoint. The solution is then unique, and the auxiliary
minimum is stable. For any more general parameter or charge regime, an
invertible saddle matrix alone does not prove a minimum. Electronic and
auxiliary stability remain separate numerical checks.

A single sector dispatches to the original EEQBC2025 implementation,
including derivatives. Multiple sectors have finite graph conductance
at contact, so their contact charges can differ from the original model.
The contact difference must be measured against independent references.

## Coordinate, cell and charge response

Membership and integer source charges are fixed during a geometry
derivative. For any coordinate or affine-strain direction \(x\),

\[
u_x=-(D+L)^{-1}L_xu,
\qquad
(q_{\mathrm{local}})_x=
(q_{\mathrm{EN/CN}})_x+F^{\mathsf T}u_x.
\]

Write \(y=(q,\lambda)\). The complete charge response is

\[
K y_x=
\begin{pmatrix}
b_x-A_xq\\
L_x\lambda
\end{pmatrix}.
\]

The \(A_x\) and \(b_x\) terms include the local-descriptor response above.
Omission of either \(L_x\lambda\) or \(F^{\mathsf T}u_x\) changes the model
derivative. The charged finite-difference fixtures specifically test both
paths.

For a scalar adjoint \(a=\partial E/\partial q\), solve

\[
Kz=
\begin{pmatrix}a\\0\end{pmatrix},
\qquad
a^{\mathsf T}q_x=
z_q^{\mathsf T}(b_x-A_xq)+z_\lambda^{\mathsf T}L_x\lambda.
\]

This expression supports a contracted derivative without solving one
charge system for each geometry direction. The prototype reuses the
verified direction-specific atomic RHS assembly. Its contracted path
uses one saddle adjoint solve and contracts each assembled RHS; it still
constructs the source CN derivative tensors.

For a future direct finite-system graph adjoint, define

\[
h_i=
\alpha_i(C^{\mathsf T}z_q)_i
-\beta_i C_{ii}z_{q,i}q_i,
\qquad
v=(D+L)^{-1}Fh,
\]

where \(\alpha_i\) and \(\beta_i\) are the source local-charge coefficients
in electronegativity and hardness. The additional adjoint on an edge
weight is

\[
\frac{\partial E}{\partial w_{fg}}\Big|_{\mathrm{graph}}
=
(z_{\lambda,f}-z_{\lambda,g})(\lambda_f-\lambda_g)
-(v_f-v_g)(u_f-u_g).
\]

The second term is the descriptor response. A direct periodic adjoint must
also differentiate the source self-capacity subtraction in the periodic
right-hand side. The general saddle-response equation above, used by the
prototype, already includes that source term.

Second derivatives require the same implicit system. For example,

\[
K y_{xy}
=
r_{xy}-K_{xy}y-K_x y_y-K_y y_x,
\]

with \(r=(b,Q^0)\), and

\[
u_{xy}=-(D+L)^{-1}
\left(L_{xy}u+L_xu_y+L_yu_x\right).
\]

These identities distinguish a complete nuclear Hessian from an
energy–Fock or orbital-Hessian audit at fixed geometry. At fixed geometry,
the pre-SCF charge is independent of the SCF density; its geometry response
enters forces through the explicit charge chain rule and basis/Pulay
response.

## Downstream consistency and acceptance

The chosen charge source must be used before construction of q-vSZP,
overlap, EHT and ACP. A geometry update or model selection invalidates the
dependent basis and matrices. A converged density in an old AO metric
cannot be treated as a converged density for the reconstructed basis.
Full SCF needs its normal electron-count, restart and stability checks.
The asymptotic sectors define the auxiliary EEQBC source. They do not impose
fragment occupations on the SCF density. Full-SCF energy additivity on
separation additionally requires the intended electronic and spin branch,
with occupation-temperature effects controlled. Auxiliary EEQBC charges
and final SCF population charges are distinct observables.

The independent core tests are in
[eeqbc_fragment.rs](../crates/tb/tests/eeqbc_fragment.rs). They contain a
legacy control that retains the nonphysical remote Li charge, neutral and
ionic benzene separation at 160 and 640 Å, isolated local descriptors and
atomic matrix blocks, the two-sector closed form, contact transfer, the
auxiliary energy directional Hessian, charged coordinate and strain
finite differences, contracted responses, periodic image response,
dilute-cell isolation, invalid sector inputs, and cache reuse after
separation and return. Passing a core charge test does not establish a
full SCF or battery-voltage result. Execution records and benchmark
results supply those separate gates.

The final core gate executed at 2026-10-12 15:52:42 UTC
(2026-10-13 00:52:42 Asia/Tokyo) passed **12 of 12 tests**, with zero failed,
ignored or filtered tests. Cargo reported 0.94 s for the release compilation
and 0.04 s for the test executable. The recorded process wall time, including
the build, was 1.217721750 s. These are validation timings; performance and
peak-RSS claims use the separate isolated A/B benchmark.
The executed test-source SHA-256 was
`9f5ead9bafeae15e7dff92a30b82226dec6fddd2437aecc183382f564c2d240c`.
Evidence is in [core-final.json](../benchmarks/gxtb-eeqbc-fragment-20261013/core-final.json)
and [core-final.log](../benchmarks/gxtb-eeqbc-fragment-20261013/core-final.log).
The exact process argument vector, executed from the repository through
the osku Python runtime, was:

```json
[
  "cargo",
  "test",
  "--offline",
  "--locked",
  "--release",
  "-p",
  "tb",
  "--features",
  "gxtb-audit",
  "--config",
  "source.vendored-sources.directory=\"target/response-vendor\"",
  "--test",
  "eeqbc_fragment",
  "--",
  "--nocapture",
  "--test-threads=1"
]
```

The final gate includes periodic single-sector compatibility and the
charged third-spectator test in addition to the original ten core cases.

The explicit-sector domain is essential. Separation between declared
sectors has the requested charge limit. If a bond breaks inside one
declared sector, its atoms still share that sector's asymptotic reference.
Reaction scans must specify the intended product sectors before the scan.
The prototype does not infer discrete redox states or choose the ground
state among neutral and ionic asymptotes.

The new graph introduces no discrete geometry repartition. Periodic
derivatives inherit the existing source Wigner–Seitz image membership and
numerical image support. Smoothness across every source membership change
requires its own acceptance test; a finite-difference pass at a generic
cell addresses the local derivative.

For lithium–graphite measurements, the sector assignment, integer source
charges, cell, electron count, spin branch, occupation temperature and
reference Li chemical potential must accompany every result. The formal
average voltage for \(x_1<x_2\) is

\[
V=
-\frac{
 E(\mathrm{Li}_{x_2}\mathrm C_6)
-E(\mathrm{Li}_{x_1}\mathrm C_6)
-(x_2-x_1)E(\mathrm{Li}_{\mathrm{bulk}})
}{(x_2-x_1)e}.
\]

For neutral periodic endpoints with neutral reference sectors, \(Q_f^0=0\)
for every sector gives \(u=0\). The local descriptor then exactly matches
the original neutral-system shift \(Q/N=0\). Only the net-sector transfer
closure changes a mixed Li–C endpoint. The single-sector graphite and
bulk-lithium references dispatch to the unchanged legacy solver. Large
corrections to charged or separated molecular limits can therefore
coexist with a small contact-energy and voltage change.

The isolated-fragment repair does not determine the sign or size of the
voltage change. Endpoint energy changes must be measured with matched
full-SCF settings. Physical voltage qualification also requires converged
electronic phases and an independent periodic reference. Wall time and
peak RSS require isolated serial runs, immutable binary/input provenance,
and the same declared product workload.
