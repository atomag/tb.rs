# Numerical storage and ownership

## Dense buffers

Every numerical array has a shape and a memory-order contract. Contiguous storage is local to a numerical block; unrelated coordinates, integer mappings and floating-point matrices do not share an artificial arena. AO matrices in production kernels use explicit row- or column-major layouts. A transpose view changes strides and leaves the allocation untouched; conversion belongs at the consuming kernel's documented boundary.

External electronic state import checks atom, shell, AO and spin-channel metadata. Matrix channels accept contiguous C or Fortran order; vector channels require contiguous logical order. Owned strided slices with holes are rejected. Import moves all accepted allocations. Tests compare pointer addresses as well as values, including a column-major density followed by a converged SCF.

## Calculation lifetime

The concrete GFN2 and g-xTB sessions privately own their prepared system. Geometry changes only through transactional replacement. A session's work cache records derivative capability, integral cutoff and resolved one-electron/SCF execution policies. Reusing identical geometry retains overlap, projections and method preparation. An energy-to-gradient upgrade or changed preparation key rebuilds the required products. Geometry replacement explicitly invalidates the key.

Low-level fixtures can mutate prepared inputs directly, so their default work does not opt into session-only retention. Cross-run Fock-generation handoffs and density-dependent derivative contexts are cleared before each SCF run. Auxiliary interactions may contain external interior state, so their classical values are refreshed even when built-in geometry products are retained.

## GPU Hamiltonian

GPU one-electron preparation produces a single owned contiguous H0 matrix. The SCF problem borrows this replacement while retaining the original prepared overlap, multipole integrals, basis and derivative data. Replacing H0 never clones the complete PreparedSystem. The CPU prepared reference H0 remains available for provenance and explicit source-based derivative construction. A required GPU policy still reports unsupported execution as an error.

The host H0 lift from f32 to f64 is an explicit precision boundary. It is retained to preserve existing numerical behavior; removing it requires a separate end-to-end precision change. The current design does not claim zero host/device transfers or removal of every Arc. Device traffic must be measured through actual backend counters.

## Observable lifetime

Scalar energy returns do not contain an electronic-state copy. Cartesian gradients have row-major `(natoms, 3)` layout in Hartree/Bohr. Sigma/stress is an unnormalized `(3, 3)` deformation derivative in Hartree. GFN2 scalar classical evaluation no longer creates four zero-filled gradient/sigma placeholders. Audit matrix snapshots intentionally allocate independent storage. Ordinary overlap and state queries borrow existing storage.

## Remaining review limits

ElectronicState still contains mapping and response scratch inherited from numerical kernels. Some generic SCF storage owners still reference method-specific preparation. These are explicit remaining internal coupling points. The changes above remove verified redundant copies and allocations without asserting that the entire source graph is acyclic or universally allocation-free.
