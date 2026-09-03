# API stability classes

This document classifies every public root module in `tb`. The classification is
mechanically checked by repository policy.

## Stable facade

The maintained calculation-facing contract consists of:

```text
calculation context electronic error method properties
```

These modules remain visible in generated documentation and carry the strongest
compatibility expectation.

## Expert public API

The documented expert surface consists of:

```text
api ceh io param post_processing solvation xtb
```

Feature gates still apply to `api`, `param`, and `post_processing`. These modules
are maintained for specialist callers, with narrower stability than the facade.

## Audit API

```text
audit
```

The audit module is available only with `gxtb-audit` and is governed as an
evidence/replay boundary.

## Crate-private infrastructure

```text
experiment parallel
```

The experiment planner records prediction-first performance evidence for
first-party development tools. The parallel module owns internal execution
machinery. Neither module is part of the public compatibility contract.

## Compatibility implementation modules

The following root modules remain public for source compatibility and are hidden
from the generated root index:

```text
adjlist basis blas classical container coulomb cutoff data disp external fit
integral lapack localization mesh multicharge ncoord optimize output pairwise
periodic_pair repulsion results scf spin time wavefunction wignerseitz
```

New code should use the stable or expert owners whenever an equivalent contract
exists. A compatibility module can become deprecated only after first-party use
has migrated and a canonical path is available.

## Narrow deprecated aliases

The old `tb::scf::shell_coulomb` path redirects to
`tb::xtb::gfn2::shell_coulomb`. The old H0 integral type paths redirect to
`tb::electronic`, and old GFN2 repulsion-table accessors redirect to
`tb::xtb::gfn2`. These aliases are hidden from generated documentation and carry
deprecation notices.
