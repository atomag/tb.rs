# Nonadditive voltage repair: first-principles identification gates

Use osku for all repository operations. Preserve prior candidates and defaults.
No voltage, battery binding energy, or per-system switches enter any parameter fit.

The accepted work scope is to identify functional, density and variational-space
errors before adding a nonadditive residual energy. Energy, Fock and nuclear
responses must follow one expression. The prior atom-only models failed molecular
transfer; the transverse two-center term improved five molecular holdouts, while
its formal full voltage changed by only -1.1365 mV.

First diagnostic: independent periodic PBE/GTH-DZVP, unchanged four phase geometries
and the same common-cell k meshes, finite Fermi smearing 0.001 Ha. Record electronic,
free and zero-temperature extrapolated energies separately. This diagnostic lacks
dispersion, basis and k convergence, spin-branch and equilibrium structure checks;
it is not an experimental reference or an admitted voltage.

The next required distinction at common geometry and representation is:
E_base-E_teacher_large = (E_base-E_teacher[P_base])
 + (E_teacher[P_base]-E_teacher_small_min)
 + (E_teacher_small_min-E_teacher_large_min).
Report representation/core/pseudopotential alignment explicitly. No assigning
all discrepancies to a named energy owner without an independent calculation.

Only a demonstrated transferable defect justifies a production algorithm change.
No parameter changes based on reaction-target closeness, no denominator clipping,
no forced magnetic gap, and no acceptance from convergence alone. Preserve raw
failures and complete numerical provenance. A blocked or incomplete diagnostic
must remain visible; defaults stay unchanged until numerical and accuracy gates
pass. Full acceptance requires molecular no-regression, atomic/ionic references,
periodic electronic and geometric validity, time and peak RSS.
