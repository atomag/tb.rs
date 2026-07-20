# Explicit SCF Temperature Schedule Design

## Goal

Reuse the existing tb.rs temperature-annealing engine for an explicit sequence
of electronic temperatures, including a zero-temperature final stage, and carry
the same setting through ase.rs and Tako.

The motivating validated sequence is 3000 K, 300 K, then 0 K for periodic
g-xTB MoS2. This is an SCF continuation strategy, not a new Hamiltonian term,
correction, mixer, or silent fallback.

## Backend representation

`ScfTemperatureAnneal` will continue to represent the existing geometric
schedule. It will gain an optional owned explicit schedule and a constructor
that accepts the complete sequence in Hartree together with the existing stage
iteration limit and execution mode.

An explicit schedule must:

- contain at least one non-final bootstrap stage and one final stage;
- contain only finite, non-negative temperatures;
- be strictly decreasing;
- keep every bootstrap temperature positive; and
- end exactly at the requested final electronic temperature.

The existing geometric constructors and syntax remain source-compatible. The
type will no longer be `Copy` because an explicit schedule owns a vector; call
sites will borrow or clone it deliberately.

## CLI syntax

Comma-separated values select an explicit schedule in Hartree:

```text
--temperature-anneal 0.009500434689,0.000950043469,0
```

The existing forms remain valid:

```text
--temperature-anneal auto
--temperature-anneal START_HA[:STAGES[:STAGE_ITERATIONS]]
--temperature-anneal fallback:START_HA[:STAGES[:STAGE_ITERATIONS]]
```

An explicit list uses the existing default bootstrap-stage iteration limit.
The existing `fallback:` prefix remains parse-compatible, although the MoS2
workflow uses the explicit always-run form. The final list entry must match the
resolved target from the method default or `--electronic-temperature`.

## Execution

`run_scf_with_temperature_annealing` remains the only annealing engine. It will
obtain either the geometric or explicit sequence from
`ScfTemperatureAnneal::schedule`, reuse the wavefunction between stages, start
fresh mixer state for each stage, apply bootstrap tolerances only before the
last stage, and report only the final-stage physical result.

## ase.rs integration

The existing `electronic_temperature_schedule_kelvin` setting will remain the
public ASE-facing setting. `set_scf_temperature_schedule_kelvin` will convert
the Kelvin list to Hartree and install a backend explicit
`ScfTemperatureAnneal` instead of running a separate hand-written stage loop.

This makes the schedule available to all workflows that clone
`AccuracySettings`, including optimizations, while retaining the existing
Kelvin getter and recipe builder. A single-entry schedule remains a fixed
temperature for compatibility. Multi-stage schedules may end at 0 K.

## Tako integration

Tako keeps its existing `temperatureScheduleKelvin` workspace and WASM setting.
Normalization, dialog parsing, and the WASM adapter will preserve a zero only
when it is the final schedule value. The adapter will pass the full sequence to
the ASE recipe, which now delegates execution to tb.rs.

The UI example will show `3000, 300, 0`. Existing geometric annealing settings
remain available and are used only when no explicit list is provided.

## Error handling

Malformed explicit schedules fail before SCF with an invalid-input error.
Values are not silently sorted, deduplicated, or fitted. Tako normalization may
discard non-numeric input, but it must not remove a valid terminal zero.

## Testing

- tb.rs parser tests prove comma-list parsing and terminal-target validation.
- tb.rs schedule tests prove exact 3000 K, 300 K, 0 K preservation and reject
  ascending, duplicate, negative, non-final-zero, and target-mismatch lists.
- Existing geometric schedule tests remain green.
- ase.rs tests prove the Kelvin recipe installs backend annealing, accepts final
  0 K, and preserves a single fixed-temperature schedule.
- Tako TypeScript tests prove terminal zero survives normalization and WASM
  serialization.
- Tako Rust adapter tests prove a 3000 K, 300 K, 0 K schedule reaches the ASE
  settings path for single-point and workflow calculations.
