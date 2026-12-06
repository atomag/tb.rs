# Static spg.rs databases

These files are raw POD (plain-old-data) dumps of the `#[repr(C)]` arrays
previously living in `spg_database.rs`, `msg_database.rs`,
`sitesym_database.rs`, and `hall_symbol.rs`.

They are embedded with `include_bytes!` and cast back to typed slices at
runtime. This removes ~195 KLOC of parsed Rust source from the compiler.

## Regeneration

The checked-in `.bin` files are the source of truth. To change the data,
temporarily restore the original static arrays in the relevant module under
different names (so they do not shadow the loader functions), update the
`#[cfg(feature = "dump_dbs")]` dumper to read those temporary names, run:

```bash
cargo run --example dump_dbs -p spg --features dump_dbs
```

and then remove the temporary static arrays again.

## Target assumptions

The `.bin` files are native-memory dumps. They assume little-endian targets
with IEEE-754 `f64` and two's-complement `i32`/`u32`. This matches all
supported build targets for this crate.
