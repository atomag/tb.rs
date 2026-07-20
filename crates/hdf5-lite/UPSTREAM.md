# Upstream provenance

This crate is localized from [`hdf5-pure` 0.21.2](https://github.com/stephenberry/hdf5-pure),
published 2026-07-14, under the MIT license.

ctb.rs imported the qc.rs localization at commit
`e127ce39493ba902ad90de0d5466812635a31a82` and adjusted the local package and
test metadata. That localization preserves upstream source files so later
changes remain auditable. It removes the build script and standalone
integration/packaging targets, splits the high-level writer, reader, and editor
surfaces into features, and changes the default from
`std + checksum + deflate` to `writer + checksum`. ctb.rs enables the contiguous
writer and reader surfaces. In particular, no C HDF5 library or compression
backend is linked.

The four small HDF5 files under `tests/fixtures` are byte-for-byte copies from
the upstream `v0.21.2` tag (`fd294e947bbe4be219eb3ab8aac8047a7f4a220a`); Cargo's
all-target check compiles the source-local test modules that embed them.

The imported checkpoint layer deliberately constructs complex HDF5 compound types
with member names `r` and `i`, matching NumPy/h5py complex dtype recognition,
rather than using upstream's `real` and `imag` convenience names.
