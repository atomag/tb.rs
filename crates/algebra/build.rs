fn main() {
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_LIBDIR");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_SYSROOT_DIR");

    if std::env::var_os("CARGO_FEATURE_SYSTEM_OPENBLAS").is_none() {
        return;
    }

    pkg_config::Config::new()
        .atleast_version("0.3")
        .statik(false)
        .probe("openblas")
        .unwrap_or_else(|error| {
            panic!(
                "feature `system-openblas` requires a dynamic, LP64 OpenBLAS discoverable as `openblas` by pkg-config: {error}"
            )
        });
}
