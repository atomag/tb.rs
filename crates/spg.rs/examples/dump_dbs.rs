fn main() -> std::io::Result<()> {
    let out = std::env::args()
        .nth(1)
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("SPG_DB_OUT_DIR").map(std::path::PathBuf::from))
        .unwrap_or_else(|| "crates/spg.rs/src/db".into());
    spg::dump_databases(&out)?;
    println!("Databases written to {}", out.display());
    Ok(())
}
