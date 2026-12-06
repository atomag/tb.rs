#[test]
fn configured_dense_math_backend_is_reportable() {
    #[cfg(feature = "system-openblas")]
    let expected = "openblas";
    #[cfg(all(
        not(feature = "system-openblas"),
        target_os = "macos",
        not(feature = "force-portable-math")
    ))]
    let expected = "accelerate";
    #[cfg(all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "force-portable-math")
    ))]
    let expected = "faer";

    assert_eq!(algebra::blas::dense_backend_name(), expected);
}

#[test]
fn configured_vector_exp_backend_is_reportable() {
    #[cfg(all(
        target_os = "macos",
        not(feature = "force-portable-math"),
        not(feature = "system-openblas")
    ))]
    let expected = "accelerate-vforce";
    #[cfg(any(
        not(target_os = "macos"),
        feature = "force-portable-math",
        feature = "system-openblas"
    ))]
    let expected = "portable-simd";

    assert_eq!(algebra::blas::exp_backend_name(), expected);
}

#[test]
fn configured_hermitian_eigensolver_backend_is_reportable() {
    #[cfg(feature = "system-openblas")]
    let expected = "openblas";
    #[cfg(all(
        not(feature = "system-openblas"),
        target_os = "macos",
        not(feature = "force-portable-math")
    ))]
    let expected = "accelerate";
    #[cfg(all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "force-portable-math")
    ))]
    let expected = "faer";

    assert_eq!(algebra::lapack::hermitian_eigensolver_name(), expected);
}
