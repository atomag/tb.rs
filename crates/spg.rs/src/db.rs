//! Static database loader helpers.
//!
//! Database files are raw POD dumps of `#[repr(C)]` arrays. They are embedded
//! with `include_bytes!` inside an `#[repr(align(8))]` wrapper so that the
//! byte buffer is sufficiently aligned for any current or future database
//! element type (all are `c_int`, `c_uint`, `c_double`, or arrays of them).

#[repr(align(8))]
pub struct AlignedBytes<const N: usize>(pub [u8; N]);

pub const fn aligned_bytes<const N: usize>(bytes: &[u8; N]) -> AlignedBytes<N> {
    AlignedBytes(*bytes)
}

/// Define a private aligned byte static and a loader function returning `&'static T`.
#[macro_export]
macro_rules! define_static_pod {
    ($bytes_name:ident, $fn_name:ident, $ty:ty, $file:expr) => {
        static $bytes_name: $crate::src::db::AlignedBytes<{ std::mem::size_of::<$ty>() }> =
            $crate::src::db::aligned_bytes(include_bytes!($file));
        #[allow(non_snake_case)]
        fn $fn_name() -> &'static $ty {
            bytemuck::from_bytes(&$bytes_name.0)
        }
    };
}

/// Define a private aligned byte static and a loader function returning `&'static [T]`.
#[macro_export]
macro_rules! define_static_pod_slice {
    ($bytes_name:ident, $fn_name:ident, $elem:ty, $count:expr, $file:expr) => {
        static $bytes_name: $crate::src::db::AlignedBytes<
            { $count * std::mem::size_of::<$elem>() },
        > = $crate::src::db::aligned_bytes(include_bytes!($file));
        #[allow(non_snake_case)]
        fn $fn_name() -> &'static [$elem] {
            bytemuck::cast_slice(&$bytes_name.0)
        }
    };
}

pub use define_static_pod;
pub use define_static_pod_slice;
