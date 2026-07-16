//! Reference: tblite/src/tblite/io/numpy/constants.f90
//!
//! Constants for npy and npz file format.

/// Magic byte marking start of npy file (0x93)
pub const MAGIC_NUMBER: u8 = 0x93;

/// Magic string "NUMPY" following the magic byte
pub const MAGIC_STRING: &str = "NUMPY";

/// Type descriptor for 8-bit signed integer
pub const TYPE_I1: &str = "<i1";
/// Type descriptor for 16-bit signed integer
pub const TYPE_I2: &str = "<i2";
/// Type descriptor for 32-bit signed integer
pub const TYPE_I4: &str = "<i4";
/// Type descriptor for 64-bit signed integer
pub const TYPE_I8: &str = "<i8";
/// Type descriptor for 32-bit floating point
pub const TYPE_RSP: &str = "<f4";
/// Type descriptor for 64-bit floating point
pub const TYPE_RDP: &str = "<f8";
/// Type descriptor for 64-bit complex (single precision complex)
pub const TYPE_CSP: &str = "<c8";
/// Type descriptor for 128-bit complex (double precision complex)
pub const TYPE_CDP: &str = "<c16";

/// ZIP local file header signature
pub const ZIP_LOCAL_SIG: u32 = 0x04034b50;
/// ZIP global (central directory) file header signature
pub const ZIP_GLOBAL_SIG: u32 = 0x02014b50;
/// ZIP end of central directory record signature
pub const ZIP_FOOTER_SIG: u32 = 0x06054b50;
/// Minimum ZIP version needed (2.0)
pub const ZIP_MIN_VERSION: u16 = 20;
