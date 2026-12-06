use crate::Error;

pub(crate) fn lsame(ca: char, cb: char) -> bool {
    ca.eq_ignore_ascii_case(&cb)
}

pub(crate) fn xerbla(srname: &str, info: i32) -> Error {
    Error::InvalidInput(format!(
        " ** On entry to {} parameter number {:2} had an illegal value",
        srname.trim(),
        info
    ))
}
