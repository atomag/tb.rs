use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    InvalidInput(String),
    MissingProperty(String),
    Mctc(mctc::Error),
    Tblite(tblite::Error),
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Error::MissingProperty(property) => {
                write!(
                    f,
                    "calculator did not return requested property: {property}"
                )
            }
            Error::Mctc(err) => write!(f, "{err}"),
            Error::Tblite(err) => write!(f, "{err}"),
            Error::Io(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Mctc(err) => Some(err),
            Error::Tblite(err) => Some(err),
            Error::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<mctc::Error> for Error {
    fn from(err: mctc::Error) -> Self {
        Self::Mctc(err)
    }
}

impl From<tblite::Error> for Error {
    fn from(err: tblite::Error) -> Self {
        Self::Tblite(err)
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
