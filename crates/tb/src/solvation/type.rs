use super::SolvationModel;

pub use super::SolvationStack;

pub trait SolvationType: SolvationModel {}

impl<T: SolvationModel + ?Sized> SolvationType for T {}
