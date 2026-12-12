use crate::basis::r#type::Cgto;

#[derive(Debug)]
pub(crate) struct MolecularBasisDerivatives {
    pub h0: Vec<Vec<Cgto>>,
    pub normal: Vec<Vec<Cgto>>,
}
