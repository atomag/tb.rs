//! Validated immutable radial operator data; generated from atomic Gaussian bases.
use crate::error::{Error, Result};
use crate::xtb::qvszp::gxtb_qvszp_basis_table;
use sha2::{Digest, Sha256};
const WIDTH: usize = 272;

#[derive(Debug, Clone, PartialEq)]
struct Element {
    z: usize,
    transform: [[f64; 4]; 2],
    present: [bool; 2],
}
#[derive(Debug, Clone, PartialEq)]
struct Pair {
    a: usize,
    b: usize,
    nodes: Vec<f64>,
    coefficient_offset: usize,
}
/// Atom-only interpolation data for the selected interatomic product sector.
/// Loading validates shapes, finiteness and native descriptor fingerprints.
/// This type alone makes no claim about the accuracy of a full Hamiltonian.
#[derive(Debug, Clone, PartialEq)]
pub struct ProductTable {
    elements: Vec<Element>,
    pairs: Vec<Pair>,
    data: Vec<u8>,
    range: [f64; 3],
}
fn invalid(message: &str) -> Error {
    Error::InvalidInput(format!("revgxtb product table: {message}"))
}
struct Reader<'a> { bytes: &'a [u8], offset: usize }
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.offset.checked_add(n).ok_or_else(|| invalid("size overflow"))?;
        let out = self.bytes.get(self.offset..end).ok_or_else(|| invalid("truncated data"))?;
        self.offset = end;
        Ok(out)
    }
    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_|invalid("integer"))?) as usize)
    }
    fn f64(&mut self) -> Result<f64> {
        let value = f64::from_le_bytes(self.take(8)?.try_into().map_err(|_|invalid("float"))?);
        if !value.is_finite() { return Err(invalid("nonfinite coefficient")); }
        Ok(value)
    }
    fn array(&mut self, n: usize) -> Result<Vec<f64>> {
        if n > (self.bytes.len()-self.offset)/8 { return Err(invalid("array exceeds payload")); }
        (0..n).map(|_|self.f64()).collect()
    }
}
impl ProductTable {
    /// Decode the versioned little-endian dataset without external libraries.
    /// The byte payload must contain every unordered pair of its element set,
    /// except pairs whose two atoms both have only an s shell.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_vec(bytes.to_vec())
    }
    /// Validate and take ownership of a serialized dataset without copying its
    /// coefficient arrays. Every coefficient is checked for finiteness here;
    /// selected spline rows are decoded only when a geometry needs them.
    pub fn from_vec(bytes: Vec<u8>) -> Result<Self> {
        let mut r = Reader { bytes: &bytes, offset: 0 };
        if r.take(8)? != b"RVGP0001" { return Err(invalid("unsupported schema")); }
        let ne = r.u32()?;
        let np = r.u32()?;
        if ne == 0 || ne > 103 || np > ne*(ne+1)/2 { return Err(invalid("invalid counts")); }
        let range = [r.f64()?,r.f64()?,r.f64()?];
        if range[0] <= 0. || range[1] != 1. || !(0.0..=1.0).contains(&range[2]) {
            return Err(invalid("unsupported range-separated kernel"));
        }
        let native = gxtb_qvszp_basis_table();
        let mut elements = Vec::with_capacity(ne);
        for _ in 0..ne {
            let z = r.u32()?;
            let ns = r.u32()?;
            if z == 0 || z > 103 || !matches!(ns,1|2)
                || elements.last().is_some_and(|e: &Element|e.z >= z) {
                return Err(invalid("invalid element ordering or shell count"));
            }
            let expected = r.take(32)?;
            let descriptors = native.gxtb_element_shell_descriptors(z)?;
            if descriptors.len() != ns { return Err(invalid("native shell count changed")); }
            let mut hash = Sha256::new();
            hash.update((z as u64).to_le_bytes());
            for desc in &descriptors {
                hash.update((desc.angular as u64).to_le_bytes());
                hash.update((desc.primitives.len() as u64).to_le_bytes());
                for p in &desc.primitives {
                    hash.update(p.exponent.to_le_bytes());
                    hash.update(p.base_coefficient.to_le_bytes());
                    hash.update(p.charge_coefficient.to_le_bytes());
                }
            }
            if hash.finalize().as_slice() != expected { return Err(invalid("native descriptor fingerprint changed")); }
            let mut e = Element { z, transform: [[0.;4];2], present: [false;2] };
            for _ in 0..ns {
                let l = r.u32()?;
                if l > 1 || e.present[l] { return Err(invalid("unsupported or duplicate shell")); }
                e.present[l] = true;
                e.transform[l] = [r.f64()?,r.f64()?,r.f64()?,r.f64()?];
            }
            if !e.present[0] { return Err(invalid("missing s shell")); }
            // Check the radial contraction map against the native normalization,
            // independently of the file fingerprint of the primitive source.
            for desc in &descriptors {
                for q in [-1.1,-0.3,0.0,0.8,2.0] {
                    let t = e.transform[desc.angular];
                    let norm = (t[0]+q*t[1]).hypot(t[2]+q*t[3]);
                    let state = desc.normalization_state(q)?;
                    if norm <= 0. || (norm*state.normalization-1.).abs() > 2e-10 {
                        return Err(invalid("radial transform violates native metric"));
                    }
                }
            }
            elements.push(e);
        }
        let mut pairs = Vec::with_capacity(np);
        for _ in 0..np {
            let a = r.u32()?; let b = r.u32()?; let n = r.u32()?;
            if a > b || !(2..=4000).contains(&n)
                || elements.binary_search_by_key(&a,|e|e.z).is_err()
                || elements.binary_search_by_key(&b,|e|e.z).is_err()
                || pairs.last().is_some_and(|p: &Pair|(p.a,p.b)>=(a,b)) {
                return Err(invalid("invalid pair record"));
            }
            let nodes = r.array(n)?;
            if nodes[0] <= 0. || nodes.windows(2).any(|w|w[1]<=w[0]) {
                return Err(invalid("nonmonotone radius grid"));
            }
            let coefficient_offset = r.offset;
            let coefficients = r.take((n-1)*4*WIDTH*8)?;
            if coefficients.chunks_exact(8).any(|v|
                !f64::from_le_bytes(v.try_into().expect("eight-byte validated chunks")).is_finite()) {
                return Err(invalid("nonfinite coefficient"));
            }
            pairs.push(Pair { a,b,nodes,coefficient_offset });
        }
        if r.offset != bytes.len() { return Err(invalid("trailing data")); }
        for (i,a) in elements.iter().enumerate() {
            for b in &elements[i..] {
                if (a.present[1] || b.present[1])
                    && pairs.binary_search_by_key(&(a.z,b.z),|p|(p.a,p.b)).is_err() {
                    return Err(invalid("missing interatomic product pair"));
                }
            }
        }
        Ok(Self { elements,pairs,data:bytes,range })
    }
    /// Compute SHA256 of the exact immutable input bytes for an explicit audit.
    /// This independent provenance operation is separate from physical evaluation.
    pub fn digest(&self) -> [u8;32] { Sha256::digest(&self.data).into() }
    /// Range parameter, long-range fraction and short-range fraction.
    pub fn range_parameters(&self) -> [f64;3] { self.range }
    pub(crate) fn elements(&self) -> impl Iterator<Item=usize> + '_ { self.elements.iter().map(|e|e.z) }
    pub(crate) fn weights(&self,z:usize,q:f64) -> Result<[[f64;2];2]> {
        if !q.is_finite() { return Err(invalid("nonfinite effective charge")); }
        let i = self.elements.binary_search_by_key(&z,|e|e.z).map_err(|_|invalid("unsupported element"))?;
        let mut out = [[0.;2];2];
        for (l,result) in out.iter_mut().enumerate() {
            if self.elements[i].present[l] {
                let t = self.elements[i].transform[l];
                let x = t[0]+q*t[1];let y = t[2]+q*t[3];let n = x.hypot(y);
                if !n.is_finite() || n <= f64::MIN_POSITIVE { return Err(invalid("singular radial contraction")); }
                *result = [x/n,y/n];
            }
        }
        Ok(out)
    }
    /// Return the two independent diatomic angular-sector Gram matrices.
    /// Radii below the tabulated domain return an error. Beyond the certified
    /// Gaussian cutoff the retained sector is zero.
    pub fn angular_gram(&self,a:usize,b:usize,qa:f64,qb:f64,radius:f64) -> Result<([[f64;4];4],f64)> {
        if a>b || !radius.is_finite() || radius<=0. { return Err(invalid("noncanonical pair or invalid radius")); }
        let wa=self.weights(a,qa)?;let wb=self.weights(b,qb)?;
        if wa[1]==[0.;2] && wb[1]==[0.;2] {return Ok(([[0.;4];4],0.));}
        let i=self.pairs.binary_search_by_key(&(a,b),|p|(p.a,p.b)).map_err(|_|invalid("missing pair"))?;
        let p=&self.pairs[i];let end=*p.nodes.last().ok_or_else(||invalid("empty grid"))?;
        if radius>=end {return Ok(([[0.;4];4],0.));}
        if radius<p.nodes[0] {return Err(invalid("radius below validated domain"));}
        let interval=p.nodes.partition_point(|v|*v<=radius)-1;
        let dx=radius-p.nodes[interval];
        let start=p.coefficient_offset+interval*4*WIDTH*8;
        let c=&self.data[start..start+4*WIDTH*8];
        let mut root=[0.;WIDTH];
        for (j,v) in root.iter_mut().enumerate() {
            let value=|order:usize| {
                let offset=(order*WIDTH+j)*8;
                f64::from_le_bytes(c[offset..offset+8].try_into().expect("validated spline row"))
            };
            *v=((value(0)*dx+value(1))*dx+value(2))*dx+value(3);
        }
        let channels=[(0,1),(1,0),(1,1),(1,1)];let mut factors=[[0.;16];4];
        for (ch,(la,lb)) in channels.into_iter().enumerate() {
            for aa in 0..2 {for bb in 0..2 {
                let w=wa[la][aa]*wb[lb][bb];
                let row=&root[(ch*4+aa*2+bb)*16..(ch*4+aa*2+bb+1)*16];
                for (v,x) in factors[ch].iter_mut().zip(row) {*v+=w*x;}
            }}
        }
        let mut gram=[[0.;4];4];
        for i in 0..4 {for j in 0..4 {gram[i][j]=factors[i].iter().zip(&factors[j]).map(|(a,b)|a*b).sum();}}
        let mut quad=[0.;4];
        for aa in 0..2 {for bb in 0..2 {
            let row=&root[256+(aa*2+bb)*4..256+(aa*2+bb+1)*4];
            for (v,x) in quad.iter_mut().zip(row) {*v+=wa[1][aa]*wb[1][bb]*x;}
        }}
        let q=quad.iter().map(|v|v*v).sum::<f64>();
        if !q.is_finite() || gram.iter().flatten().any(|v|!v.is_finite()) {return Err(invalid("interpolation overflow"));}
        Ok((gram,q))
    }
}
