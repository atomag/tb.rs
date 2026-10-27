//! Bounded little-endian storage for immutable native tensor energy tables.
use super::{TensorCore,TensorTrain,TensorLocalTable};
use crate::error::{Error,Result};
fn invalid(s:&str)->Error {Error::InvalidInput(format!("revgxtb tensor data: {s}"))}
struct Reader<'a>{bytes:&'a[u8],offset:usize}
impl<'a> Reader<'a> {
    fn take(&mut self,n:usize)->Result<&'a[u8]> {
        let end=self.offset.checked_add(n).ok_or_else(||invalid("size overflow"))?;
        let a=self.bytes.get(self.offset..end).ok_or_else(||invalid("truncated payload"))?;
        self.offset=end;Ok(a)
    }
    fn integer(&mut self)->Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_|invalid("integer width"))?) as usize)
    }
    fn scalar(&mut self)->Result<f64> {
        let x=f64::from_le_bytes(self.take(8)?.try_into().map_err(|_|invalid("scalar width"))?);
        if !x.is_finite(){return Err(invalid("nonfinite coefficient or domain"));}Ok(x)
    }
    fn vector(&mut self,n:usize)->Result<Vec<f64>> {
        let length=n.checked_mul(8).ok_or_else(||invalid("array size overflow"))?;
        let raw=self.take(length)?;let mut values=Vec::with_capacity(n);
        for b in raw.chunks_exact(8) {
            let v=f64::from_le_bytes(b.try_into().map_err(|_|invalid("array scalar width"))?);
            if !v.is_finite(){return Err(invalid("nonfinite tensor coefficient"));}values.push(v);
        }
        Ok(values)
    }
}
impl TensorLocalTable {
    /// Decode a version-one native electronic tensor dataset (`RVTENS01`).
    /// All domain, rank, bond, coefficient and element checks are performed at load.
    /// The data is a model input; numerical decoding does not certify its chemistry.
    pub fn from_bytes(bytes:&[u8])->Result<Self> {
        let mut r=Reader{bytes,offset:0};
        if r.take(8)?!=b"RVTENS01"{return Err(invalid("unsupported schema"));}
        let count=r.integer()?;let angular=r.integer()?;
        if !(1..=103).contains(&count) || angular>1 {return Err(invalid("invalid header counts"));}
        let mut entries=Vec::with_capacity(count);let mut curvatures=Vec::with_capacity(count);let mut previous=0;
        for _ in 0..count {
            let z=r.integer()?;let dimensions=r.integer()?;let chart=r.integer()?;let shift=r.scalar()?;
            if z<=previous || z>103 || !matches!(dimensions,2|4) || chart>1 || (chart==0 && shift!=0.) {
                return Err(invalid("invalid element, dimensions or coordinate chart"));
            }
            previous=z;
            let centers=r.vector(dimensions)?;let scales=r.vector(dimensions)?;
            let mut cores=Vec::with_capacity(dimensions);
            for _ in 0..dimensions {
                let left=r.integer()?;let right=r.integer()?;let order=r.integer()?;
                if !(1..=32).contains(&left) || !(1..=32).contains(&right) || !(1..=24).contains(&order) {
                    return Err(invalid("tensor dimensions exceed supported bounds"));
                }
                cores.push(TensorCore::new(left,right,order,r.vector(left*right*order)?)?);
            }
            let mut model=TensorTrain::new(cores,centers,scales)?;
            if chart==1 {model=model.with_cube_root_coordinates(shift)?;}
            let c=[r.scalar()?,r.scalar()?,r.scalar()?,r.scalar()?];
            if angular==0 && c.iter().any(|v|*v!=0.) {return Err(invalid("disabled angular block contains data"));}
            entries.push((z,model));curvatures.push((z,c));
        }
        if r.offset!=bytes.len(){return Err(invalid("trailing payload"));}
        let table=TensorLocalTable::new(entries)?;
        if angular==1 {table.with_angular_coefficients(curvatures)}else{Ok(table)}
    }
}
