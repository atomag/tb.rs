//! Binary roundtrip and malformed-input gates without generated artifacts.
use tb::xtb::revgxtb::{TensorCore,TensorTrain,TensorLocalTable};
fn bytes(angular:bool)->Vec<u8> {
    let mut b=b"RVTENS01".to_vec();
    let integer=|b:&mut Vec<u8>,v:u32|b.extend(v.to_le_bytes());
    let scalar=|b:&mut Vec<u8>,v:f64|b.extend(v.to_le_bytes());
    integer(&mut b,1);integer(&mut b,u32::from(angular));
    integer(&mut b,1);integer(&mut b,2);integer(&mut b,1);scalar(&mut b,0.001);
    for v in [0.5,0.5,0.5,0.5] {scalar(&mut b,v);}
    for values in [[0.2,0.1],[1.,-0.2]] {
        integer(&mut b,1);integer(&mut b,1);integer(&mut b,2);
        for v in values {scalar(&mut b,v);}
    }
    for _ in 0..4 {scalar(&mut b,0.);}
    b
}
fn table(angular:bool)->TensorLocalTable {
    let model=TensorTrain::new(vec![TensorCore::new(1,1,2,vec![0.2,0.1]).unwrap(),
        TensorCore::new(1,1,2,vec![1.,-0.2]).unwrap()],vec![0.5;2],vec![0.5;2]).unwrap()
        .with_cube_root_coordinates(0.001).unwrap();
    let table=TensorLocalTable::new(vec![(1,model)]).unwrap();
    if angular {table.with_angular_coefficients(vec![(1,[0.;4])]).unwrap()}else{table}
}
#[test]
fn tensor_binary_matches_explicit_construction() {
    for angular in [false,true] {assert_eq!(TensorLocalTable::from_bytes(&bytes(angular)).unwrap(),table(angular));}
}
#[test]
fn tensor_binary_rejects_truncation_and_invalid_scalars() {
    let source=bytes(false);
    for n in [0,7,15,35,67,source.len()-1] {assert!(TensorLocalTable::from_bytes(&source[..n]).is_err());}
    let mut b=source.clone();b.push(0);assert!(TensorLocalTable::from_bytes(&b).is_err());
    for offset in [0,8,12,16,20,24,68,72,76] {
        let mut b=source.clone();b[offset..offset+4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(TensorLocalTable::from_bytes(&b).is_err(),"offset {offset}");
    }
    for offset in [28,36,52,80,source.len()-8] {
        let mut b=source.clone();b[offset..offset+8].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(TensorLocalTable::from_bytes(&b).is_err(),"nonfinite offset {offset}");
    }
    let mut b=source.clone();let n=b.len();b[n-8..].copy_from_slice(&1.0_f64.to_le_bytes());
    assert!(TensorLocalTable::from_bytes(&b).is_err(),"disabled angular field");
}
