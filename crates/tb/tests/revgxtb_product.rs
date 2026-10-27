//! Independent Libcint replay, variational derivatives and strict domain gates.
use mctc::io::{Element,Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{Value,json};
use tb::xtb::qvszp::gxtb_qvszp_basis_table;
use tb::xtb::revgxtb::{ProductTable,ProductCompletion};
fn root()->std::path::PathBuf {std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/revgxtb-native-20261014")}
fn table()->ProductTable {ProductTable::from_bytes(&std::fs::read(root().join("product-operators.bin")).unwrap()).unwrap()}
fn element(z:u64)->Element {match z {1=>Element::H,3=>Element::Lithium,6=>Element::C,8=>Element::O,_=>panic!("test element")}}
fn matrix(v:&Value)->Array2<f64> {let n=v.as_array().unwrap().len();Array2::from_shape_fn((n,n),|(i,j)|v[i][j].as_f64().unwrap())}
fn setup(row:&Value,t:&ProductTable)->(ProductCompletion,Vec<Array2<f64>>) {
    let elements=row["atomic_numbers"].as_array().unwrap().iter().map(|z|element(z.as_u64().unwrap())).collect();
    let positions=row["positions_Bohr"].as_array().unwrap().iter().map(|r|Point3::new(r[0].as_f64().unwrap(),r[1].as_f64().unwrap(),r[2].as_f64().unwrap())).collect();
    let s=Structure::new(elements,positions).unwrap();
    let q:Vec<_>=row["qeff"].as_array().unwrap().iter().map(|v|v.as_f64().unwrap()).collect();
    let b=gxtb_qvszp_basis_table().gxtb_descriptor_basis_set(&s,&q).unwrap();
    let kernel=ProductCompletion::prepare(t,&s,&b,&q).unwrap();
    let p=row["density"].as_array().unwrap().iter().map(matrix).collect();(kernel,p)
}
fn cases()->Value {serde_json::from_slice(&std::fs::read(root().join("product-oracles.json")).unwrap()).unwrap()}
#[test]
fn direct_libcint_product_replay() {
    let t=table();let cases=cases();let mut ee=0.0_f64;let mut ff=0.0_f64;
    for row in cases["cases"].as_array().unwrap() {
        let (k,p)=setup(row,&t);assert!(k.pair_count()>0);
        let mut f=vec![Array2::zeros(p[0].dim());p.len()];k.add_fock(&p,&mut f).unwrap();
        ee=ee.max((k.energy(&p).unwrap()-row["energy_Ha"].as_f64().unwrap()).abs());
        for (i,f) in f.iter().enumerate() {let expected=matrix(&row["fock"][i]);
            ff=ff.max(f.iter().zip(expected.iter()).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max));}
    }
    println!("REV_PRODUCT_REPLAY {}",json!({"energy_error_Ha":ee,"fock_error_Ha":ff}));
    assert!(ee<2e-9,"energy {ee:e}");assert!(ff<3e-9,"Fock {ff:e}");
}
#[test]
fn product_derivatives_and_one_electron_cancellation() {
    let t=table();let rows=cases();
    for row in rows["cases"].as_array().unwrap().iter().step_by(3) {
        let (k,p)=setup(row,&t);let n=p[0].nrows();
        let dp:Vec<_>=(0..p.len()).map(|sp|Array2::from_shape_fn((n,n),|(i,j)|0.07*((i+j+sp+1)as f64).sin())).collect();
        let mut f=vec![Array2::zeros((n,n));p.len()];let mut df=f.clone();
        k.add_fock(&p,&mut f).unwrap();k.add_response(&dp,&mut df).unwrap();
        let h=1e-4;let plus:Vec<_>=p.iter().zip(&dp).map(|(p,d)|p+&(d*h)).collect();
        let minus:Vec<_>=p.iter().zip(&dp).map(|(p,d)|p-&(d*h)).collect();
        let fd=(k.energy(&plus).unwrap()-k.energy(&minus).unwrap())/(2.*h);
        let first:f64=f.iter().zip(&dp).map(|(f,d)|f.iter().zip(d).map(|(a,b)|a*b).sum::<f64>()).sum();
        assert!((fd-first).abs()<2e-11);
        let mut fp=f.clone();for f in &mut fp {f.fill(0.);}
        let mut fm=fp.clone();k.add_fock(&plus,&mut fp).unwrap();k.add_fock(&minus,&mut fm).unwrap();
        for ((a,b),c) in fp.iter().zip(&fm).zip(&df) {
            assert!(a.iter().zip(b).zip(c).all(|((a,b),c)|((a-b)/(2.*h)-c).abs()<2e-11));
        }
        let orbital:Vec<_>=(0..n).map(|i|0.3*((i+1)as f64).cos()).collect();
        let one=vec![Array2::from_shape_fn((n,n),|(i,j)|orbital[i]*orbital[j]),Array2::zeros((n,n))];
        assert!(k.energy(&p).unwrap().abs()>1e-6,"nonvacuous product probe");
        assert!(k.energy(&one).unwrap().abs()<2e-13);
    }
}
#[test]
fn product_table_and_density_reject_invalid_inputs() {
    let bytes=std::fs::read(root().join("product-operators.bin")).unwrap();
    for end in [0,7,16,39,bytes.len()-1] {assert!(ProductTable::from_bytes(&bytes[..end]).is_err());}
    let mut bad=bytes.clone();bad[0]=0;assert!(ProductTable::from_bytes(&bad).is_err());
    let mut bad=bytes.clone();bad.extend([0]);assert!(ProductTable::from_bytes(&bad).is_err());
    let mut bad=bytes.clone();bad[16..24].copy_from_slice(&f64::NAN.to_le_bytes());assert!(ProductTable::from_bytes(&bad).is_err());
    let t=table();
    use sha2::{Digest,Sha256};
    let expected:[u8;32]=Sha256::digest(&bytes).into();assert_eq!(t.digest(),expected);
    let owned=ProductTable::from_vec(bytes.clone()).unwrap();assert_eq!(t.digest(),owned.digest());
    let mut bad=bytes.clone();let end=bad.len();bad[end-8..].copy_from_slice(&f64::INFINITY.to_le_bytes());
    assert!(ProductTable::from_vec(bad).is_err());
    assert!(t.angular_gram(1,3,0.,0.,0.4).is_err());assert!(t.angular_gram(3,1,0.,0.,3.).is_err());
    assert!(t.angular_gram(1,7,0.,0.,3.).is_err());assert_eq!(t.angular_gram(1,3,0.,0.,1000.).unwrap(),([[0.;4];4],0.));
    let rows=cases();let (k,mut p)=setup(&rows["cases"][0],&t);p[0][[0,1]]+=0.1;assert!(k.energy(&p).is_err());
    p[0][[0,1]]=f64::NAN;assert!(k.energy(&p).is_err());
}
