//! Versioned physical tensor data loading for explicit research tests.
use std::sync::Arc;
use serde_json::Value;
use tb::xtb::revgxtb::{TensorCore,TensorTrain,TensorLocalTable};
pub fn root()->std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/revgxtb-r4-20261015")
}
pub fn model(v:&Value)->TensorTrain {
    let cores=v["cores"].as_array().unwrap().iter().map(|c|TensorCore::new(
        c["left"].as_u64().unwrap() as usize,c["right"].as_u64().unwrap() as usize,
        c["order"].as_u64().unwrap() as usize,
        c["coefficients"].as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect()).unwrap()).collect();
    let floats=|name:&str|v[name].as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect();
    let m=TensorTrain::new(cores,floats("centers"),floats("scales")).unwrap();
    match v["cube_root_shift"].as_f64() {Some(s)=>m.with_cube_root_coordinates(s).unwrap(),None=>m}
}
pub fn records()->Vec<Value> {
    let index:Value=serde_json::from_slice(&std::fs::read(root().join("model-index.json")).unwrap()).unwrap();
    assert_eq!(index["schema"],1);
    index["files"].as_array().unwrap().iter().map(|p|{
        let name=p.as_str().unwrap();assert!(!name.contains('/') && !name.contains(".."));
        serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
    }).collect()
}
pub fn table_with_angular(angular:bool)->Arc<TensorLocalTable> {
    if std::env::var_os("REV_TENSOR_BINARY").is_some() {
        let filename=if angular{"tensor-atomic-angular.bin"}else{"tensor-atomic.bin"};
        return Arc::new(TensorLocalTable::from_bytes(&std::fs::read(root().join(filename)).unwrap()).unwrap());
    }
    let rows=records();
    let mut table=TensorLocalTable::new(rows.iter().map(|v|
        (v["z"].as_u64().unwrap() as usize,model(&v["model"]))).collect()).unwrap();
    if angular {
        let entries=rows.iter().map(|v|{
            let z=v["z"].as_u64().unwrap() as usize;
            let r:Value=serde_json::from_slice(&std::fs::read(root().join(format!("angular-{z}.json"))).unwrap()).unwrap();
            assert_eq!(r["z"],z);assert_eq!(r["curvatures_Ha"].as_array().unwrap().len(),4);
            (z,std::array::from_fn(|i|r["curvatures_Ha"][i].as_f64().unwrap()))
        }).collect();
        table=table.with_angular_coefficients(entries).unwrap();
    }
    Arc::new(table)
}
