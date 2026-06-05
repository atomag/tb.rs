use std::env;
use std::path::Path;

use mctc::io::{read_structure, CoordinateUnit, FileType};
use tblite::calculator::Calculator;
use tblite::properties::{
    PropertyRequest, PropertyResult, TransitionResponseMethod, TransitionResponseRequest,
};
use tblite::xtb::XtbCalculator;

fn main() {
    let mut args = env::args().skip(1);
    let input = args.next().expect("usage: stda_response_probe <input>");
    let mut charge = 0;
    let mut unpaired = 0usize;
    let mut nstates = 64usize;
    let mut frequencies = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--charge" => charge = args.next().expect("--charge value").parse().unwrap(),
            "--unpaired" => unpaired = args.next().expect("--unpaired value").parse().unwrap(),
            "--states" => nstates = args.next().expect("--states value").parse().unwrap(),
            "--freq" => frequencies.push(args.next().expect("--freq value").parse().unwrap()),
            other => panic!("unknown argument {other}"),
        }
    }
    if frequencies.is_empty() {
        frequencies.extend([0.0, 0.650_153_160, 1.165_265_08]);
    }

    let path = Path::new(&input);
    let format = if path.file_name().is_some_and(|name| name == "coord") {
        Some(FileType::Turbomole)
    } else {
        None
    };
    let units = match format.or_else(|| FileType::from_path(path).ok()) {
        Some(FileType::Turbomole) => CoordinateUnit::Bohr,
        _ => CoordinateUnit::Angstrom,
    };
    let mut structure = read_structure(path, format, units).unwrap();
    structure.total_charge = charge as f64;
    structure.num_unpaired = unpaired;

    let calculator = XtbCalculator::new_gfn2(&structure).unwrap();
    let result = calculator
        .compute_property(
            &structure,
            PropertyRequest::TransitionResponse(TransitionResponseRequest {
                method: TransitionResponseMethod::StdaXtbLinearResponse,
                nstates,
                frequencies_ev: frequencies,
            }),
        )
        .unwrap();

    let PropertyResult::TransitionResponse(response) = result else {
        panic!("expected transition response");
    };

    println!("method {:?}", response.method);
    println!("nstates {}", response.nstates);
    for tensor in response.tensors_au {
        println!(
            "frequency_ev {:.12} isotropic_au {:.12} max_asymmetry_au {:.12}",
            tensor.frequency_ev, tensor.isotropic_au, tensor.max_asymmetry_au
        );
        for row in tensor.tensor_au {
            println!("{:.12} {:.12} {:.12}", row[0], row[1], row[2]);
        }
    }
}
