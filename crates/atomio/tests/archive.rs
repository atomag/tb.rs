use atomio::{archive, input::JobInput, Structure};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNT: AtomicUsize = AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "atomio-{}-{}.h5",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        )))
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn molecule() -> Structure {
    Structure {
        atomic_numbers: vec![1, 1],
        positions: vec![[0.; 3], [1.4, 0., 0.]],
        cell: None,
        periodic: [false; 3],
        charge: 0.,
        unpaired: 0,
    }
}
fn wavefunction() -> Vec<u8> {
    let mut backend = atomio::hdf5::FileBuilder::new();
    backend
        .create_dataset("mol")
        .with_vlen_strings(&["molecule"])
        .with_shape(&[]);
    let mut scf = backend.create_group("scf");
    scf.create_dataset("e_tot")
        .with_f64_data(&[-1.])
        .with_shape(&[]);
    backend.add_group(scf.finish());
    backend.finish().unwrap()
}

fn archive<'a>(structure: &'a Structure, wavefunction: &'a [u8]) -> archive::Archive<'a> {
    archive::Archive {
        structure,
        atoms_snapshot: Some(b"snapshot"),
        wavefunction,
        results: None,
        status: None,
    }
}

#[test]
fn archive_round_trips_wavefunction_and_structure_only_states() {
    // preserves the engine wavefunction
    {
        let fixture = Fixture::new();
        let structure = molecule();
        let wavefunction = wavefunction();
        archive::write(fixture.path(), &archive(&structure, &wavefunction)).unwrap();
        let file = atomio::hdf5::File::open(fixture.path()).unwrap();
        assert_eq!(
            file.dataset("scf/e_tot").unwrap().read_f64().unwrap(),
            [-1.]
        );
        let loaded = archive::read(fixture.path()).unwrap();
        assert_eq!(loaded.structure, molecule());
        assert_eq!(
            loaded.atoms_snapshot.as_deref(),
            Some(b"snapshot".as_slice())
        );
        assert!(loaded.wavefunction.starts_with(b"\x89HDF\r\n\x1a\n"));
        archive::write(
            fixture.path(),
            &archive(&loaded.structure, &loaded.wavefunction),
        )
        .unwrap();
        assert_eq!(archive::read(fixture.path()).unwrap().structure, molecule());
    }
    // structure only archive has no wavefunction
    {
        let fixture = Fixture::new();
        let structure = molecule();
        archive::write(fixture.path(), &archive(&structure, &[])).unwrap();
        assert!(archive::read(fixture.path())
            .unwrap()
            .wavefunction
            .is_empty());
    }
    // non hdf5 wavefunction is rejected
    {
        let fixture = Fixture::new();
        let structure = molecule();
        assert!(archive::write(fixture.path(), &archive(&structure, b"native-state")).is_err());
    }
}

#[test]
fn unconverged_or_failed_updates_preserve_the_archive() {
    // unconverged state cannot publish results
    {
        let fixture = Fixture::new();
        let structure = molecule();
        let wavefunction = wavefunction();
        let status = Some(archive::ElectronicStatus {
            converged: false,
            cycles: 1,
        });
        let mut results = atomio::results::Results::new();
        let unconverged = archive::Archive {
            results: Some(&results),
            status,
            ..archive(&structure, &wavefunction)
        };
        archive::write(fixture.path(), &unconverged).unwrap();
        let before = std::fs::read(fixture.path()).unwrap();
        let file = atomio::hdf5::File::open_streaming(fixture.path()).unwrap();
        assert_eq!(
            file.dataset("atomli/electronic_state/converged")
                .unwrap()
                .read_u8()
                .unwrap(),
            [0]
        );
        assert_eq!(
            file.dataset("atomli/electronic_state/cycles")
                .unwrap()
                .read_u64()
                .unwrap(),
            [1]
        );
        drop(file);
        results.insert(
            "energy".into(),
            atomio::results::Array {
                shape: vec![],
                values: vec![-1.],
                method: "calculator".into(),
            },
        );
        let publishing = archive::Archive {
            results: Some(&results),
            status,
            ..archive(&structure, &wavefunction)
        };
        assert!(archive::write(fixture.path(), &publishing).is_err());
        assert_eq!(std::fs::read(fixture.path()).unwrap(), before);
    }
    // failed update preserves file
    {
        let fixture = Fixture::new();
        let structure = molecule();
        archive::write(fixture.path(), &archive(&structure, &[])).unwrap();
        let before = std::fs::read(fixture.path()).unwrap();
        assert!(archive::atomic_update(fixture.path(), |temp| {
            std::fs::write(temp, b"incomplete")?;
            Err(std::io::Error::other("test failure").into())
        })
        .is_err());
        assert_eq!(std::fs::read(fixture.path()).unwrap(), before);
    }
}

const INPUT: &str = r#"
version = 1
task = "singlepoint"
[geometry]
file = "water.xyz"
charge = 0
multiplicity = 1
[calculator]
engine = "tb"
method = "gfn2"
[output]
file = "water.h5"
[output.density]
shape = [8, 9, 10]
"#;

#[test]
fn job_input_resolves_paths_and_rejects_invalid() {
    // input paths and units
    {
        let input = JobInput::from_toml(INPUT, Path::new("/jobs")).unwrap();
        assert_eq!(input.geometry.file, Path::new("/jobs/water.xyz"));
        assert_eq!(input.output.file, Path::new("/jobs/water.h5"));
        assert_eq!(input.output.density.unwrap().margin, 3.);
    }
    // input rejects invalid
    {
        for (old, new) in [
            ("version = 1", "version = 2"),
            ("multiplicity = 1", "multiplicity = 0"),
            ("water.h5", "water.cube"),
            ("[8, 9, 10]", "[0, 9, 10]"),
            ("charge = 0", "charge = 0\nunknown = true"),
            ("engine = \"tb\"", "engine = \"other\""),
        ] {
            assert!(
                JobInput::from_toml(&INPUT.replace(old, new), Path::new("/jobs")).is_err(),
                "{new}"
            );
        }
    }
}

#[test]
fn orbital_axes_and_values() {
    use atomio::electronic::{write_orbitals, Orbitals, Values};
    let mut file = atomio::hdf5::FileBuilder::new();
    let mut scf = file.create_group("scf");
    let valid = Orbitals {
        total_energy: Some(-1.),
        orbital_shape: &[2, 2],
        coefficient_shape: &[2, 3, 2],
        energies: Values::Real(&[-1., 1., -0.5, 1.5]),
        occupations: Values::Real(&[1., 0., 1., 0.]),
        coefficients: Values::Real(&[0.; 12]),
    };
    write_orbitals(&mut scf, valid).unwrap();
    file.add_group(scf.finish());
    let loaded = atomio::hdf5::File::from_bytes(file.finish().unwrap()).unwrap();
    assert_eq!(
        loaded.dataset("scf/mo_coeff").unwrap().shape().unwrap(),
        [2, 3, 2]
    );
    for (shape, energy) in [([2, 2, 3], -1.), ([2, 3, 2], f64::NAN)] {
        let mut group = atomio::hdf5::FileBuilder::new().create_group("scf");
        assert!(write_orbitals(
            &mut group,
            Orbitals {
                total_energy: Some(energy),
                orbital_shape: &[2, 2],
                coefficient_shape: &shape,
                energies: Values::Real(&[-1.; 4]),
                occupations: Values::Real(&[1.; 4]),
                coefficients: Values::Real(&[0.; 12]),
            }
        )
        .is_err());
    }
}
