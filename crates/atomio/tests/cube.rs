use atomio::cube::{self, CubeAtom, CubeGrid, CubeScalarField, CubeValueWriter};
use std::io::{self, Write};

fn grid(dims: [usize; 3]) -> CubeGrid {
    CubeGrid {
        origin: [-1.0, 2.0, -3.0],
        axes: [[0.5, 0.1, 0.0], [0.0, 0.6, 0.2], [0.1, 0.0, 0.7]],
        dims,
    }
}

#[test]
fn cube_round_trip_and_streamed_values_match() -> io::Result<()> {
    // scalar cube preserves geometry charges and value order
    {
        let grid = grid([2, 2, 2]);
        let atoms = [CubeAtom {
            atomic_number: 8,
            charge: 6.0,
            position: [0.1, -0.2, 0.3],
        }];
        let values = [1.25, -0.5, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut bytes = Vec::new();
        cube::write_cube(&mut bytes, &atoms, &grid, &values, "density", "Bohr")?;
        let text = std::str::from_utf8(&bytes).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(
            lines[7],
            "    1.250000E0  -5.000000E-1    0.000000E0    2.000000E0    3.000000E0    4.000000E0"
        );
        assert_eq!(lines[8], "    5.000000E0    6.000000E0");
        let parsed = CubeScalarField::read(bytes.as_slice())?;
        assert_eq!(parsed.title, "density");
        assert_eq!(parsed.comment, "Bohr");
        assert_eq!(parsed.grid, grid);
        assert_eq!(parsed.atom_numbers, [8]);
        assert_eq!(parsed.atom_charges, [6.0]);
        assert_eq!(parsed.atom_positions, [[0.1, -0.2, 0.3]]);
        assert_eq!(parsed.values, values);
    }
    // stream and string blocks match across line and field boundaries
    {
        let values = (0..4103).map(|i| i as f64 * 0.25 - 1.0).collect::<Vec<_>>();
        let mut bytes = Vec::new();
        let mut writer = CubeValueWriter::new(&mut bytes, values.len());
        for block in values.chunks(4096) {
            for &value in block {
                writer.push(value)?;
            }
        }
        assert_eq!(writer.count(), values.len());
        writer.finish()?;
        let mut text = String::new();
        for (index, block) in values.chunks(7).enumerate() {
            cube::append_cube_values(&mut text, block.iter().copied(), index * 7, values.len())?;
        }
        assert_eq!(text.as_bytes(), bytes);
        assert_eq!(text.lines().last().unwrap().split_whitespace().count(), 5);
        assert_eq!(
            text.split_whitespace()
                .map(|v| v.parse::<f64>().unwrap())
                .collect::<Vec<_>>(),
            values
        );
    }
    Ok(())
}

#[test]
fn invalid_cubes_and_failing_writers_return_errors() -> io::Result<()> {
    // invalid data and incomplete streams return errors
    {
        let mut bytes = Vec::new();
        assert!(cube::write_cube(
            &mut bytes,
            &[],
            &grid([1; 3]),
            &[f64::NAN],
            "density",
            "Bohr"
        )
        .is_err());
        assert!(bytes.is_empty());
        assert!(cube::write_cube(
            &mut bytes,
            &[],
            &grid([1; 3]),
            &[1.0, 2.0],
            "density",
            "Bohr"
        )
        .is_err());
        assert!(bytes.is_empty());
        assert!(
            cube::write_cube(&mut bytes, &[], &grid([1; 3]), &[1.0], "bad\ntitle", "Bohr").is_err()
        );
        assert!(bytes.is_empty());
        assert!(cube::validate_grid(&grid([usize::MAX, 2, 2])).is_err());
        assert!(cube::validate_grid(&grid([0, 1, 1])).is_err());
        let mut writer = CubeValueWriter::new(&mut bytes, 2);
        writer.push(1.0).unwrap();
        assert!(writer.finish().is_err());
        let mut writer = CubeValueWriter::new(&mut bytes, 1);
        assert!(writer.push(f64::INFINITY).is_err());
        writer.push(1.0).unwrap();
        assert!(writer.push(2.0).is_err());
        let mut text = String::new();
        assert!(cube::append_cube_values(&mut text, [1.0], 1, 1).is_err());
        assert!(cube::append_cube_values(&mut text, [], 2, 1).is_err());
        let negative_axes = b"density\nBohr\n0 0 0 0\n-1 1 0 0\n1 0 1 0\n1 0 0 1\n0\n";
        assert!(CubeScalarField::read(negative_axes.as_slice())
            .unwrap_err()
            .to_string()
            .contains("unsupported angstrom"));
    }
    // value writer batches io and propagates write errors
    {
        #[derive(Default)]
        struct CountingWriter {
            writes: usize,
            bytes: Vec<u8>,
        }
        impl Write for CountingWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.writes += 1;
                self.bytes.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut output = CountingWriter::default();
        let mut writer = CubeValueWriter::new(&mut output, 13);
        for value in 0..13 {
            writer.push(value as f64)?;
        }
        writer.finish()?;
        assert_eq!(output.writes, 3);
        assert_eq!(
            std::str::from_utf8(&output.bytes).unwrap().lines().count(),
            3
        );
        struct FailingWriter;
        impl Write for FailingWriter {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut writer = CubeValueWriter::new(FailingWriter, 1);
        assert_eq!(
            writer.push(1.0).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert!(writer.push(1.0).is_err());
        assert!(writer.finish().is_err());
    }
    Ok(())
}
