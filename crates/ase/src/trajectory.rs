use crate::dynamics::MdFrame;
use crate::Result;
use mctc::env::Real;
use std::io::{BufWriter, Write};
use std::path::Path;

const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;

pub trait TrajectoryWriter {
    fn write_frame(&mut self, frame: &MdFrame) -> Result<()>;
}

pub struct XyzTrajectory {
    writer: BufWriter<std::fs::File>,
}

impl XyzTrajectory {
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let file = std::fs::File::create(path)?;
        Ok(Self {
            writer: BufWriter::new(file),
        })
    }
}

impl TrajectoryWriter for &mut XyzTrajectory {
    fn write_frame(&mut self, frame: &MdFrame) -> Result<()> {
        let structure = frame.atoms.structure();
        writeln!(self.writer, "{}", structure.natoms)?;
        writeln!(
            self.writer,
            "tb.rs ASE step={} t={} fs E={:+.10} Ha E_kin={:+.10} Ha",
            frame.step, frame.time_fs, frame.potential_energy, frame.kinetic_energy
        )?;
        for (element, position) in structure.elements.iter().zip(structure.positions.iter()) {
            writeln!(
                self.writer,
                "{:<2} {:>20.12} {:>20.12} {:>20.12}",
                element.symbol(),
                position.x * BOHR_TO_ANGSTROM,
                position.y * BOHR_TO_ANGSTROM,
                position.z * BOHR_TO_ANGSTROM
            )?;
        }
        self.writer.flush()?;
        Ok(())
    }
}
