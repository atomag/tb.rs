#!/usr/bin/env node

import fs from "node:fs";
import { pathToFileURL } from "node:url";

function numericFields(line, expected, label) {
  const values = line.trim().split(/\s+/).slice(0, expected).map(Number);
  if (values.length !== expected || values.some((value) => !Number.isFinite(value))) {
    throw new Error(`invalid ${label}: ${line}`);
  }
  return values;
}

export function parsePoscar(text) {
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  if (lines.length < 9) {
    throw new Error("POSCAR is too short");
  }

  const comment = lines[0];
  const scale = Number(lines[1]);
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new Error(`unsupported POSCAR scale: ${lines[1]}`);
  }
  const lattice = lines
    .slice(2, 5)
    .map((line, index) =>
      numericFields(line, 3, `lattice vector ${index + 1}`).map(
        (value) => value * scale,
      ),
    );
  const species = lines[5].split(/\s+/);
  const counts = lines[6].split(/\s+/).map(Number);
  if (
    species.length !== counts.length ||
    counts.some((count) => !Number.isInteger(count) || count <= 0)
  ) {
    throw new Error("POSCAR species and counts are inconsistent");
  }

  let modeIndex = 7;
  if (lines[modeIndex].toLowerCase().startsWith("s")) {
    modeIndex += 1;
  }
  if (!lines[modeIndex].toLowerCase().startsWith("d")) {
    throw new Error("only Direct POSCAR coordinates are supported");
  }

  const atomCount = counts.reduce((sum, count) => sum + count, 0);
  const coordinates = lines
    .slice(modeIndex + 1, modeIndex + 1 + atomCount)
    .map((line, index) =>
      numericFields(line, 3, `coordinate ${index + 1}`),
    );
  if (coordinates.length !== atomCount) {
    throw new Error(
      `POSCAR contains ${coordinates.length} coordinates, expected ${atomCount}`,
    );
  }
  return { comment, lattice, species, counts, coordinates };
}

function format(value) {
  const normalized = Math.abs(value) < 5e-16 ? 0 : value;
  return normalized.toFixed(16);
}

export function generatePoscarSupercell(text, replication, comment) {
  if (
    replication.length !== 3 ||
    replication.some((value) => !Number.isInteger(value) || value <= 0)
  ) {
    throw new Error("replication must contain three positive integers");
  }
  const primitive = parsePoscar(text);
  const multiplicity = replication.reduce((product, value) => product * value);
  const lattice = primitive.lattice.map((vector, axis) =>
    vector.map((value) => value * replication[axis]),
  );
  const counts = primitive.counts.map((count) => count * multiplicity);
  const coordinates = [];

  let atomOffset = 0;
  for (const speciesCount of primitive.counts) {
    for (let localAtom = 0; localAtom < speciesCount; localAtom += 1) {
      const coordinate = primitive.coordinates[atomOffset + localAtom];
      for (let ix = 0; ix < replication[0]; ix += 1) {
        for (let iy = 0; iy < replication[1]; iy += 1) {
          for (let iz = 0; iz < replication[2]; iz += 1) {
            coordinates.push([
              (coordinate[0] + ix) / replication[0],
              (coordinate[1] + iy) / replication[1],
              (coordinate[2] + iz) / replication[2],
            ]);
          }
        }
      }
    }
    atomOffset += speciesCount;
  }

  const lines = [
    comment,
    "1.0",
    ...lattice.map((vector) => vector.map(format).join("  ")),
    primitive.species.join(" "),
    counts.join(" "),
    "Direct",
    ...coordinates.map((coordinate) => coordinate.map(format).join("  ")),
  ];
  return `${lines.join("\n")}\n`;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [input, output, nxRaw, nyRaw, nzRaw, ...commentParts] =
    process.argv.slice(2);
  if (!input || !output || !nxRaw || !nyRaw || !nzRaw) {
    throw new Error(
      "usage: generate_poscar_supercell.mjs INPUT OUTPUT NX NY NZ [COMMENT]",
    );
  }
  const replication = [nxRaw, nyRaw, nzRaw].map(Number);
  const source = fs.readFileSync(input, "utf8");
  const defaultComment = `${parsePoscar(source).comment} ${replication.join("x")} supercell`;
  fs.writeFileSync(
    output,
    generatePoscarSupercell(
      source,
      replication,
      commentParts.join(" ") || defaultComment,
    ),
  );
}
