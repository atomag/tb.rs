import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";

import {
  generatePoscarSupercell,
  parsePoscar,
} from "./generate_poscar_supercell.mjs";

const primitive = `AB primitive
1.0
1 0 0
0 2 0
0 0 3
A B
1 1
Direct
0 0 0
0.25 0.5 0.75
`;

test("replicates a direct-coordinate POSCAR without mixing species", () => {
  const generated = generatePoscarSupercell(primitive, [2, 1, 2], "AB 2x1x2");
  const parsed = parsePoscar(generated);

  assert.equal(parsed.comment, "AB 2x1x2");
  assert.deepEqual(parsed.species, ["A", "B"]);
  assert.deepEqual(parsed.counts, [4, 4]);
  assert.deepEqual(parsed.lattice, [
    [2, 0, 0],
    [0, 2, 0],
    [0, 0, 6],
  ]);
  assert.deepEqual(parsed.coordinates.slice(0, 4), [
    [0, 0, 0],
    [0, 0, 0.5],
    [0.5, 0, 0],
    [0.5, 0, 0.5],
  ]);
  assert.deepEqual(parsed.coordinates.slice(4), [
    [0.125, 0.5, 0.375],
    [0.125, 0.5, 0.875],
    [0.625, 0.5, 0.375],
    [0.625, 0.5, 0.875],
  ]);
});

test("can be imported from an eval module without a script argv entry", () => {
  const result = spawnSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      'await import("./scripts/generate_poscar_supercell.mjs")',
    ],
    { encoding: "utf8" },
  );
  assert.equal(result.status, 0, result.stderr);
});
