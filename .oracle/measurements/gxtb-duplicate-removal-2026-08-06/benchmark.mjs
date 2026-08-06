#!/usr/bin/env node

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { spawnSync } from "node:child_process";

const worktree = process.cwd();
const fixtureRoot = "/Users/boyu/code/ctb.rs";
const outputDirectory = path.join(
  worktree,
  ".oracle/measurements/gxtb-duplicate-removal-2026-08-06",
);
const workDirectory = fs.mkdtempSync(
  path.join(os.tmpdir(), "gxtb-duplicate-removal-"),
);
const repetitions = Number(process.env.GXTB_BENCH_REPETITIONS ?? "3");
const threads = 4;
const implementations = [
  {
    id: "baseline",
    binary: path.join(fixtureRoot, "target/release-lto/tb"),
  },
  {
    id: "candidate",
    binary: path.join(worktree, "target/release-lto/tb"),
  },
];
const cases = [
  {
    id: "caffeine12_288",
    atoms: 288,
    kind: "molecular",
    geometry: path.join(fixtureRoot, "bench_data/caffeine12_dense.xyz"),
    timeoutMs: 180_000,
  },
  {
    id: "eugenol_cluster_384",
    atoms: 384,
    kind: "molecular",
    geometry: path.join(fixtureRoot, "ref/ptb/systems/eugenol_cluster.xyz"),
    timeoutMs: 180_000,
  },
  {
    id: "rho2_rutile_1x1x2",
    atoms: 6,
    kind: "periodic",
    geometry: path.join(
      fixtureRoot,
      ".oracle/measurements/rho2-pbc-2026-08-06/RhO2_rutile_1x1x2.poscar",
    ),
    timeoutMs: 30_000,
  },
];

if (!Number.isInteger(repetitions) || repetitions < 1) {
  throw new Error("GXTB_BENCH_REPETITIONS must be a positive integer");
}
for (const implementation of implementations) {
  if (!fs.existsSync(implementation.binary)) {
    throw new Error(`missing binary: ${implementation.binary}`);
  }
}
for (const fixture of cases) {
  if (!fs.existsSync(fixture.geometry)) {
    throw new Error(`missing fixture: ${fixture.geometry}`);
  }
}

function sha256(file) {
  return crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
}

function median(values) {
  const ordered = [...values].sort((left, right) => left - right);
  const midpoint = Math.floor(ordered.length / 2);
  return ordered.length % 2
    ? ordered[midpoint]
    : 0.5 * (ordered[midpoint - 1] + ordered[midpoint]);
}

function summarize(values) {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return {
    minimum: Math.min(...values),
    median: median(values),
    mean,
    maximum: Math.max(...values),
  };
}

function parseRssBytes(text) {
  const match = text.match(/^\s*(\d+)\s+maximum resident set size\s*$/m);
  return match ? Number(match[1]) : null;
}

function parseStdout(text) {
  const energy = text.match(/Total Energy:\s+([-+0-9.eE]+)\s+Ha/);
  const gradient = text.match(
    /Gradient norm:\s+([-+0-9.eE]+)\s+\(Hartree\/bohr\)/,
  );
  const iterations = text.match(/Iterations:\s+(\d+)/);
  return {
    converged: text.includes("Converged: true"),
    energyHartree: energy ? Number(energy[1]) : null,
    gradientNormHartreePerBohr: gradient ? Number(gradient[1]) : null,
    iterations: iterations ? Number(iterations[1]) : null,
  };
}

function parseTaggedValues(file) {
  const text = fs.readFileSync(file, "utf8");
  const lines = text.split(/\r?\n/);
  const valuesAfter = (label, count) => {
    const start = lines.findIndex((line) => line.startsWith(label));
    if (start < 0) {
      return null;
    }
    return lines
      .slice(start + 1, start + 1 + count)
      .map((line) => Number(line.trim()));
  };
  const gradientHeader = lines.find((line) => line.startsWith("gradient"));
  const gradientShape = gradientHeader?.match(/:(\d+),(\d+)\s*$/);
  const gradientCount = gradientShape
    ? Number(gradientShape[1]) * Number(gradientShape[2])
    : 0;
  return {
    energy: valuesAfter("energy", 1)?.[0] ?? null,
    gradient: gradientCount ? valuesAfter("gradient", gradientCount) : null,
    virial: valuesAfter("virial", 9),
  };
}

function runCase(implementation, fixture, measured, repetition) {
  const tag = path.join(
    workDirectory,
    `${fixture.id}-${implementation.id}-${measured ? repetition : "warmup"}.tag`,
  );
  const started = performance.now();
  const result = spawnSync(
    "/usr/bin/time",
    [
      "-l",
      implementation.binary,
      "run",
      "-m",
      "gxtb",
      "--grad",
      tag,
      fixture.geometry,
    ],
    {
      cwd: workDirectory,
      env: {
        ...process.env,
        TB_THREADS: String(threads),
        OMP_NUM_THREADS: String(threads),
        OPENBLAS_NUM_THREADS: String(threads),
        GOTO_NUM_THREADS: String(threads),
        VECLIB_MAXIMUM_THREADS: String(threads),
      },
      encoding: "utf8",
      maxBuffer: 128 * 1024 * 1024,
      timeout: fixture.timeoutMs,
      killSignal: "SIGKILL",
    },
  );
  const wallSeconds = (performance.now() - started) / 1000;
  const combined = `${result.stdout ?? ""}\n${result.stderr ?? ""}`;
  const parsed = parseStdout(combined);
  const tagged = result.status === 0 && fs.existsSync(tag) ? parseTaggedValues(tag) : null;
  const completed =
    result.status === 0 &&
    parsed.converged &&
    parsed.energyHartree != null &&
    parsed.gradientNormHartreePerBohr != null &&
    tagged?.gradient != null;
  return {
    fixture: fixture.id,
    implementation: implementation.id,
    measured,
    repetition,
    completed,
    status: result.status,
    signal: result.signal,
    wallSeconds,
    peakRssBytes: parseRssBytes(combined),
    ...parsed,
    tagged,
    diagnosticTail: completed ? null : combined.slice(-4096),
  };
}

function relativeScalar(left, right) {
  return Math.abs(left - right) / Math.max(Math.abs(left), Number.MIN_VALUE);
}

function relativeVector(left, right) {
  const difference = Math.sqrt(
    left.reduce((sum, value, index) => sum + (value - right[index]) ** 2, 0),
  );
  const scale = Math.sqrt(left.reduce((sum, value) => sum + value ** 2, 0));
  return difference / Math.max(scale, Number.MIN_VALUE);
}

const raw = [];
for (const fixture of cases) {
  for (const implementation of implementations) {
    const warmup = runCase(implementation, fixture, false, 0);
    raw.push(warmup);
    if (!warmup.completed) {
      throw new Error(
        `${fixture.id} ${implementation.id} warmup failed: ${warmup.diagnosticTail}`,
      );
    }
  }
  for (let repetition = 1; repetition <= repetitions; repetition += 1) {
    const order = repetition % 2 ? implementations : [...implementations].reverse();
    for (const implementation of order) {
      const sample = runCase(implementation, fixture, true, repetition);
      raw.push(sample);
      if (!sample.completed) {
        throw new Error(
          `${fixture.id} ${implementation.id} repetition ${repetition} failed: ${sample.diagnosticTail}`,
        );
      }
    }
  }
}

const summary = {};
for (const fixture of cases) {
  const byImplementation = {};
  for (const implementation of implementations) {
    const samples = raw.filter(
      (sample) =>
        sample.fixture === fixture.id &&
        sample.implementation === implementation.id &&
        sample.measured,
    );
    byImplementation[implementation.id] = {
      samples: samples.length,
      wallSeconds: summarize(samples.map((sample) => sample.wallSeconds)),
      peakRssMiB: summarize(
        samples.map((sample) => sample.peakRssBytes / 1024 / 1024),
      ),
      energyHartree: samples[0].energyHartree,
      gradientNormHartreePerBohr: samples[0].gradientNormHartreePerBohr,
      iterations: samples[0].iterations,
      tagged: samples[0].tagged,
    };
  }
  const baseline = byImplementation.baseline;
  const candidate = byImplementation.candidate;
  summary[fixture.id] = {
    kind: fixture.kind,
    atoms: fixture.atoms,
    baseline,
    candidate,
    change: {
      wallReduction:
        1 - candidate.wallSeconds.median / baseline.wallSeconds.median,
      rssReduction:
        1 - candidate.peakRssMiB.median / baseline.peakRssMiB.median,
      energyRelative: relativeScalar(
        baseline.energyHartree,
        candidate.energyHartree,
      ),
      gradientRelativeFrobenius: relativeVector(
        baseline.tagged.gradient,
        candidate.tagged.gradient,
      ),
      virialRelativeFrobenius:
        baseline.tagged.virial && candidate.tagged.virial
          ? relativeVector(baseline.tagged.virial, candidate.tagged.virial)
          : null,
      iterationDelta: candidate.iterations - baseline.iterations,
    },
  };
}

const output = {
  generatedAt: new Date().toISOString(),
  host: "Apple silicon macOS",
  workload: "g-xTB energy plus analytical gradient",
  threads,
  repetitions,
  warmupsPerImplementationAndFixture: 1,
  timingScope: "end-to-end native process wall time",
  rssDefinition: "macOS /usr/bin/time -l maximum resident set size",
  parameterChanges: "none",
  profile: {
    name: "release-lto",
    optLevel: 3,
    lto: "fat",
    codegenUnits: 1,
    panic: "abort",
  },
  implementations: Object.fromEntries(
    implementations.map((implementation) => [
      implementation.id,
      {
        binary: implementation.binary,
        sha256: sha256(implementation.binary),
      },
    ]),
  ),
  cases,
  summary,
  raw,
};

fs.mkdirSync(outputDirectory, { recursive: true });
fs.writeFileSync(
  path.join(outputDirectory, "results.json"),
  `${JSON.stringify(output, null, 2)}\n`,
);
fs.rmSync(workDirectory, { recursive: true });
console.log(JSON.stringify(summary, null, 2));
