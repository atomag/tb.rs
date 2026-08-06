#!/usr/bin/env node

import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { performance } from "node:perf_hooks";
import { pathToFileURL } from "node:url";

const root = path.resolve(import.meta.dirname, "..");
const binary =
  process.env.TB_EXPERIMENT_BINARY ||
  path.join(root, "target/release/tb");
const outputRoot = path.join(
  root,
  ".oracle/experiments/pbc-approx-2026-08-06",
);
const diagnosticEnv = "TB_DIAG_GXTB_PBC_TRANSLATION_BLOCKS";
const disableEnv = "TB_DISABLE_GXTB_PBC_TRANSLATION_BLOCKS";
const acceptanceThreshold = 1e-3;

const cases = [
  {
    name: "tio2_4x4x2",
    geometry: "bench_data/pbc_supercells/TiO2_4x4x2.poscar",
  },
  ...["2x1x1", "1x2x1", "1x1x2", "2x2x1", "2x1x2", "1x2x2", "2x2x2"].map(
    (shape) => ({
      name: `fe3o4_${shape}`,
      geometry: `bench_data/pbc_supercells/Fe3O4_${shape}.poscar`,
    }),
  ),
  ...["2x1x1", "1x2x1", "1x1x2", "2x2x1", "2x1x2", "1x2x2", "2x2x2"].map(
    (shape) => ({
      name: `lacl3_${shape}`,
      geometry: `bench_data/pbc_supercells/LaCl3_${shape}.poscar`,
    }),
  ),
  ...["Ce2O3_a_type", "CeCl3", "MnO2", "NaCoO2", "TiO2"].flatMap(
    (material) =>
      ["2x1x1", "1x2x1", "1x1x2"].map((shape) => ({
        name: `${material.toLowerCase()}_${shape}`,
        geometry: `bench_data/pbc_supercells/${material}_${shape}.poscar`,
      })),
  ),
  ...["H2O", "NaCl", "SiH4"].flatMap((material) =>
    ["2x1x1", "1x2x1", "1x1x2"].map((shape) => ({
      name: `${material.toLowerCase()}_skewed_${shape}`,
      geometry: `bench_data/pbc_supercells/${material}_skewed_${shape}.poscar`,
    })),
  ),
  ...["CeCl3", "LuF3", "I2", "XeF2"].flatMap((material) =>
    ["2x1x1", "1x2x1", "1x1x2"].map((shape) => ({
      name: `${material.toLowerCase()}_molecular_${shape}`,
      geometry: `bench_data/pbc_supercells/${material}_molecular_${shape}.poscar`,
    })),
  ),
];

const accuracyCases = [
  {
    name: "cecl3_molecular_1x2x1",
    geometry: "bench_data/pbc_supercells/CeCl3_molecular_1x2x1.poscar",
  },
  {
    name: "luf3_molecular_2x1x1",
    geometry: "bench_data/pbc_supercells/LuF3_molecular_2x1x1.poscar",
  },
  {
    name: "luf3_molecular_1x2x1",
    geometry: "bench_data/pbc_supercells/LuF3_molecular_1x2x1.poscar",
  },
  {
    name: "luf3_molecular_1x1x2",
    geometry: "bench_data/pbc_supercells/LuF3_molecular_1x1x2.poscar",
  },
  {
    name: "xef2_molecular_1x2x1",
    geometry: "bench_data/pbc_supercells/XeF2_molecular_1x2x1.poscar",
  },
  {
    name: "xef2_molecular_1x1x2",
    geometry: "bench_data/pbc_supercells/XeF2_molecular_1x1x2.poscar",
  },
];

function lastNumber(text, name) {
  const matches = [
    ...text.matchAll(new RegExp(`${name}=([-+0-9.eE]+)`, "g")),
  ];
  return matches.length ? Number(matches.at(-1)[1]) : null;
}

function lastInteger(text, name) {
  const value = lastNumber(text, name);
  return Number.isInteger(value) ? value : null;
}

export function parseCandidateLog(text, returncode = 0) {
  const exactPolicy = text.includes(
    "policy=maximal_roundoff_overlap_subgroup",
  );
  const approximatePolicy = text.includes(
    "policy=minimum_overlap_commutator_approximate_involution",
  );
  const summaryExists = text.includes("DBG_GXTB_PBC_TRANSLATION_SUMMARY");
  const etaS = lastNumber(text, "eta_s");
  const maxEtaF = lastNumber(text, "max_eta_f");
  const roundoffGate = lastNumber(text, "roundoff_gate");
  const energyMatch = [
    ...text.matchAll(/Total Energy:\s+([-+0-9.eE]+)\s+Ha/g),
  ].at(-1);
  const convergenceMatch = [
    ...text.matchAll(/Converged:\s+(true|false)/g),
  ].at(-1);
  const iterationsMatch = [...text.matchAll(/Iterations:\s+(\d+)/g)].at(-1);
  const translationOrder =
    lastInteger(text, "selected_translation_order") ??
    lastInteger(text, "selected_order");

  let classification;
  if (
    text.includes("requires a nontrivial internal pure-translation group") ||
    text.includes("two-torsion subgroup is trivial") ||
    text.includes("AO action is not free")
  ) {
    classification = "ineligible";
  } else if (returncode !== 0 || !summaryExists) {
    classification = "failed";
  } else if (
    approximatePolicy ||
    (roundoffGate != null &&
      ((etaS != null && etaS > roundoffGate) ||
        (maxEtaF != null && maxEtaF > roundoffGate)))
  ) {
    classification = "reynolds_projected";
  } else if (exactPolicy) {
    classification = "roundoff_exact";
  } else {
    classification = "failed";
  }

  return {
    classification,
    returncode,
    converged: convergenceMatch?.[1] === "true",
    energyHartree: energyMatch ? Number(energyMatch[1]) : null,
    iterations: iterationsMatch ? Number(iterationsMatch[1]) : null,
    translationOrder,
    availableTwoTorsionOrder: lastInteger(
      text,
      "available_two_torsion_order",
    ),
    etaS,
    maxEtaF,
    roundoffGate,
    constrainedCycles: lastInteger(text, "constrained_cycles"),
    canonicalValidationCycles: lastInteger(
      text,
      "canonical_validation_cycles",
    ),
    roundoffExactSpinSolves: lastInteger(
      text,
      "roundoff_exact_spin_solves",
    ),
    noSilentFallback: text.includes("no_silent_fallback=true"),
  };
}

function taggedSection(text, name) {
  const lines = text.split(/\r?\n/);
  const headerIndex = lines.findIndex((line) =>
    line.trimStart().startsWith(`${name} `),
  );
  if (headerIndex < 0) {
    throw new Error(`tagged output is missing ${name}`);
  }
  const header = lines[headerIndex].trim();
  const dimensions = header
    .split(":")
    .slice(3)
    .join(":")
    .split(",")
    .filter(Boolean)
    .map(Number);
  const valueCount = dimensions.length
    ? dimensions.reduce((product, value) => product * value, 1)
    : 1;
  const values = lines
    .slice(headerIndex + 1, headerIndex + 1 + valueCount)
    .map((line) => Number(line.trim()));
  if (
    values.length !== valueCount ||
    values.some((value) => !Number.isFinite(value))
  ) {
    throw new Error(`tagged output has invalid ${name} values`);
  }
  return values;
}

export function parseTaggedResults(text) {
  return {
    energyHartree: taggedSection(text, "energy")[0],
    gradient: taggedSection(text, "gradient"),
    virial: taggedSection(text, "virial"),
  };
}

function l2Norm(values) {
  return Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
}

export function relativeL2Error(candidate, reference) {
  if (candidate.length !== reference.length) {
    throw new Error("relative error arrays have different lengths");
  }
  const difference = candidate.map(
    (value, index) => value - reference[index],
  );
  const referenceNorm = l2Norm(reference);
  if (referenceNorm === 0) {
    return l2Norm(difference) === 0 ? 0 : Number.POSITIVE_INFINITY;
  }
  return l2Norm(difference) / referenceNorm;
}

function scalarRelativeError(candidate, reference) {
  if (reference === 0) {
    return candidate === 0 ? 0 : Number.POSITIVE_INFINITY;
  }
  return Math.abs(candidate - reference) / Math.abs(reference);
}

function maxAbsoluteDifference(candidate, reference) {
  return candidate.reduce(
    (maximum, value, index) =>
      Math.max(maximum, Math.abs(value - reference[index])),
    0,
  );
}

function runCandidate(testCase, threads) {
  const geometry = path.join(root, testCase.geometry);
  const env = {
    ...process.env,
    TB_THREADS: String(threads),
    [diagnosticEnv]: "1",
  };
  const started = performance.now();
  const result = spawnSync(
    binary,
    ["energy", "-m", "gxtb", "-a", "normal", geometry],
    {
      cwd: root,
      env,
      encoding: "utf8",
      maxBuffer: 64 * 1024 * 1024,
    },
  );
  const wallSeconds = (performance.now() - started) / 1000;
  const combined = `${result.stdout ?? ""}${result.stderr ?? ""}`;
  const logPath = path.join(
    outputRoot,
    `classify-${testCase.name}-t${threads}.log`,
  );
  fs.writeFileSync(logPath, combined);
  return {
    name: testCase.name,
    geometry: testCase.geometry,
    threads,
    wallSeconds,
    logPath,
    ...parseCandidateLog(combined, result.status),
  };
}

function runClassification() {
  fs.mkdirSync(outputRoot, { recursive: true });
  const caseFilter = process.env.TB_EXPERIMENT_CASE_FILTER;
  const selectedCases = caseFilter
    ? cases.filter((testCase) => new RegExp(caseFilter).test(testCase.name))
    : cases;
  const report = {
    generatedAt: new Date().toISOString(),
    binary,
    diagnosticEnv: `${diagnosticEnv}=1`,
    cases: [],
  };
  for (const testCase of selectedCases) {
    process.stderr.write(`classifying ${testCase.name} at one thread\n`);
    const result = runCandidate(testCase, 1);
    report.cases.push(result);
    process.stdout.write(
      [
        result.name,
        `classification=${result.classification}`,
        `converged=${result.converged}`,
        `order=${result.translationOrder}`,
        `eta_s=${result.etaS}`,
        `max_eta_f=${result.maxEtaF}`,
        `gate=${result.roundoffGate}`,
        `wall=${result.wallSeconds.toFixed(3)}s`,
      ].join(" "),
    );
    process.stdout.write("\n");
  }
  const reportPath = path.join(outputRoot, "classification.json");
  fs.writeFileSync(reportPath, `${JSON.stringify(report, null, 2)}\n`);
  process.stdout.write(`report=${reportPath}\n`);
}

function runProperties(testCase, mode, threads, executable) {
  const geometry = path.join(root, testCase.geometry);
  const tagPath = path.join(
    outputRoot,
    `properties-${testCase.name}-${mode}-t${threads}.tag`,
  );
  const logPath = path.join(
    outputRoot,
    `properties-${testCase.name}-${mode}-t${threads}.log`,
  );
  const env = {
    ...process.env,
    TB_THREADS: String(threads),
  };
  if (mode === "candidate") {
    delete env[disableEnv];
    env[diagnosticEnv] = "1";
  } else {
    delete env[diagnosticEnv];
    env[disableEnv] = "1";
  }
  const started = performance.now();
  const result = spawnSync(
    executable,
    [
      "run",
      "-m",
      "gxtb",
      "--electronic-temperature",
      "0",
      "--grad",
      tagPath,
      geometry,
    ],
    {
      cwd: root,
      env,
      encoding: "utf8",
      maxBuffer: 64 * 1024 * 1024,
    },
  );
  const wallSeconds = (performance.now() - started) / 1000;
  const combined = `${result.stdout ?? ""}${result.stderr ?? ""}`;
  fs.writeFileSync(logPath, combined);
  const convergenceMatch = [
    ...combined.matchAll(/Converged:\s+(true|false)/g),
  ].at(-1);
  const iterationsMatch = [...combined.matchAll(/Iterations:\s+(\d+)/g)].at(
    -1,
  );
  if (result.status !== 0) {
    throw new Error(
      `${testCase.name} ${mode} t${threads} exited ${result.status}; see ${logPath}`,
    );
  }
  if (convergenceMatch?.[1] !== "true") {
    throw new Error(
      `${testCase.name} ${mode} t${threads} did not converge; see ${logPath}`,
    );
  }
  const tagged = parseTaggedResults(fs.readFileSync(tagPath, "utf8"));
  return {
    mode,
    threads,
    executable,
    wallSeconds,
    iterations: iterationsMatch ? Number(iterationsMatch[1]) : null,
    tagPath,
    logPath,
    ...tagged,
  };
}

function compareRuns(candidate, baseline) {
  const errors = {
    energyRelative: scalarRelativeError(
      candidate.energyHartree,
      baseline.energyHartree,
    ),
    gradientRelativeFrobenius: relativeL2Error(
      candidate.gradient,
      baseline.gradient,
    ),
    virialRelativeFrobenius: relativeL2Error(
      candidate.virial,
      baseline.virial,
    ),
    gradientMaxAbsolute: maxAbsoluteDifference(
      candidate.gradient,
      baseline.gradient,
    ),
    virialMaxAbsolute: maxAbsoluteDifference(
      candidate.virial,
      baseline.virial,
    ),
  };
  return {
    errors,
    accepted:
      errors.energyRelative < acceptanceThreshold &&
      errors.gradientRelativeFrobenius < acceptanceThreshold &&
      errors.virialRelativeFrobenius < acceptanceThreshold,
  };
}

function runAccuracyMeasurement() {
  fs.mkdirSync(outputRoot, { recursive: true });
  const baselineBinary =
    process.env.TB_BASELINE_BINARY ||
    path.join(root, "target-pbc-baseline/release/tb");
  const candidateBinary =
    process.env.TB_CANDIDATE_BINARY ||
    path.join(root, "target/release/tb");
  const report = {
    generatedAt: new Date().toISOString(),
    threshold: acceptanceThreshold,
    baselineBinary,
    candidateBinary,
    cases: [],
  };
  for (const testCase of accuracyCases) {
    const diagnosticLogPath = path.join(
      outputRoot,
      `classify-${testCase.name}-t1.log`,
    );
    const diagnostic = parseCandidateLog(
      fs.readFileSync(diagnosticLogPath, "utf8"),
    );
    if (
      diagnostic.classification !== "reynolds_projected" ||
      !diagnostic.converged ||
      !diagnostic.noSilentFallback
    ) {
      throw new Error(
        `${testCase.name} is not a converged no-fallback approximate case`,
      );
    }
    const caseReport = {
      name: testCase.name,
      geometry: testCase.geometry,
      diagnostic,
      comparisons: [],
    };
    for (const threads of [1, 4]) {
      process.stderr.write(
        `measuring ${testCase.name} baseline t${threads}\n`,
      );
      const baseline = runProperties(
        testCase,
        "baseline",
        threads,
        baselineBinary,
      );
      process.stderr.write(
        `measuring ${testCase.name} candidate t${threads}\n`,
      );
      const candidate = runProperties(
        testCase,
        "candidate",
        threads,
        candidateBinary,
      );
      const comparison = {
        threads,
        baseline,
        candidate,
        ...compareRuns(candidate, baseline),
      };
      caseReport.comparisons.push(comparison);
      process.stdout.write(
        [
          testCase.name,
          `t${threads}`,
          `dErel=${comparison.errors.energyRelative.toExponential(6)}`,
          `dGrel=${comparison.errors.gradientRelativeFrobenius.toExponential(6)}`,
          `dVrel=${comparison.errors.virialRelativeFrobenius.toExponential(6)}`,
          `accepted=${comparison.accepted}`,
        ].join(" "),
      );
      process.stdout.write("\n");
    }
    report.cases.push(caseReport);
  }
  report.accepted = report.cases.every((testCase) =>
    testCase.comparisons.every((comparison) => comparison.accepted),
  );
  const reportPath = path.join(outputRoot, "accuracy.json");
  fs.writeFileSync(reportPath, `${JSON.stringify(report, null, 2)}\n`);
  process.stdout.write(
    `overall_accepted=${report.accepted} report=${reportPath}\n`,
  );
  if (!report.accepted) {
    process.exitCode = 2;
  }
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const command = process.argv[2] || "classify";
  if (command === "classify") {
    runClassification();
  } else if (command === "measure") {
    runAccuracyMeasurement();
  } else {
    throw new Error(`unknown command: ${command}`);
  }
}
