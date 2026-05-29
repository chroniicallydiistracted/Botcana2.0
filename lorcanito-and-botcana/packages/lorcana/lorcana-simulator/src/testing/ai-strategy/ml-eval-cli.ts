// Phase 1 evaluation CLI: deck-balanced, seat-swapped learned-vs-champion go/no-go.
//
// Official, competition-legal Fair (DEFAULT). Learned policy, champion, and base strategy are
// all Fair; opponent knowledge is public-zones only.
//   WEIGHTS=.artifacts/ml-phase3/fair/weights.json DECKS=4 REPEATS=7 \
//     OUTJSON=.artifacts/ml-phase3/fair/eval.json OUTMD=.artifacts/ml-phase3/fair/eval.md \
//     bun src/testing/ai-strategy/ml-eval-cli.ts
//
// Official promotion gate (fails fast on Oracle policy, Oracle-trained weights, or missing
// diagnostics):
//   PROMOTION=1 INFORMATION_POLICY=fair DIAGNOSTIC_BASELINE=<fair-mirror-eval.json> \
//     WEIGHTS=.artifacts/ml-phase3/fair/weights.json bun src/testing/ai-strategy/ml-eval-cli.ts
//
// Research-only Oracle upper-bound (NEVER promotable; explicit opt-in):
//   INFORMATION_POLICY=oracle ORACLE_RESEARCH=1 WEIGHTS=... bun src/testing/ai-strategy/ml-eval-cli.ts
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  createLinearPolicyStrategyFromWeightsFile,
  parseLinearPolicyWeightsFile,
} from "@tcg/lorcana-engine";

import { DECK_FIXTURES } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import {
  assertWeightsPromotionEligible,
  resolveMlInformationPolicy,
} from "./ml-information-policy.js";
import {
  extractDiagnosticRates,
  resolveEvalDiagnosticsConfig,
  runBalancedEvaluation,
  type BalancedEvaluationReport,
  type DiagnosticRates,
} from "./ml-evaluate.js";
import type { DatasetDeckSpec } from "./ml-selfplay-datagen.js";

// Resolve information policy FIRST so PROMOTION=1 INFORMATION_POLICY=oracle fails before any work.
const policy = resolveMlInformationPolicy();

const weightsPath =
  process.env.WEIGHTS ??
  join(tmpdir(), "lorcana-ml", policy.artifactSegment, "phase1", "weights.json");
const deckCount = Number(process.env.DECKS ?? "4");
const repeatsPerCell = Number(process.env.REPEATS ?? "7");
const seedPrefix = process.env.SEED ?? "phase1-eval";
const outJson =
  process.env.OUTJSON ?? join(tmpdir(), "lorcana-ml", policy.artifactSegment, "phase1", "eval.json");
const outMd =
  process.env.OUTMD ?? join(tmpdir(), "lorcana-ml", policy.artifactSegment, "phase1", "eval.md");
const artifactRoot =
  process.env.ARTIFACTS ??
  join(tmpdir(), "lorcana-ml", policy.artifactSegment, "phase1", "eval-artifacts");
const baseRankOverride = process.env.BASERANK ? Number(process.env.BASERANK) : undefined;

// Diagnostic-regression gate. PROMOTION=1 marks an official run and REQUIRES enforcement:
//   - DIAGNOSTIC_BASELINE=<prior eval JSON> → baseline mode (preferred for promotion), or
//   - STRICT_DIAGNOSTICS=1 → absolute thresholds.
// Smoke runs (no PROMOTION) default to "off". The resolver throws if PROMOTION lacks both.
const diagnosticBaselinePath = process.env.DIAGNOSTIC_BASELINE;
const strictDiagnostics = process.env.STRICT_DIAGNOSTICS === "1";
const promotion = process.env.PROMOTION === "1";
let baselineRates: DiagnosticRates | undefined;
if (diagnosticBaselinePath) {
  const prior = JSON.parse(readFileSync(diagnosticBaselinePath, "utf8")) as BalancedEvaluationReport;
  baselineRates = extractDiagnosticRates(prior);
}
const diagnostics = resolveEvalDiagnosticsConfig({
  promotion,
  strictDiagnostics,
  ...(baselineRates ? { baseline: baselineRates } : {}),
});

const weightsFile = parseLinearPolicyWeightsFile(
  JSON.parse(readFileSync(weightsPath, "utf8")),
);

// Promotion safety: reject Oracle-trained weights before running any games.
const weightsCheck = assertWeightsPromotionEligible({
  weightsFile,
  promotion: policy.promotion,
});
if (weightsCheck.warning) {
  // eslint-disable-next-line no-console
  console.warn(`[eval] WARNING: ${weightsCheck.warning}`);
}

// Official learned + champion are BOTH constructed Fair (or both Oracle in research mode), built
// on the policy's resolved base strategy, with the information policy passed explicitly so the
// learned wrapper can never silently inherit Oracle.
const learned = createLinearPolicyStrategyFromWeightsFile({
  baseStrategy: policy.baseStrategy,
  weightsFile,
  name: "linear-policy-learned",
  informationPolicy: policy.informationPolicy,
  ...(baseRankOverride !== undefined ? { baseRankWeight: baseRankOverride } : {}),
});

const decks: DatasetDeckSpec[] = DECK_FIXTURES.slice(0, Math.max(2, deckCount)).map((fixture) => ({
  id: fixture.id,
  fixture,
}));

// eslint-disable-next-line no-console
console.log(
  `[eval] policy=${policy.informationPolicy} (${policy.reason}) ` +
    `weights=${weightsPath} decks=${decks.length} repeats=${repeatsPerCell} ` +
    `baseRank=${baseRankOverride ?? weightsFile.baseRankWeight ?? 0} ` +
    `promotion=${promotion} diagnostics=${diagnostics.mode}`,
);

const report = runBalancedEvaluation({
  learned: { id: "linear-policy-learned", strategy: learned },
  champion: { id: policy.baseStrategyId, strategy: policy.baseStrategy },
  decks,
  repeatsPerCell,
  seedPrefix,
  artifactRoot,
  diagnostics,
  // Official promotion runs must be competition-legal Fair end-to-end.
  requireFair: policy.promotion,
  outputJsonPath: outJson,
  outputMarkdownPath: outMd,
  onGame: (i, total) => {
    if (i % 20 === 0 || i === total) {
      // eslint-disable-next-line no-console
      console.log(`[eval] ${i}/${total} games`);
    }
  },
});

// eslint-disable-next-line no-console
console.log(
  `[eval] DONE games=${report.totalGames} learnedWinRate=${(report.learnedWinRate * 100).toFixed(1)}% ` +
    `(learned ${report.learnedWins} / champion ${report.championWins} / draws ${report.draws}) ` +
    `completion=${(report.diagnostics.completionRate * 100).toFixed(0)}% deadlock=${(report.diagnostics.deadlockRate * 100).toFixed(0)}% ` +
    `gate=${report.gate.pass ? "PASS" : "FAIL"} :: ${report.gate.reasons.join("; ")}`,
);
