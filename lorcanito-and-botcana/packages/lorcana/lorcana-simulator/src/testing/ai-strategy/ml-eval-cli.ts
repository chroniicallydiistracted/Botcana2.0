// Phase 1 evaluation CLI: deck-balanced, seat-swapped learned-vs-champion go/no-go.
//
// Usage:
//   WEIGHTS=/tmp/lorcana-ml/phase1/weights.json DECKS=4 REPEATS=7 \
//     OUTJSON=/tmp/lorcana-ml/phase1/eval.json OUTMD=/tmp/lorcana-ml/phase1/eval.md \
//     bun src/testing/ai-strategy/ml-eval-cli.ts
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  createLinearPolicyStrategyFromWeightsFile,
  deckAwareLoreRaceAutomatedActionStrategy,
  parseLinearPolicyWeightsFile,
} from "@tcg/lorcana-engine";

import { DECK_FIXTURES } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import {
  extractDiagnosticRates,
  resolveEvalDiagnosticsConfig,
  runBalancedEvaluation,
  type BalancedEvaluationReport,
  type DiagnosticRates,
} from "./ml-evaluate.js";
import type { DatasetDeckSpec } from "./ml-selfplay-datagen.js";

const weightsPath = process.env.WEIGHTS ?? join(tmpdir(), "lorcana-ml", "phase1", "weights.json");
const deckCount = Number(process.env.DECKS ?? "4");
const repeatsPerCell = Number(process.env.REPEATS ?? "7");
const seedPrefix = process.env.SEED ?? "phase1-eval";
const outJson = process.env.OUTJSON ?? join(tmpdir(), "lorcana-ml", "phase1", "eval.json");
const outMd = process.env.OUTMD ?? join(tmpdir(), "lorcana-ml", "phase1", "eval.md");
const artifactRoot = process.env.ARTIFACTS ?? join(tmpdir(), "lorcana-ml", "phase1", "eval-artifacts");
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
const learned = createLinearPolicyStrategyFromWeightsFile({
  baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
  weightsFile,
  name: "linear-policy-learned",
  ...(baseRankOverride !== undefined ? { baseRankWeight: baseRankOverride } : {}),
});

const decks: DatasetDeckSpec[] = DECK_FIXTURES.slice(0, Math.max(2, deckCount)).map((fixture) => ({
  id: fixture.id,
  fixture,
}));

// eslint-disable-next-line no-console
console.log(
  `[eval] weights=${weightsPath} decks=${decks.length} repeats=${repeatsPerCell} ` +
    `baseRank=${baseRankOverride ?? weightsFile.baseRankWeight ?? 0} ` +
    `promotion=${promotion} diagnostics=${diagnostics.mode}`,
);

const report = runBalancedEvaluation({
  learned: { id: "linear-policy-learned", strategy: learned },
  champion: { id: "deck-aware-lore-race", strategy: deckAwareLoreRaceAutomatedActionStrategy },
  decks,
  repeatsPerCell,
  seedPrefix,
  artifactRoot,
  diagnostics,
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
