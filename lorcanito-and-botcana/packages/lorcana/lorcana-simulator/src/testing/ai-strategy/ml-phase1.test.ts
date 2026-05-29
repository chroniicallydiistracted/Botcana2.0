import { describe, expect, it } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  createLinearPolicyStrategyFromWeightsFile,
  deckAwareLoreRaceAutomatedActionStrategy,
  parseLinearPolicyWeightsFile,
} from "@tcg/lorcana-engine";

import { DECK_FIXTURES } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import {
  generateSelfPlayDataset,
  type DatasetDeckSpec,
  type SelfPlayDecisionRecord,
} from "./ml-selfplay-datagen.js";
import { runBalancedEvaluation } from "./ml-evaluate.js";

const ROOT = mkdtempSync(join(tmpdir(), "lorcana-ml-phase1-"));
const decks: DatasetDeckSpec[] = DECK_FIXTURES.slice(0, 2).map((fixture) => ({
  id: fixture.id,
  fixture,
}));

describe("Phase 1 — multi-game datagen", () => {
  it("generates a balanced dataset and emits schema-valid records", () => {
    const outputPath = join(ROOT, "data.jsonl");
    const result = generateSelfPlayDataset({
      decks,
      teacher: deckAwareLoreRaceAutomatedActionStrategy,
      teacherId: "deck-aware-lore-race",
      games: 2,
      seedPrefix: "phase1-test-datagen",
      outputPath,
      artifactRoot: join(ROOT, "datagen-artifacts"),
    });

    expect(result.totalRecords).toBeGreaterThan(0);
    expect(result.completionRate).toBe(1);
    expect(result.deadlockRate).toBe(0);
    expect(existsSync(result.metadataPath)).toBe(true);

    const lines = readFileSync(outputPath, "utf8").trim().split("\n").filter(Boolean);
    expect(lines.length).toBe(result.totalRecords);
    for (const line of lines) {
      const record = JSON.parse(line) as SelfPlayDecisionRecord;
      expect(record.candidates.length).toBeGreaterThanOrEqual(2);
      const selected = record.candidates.filter((c) => c.selected);
      expect(selected.length).toBe(1);
      // selectedStableKey must point at the one selected candidate.
      expect(record.selectedStableKey).toBe(selected[0]!.stableKey);
      expect([-1, 0, 1]).toContain(record.reward);
      // features include the family one-hot.
      const first = record.candidates[0]!;
      expect(first.features[`family:${first.family}`]).toBe(1);
    }
  }, 60_000);
});

describe("Phase 1 — learned weights loading + smoke game", () => {
  it("loads a weights file and plays a full game", () => {
    const weightsFile = parseLinearPolicyWeightsFile({
      schemaVersion: "lorcana-linear-candidate-v1",
      bias: 0,
      features: { "family:quest": 2.0, "h:questLore": 1.0, "family:challenge": 0.5 },
      baseRankWeight: 0.5,
    });
    const learned = createLinearPolicyStrategyFromWeightsFile({
      baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
      weightsFile,
      name: "linear-policy-learned-test",
    });

    const report = runBalancedEvaluation({
      learned: { id: learned.name, strategy: learned },
      champion: { id: "deck-aware-lore-race", strategy: deckAwareLoreRaceAutomatedActionStrategy },
      decks: [decks[0]!],
      repeatsPerCell: 1,
      seedPrefix: "phase1-test-smoke",
      artifactRoot: join(ROOT, "smoke-artifacts"),
      minGamesGate: 1,
    });
    // One mirror cell, repeats=1 → 2 games (learned P1, learned P2).
    expect(report.totalGames).toBe(2);
    expect(report.diagnostics.completionRate).toBe(1);
    expect(report.diagnostics.deadlockRate).toBe(0);
    expect(report.learnedWins + report.championWins + report.draws).toBe(2);
  }, 60_000);
});

describe("Phase 1 — balanced evaluation smoke", () => {
  it("runs a balanced seat-swapped two-deck eval and computes a gate", () => {
    // baseline-mirror learned policy: empty features + base-rank prior ≈ champion.
    const mirror = createLinearPolicyStrategyFromWeightsFile({
      baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
      weightsFile: parseLinearPolicyWeightsFile({ features: {}, baseRankWeight: 1 }),
      name: "linear-policy-mirror",
    });
    const report = runBalancedEvaluation({
      learned: { id: mirror.name, strategy: mirror },
      champion: { id: "deck-aware-lore-race", strategy: deckAwareLoreRaceAutomatedActionStrategy },
      decks,
      repeatsPerCell: 1,
      seedPrefix: "phase1-test-balanced",
      artifactRoot: join(ROOT, "balanced-artifacts"),
      minGamesGate: 1,
    });
    // 2 decks, repeats=1: mirror cells (2 games each ×2) + 1 cross cell (4 games) = 8 games.
    expect(report.totalGames).toBe(8);
    expect(report.seatBreakdown.asPlayerOne.games).toBe(4);
    expect(report.seatBreakdown.asPlayerTwo.games).toBe(4);
    // Each deck is piloted by the learned policy an equal number of times.
    for (const deckId of report.deckIds) {
      expect(report.fixtureBreakdown[deckId]!.games).toBe(4);
    }
    expect(report.gate.minGamesPass).toBe(true);
    expect(typeof report.gate.pass).toBe("boolean");
  }, 120_000);
});

describe("Phase 1.5 hardening — diagnostic-regression gate", () => {
  const mirror = createLinearPolicyStrategyFromWeightsFile({
    baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
    weightsFile: parseLinearPolicyWeightsFile({ features: {}, baseRankWeight: 1 }),
    name: "linear-policy-mirror",
  });
  const runWith = (diagnostics: Parameters<typeof runBalancedEvaluation>[0]["diagnostics"]) =>
    runBalancedEvaluation({
      learned: { id: mirror.name, strategy: mirror },
      champion: { id: "deck-aware-lore-race", strategy: deckAwareLoreRaceAutomatedActionStrategy },
      decks,
      repeatsPerCell: 1,
      seedPrefix: "phase1-test-diag",
      artifactRoot: join(ROOT, "diag-artifacts"),
      winRateGate: 0, // isolate the diagnostic gate from the win-rate gate
      minGamesGate: 1,
      ...(diagnostics ? { diagnostics } : {}),
    });

  it("does not enforce diagnostics in 'off' mode (smoke)", () => {
    const report = runWith({ mode: "off" });
    expect(report.gate.diagnosticsChecked).toBe(false);
    expect(report.gate.diagnosticsPass).toBe(true);
    expect(report.gate.pass).toBe(true); // win-rate gate is 0 and no diagnostics enforced
  }, 120_000);

  it("FAILS the gate on a diagnostic regression (absolute thresholds exceeded)", () => {
    const report = runWith({
      mode: "absolute",
      minCompletionRate: 0,
      absolute: {
        validationRejectsPerGame: 0, // any validation reject is a "regression" here
        fallbackPassTurnPerGame: 0,
        unsupportedSkipsPerGame: 0,
        fallbackConcedePerGame: 0,
      },
    });
    expect(report.gate.diagnosticsChecked).toBe(true);
    // Real games produce validation rejects / passTurn fallbacks, so the impossible ceilings trip.
    expect(report.gate.diagnosticsPass).toBe(false);
    expect(report.gate.pass).toBe(false);
    expect(report.gate.reasons.some((r) => r.includes("diagnostic regression"))).toBe(true);
  }, 120_000);
});

describe("Phase 1 — train_policy.py smoke (skipped if python3/numpy missing)", () => {
  it("trains weights.json + metrics.json from synthetic records", () => {
    const probe = Bun.spawnSync(["python3", "-c", "import numpy"]);
    if (probe.exitCode !== 0) {
      // Environment without numpy; treat as skipped.
      expect(true).toBe(true);
      return;
    }

    const dataPath = join(ROOT, "synthetic.jsonl");
    const weightsPath = join(ROOT, "weights.json");
    const metricsPath = join(ROOT, "metrics.json");
    // Synthetic decisions: "quest" wins games (reward +1), "ink" loses (reward -1).
    const records = [
      {
        matchId: "m1",
        reward: 1,
        selectedStableKey: "quest:a",
        candidates: [
          { stableKey: "quest:a", family: "quest", features: { "family:quest": 1 }, selected: true },
          { stableKey: "ink:a", family: "putCardIntoInkwell", features: { "family:putCardIntoInkwell": 1 }, selected: false },
        ],
      },
      {
        matchId: "m2",
        reward: -1,
        selectedStableKey: "ink:b",
        candidates: [
          { stableKey: "ink:b", family: "putCardIntoInkwell", features: { "family:putCardIntoInkwell": 1 }, selected: true },
          { stableKey: "quest:b", family: "quest", features: { "family:quest": 1 }, selected: false },
        ],
      },
    ];
    writeFileSync(dataPath, records.map((r) => JSON.stringify(r)).join("\n") + "\n");

    const trainer = join(
      import.meta.dir,
      "../../../../lorcana-engine/src/automation/ml/train_policy.py",
    );
    const run = Bun.spawnSync([
      "python3",
      trainer,
      "--data",
      dataPath,
      "--out",
      weightsPath,
      "--metrics",
      metricsPath,
      "--epochs",
      "30",
      "--val-fraction",
      "0",
      "--allow-small-data", // synthetic 2-record smoke is below the default --min-records gate
    ]);
    expect(run.exitCode).toBe(0);
    expect(existsSync(weightsPath)).toBe(true);
    expect(existsSync(metricsPath)).toBe(true);

    const weights = parseLinearPolicyWeightsFile(JSON.parse(readFileSync(weightsPath, "utf8")));
    expect(weights.schemaVersion).toBe("lorcana-linear-candidate-v1");
    // Advantage weighting should push quest up and ink down.
    expect((weights.features["family:quest"] ?? 0)).toBeGreaterThan(
      weights.features["family:putCardIntoInkwell"] ?? 0,
    );
  }, 60_000);
});
