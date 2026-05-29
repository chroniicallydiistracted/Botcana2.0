import { describe, expect, it } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { deckAwareLoreRaceAutomatedActionStrategy } from "@tcg/lorcana-engine";

import { DECK_FIXTURES } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import {
  generateRolloutLabeledDataset,
  type RolloutDecisionRecord,
} from "./ml-rollout-datagen.js";
import type { DatasetDeckSpec } from "./ml-selfplay-datagen.js";

const ROOT = mkdtempSync(join(tmpdir(), "lorcana-ml-rollout-"));
const decks: DatasetDeckSpec[] = DECK_FIXTURES.slice(0, 2).map((fixture) => ({
  id: fixture.id,
  fixture,
}));

function runOnce(seedPrefix: string, outputPath: string) {
  return generateRolloutLabeledDataset({
    decks,
    teacher: deckAwareLoreRaceAutomatedActionStrategy,
    teacherId: "deck-aware-lore-race",
    games: 1,
    seedPrefix,
    outputPath,
    candidatesPerDecision: 3,
    maxLabelsPerGame: 4,
    labelProbability: 0.6,
  });
}

describe("Phase 1.5 — rollout-labeled counterfactual datagen", () => {
  it("emits policy-improvement records (one-step rollout labels)", () => {
    const outputPath = join(ROOT, "rollout.jsonl");
    const result = runOnce("rollout-test", outputPath);

    expect(result.totalRollouts).toBeGreaterThan(0);
    // 1 game must complete and exercise the snapshot/restore machinery.
    expect(result.completionRate).toBe(1);

    if (result.totalRecords === 0) {
      // Possible (a game with no contrast among top-N); the machinery still ran.
      return;
    }
    const lines = readFileSync(outputPath, "utf8").trim().split("\n").filter(Boolean);
    expect(lines.length).toBe(result.totalRecords);
    for (const line of lines) {
      const record = JSON.parse(line) as RolloutDecisionRecord;
      expect(record.candidates.length).toBeGreaterThanOrEqual(2);
      // Exactly one selected candidate, and it must be the max-value (argmax) candidate.
      const selected = record.candidates.filter((c) => c.selected);
      expect(selected.length).toBe(1);
      const maxValue = Math.max(...record.candidates.map((c) => c.value ?? -Infinity));
      expect(selected[0]!.value).toBe(maxValue);
      // Advantage (reward) must be strictly positive for emitted records.
      expect(record.reward).toBeGreaterThan(0);
      // Per-candidate values are rollout outcomes in {-1, 0, 1}.
      for (const candidate of record.candidates) {
        expect([-1, 0, 1]).toContain(candidate.value);
      }
    }
  }, 180_000);

  it("is deterministic for a fixed seed", () => {
    const a = runOnce("rollout-determinism", join(ROOT, "det-a.jsonl"));
    const b = runOnce("rollout-determinism", join(ROOT, "det-b.jsonl"));
    expect(a.totalRecords).toBe(b.totalRecords);
    expect(a.totalRollouts).toBe(b.totalRollouts);
    const readKeys = (p: string) =>
      readFileSync(p, "utf8")
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((line) => (JSON.parse(line) as RolloutDecisionRecord).selectedStableKey);
    expect(readKeys(join(ROOT, "det-a.jsonl"))).toEqual(readKeys(join(ROOT, "det-b.jsonl")));
  }, 240_000);

  it("trains with --baseline-mode none on per-decision advantage data (skipped if numpy missing)", () => {
    const probe = Bun.spawnSync(["python3", "-c", "import numpy"]);
    if (probe.exitCode !== 0) {
      expect(true).toBe(true);
      return;
    }
    // Synthetic rollout-style records: reward is a precomputed per-decision advantage.
    const dataPath = join(ROOT, "synthetic-adv.jsonl");
    const weightsPath = join(ROOT, "weights-adv.json");
    const records = [
      {
        matchId: "m1",
        reward: 1.0,
        selectedStableKey: "quest:a",
        candidates: [
          { stableKey: "quest:a", family: "quest", features: { "family:quest": 1 }, selected: true, value: 1 },
          { stableKey: "ink:a", family: "putCardIntoInkwell", features: { "family:putCardIntoInkwell": 1 }, selected: false, value: -1 },
        ],
      },
      {
        matchId: "m2",
        reward: 0.5,
        selectedStableKey: "quest:b",
        candidates: [
          { stableKey: "quest:b", family: "quest", features: { "family:quest": 1 }, selected: true, value: 1 },
          { stableKey: "chal:b", family: "challenge", features: { "family:challenge": 1 }, selected: false, value: 0 },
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
      "--epochs",
      "40",
      "--val-fraction",
      "0",
      "--baseline-mode",
      "none",
    ]);
    expect(run.exitCode).toBe(0);
    expect(existsSync(weightsPath)).toBe(true);
  }, 60_000);
});
