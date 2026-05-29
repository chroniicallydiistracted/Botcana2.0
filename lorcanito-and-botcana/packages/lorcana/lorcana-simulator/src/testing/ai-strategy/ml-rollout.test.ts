import { describe, expect, it } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { deckAwareLoreRaceAutomatedActionStrategy } from "@tcg/lorcana-engine";

import { DECK_FIXTURES } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import {
  generateRolloutLabeledDataset,
  resolveShardGameIndexes,
  type RolloutDecisionRecord,
} from "./ml-rollout-datagen.js";
import type { DatasetDeckSpec } from "./ml-selfplay-datagen.js";

const ROOT = mkdtempSync(join(tmpdir(), "lorcana-ml-rollout-"));
const decks: DatasetDeckSpec[] = DECK_FIXTURES.slice(0, 2).map((fixture) => ({
  id: fixture.id,
  fixture,
}));
const TRAINER = join(
  import.meta.dir,
  "../../../../lorcana-engine/src/automation/ml/train_policy.py",
);

function runOnce(seedPrefix: string, outputPath: string, games = 1) {
  return generateRolloutLabeledDataset({
    decks,
    teacher: deckAwareLoreRaceAutomatedActionStrategy,
    teacherId: "deck-aware-lore-race",
    games,
    seedPrefix,
    outputPath,
    candidatesPerDecision: 3,
    maxLabelsPerGame: 4,
    labelProbability: 1,
  });
}

describe("Phase 1.5 hardening — forced-candidate rollout correctness", () => {
  it("verifies the forced first action and records integrity counters", () => {
    const outputPath = join(ROOT, "forced.jsonl");
    const result = runOnce("rollout-forced", outputPath);

    // Rollouts ran and the snapshot/restore + forcing machinery exercised.
    expect(result.counters.forcedCandidateAttempted).toBeGreaterThan(0);
    expect(result.counters.forcedCandidateSelected).toBeGreaterThan(0);
    // CORE INVARIANT: no candidate was silently valued as a different move.
    expect(result.counters.forcedCandidateMismatch).toBe(0);
    expect(result.counters.forcedCandidateMissing).toBe(0);
    expect(result.counters.forcedCandidateExecutionFailed).toBe(0);
    // Metadata + sidecar diagnostics written.
    expect(existsSync(result.metadataPath)).toBe(true);
    expect(existsSync(result.diagnosticsPath)).toBe(true);
    expect(existsSync(`${result.metadataPath}.report.md`)).toBe(true);
    const meta = JSON.parse(readFileSync(result.metadataPath, "utf8"));
    expect(meta.counters.forcedCandidateAttempted).toBe(result.counters.forcedCandidateAttempted);
    expect(meta.distributions).toBeDefined();
    // Renamed (unambiguous) decision-level skip counter is present; old name is gone.
    expect(meta.counters).toHaveProperty("skippedInsufficientVerifiedCandidates");
    expect(meta.counters).not.toHaveProperty("skippedForcedCandidateMissing");

    // Every emitted candidate must be a verified ("selected") forced rollout, and the
    // `selected` label must be the max-value candidate.
    if (result.totalRecords > 0) {
      const lines = readFileSync(outputPath, "utf8").trim().split("\n").filter(Boolean);
      for (const line of lines) {
        const record = JSON.parse(line) as RolloutDecisionRecord;
        expect(record.candidates.length).toBeGreaterThanOrEqual(2);
        for (const candidate of record.candidates) {
          expect(candidate.forcedStatus).toBe("selected");
          expect([-1, 0, 1]).toContain(candidate.value);
        }
        const selected = record.candidates.filter((c) => c.selected);
        expect(selected.length).toBe(1);
        const maxValue = Math.max(...record.candidates.map((c) => c.value ?? -Infinity));
        expect(selected[0]!.value).toBe(maxValue);
        expect(record.reward).toBeGreaterThan(0);
      }
    }
  }, 180_000);

  it("is deterministic and leak-free: same seed reproduces identical per-candidate values", () => {
    const a = runOnce("rollout-determinism", join(ROOT, "det-a.jsonl"));
    const b = runOnce("rollout-determinism", join(ROOT, "det-b.jsonl"));
    expect(a.totalRecords).toBe(b.totalRecords);
    expect(a.totalRollouts).toBe(b.totalRollouts);
    expect(a.counters.forcedCandidateSelected).toBe(b.counters.forcedCandidateSelected);

    const readRecords = (p: string): RolloutDecisionRecord[] =>
      readFileSync(p, "utf8")
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((line) => JSON.parse(line) as RolloutDecisionRecord);
    const ra = readRecords(join(ROOT, "det-a.jsonl"));
    const rb = readRecords(join(ROOT, "det-b.jsonl"));
    expect(ra.map((r) => r.selectedStableKey)).toEqual(rb.map((r) => r.selectedStableKey));
    // Per-candidate values identical run-to-run ⇒ no rollout-server state leakage across
    // candidate valuations (each candidate restores a private snapshot).
    expect(ra.map((r) => r.candidates.map((c) => c.value))).toEqual(
      rb.map((r) => r.candidates.map((c) => c.value)),
    );
  }, 240_000);
});

describe("Phase 1.5 hardening — step-cap vs no-winner accounting", () => {
  it("counts step-cap exhaustion separately (not absorbed into noWinner)", () => {
    const outputPath = join(ROOT, "stepcap.jsonl");
    const result = generateRolloutLabeledDataset({
      decks,
      teacher: deckAwareLoreRaceAutomatedActionStrategy,
      teacherId: "deck-aware-lore-race",
      games: 1,
      seedPrefix: "rollout-stepcap",
      outputPath,
      candidatesPerDecision: 2,
      maxLabelsPerGame: 4,
      labelProbability: 1,
      rolloutMaxSteps: 2, // far too few steps to ever reach a winner from an early decision
    });

    // The whole point: step-cap is now observable.
    expect(result.counters.forcedCandidateSelected).toBeGreaterThan(0);
    expect(result.counters.rolloutStepCap).toBeGreaterThan(0);
    // Step-cap cases must NOT be silently relabeled as completed.
    expect(result.counters.rolloutCompleted).toBe(0);
    // The sidecar records the per-candidate rollout ending.
    const diagLines = readFileSync(result.diagnosticsPath, "utf8").trim().split("\n").filter(Boolean);
    const endings = diagLines
      .flatMap((line) => JSON.parse(line).candidates as Array<{ rolloutEnd?: string }>)
      .map((c) => c.rolloutEnd);
    expect(endings.some((e) => e === "stepCap")).toBe(true);
  }, 120_000);
});

describe("Phase 1.5 hardening — deterministic sharding", () => {
  it("computes non-overlapping global game indexes that union to the serial schedule", () => {
    const games = 8;
    const shard0 = resolveShardGameIndexes(games, 0, 2);
    const shard1 = resolveShardGameIndexes(games, 1, 2);
    expect(shard0).toEqual([0, 2, 4, 6]);
    expect(shard1).toEqual([1, 3, 5, 7]);
    expect(new Set([...shard0, ...shard1]).size).toBe(games);
    // Overlap is empty.
    expect(shard0.filter((g) => shard1.includes(g))).toEqual([]);
  });

  it("produces disjoint matchIds and reproduces the global seed schedule (maxLabels=0)", () => {
    // maxLabels=0 → no rollouts, fast: we only assert scheduling/sharding invariants.
    const common = {
      decks,
      teacher: deckAwareLoreRaceAutomatedActionStrategy,
      teacherId: "deck-aware-lore-race",
      games: 4,
      seedPrefix: "rollout-shard",
      maxLabelsPerGame: 0,
      candidatesPerDecision: 2,
      labelProbability: 0,
    };
    const s0 = generateRolloutLabeledDataset({
      ...common,
      outputPath: join(ROOT, "shard0.jsonl"),
      gameStart: 0,
      gameStride: 2,
      shardIndex: 0,
      shardCount: 2,
    });
    const s1 = generateRolloutLabeledDataset({
      ...common,
      outputPath: join(ROOT, "shard1.jsonl"),
      gameStart: 1,
      gameStride: 2,
      shardIndex: 1,
      shardCount: 2,
    });
    expect(s0.gameIndexes).toEqual([0, 2]);
    expect(s1.gameIndexes).toEqual([1, 3]);
    // Disjoint match IDs.
    expect(s0.matchIds.filter((id) => s1.matchIds.includes(id))).toEqual([]);
    // Combined = full schedule of 4 games.
    expect(new Set([...s0.matchIds, ...s1.matchIds]).size).toBe(4);
    // Seeds match the serial global schedule `${prefix}:${g}`.
    expect(s0.seeds).toEqual(["rollout-shard:0", "rollout-shard:2"]);
    expect(s1.seeds).toEqual(["rollout-shard:1", "rollout-shard:3"]);
  }, 120_000);
});

describe("Phase 1.5 hardening — trainer multi-shard + min-records (skipped if numpy missing)", () => {
  it("trains across multiple shards and enforces the min-records gate", () => {
    const probe = Bun.spawnSync(["python3", "-c", "import numpy"]);
    if (probe.exitCode !== 0) {
      expect(true).toBe(true);
      return;
    }
    const shardA = join(ROOT, "trainshard-a.jsonl");
    const shardB = join(ROOT, "trainshard-b.jsonl");
    const mk = (family: string, value: number) => ({
      matchId: `${family}-${value}`,
      reward: 1,
      selectedStableKey: `${family}:x`,
      candidates: [
        { stableKey: `${family}:x`, family, features: { [`family:${family}`]: 1 }, selected: true, value: 1 },
        { stableKey: "ink:x", family: "putCardIntoInkwell", features: { "family:putCardIntoInkwell": 1 }, selected: false, value: -1 },
      ],
    });
    writeFileSync(shardA, [mk("quest", 1), mk("quest", 1)].map((r) => JSON.stringify(r)).join("\n") + "\n");
    writeFileSync(shardB, [mk("challenge", 1), mk("quest", 1)].map((r) => JSON.stringify(r)).join("\n") + "\n");

    // Too-small dataset must be rejected (exit 2) without --allow-small-data.
    const rejected = Bun.spawnSync([
      "python3", TRAINER, "--data", shardA, shardB,
      "--out", join(ROOT, "rej.json"), "--baseline-mode", "none",
      "--min-records", "1000",
    ]);
    expect(rejected.exitCode).toBe(2);

    // With --allow-small-data the multi-shard run succeeds.
    const ok = Bun.spawnSync([
      "python3", TRAINER, "--data", shardA, shardB,
      "--out", join(ROOT, "multi.json"), "--metrics", join(ROOT, "multi.metrics.json"),
      "--baseline-mode", "none", "--epochs", "30", "--val-fraction", "0", "--allow-small-data",
    ]);
    expect(ok.exitCode).toBe(0);
    expect(existsSync(join(ROOT, "multi.json"))).toBe(true);
    const metrics = JSON.parse(readFileSync(join(ROOT, "multi.metrics.json"), "utf8"));
    expect(metrics.records.valid).toBe(4); // both shards merged
    expect(metrics.shards.length).toBe(2);
    expect(metrics.selectedFamilyDistribution).toBeDefined();
  }, 60_000);
});
