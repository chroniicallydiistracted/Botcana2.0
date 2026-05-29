import { describe, expect, it, beforeEach } from "bun:test";
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { aggregateRolloutShards } from "./ml-rollout-aggregate.js";
import {
  renderRolloutDatasetReport,
  type GenerateRolloutDatasetResult,
} from "./ml-rollout-datagen.js";

interface ShardSpec {
  shardIndex: number;
  shardCount: number;
  gameIndexes: number[];
  informationPolicy?: string;
  promotionEligible?: boolean;
  fullDeck?: number;
  forcedMissing?: number;
  forcedMismatch?: number;
  forcedFailed?: number;
  records?: number;
  seedPrefix?: string;
  deckIds?: string[];
  candidatesPerDecision?: number;
}

let workDir: string;

function writeShard(spec: ShardSpec): string {
  const policy = spec.informationPolicy ?? "fair";
  const records = spec.records ?? spec.gameIndexes.length;
  const fullDeck = spec.fullDeck ?? 0;
  const seedPrefix = spec.seedPrefix ?? "shard-seed";
  const knowledge: Record<string, number> =
    fullDeck > 0 ? { "full-deck": fullDeck } : { none: records, "public-zones": 0 };
  const meta = {
    schemaVersion: "lorcana-rollout-dataset-v3",
    seedPrefix,
    rolloutTeacherStrategyId: "deck-aware-lore-race-fair",
    deckIds: spec.deckIds ?? ["amber-amethyst", "ruby-sapphire"],
    candidatesPerDecision: spec.candidatesPerDecision ?? 4,
    informationPolicy: policy,
    promotionEligible: spec.promotionEligible ?? (policy === "fair" && fullDeck === 0),
    opponentKnowledgeSourceCounts: knowledge,
    gamesPlayed: spec.gameIndexes.length,
    gameIndexes: spec.gameIndexes,
    seeds: spec.gameIndexes.map((g) => `${seedPrefix}:${g}`),
    matchIds: spec.gameIndexes.map((g) => `${seedPrefix}-${g}-deckA-vs-deckB`),
    shardIndex: spec.shardIndex,
    shardCount: spec.shardCount,
    totalRecords: records,
    totalRollouts: records * 3,
    elapsedSeconds: 10,
    counters: {
      forcedCandidateAttempted: records * 3,
      forcedCandidateSelected: records * 3,
      forcedCandidateMissing: spec.forcedMissing ?? 0,
      forcedCandidateMismatch: spec.forcedMismatch ?? 0,
      forcedCandidateExecutionFailed: spec.forcedFailed ?? 0,
      oracleFullDeckDecisions: fullDeck,
      rolloutCompleted: records * 3,
      rolloutStepCap: 0,
      emittedRecords: records,
      noContrastDecisions: 0,
      skippedInsufficientVerifiedCandidates: 0,
    },
    distributions: { selectedFamilyDistribution: { playCard: records } },
  };
  const jsonlPath = join(workDir, `rollout.shard${spec.shardIndex}of${spec.shardCount}.jsonl`);
  const lines = Array.from({ length: records }, (_unused, i) =>
    JSON.stringify({
      matchId: `${seedPrefix}-${spec.gameIndexes[0] ?? 0}-deckA-vs-deckB`,
      reward: 1,
      selectedStableKey: `k${i}`,
      informationPolicy: policy,
      opponentKnowledgeSource: fullDeck > 0 ? "full-deck" : "none",
      candidates: [
        { stableKey: `k${i}`, family: "playCard", features: { "family:playCard": 1 }, selected: true, value: 1 },
        { stableKey: `q${i}`, family: "quest", features: { "family:quest": 1 }, selected: false, value: -1 },
      ],
    }),
  );
  writeFileSync(jsonlPath, lines.length ? `${lines.join("\n")}\n` : "");
  writeFileSync(`${jsonlPath}.meta.json`, JSON.stringify(meta, null, 2));
  return `${jsonlPath}.meta.json`;
}

describe("aggregateRolloutShards — Fair provenance + deterministic-sharding gate", () => {
  beforeEach(() => {
    workDir = mkdtempSync(join(tmpdir(), "lorcana-agg-"));
  });

  it("accepts clean, disjoint Fair shards and merges JSONL + metadata + report", () => {
    writeShard({ shardIndex: 0, shardCount: 2, gameIndexes: [0, 2], records: 3 });
    writeShard({ shardIndex: 1, shardCount: 2, gameIndexes: [1, 3], records: 4 });
    const outDir = join(workDir, "aggregate");
    const result = aggregateRolloutShards({ shardDir: workDir, outDir, minRecords: 1 });

    expect(result.informationPolicy).toBe("fair");
    expect(result.promotionEligible).toBe(true);
    expect(result.workerCount).toBe(2);
    expect(result.totalGamesPlayed).toBe(4);
    expect(result.totalRecords).toBe(7);
    expect(result.opponentKnowledgeSourceCounts["full-deck"]).toBeUndefined();
    // Aggregate JSONL has all merged lines.
    const merged = readFileSync(result.aggregateJsonlPath, "utf8").trim().split("\n").filter(Boolean);
    expect(merged.length).toBe(7);
    // Report + metadata exist.
    expect(readdirSync(outDir).some((f) => f.endsWith(".report.md"))).toBe(true);
    expect(readFileSync(result.aggregateMetadataPath, "utf8")).toContain("lorcana-rollout-aggregate-v1");
  });

  it("REJECTS overlapping gameIndexes (sharding not disjoint)", () => {
    writeShard({ shardIndex: 0, shardCount: 2, gameIndexes: [0, 2] });
    writeShard({ shardIndex: 1, shardCount: 2, gameIndexes: [2, 3] }); // 2 overlaps
    expect(() =>
      aggregateRolloutShards({ shardDir: workDir, outDir: join(workDir, "agg") }),
    ).toThrow(/overlapping gameIndexes/);
  });

  it("REJECTS overlapping seeds / matchIds (same seedPrefix + index)", () => {
    writeShard({ shardIndex: 0, shardCount: 2, gameIndexes: [0, 1], seedPrefix: "S" });
    writeShard({ shardIndex: 1, shardCount: 2, gameIndexes: [1, 2], seedPrefix: "S" });
    expect(() =>
      aggregateRolloutShards({ shardDir: workDir, outDir: join(workDir, "agg") }),
    ).toThrow(/overlapping (gameIndexes|seeds|matchIds)/);
  });

  it("REJECTS an Oracle shard", () => {
    writeShard({ shardIndex: 0, shardCount: 2, gameIndexes: [0, 2] });
    writeShard({
      shardIndex: 1,
      shardCount: 2,
      gameIndexes: [1, 3],
      informationPolicy: "oracle",
      promotionEligible: false,
    });
    expect(() =>
      aggregateRolloutShards({ shardDir: workDir, outDir: join(workDir, "agg") }),
    ).toThrow(/informationPolicy=oracle|mixed/);
  });

  it("REJECTS full-deck (Oracle) opponent-knowledge records", () => {
    writeShard({ shardIndex: 0, shardCount: 2, gameIndexes: [0, 2] });
    writeShard({ shardIndex: 1, shardCount: 2, gameIndexes: [1, 3], fullDeck: 5, promotionEligible: false });
    expect(() =>
      aggregateRolloutShards({ shardDir: workDir, outDir: join(workDir, "agg") }),
    ).toThrow(/full-deck|promotionEligible/);
  });

  it("REJECTS a mixed Fair/Oracle shard set", () => {
    writeShard({ shardIndex: 0, shardCount: 2, gameIndexes: [0, 2], informationPolicy: "fair" });
    writeShard({
      shardIndex: 1,
      shardCount: 2,
      gameIndexes: [1, 3],
      informationPolicy: "oracle",
      promotionEligible: false,
    });
    expect(() =>
      aggregateRolloutShards({ shardDir: workDir, outDir: join(workDir, "agg") }),
    ).toThrow();
  });

  it("REJECTS forcedCandidateMismatch / executionFailed (integrity)", () => {
    writeShard({ shardIndex: 0, shardCount: 2, gameIndexes: [0, 2], forcedMismatch: 1 });
    writeShard({ shardIndex: 1, shardCount: 2, gameIndexes: [1, 3] });
    expect(() =>
      aggregateRolloutShards({ shardDir: workDir, outDir: join(workDir, "agg") }),
    ).toThrow(/forcedCandidateMismatch/);
  });

  it("WARNS (does not fail) on forcedCandidateMissing>0 by default; FAILS under strict", () => {
    writeShard({ shardIndex: 0, shardCount: 2, gameIndexes: [0, 2], forcedMissing: 2 });
    writeShard({ shardIndex: 1, shardCount: 2, gameIndexes: [1, 3] });
    const result = aggregateRolloutShards({ shardDir: workDir, outDir: join(workDir, "agg") });
    expect(result.warnings.some((w) => w.includes("forcedCandidateMissing"))).toBe(true);

    expect(() =>
      aggregateRolloutShards({
        shardDir: workDir,
        outDir: join(workDir, "agg2"),
        allowMissingForced: false,
      }),
    ).toThrow(/forcedCandidateMissing/);
  });

  it("REJECTS when totalRecords < minRecords", () => {
    writeShard({ shardIndex: 0, shardCount: 1, gameIndexes: [0], records: 1 });
    expect(() =>
      aggregateRolloutShards({ shardDir: workDir, outDir: join(workDir, "agg"), minRecords: 100 }),
    ).toThrow(/totalRecords 1 < minRecords 100/);
  });
});

describe("renderRolloutDatasetReport — includes rolloutStepCap", () => {
  it("emits stepCap in the rollout-endings line", () => {
    const result = {
      shardIndex: 0,
      shardCount: 1,
      teacherId: "deck-aware-lore-race-fair",
      informationPolicy: "fair",
      promotionEligible: true,
      opponentKnowledgeSourceCounts: { none: 3 },
      gamesPlayed: 2,
      gameIndexes: [0, 1],
      gameStart: 0,
      gameStride: 1,
      totalRecords: 2,
      recordsPerGame: 1,
      totalRollouts: 6,
      rolloutsPerSecond: 0.5,
      completionRate: 1,
      counters: {
        forcedCandidateAttempted: 6,
        forcedCandidateSelected: 6,
        forcedCandidateMissing: 0,
        forcedCandidateMismatch: 0,
        forcedCandidateExecutionFailed: 0,
        rolloutCompleted: 4,
        rolloutNoWinner: 0,
        rolloutStepCap: 2,
        rolloutBlocked: 0,
        rolloutRepeatedStateStop: 0,
        eligibleDecisions: 2,
        sampledDecisions: 2,
        emittedRecords: 2,
        noContrastDecisions: 0,
        skippedInsufficientVerifiedCandidates: 0,
        skippedForcedCandidateFailed: 0,
      },
      distributions: {
        averageCandidatesPerDecision: 3,
        selectedFamilyDistribution: { playCard: 2 },
        recordsByActorSeat: {},
        recordsByTurnNumberBucket: {},
      },
    } as unknown as GenerateRolloutDatasetResult;
    const md = renderRolloutDatasetReport(result);
    expect(md).toMatch(/stepCap 2/);
    expect(md).toContain("completed 4");
  });
});
