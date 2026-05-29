// Phase 1.5 rollout-labeled datagen CLI (Phase-3-ready: deterministic sharding).
//
// Serial:
//   GAMES=24 DECKS=4 OUT=/tmp/lorcana-ml/p15/rollout.jsonl \
//     MAXLABELS=10 TOPN=4 LABELPROB=0.3 \
//     bun src/testing/ai-strategy/ml-rollout-cli.ts
//
// Sharded (non-overlapping global game indexes; aggregate == serial run with same seeds):
//   GAMES=240 SHARD_INDEX=0 SHARD_COUNT=8 OUT=/tmp/lorcana-ml/p15/rollout.jsonl bun ...
//   GAMES=240 SHARD_INDEX=1 SHARD_COUNT=8 OUT=/tmp/lorcana-ml/p15/rollout.jsonl bun ...
// or the equivalent GAME_START / GAME_STRIDE form.
import { tmpdir } from "node:os";
import { join } from "node:path";

import { DECK_FIXTURES } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import { resolveMlInformationPolicy } from "./ml-information-policy.js";
import { generateRolloutLabeledDataset } from "./ml-rollout-datagen.js";
import type { DatasetDeckSpec } from "./ml-selfplay-datagen.js";

const policy = resolveMlInformationPolicy();

const games = Number(process.env.GAMES ?? "24"); // GLOBAL schedule length (shared across shards)
const deckCount = Number(process.env.DECKS ?? "4");
const seedPrefix = process.env.SEED ?? "p15-rollout";
const candidatesPerDecision = Number(process.env.TOPN ?? "4");
const maxLabelsPerGame = Number(process.env.MAXLABELS ?? "10");
const labelProbability = Number(process.env.LABELPROB ?? "0.3");

// Sharding: prefer SHARD_INDEX/SHARD_COUNT, else GAME_START/GAME_STRIDE, else serial.
const shardCount = Number(process.env.SHARD_COUNT ?? "1");
const shardIndex = Number(process.env.SHARD_INDEX ?? "0");
const gameStart = process.env.GAME_START !== undefined ? Number(process.env.GAME_START) : shardIndex;
const gameStride =
  process.env.GAME_STRIDE !== undefined ? Number(process.env.GAME_STRIDE) : shardCount;

const baseOut =
  process.env.OUT ?? join(tmpdir(), "lorcana-ml", policy.artifactSegment, "p15", "rollout.jsonl");
// Default output path carries the shard id to prevent overwrite when sharded.
const outputPath =
  shardCount > 1 && !process.env.OUT_EXACT
    ? baseOut.replace(/\.jsonl$/, "") + `.shard${shardIndex}of${shardCount}.jsonl`
    : baseOut;

const decks: DatasetDeckSpec[] = DECK_FIXTURES.slice(0, Math.max(1, deckCount)).map((fixture) => ({
  id: fixture.id,
  fixture,
}));

// eslint-disable-next-line no-console
console.log(
  `[rollout] policy=${policy.informationPolicy} (${policy.reason}) ` +
    `games=${games} shard=${shardIndex}/${shardCount} start=${gameStart} stride=${gameStride} ` +
    `decks=${decks.length} topN=${candidatesPerDecision} out=${outputPath}`,
);

const result = generateRolloutLabeledDataset({
  decks,
  teacher: policy.baseStrategy,
  teacherId: policy.baseStrategyId,
  games,
  seedPrefix,
  outputPath,
  candidatesPerDecision,
  maxLabelsPerGame,
  labelProbability,
  gameStart,
  gameStride,
  shardIndex,
  shardCount,
});

const c = result.counters;
const integrity =
  c.forcedCandidateMissing + c.forcedCandidateMismatch + c.forcedCandidateExecutionFailed;
// eslint-disable-next-line no-console
console.log(
  `[rollout] done: records=${result.totalRecords} rollouts=${result.totalRollouts} ` +
    `policy=${result.informationPolicy} promotionEligible=${result.promotionEligible} ` +
    `oppKnowledge=${JSON.stringify(result.opponentKnowledgeSourceCounts)} ` +
    `gamesPlayed=${result.gamesPlayed} completion=${(result.completionRate * 100).toFixed(0)}% ` +
    `forced(attempted=${c.forcedCandidateAttempted},selected=${c.forcedCandidateSelected},` +
    `missing=${c.forcedCandidateMissing},mismatch=${c.forcedCandidateMismatch},failed=${c.forcedCandidateExecutionFailed}) ` +
    `integrity=${integrity === 0 ? "CLEAN" : "DEGRADED"} ` +
    `rollouts/s=${result.rolloutsPerSecond.toFixed(2)} meta=${result.metadataPath}`,
);
