// Phase 3A aggregate CLI: merge + validate Fair rollout shards into one training JSONL.
//
// Usage:
//   SHARD_DIR=.artifacts/ml-phase3/fair/rollout-shards \
//   OUTDIR=.artifacts/ml-phase3/fair/aggregate MIN_RECORDS=1 \
//     bun src/testing/ai-strategy/ml-rollout-aggregate-cli.ts
//
// Fails fast (non-zero exit) if any shard is not competition-legal Fair, if sharding overlaps,
// or if forced-candidate integrity / label-quality floors are not met.
import { join } from "node:path";

import { aggregateRolloutShards } from "./ml-rollout-aggregate.js";

const shardDir = process.env.SHARD_DIR ?? ".artifacts/ml-phase3/fair/rollout-shards";
const outDir = process.env.OUTDIR ?? ".artifacts/ml-phase3/fair/aggregate";
const aggregateName = process.env.AGGREGATE_NAME ?? "aggregate.jsonl";
const minRecords = Number(process.env.MIN_RECORDS ?? "1");
const allowMissingForced = process.env.STRICT_MISSING !== "1";

try {
  const result = aggregateRolloutShards({
    shardDir,
    outDir,
    aggregateName,
    minRecords,
    allowMissingForced,
    requireFair: true,
    commandConfig: { shardDir, outDir, minRecords, strictMissing: !allowMissingForced },
  });
  // eslint-disable-next-line no-console
  console.log(
    `[aggregate] OK policy=${result.informationPolicy} promotionEligible=${result.promotionEligible} ` +
      `workers=${result.workerCount} games=${result.totalGamesPlayed} records=${result.totalRecords} ` +
      `rollouts=${result.totalRollouts} recordsPerGame=${result.recordsPerGame.toFixed(2)} ` +
      `out=${result.aggregateJsonlPath}`,
  );
  if (result.warnings.length > 0) {
    // eslint-disable-next-line no-console
    console.warn(`[aggregate] warnings:\n - ${result.warnings.join("\n - ")}`);
  }
  // eslint-disable-next-line no-console
  console.log(`[aggregate] report=${join(outDir, `${aggregateName}.report.md`)}`);
} catch (error) {
  // eslint-disable-next-line no-console
  console.error(`[aggregate] FAILED: ${(error as Error).message}`);
  process.exit(1);
}
