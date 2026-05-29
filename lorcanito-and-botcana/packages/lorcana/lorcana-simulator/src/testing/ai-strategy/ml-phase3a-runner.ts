// Phase 3A runner: launch N deterministic, non-overlapping Fair rollout-label workers in
// parallel, then aggregate + validate the shards into one training JSONL.
//
// Design: each worker is an unmodified `ml-rollout-cli.ts` subprocess with a unique SHARD_INDEX
// over a shared SHARD_COUNT / GAMES / SEED schedule, so it reuses the already-hardened sharding,
// Fair information-policy resolver, forced-action verification, and provenance stamping verbatim.
// Workers write `rollout.shard{i}of{N}.jsonl(+.meta.json/.diag.jsonl/.report.md)`; the aggregator
// (`ml-rollout-aggregate.ts`) then proves Fair provenance + disjoint sharding before training.
//
// Usage (official Fair — DEFAULT):
//   WORKERS=4 GAMES=240 DECKS=4 TOPN=4 MAXLABELS=10 LABELPROB=0.5 SEED=phase3a \
//     OUTDIR=.artifacts/ml-phase3/fair bun src/testing/ai-strategy/ml-phase3a-runner.ts
//
// Research-only Oracle (explicit opt-in; lands under the oracle-research segment; NOT promotable):
//   INFORMATION_POLICY=oracle ORACLE_RESEARCH=1 WORKERS=2 GAMES=8 \
//     bun src/testing/ai-strategy/ml-phase3a-runner.ts
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { aggregateRolloutShards } from "./ml-rollout-aggregate.js";
import { resolveMlInformationPolicy } from "./ml-information-policy.js";

const policy = resolveMlInformationPolicy();

const workers = Math.max(1, Number(process.env.WORKERS ?? process.env.SHARD_COUNT ?? "2"));
const games = Number(process.env.GAMES ?? "8");
const decks = Number(process.env.DECKS ?? "2");
const topN = Number(process.env.TOPN ?? "4");
const maxLabels = Number(process.env.MAXLABELS ?? "6");
const labelProb = Number(process.env.LABELPROB ?? "0.5");
const seed = process.env.SEED ?? "phase3a-rollout";
const minRecords = Number(process.env.MIN_RECORDS ?? "1");
const rolloutMaxSteps = process.env.ROLLOUT_MAX_STEPS;
const mainMaxSteps = process.env.MAIN_MAX_STEPS;

// All Fair artifacts under <OUTDIR>/<segment>/...; Oracle research is segment-separated.
const outRoot = process.env.OUTDIR ?? join(".artifacts", "ml-phase3");
const segmentRoot = join(outRoot, policy.artifactSegment);
const shardDir = join(segmentRoot, "rollout-shards");
const aggregateDir = join(segmentRoot, "aggregate");

const here = dirname(fileURLToPath(import.meta.url));
const rolloutCli = join(here, "ml-rollout-cli.ts");

// eslint-disable-next-line no-console
console.log(
  `[phase3a] policy=${policy.informationPolicy} (${policy.reason}) workers=${workers} games=${games} ` +
    `decks=${decks} topN=${topN} maxLabels=${maxLabels} labelProb=${labelProb} seed=${seed} segment=${segmentRoot}`,
);

// SvelteKit augments `process.env` with non-string members (DEV/SSR booleans) in this project's
// ambient types, so narrow to a string-only env map before spreading.
const baseEnv = process.env as unknown as Record<string, string | undefined>;

function runWorker(shardIndex: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const env: Record<string, string | undefined> = {
      ...baseEnv,
      INFORMATION_POLICY: policy.informationPolicy,
      ...(policy.oracleResearch ? { ORACLE_RESEARCH: "1" } : {}),
      GAMES: String(games),
      DECKS: String(decks),
      TOPN: String(topN),
      MAXLABELS: String(maxLabels),
      LABELPROB: String(labelProb),
      SEED: seed,
      SHARD_INDEX: String(shardIndex),
      SHARD_COUNT: String(workers),
      OUT: join(shardDir, "rollout.jsonl"),
      ...(rolloutMaxSteps ? { ROLLOUT_MAX_STEPS: rolloutMaxSteps } : {}),
      ...(mainMaxSteps ? { MAIN_MAX_STEPS: mainMaxSteps } : {}),
    };
    delete env.OUT_EXACT; // ensure each shard gets its own `.shard{i}of{N}.jsonl` suffix
    const child = spawn("bun", [rolloutCli], {
      env: env as unknown as NodeJS.ProcessEnv,
      stdio: "inherit",
    });
    child.on("error", reject);
    child.on("exit", (code: number | null) => {
      if (code === 0) resolve();
      else reject(new Error(`worker shard ${shardIndex} exited with code ${code}`));
    });
  });
}

async function main(): Promise<void> {
  const start = performance.now();
  await Promise.all(Array.from({ length: workers }, (_unused, i) => runWorker(i)));
  const elapsed = (performance.now() - start) / 1000;
  // eslint-disable-next-line no-console
  console.log(`[phase3a] all ${workers} workers done in ${elapsed.toFixed(1)}s — aggregating…`);

  const result = aggregateRolloutShards({
    shardDir,
    outDir: aggregateDir,
    minRecords,
    requireFair: policy.informationPolicy === "fair",
    allowMissingForced: process.env.STRICT_MISSING !== "1",
    commandConfig: {
      workers,
      games,
      decks,
      topN,
      maxLabels,
      labelProb,
      seed,
      informationPolicy: policy.informationPolicy,
      promotionEligible: policy.promotionEligible,
    },
  });

  // eslint-disable-next-line no-console
  console.log(
    `[phase3a] AGGREGATE OK policy=${result.informationPolicy} promotionEligible=${result.promotionEligible} ` +
      `games=${result.totalGamesPlayed} records=${result.totalRecords} rollouts=${result.totalRollouts} ` +
      `recordsPerGame=${result.recordsPerGame.toFixed(2)} oppKnowledge=${JSON.stringify(result.opponentKnowledgeSourceCounts)}`,
  );
  if (result.warnings.length > 0) {
    // eslint-disable-next-line no-console
    console.warn(`[phase3a] warnings:\n - ${result.warnings.join("\n - ")}`);
  }
  // eslint-disable-next-line no-console
  console.log(
    `[phase3a] aggregate JSONL: ${result.aggregateJsonlPath}\n` +
      `[phase3a] aggregate report: ${result.aggregateReportPath}\n` +
      `[phase3a] NEXT: train_policy.py --data ${result.aggregateJsonlPath} --baseline-mode none --min-records <N>`,
  );
}

main().catch((error) => {
  // eslint-disable-next-line no-console
  console.error(`[phase3a] FAILED: ${(error as Error).message}`);
  process.exit(1);
});
