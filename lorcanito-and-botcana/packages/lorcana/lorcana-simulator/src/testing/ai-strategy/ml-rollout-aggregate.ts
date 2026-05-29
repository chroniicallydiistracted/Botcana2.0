/**
 * Responsibility: Phase-3A **shard aggregation + Fair-provenance validation**.
 *
 * The Phase-3A runner launches N deterministic, non-overlapping rollout-label workers (each a
 * `ml-rollout-cli.ts` process with a unique `SHARD_INDEX` over a shared `SHARD_COUNT`/`GAMES`/
 * seed schedule). This module merges those shard JSONLs into one training file and proves the
 * merged dataset is competition-legal and deterministically non-overlapping BEFORE training:
 *
 *   - Fair provenance: every shard `informationPolicy === "fair"`, `promotionEligible === true`,
 *     `oracleFullDeckDecisions === 0`, and no `full-deck` opponent-knowledge records.
 *   - Determinism: gameIndexes / seeds / matchIds are pairwise disjoint across shards and the
 *     union size equals the sum of per-shard game counts; shard settings (seedPrefix, deckIds,
 *     candidatesPerDecision) agree.
 *   - Forced-candidate integrity: attempted/selected > 0, mismatch === 0, executionFailed === 0
 *     (hard fail); missing > 0 is surfaced as a WARNING (the generator already drops missing
 *     candidates and never values them) unless `allowMissingForced: false`.
 *   - Label quality: totalRecords ≥ minRecords (hard fail otherwise); recordsPerGame,
 *     noContrastDecisions, skippedInsufficientVerifiedCandidates, selected-family dist reported.
 *
 * Pure file IO; no game simulation. It is the gate that keeps old Oracle artifacts and any
 * accidental hidden-information data out of an official Fair training run.
 */
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { dirname, join } from "node:path";

export const ROLLOUT_AGGREGATE_SCHEMA_VERSION = "lorcana-rollout-aggregate-v1";

/** Subset of a rollout shard `.meta.json` (lorcana-rollout-dataset-v3) we read for validation. */
interface ShardMeta {
  schemaVersion?: string;
  seedPrefix?: string;
  rolloutTeacherStrategyId?: string;
  deckIds?: string[];
  candidatesPerDecision?: number;
  informationPolicy?: string;
  promotionEligible?: boolean;
  opponentKnowledgeSourceCounts?: Record<string, number>;
  gamesPlayed?: number;
  gameIndexes?: number[];
  seeds?: string[];
  matchIds?: string[];
  shardIndex?: number;
  shardCount?: number;
  totalRecords?: number;
  totalRollouts?: number;
  elapsedSeconds?: number;
  counters?: Record<string, number>;
  distributions?: { selectedFamilyDistribution?: Record<string, number> };
}

export interface AggregateRolloutOptions {
  /** Explicit shard `.meta.json` paths. If omitted, `shardDir` is scanned for `*.jsonl.meta.json`. */
  shardMetaPaths?: string[];
  shardDir?: string;
  /** Output directory for the aggregate JSONL + metadata + report. */
  outDir: string;
  /** Aggregate JSONL file name (default "aggregate.jsonl"). */
  aggregateName?: string;
  /** Minimum total records required (hard fail below). Default 1. */
  minRecords?: number;
  /** When false, any shard with forcedCandidateMissing > 0 is a hard fail (default true → warn). */
  allowMissingForced?: boolean;
  /** Require Fair provenance on every shard (default true). */
  requireFair?: boolean;
  /** Optional record of the command/config that produced the run (stored in aggregate metadata). */
  commandConfig?: Record<string, unknown>;
}

export interface AggregateRolloutResult {
  schemaVersion: string;
  aggregateJsonlPath: string;
  aggregateMetadataPath: string;
  aggregateReportPath: string;
  informationPolicy: string;
  promotionEligible: boolean;
  workerCount: number;
  shardMetaPaths: string[];
  shardJsonlPaths: string[];
  totalGamesPlayed: number;
  totalRecords: number;
  totalRollouts: number;
  recordsPerGame: number;
  counters: Record<string, number>;
  selectedFamilyDistribution: Record<string, number>;
  opponentKnowledgeSourceCounts: Record<string, number>;
  seedPrefix?: string;
  deckIds: string[];
  candidatesPerDecision?: number;
  rolloutsPerSecond?: number;
  gamesPerSecond?: number;
  warnings: string[];
}

function discoverShardMetaPaths(shardDir: string): string[] {
  if (!existsSync(shardDir)) {
    return [];
  }
  return readdirSync(shardDir)
    .filter((name) => name.endsWith(".jsonl.meta.json"))
    .map((name) => join(shardDir, name))
    .sort();
}

function shardJsonlPathFromMeta(metaPath: string): string {
  return metaPath.replace(/\.meta\.json$/, "");
}

function addCounter(into: Record<string, number>, key: string, value: number): void {
  into[key] = (into[key] ?? 0) + value;
}

/**
 * Aggregate + validate Fair rollout shards. Throws (with all collected reasons) when the merged
 * dataset is not competition-legal or not deterministically disjoint; otherwise writes the
 * aggregate JSONL/metadata/report and returns the summary (with non-fatal warnings).
 */
export function aggregateRolloutShards(
  options: AggregateRolloutOptions,
): AggregateRolloutResult {
  const requireFair = options.requireFair ?? true;
  const allowMissingForced = options.allowMissingForced ?? true;
  const minRecords = options.minRecords ?? 1;
  const aggregateName = options.aggregateName ?? "aggregate.jsonl";

  const shardMetaPaths = (
    options.shardMetaPaths ?? (options.shardDir ? discoverShardMetaPaths(options.shardDir) : [])
  )
    .slice()
    .sort();
  const errors: string[] = [];
  const warnings: string[] = [];

  if (shardMetaPaths.length === 0) {
    throw new Error(
      `aggregateRolloutShards: no shard meta files found (shardDir=${options.shardDir ?? "?"}). ` +
        "Run the Phase-3A rollout workers first.",
    );
  }

  const shardJsonlPaths: string[] = [];
  const metas: ShardMeta[] = [];
  for (const metaPath of shardMetaPaths) {
    if (!existsSync(metaPath)) {
      errors.push(`shard meta missing: ${metaPath}`);
      continue;
    }
    let meta: ShardMeta;
    try {
      meta = JSON.parse(readFileSync(metaPath, "utf8")) as ShardMeta;
    } catch (cause) {
      errors.push(`shard meta unreadable JSON: ${metaPath} (${String(cause)})`);
      continue;
    }
    const jsonlPath = shardJsonlPathFromMeta(metaPath);
    if (!existsSync(jsonlPath)) {
      errors.push(`shard jsonl missing for ${metaPath}: expected ${jsonlPath}`);
      continue;
    }
    metas.push(meta);
    shardJsonlPaths.push(jsonlPath);
  }
  if (errors.length > 0) {
    throw new Error(`aggregateRolloutShards: fatal shard discovery errors:\n - ${errors.join("\n - ")}`);
  }

  // --- Fair provenance + settings agreement ---
  const policies = new Set<string>();
  const seedPrefixes = new Set<string>();
  const candidateCounts = new Set<number>();
  const deckIdSignatures = new Set<string>();
  const combinedCounters: Record<string, number> = {};
  const selectedFamilyDistribution: Record<string, number> = {};
  const opponentKnowledgeSourceCounts: Record<string, number> = {};
  const allGameIndexes: number[] = [];
  const allSeeds: string[] = [];
  const allMatchIds: string[] = [];
  let totalGamesPlayed = 0;
  let totalRecords = 0;
  let totalRollouts = 0;
  let totalElapsedSeconds = 0;

  metas.forEach((meta, i) => {
    const tag = `shard[${i}] (${shardMetaPaths[i]})`;
    policies.add(meta.informationPolicy ?? "unknown");
    if (meta.seedPrefix !== undefined) seedPrefixes.add(meta.seedPrefix);
    if (meta.candidatesPerDecision !== undefined) candidateCounts.add(meta.candidatesPerDecision);
    if (meta.deckIds) deckIdSignatures.add(meta.deckIds.join(","));

    if (requireFair) {
      if (meta.informationPolicy !== "fair") {
        errors.push(`${tag}: informationPolicy=${meta.informationPolicy ?? "?"} (expected "fair")`);
      }
      if (meta.promotionEligible !== true) {
        errors.push(`${tag}: promotionEligible=${meta.promotionEligible} (expected true)`);
      }
      const fullDeck = meta.opponentKnowledgeSourceCounts?.["full-deck"] ?? 0;
      if (fullDeck > 0) {
        errors.push(`${tag}: ${fullDeck} full-deck (Oracle) opponent-knowledge records`);
      }
      const oracleFullDeck = meta.counters?.oracleFullDeckDecisions ?? 0;
      if (oracleFullDeck > 0) {
        errors.push(`${tag}: counters.oracleFullDeckDecisions=${oracleFullDeck} (expected 0)`);
      }
    }

    // Forced-candidate integrity.
    const mismatch = meta.counters?.forcedCandidateMismatch ?? 0;
    const failed = meta.counters?.forcedCandidateExecutionFailed ?? 0;
    const missing = meta.counters?.forcedCandidateMissing ?? 0;
    if (mismatch > 0) errors.push(`${tag}: forcedCandidateMismatch=${mismatch} (must be 0)`);
    if (failed > 0) errors.push(`${tag}: forcedCandidateExecutionFailed=${failed} (must be 0)`);
    if (missing > 0) {
      const msg = `${tag}: forcedCandidateMissing=${missing}`;
      if (allowMissingForced) warnings.push(`${msg} (dropped, never valued — tolerated)`);
      else errors.push(`${msg} (strict mode: must be 0)`);
    }

    for (const [key, value] of Object.entries(meta.counters ?? {})) {
      if (typeof value === "number") addCounter(combinedCounters, key, value);
    }
    for (const [fam, value] of Object.entries(
      meta.distributions?.selectedFamilyDistribution ?? {},
    )) {
      if (typeof value === "number") addCounter(selectedFamilyDistribution, fam, value);
    }
    for (const [src, value] of Object.entries(meta.opponentKnowledgeSourceCounts ?? {})) {
      if (typeof value === "number") addCounter(opponentKnowledgeSourceCounts, src, value);
    }

    totalGamesPlayed += meta.gamesPlayed ?? meta.gameIndexes?.length ?? 0;
    totalRecords += meta.totalRecords ?? 0;
    totalRollouts += meta.totalRollouts ?? 0;
    totalElapsedSeconds += meta.elapsedSeconds ?? 0;
    allGameIndexes.push(...(meta.gameIndexes ?? []));
    allSeeds.push(...(meta.seeds ?? []));
    allMatchIds.push(...(meta.matchIds ?? []));
  });

  // --- Determinism: disjoint indexes/seeds/matchIds, agreeing settings ---
  const dupCheck = (label: string, values: Array<string | number>): void => {
    const seen = new Set<string | number>();
    const dups = new Set<string | number>();
    for (const value of values) {
      if (seen.has(value)) dups.add(value);
      seen.add(value);
    }
    if (dups.size > 0) {
      errors.push(
        `overlapping ${label} across shards (sharding NOT disjoint): ${[...dups].slice(0, 8).join(", ")}` +
          (dups.size > 8 ? ` …(+${dups.size - 8})` : ""),
      );
    }
  };
  dupCheck("gameIndexes", allGameIndexes);
  dupCheck("seeds", allSeeds);
  dupCheck("matchIds", allMatchIds);
  if (new Set(allGameIndexes).size !== totalGamesPlayed) {
    errors.push(
      `union gameIndexes (${new Set(allGameIndexes).size}) != sum of shard gamesPlayed (${totalGamesPlayed})`,
    );
  }
  if (requireFair && (policies.size !== 1 || !policies.has("fair"))) {
    errors.push(`mixed/!= fair information policies across shards: ${[...policies].join(", ")}`);
  }
  if (seedPrefixes.size > 1) {
    errors.push(`shards disagree on seedPrefix: ${[...seedPrefixes].join(", ")}`);
  }
  if (candidateCounts.size > 1) {
    errors.push(`shards disagree on candidatesPerDecision: ${[...candidateCounts].join(", ")}`);
  }
  if (deckIdSignatures.size > 1) {
    errors.push(`shards disagree on deckIds: ${[...deckIdSignatures].join(" | ")}`);
  }

  // --- Forced-candidate aggregate sanity + label quality ---
  if ((combinedCounters.forcedCandidateAttempted ?? 0) <= 0) {
    errors.push("aggregate forcedCandidateAttempted == 0 (no rollouts were attempted)");
  }
  if ((combinedCounters.forcedCandidateSelected ?? 0) <= 0) {
    errors.push("aggregate forcedCandidateSelected == 0 (no forced action was ever verified)");
  }
  if (totalRecords < minRecords) {
    errors.push(`totalRecords ${totalRecords} < minRecords ${minRecords}`);
  }

  if (errors.length > 0) {
    throw new Error(
      `aggregateRolloutShards: validation FAILED (${errors.length}):\n - ${errors.join("\n - ")}`,
    );
  }

  // --- Merge JSONL ---
  mkdirSync(options.outDir, { recursive: true });
  const aggregateJsonlPath = join(options.outDir, aggregateName);
  mkdirSync(dirname(aggregateJsonlPath), { recursive: true });
  writeFileSync(aggregateJsonlPath, "");
  let mergedLines = 0;
  for (const jsonlPath of shardJsonlPaths) {
    const content = readFileSync(jsonlPath, "utf8");
    const trimmed = content.endsWith("\n") ? content : content ? `${content}\n` : "";
    if (trimmed) {
      appendFileSync(aggregateJsonlPath, trimmed, "utf8");
      mergedLines += trimmed.split("\n").filter(Boolean).length;
    }
  }
  if (mergedLines !== totalRecords) {
    // Non-fatal: report the discrepancy (shard meta vs actual lines) for auditability.
    warnings.push(
      `merged JSONL line count (${mergedLines}) != sum of shard totalRecords (${totalRecords})`,
    );
  }

  const seedPrefix = seedPrefixes.size === 1 ? [...seedPrefixes][0] : undefined;
  const deckIds = deckIdSignatures.size === 1 ? [...deckIdSignatures][0]!.split(",") : [];
  const candidatesPerDecision =
    candidateCounts.size === 1 ? [...candidateCounts][0] : undefined;

  const result: AggregateRolloutResult = {
    schemaVersion: ROLLOUT_AGGREGATE_SCHEMA_VERSION,
    aggregateJsonlPath,
    aggregateMetadataPath: `${aggregateJsonlPath}.meta.json`,
    aggregateReportPath: `${aggregateJsonlPath}.report.md`,
    informationPolicy: policies.size === 1 ? [...policies][0]! : "mixed",
    promotionEligible: requireFair && policies.size === 1 && policies.has("fair"),
    workerCount: metas.length,
    shardMetaPaths,
    shardJsonlPaths,
    totalGamesPlayed,
    totalRecords,
    totalRollouts,
    recordsPerGame: totalGamesPlayed > 0 ? totalRecords / totalGamesPlayed : 0,
    counters: combinedCounters,
    selectedFamilyDistribution,
    opponentKnowledgeSourceCounts,
    ...(seedPrefix !== undefined ? { seedPrefix } : {}),
    deckIds,
    ...(candidatesPerDecision !== undefined ? { candidatesPerDecision } : {}),
    ...(totalElapsedSeconds > 0
      ? {
          rolloutsPerSecond: totalRollouts / totalElapsedSeconds,
          gamesPerSecond: totalGamesPlayed / totalElapsedSeconds,
        }
      : {}),
    warnings,
  };

  writeFileSync(
    result.aggregateMetadataPath,
    JSON.stringify(
      {
        ...result,
        ...(options.commandConfig ? { commandConfig: options.commandConfig } : {}),
        sourceShardMetaPaths: shardMetaPaths,
      },
      null,
      2,
    ),
    "utf8",
  );
  writeFileSync(result.aggregateReportPath, renderAggregateReport(result), "utf8");
  return result;
}

export function renderAggregateReport(result: AggregateRolloutResult): string {
  const c = result.counters;
  const lines: string[] = [];
  lines.push(`# Phase 3A Fair rollout aggregate`);
  lines.push("");
  lines.push(`- Schema: ${result.schemaVersion}`);
  lines.push(`- Information policy: **${result.informationPolicy}**`);
  lines.push(`- promotionEligible: **${result.promotionEligible}**`);
  lines.push(`- Workers (shards): ${result.workerCount}`);
  lines.push(`- Seed prefix: \`${result.seedPrefix ?? "?"}\``);
  lines.push(`- Decks: ${result.deckIds.join(", ")}`);
  lines.push(`- candidatesPerDecision: ${result.candidatesPerDecision ?? "?"}`);
  lines.push(`- Games played (union): ${result.totalGamesPlayed}`);
  lines.push(
    `- **Records: ${result.totalRecords}** (${result.recordsPerGame.toFixed(2)}/game), rollouts: ${result.totalRollouts}`,
  );
  if (result.rolloutsPerSecond !== undefined) {
    lines.push(
      `- Throughput: ${result.rolloutsPerSecond.toFixed(2)} rollouts/s, ${result.gamesPerSecond?.toFixed(3)} games/s (summed shard wall-time)`,
    );
  }
  lines.push("");
  lines.push("## Forced-candidate integrity");
  lines.push(
    `- attempted ${c.forcedCandidateAttempted ?? 0}, selected ${c.forcedCandidateSelected ?? 0}, ` +
      `missing ${c.forcedCandidateMissing ?? 0}, mismatch ${c.forcedCandidateMismatch ?? 0}, ` +
      `executionFailed ${c.forcedCandidateExecutionFailed ?? 0}`,
  );
  const integrity =
    (c.forcedCandidateMissing ?? 0) +
    (c.forcedCandidateMismatch ?? 0) +
    (c.forcedCandidateExecutionFailed ?? 0);
  lines.push(`- **forced-action integrity: ${integrity === 0 ? "CLEAN" : "see warnings"}**`);
  lines.push("");
  lines.push("## Rollout endings");
  lines.push(
    `- completed ${c.rolloutCompleted ?? 0}, noWinner ${c.rolloutNoWinner ?? 0}, ` +
      `stepCap ${c.rolloutStepCap ?? 0}, blocked ${c.rolloutBlocked ?? 0}, ` +
      `repeatedStateStop ${c.rolloutRepeatedStateStop ?? 0}`,
  );
  lines.push("");
  lines.push("## Label quality");
  lines.push(
    `- emitted ${c.emittedRecords ?? 0}, noContrast ${c.noContrastDecisions ?? 0}, ` +
      `insufficientVerified ${c.skippedInsufficientVerifiedCandidates ?? 0}`,
  );
  lines.push(`- selected family dist: ${JSON.stringify(result.selectedFamilyDistribution)}`);
  lines.push(`- opponent knowledge sources: ${JSON.stringify(result.opponentKnowledgeSourceCounts)}`);
  lines.push("");
  if (result.warnings.length > 0) {
    lines.push("## Warnings");
    for (const warning of result.warnings) lines.push(`- ${warning}`);
    lines.push("");
  }
  lines.push("## Shards");
  for (const path of result.shardMetaPaths) lines.push(`- ${path}`);
  lines.push("");
  return lines.join("\n");
}
