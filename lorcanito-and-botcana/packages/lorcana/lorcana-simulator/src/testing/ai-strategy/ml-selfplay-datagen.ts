/**
 * Responsibility: turn headless self-play games into candidate-ranking training records.
 *
 * Reuses the existing deterministic self-play harness (`simulateAutomatedDeckMatch` in
 * `strategy-suite.ts`), which already drives full games through Lorcanito's
 * `takeAutomatedActionForCurrentActor` and writes per-decision `AutomatedActionDecisionTrace`
 * records to a JSONL artifact. We read those traces back, encode each ordered candidate with
 * the *same* feature extractor used at inference time (`encodeCandidateSummaryFeatures`), and
 * emit one record per decision point containing:
 *   - the full candidate set with features (the variable action space),
 *   - which candidate the acting policy selected (the policy/imitation target),
 *   - the eventual game reward from the actor's perspective (the value/return target).
 *
 * This is the data substrate for REINFORCE / advantage-weighted candidate classification and
 * for value-head regression. Lorcanito remains the sole source of legal candidates; we never
 * fabricate actions.
 */
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { readFileSync } from "node:fs";
import { dirname } from "node:path";

import {
  encodeCandidateSummaryFeatures,
  type AutomatedActionCandidateSummary,
  type AutomatedActionOpponentKnowledgeSource,
  type AutomatedActionSearchCaps,
  type AutomatedActionStrategy,
  type PlayerId,
  type StrategyInformationPolicy,
} from "@tcg/lorcana-engine";

import { simulateAutomatedDeckMatch } from "./strategy-suite.js";
import type {
  StrategyDeckMatchInput,
  StrategyMatchSummary,
  StrategyDecisionLogEntry,
} from "./strategy-suite.js";
import type { DeckFixture } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";

export interface SelfPlayCandidateRecord {
  stableKey: string;
  family: string;
  /** Flat named feature map identical to inference-time encoding. */
  features: Record<string, number>;
  /** True for the training label candidate (executed, or rollout-best for counterfactual data). */
  selected: boolean;
  /** Optional per-candidate value (e.g. 1-ply rollout outcome from the actor's perspective). */
  value?: number;
}

export interface SelfPlayDecisionRecord {
  matchId: string;
  seed: string;
  moveNumber: number;
  actorId?: PlayerId;
  turnNumber: number;
  /** +1 if the acting player won the game, -1 if they lost, 0 if no winner. */
  reward: number;
  /** Stable key of the executed candidate, if any (absent on fallback pass/concede). */
  selectedStableKey?: string;
  /** Information policy this decision was planned under (Fair = competition-legal). */
  informationPolicy?: StrategyInformationPolicy;
  /** Opponent knowledge source for this decision ("public-zones"/"none" Fair; "full-deck" Oracle). */
  opponentKnowledgeSource?: AutomatedActionOpponentKnowledgeSource;
  candidates: SelfPlayCandidateRecord[];
}

export interface GenerateSelfPlayDataOptions {
  playerOne: StrategyDeckMatchInput;
  playerTwo: StrategyDeckMatchInput;
  seed: string;
  matchId?: string;
  artifactRoot?: string;
  actionLimit?: number;
  turnLimit?: number;
  searchCaps?: Partial<AutomatedActionSearchCaps>;
}

export interface GenerateSelfPlayDataResult {
  summary: StrategyMatchSummary;
  records: SelfPlayDecisionRecord[];
}

function readDecisionTraces(path: string): StrategyDecisionLogEntry[] {
  const content = readFileSync(path, "utf8").trim();
  if (!content) {
    return [];
  }
  return content
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line) as StrategyDecisionLogEntry);
}

function rewardForActor(
  actorId: PlayerId | undefined,
  winner: PlayerId | undefined,
): number {
  if (!winner || !actorId) {
    return 0;
  }
  return actorId === winner ? 1 : -1;
}

/**
 * Run one self-play game and return per-decision candidate-ranking records.
 * Deterministic for a fixed `seed` (Lorcanito threads `seed` through `ctx.random`).
 */
export function generateSelfPlayMatchData(
  options: GenerateSelfPlayDataOptions,
): GenerateSelfPlayDataResult {
  const summary = simulateAutomatedDeckMatch({
    matchId: options.matchId,
    seed: options.seed,
    playerOne: options.playerOne,
    playerTwo: options.playerTwo,
    ...(options.artifactRoot ? { artifactRoot: options.artifactRoot } : {}),
    ...(options.actionLimit !== undefined ? { actionLimit: options.actionLimit } : {}),
    ...(options.turnLimit !== undefined ? { turnLimit: options.turnLimit } : {}),
    ...(options.searchCaps ? { searchCaps: options.searchCaps } : {}),
  });

  const traces = readDecisionTraces(summary.artifactPaths.strategyDecisions);
  const records: SelfPlayDecisionRecord[] = [];

  for (const trace of traces) {
    if (trace.kind !== "execution") {
      continue;
    }
    // Only learn from decision points that had a real choice between ≥2 candidates.
    if (trace.orderedCandidates.length < 2) {
      continue;
    }

    const selectedStableKey = trace.selectedCandidate?.stableKey;
    const candidates: SelfPlayCandidateRecord[] = trace.orderedCandidates.map(
      (candidate: AutomatedActionCandidateSummary) => ({
        stableKey: candidate.stableKey,
        family: candidate.family,
        features: encodeCandidateSummaryFeatures(candidate),
        selected: selectedStableKey !== undefined && candidate.stableKey === selectedStableKey,
      }),
    );

    records.push({
      matchId: trace.matchId,
      seed: trace.seed,
      moveNumber: trace.moveNumber,
      ...(trace.actorId ? { actorId: trace.actorId } : {}),
      turnNumber: trace.turnNumber,
      reward: rewardForActor(trace.actorId, summary.winner),
      ...(selectedStableKey ? { selectedStableKey } : {}),
      ...(trace.informationPolicy ? { informationPolicy: trace.informationPolicy } : {}),
      ...(trace.opponentKnowledgeSource
        ? { opponentKnowledgeSource: trace.opponentKnowledgeSource }
        : {}),
      candidates,
    });
  }

  return { summary, records };
}

// ---------------------------------------------------------------------------
// Multi-game, deck-balanced, seat-swapped dataset generation (Phase 1, part B).
// ---------------------------------------------------------------------------

export interface DatasetDeckSpec {
  id: string;
  fixture: DeckFixture;
}

export interface GenerateSelfPlayDatasetOptions {
  /** Deck pool. Balanced schedule covers every ordered pair (both seats). */
  decks: DatasetDeckSpec[];
  /** Teacher strategy both seats use to generate self-play data. */
  teacher: AutomatedActionStrategy;
  teacherId?: string;
  /** Total games to play (round-robin over the balanced schedule). */
  games: number;
  seedPrefix: string;
  /** JSONL output path for decision records. */
  outputPath: string;
  /** Metadata JSON output path (defaults to outputPath + ".meta.json"). */
  metadataPath?: string;
  /** Artifact root for the harness's per-match traces (temp dir is fine). */
  artifactRoot?: string;
  searchCaps?: Partial<AutomatedActionSearchCaps>;
  actionLimit?: number;
  turnLimit?: number;
  /** Include same-deck mirror matchups in the schedule (default true). */
  includeMirrors?: boolean;
}

export interface SelfPlayGameMeta {
  index: number;
  matchId: string;
  seed: string;
  playerOneDeckId: string;
  playerTwoDeckId: string;
  winner?: PlayerId;
  endReason: string;
  deadlock: boolean;
  turns: number;
  actions: number;
  records: number;
}

export interface GenerateSelfPlayDatasetResult {
  outputPath: string;
  metadataPath: string;
  teacherId: string;
  /** Teacher information policy (Fair = competition-legal). */
  informationPolicy: StrategyInformationPolicy;
  /** Whether this dataset may be used as competition-legal promotion evidence (Fair only). */
  promotionEligible: boolean;
  /** Per-record opponent-knowledge-source counts ("public-zones"/"none" Fair; "full-deck" Oracle). */
  opponentKnowledgeSourceCounts: Record<string, number>;
  /** Records that observed full-deck (Oracle) opponent knowledge. Must be 0 for official Fair data. */
  oracleFullDeckRecords: number;
  gamesPlayed: number;
  totalRecords: number;
  recordsPerGame: number;
  completionRate: number;
  deadlockRate: number;
  fallback: { concede: number; passTurn: number };
  elapsedSeconds: number;
  gamesPerSecond: number;
  games: SelfPlayGameMeta[];
}

/** Ordered (seat-aware) matchup schedule: every pair in both seat orderings. */
function buildBalancedSchedule(
  decks: DatasetDeckSpec[],
  includeMirrors: boolean,
): Array<{ playerOne: DatasetDeckSpec; playerTwo: DatasetDeckSpec }> {
  const schedule: Array<{ playerOne: DatasetDeckSpec; playerTwo: DatasetDeckSpec }> = [];
  for (let i = 0; i < decks.length; i += 1) {
    for (let j = 0; j < decks.length; j += 1) {
      if (i === j && !includeMirrors) {
        continue;
      }
      schedule.push({ playerOne: decks[i]!, playerTwo: decks[j]! });
    }
  }
  return schedule;
}

/**
 * Generate a Phase-1 training dataset: many full self-play games with a balanced,
 * seat-swapped matchup schedule, streaming candidate-ranking records to JSONL and writing a
 * reproducibility metadata file. Deterministic given the seed prefix + schedule.
 */
export function generateSelfPlayDataset(
  options: GenerateSelfPlayDatasetOptions,
): GenerateSelfPlayDatasetResult {
  const teacherId = options.teacherId ?? options.teacher.name;
  const metadataPath = options.metadataPath ?? `${options.outputPath}.meta.json`;
  const schedule = buildBalancedSchedule(options.decks, options.includeMirrors ?? true);
  if (schedule.length === 0) {
    throw new Error("generateSelfPlayDataset: empty schedule (need >= 1 deck)");
  }

  mkdirSync(dirname(options.outputPath), { recursive: true });
  writeFileSync(options.outputPath, "");

  const informationPolicy: StrategyInformationPolicy = options.teacher.informationPolicy ?? "oracle";
  const games: SelfPlayGameMeta[] = [];
  let totalRecords = 0;
  let completed = 0;
  let deadlocks = 0;
  const fallback = { concede: 0, passTurn: 0 };
  const opponentKnowledgeSourceCounts: Record<string, number> = {};
  let oracleFullDeckRecords = 0;
  const start = performance.now();

  for (let index = 0; index < options.games; index += 1) {
    const pair = schedule[index % schedule.length]!;
    const seed = `${options.seedPrefix}:${index}`;
    const matchId = `${options.seedPrefix}-${index}-${pair.playerOne.id}-vs-${pair.playerTwo.id}`;

    const { summary, records } = generateSelfPlayMatchData({
      matchId,
      seed,
      ...(options.artifactRoot ? { artifactRoot: options.artifactRoot } : {}),
      ...(options.actionLimit !== undefined ? { actionLimit: options.actionLimit } : {}),
      ...(options.turnLimit !== undefined ? { turnLimit: options.turnLimit } : {}),
      ...(options.searchCaps ? { searchCaps: options.searchCaps } : {}),
      playerOne: {
        fixture: pair.playerOne.fixture,
        id: pair.playerOne.id,
        strategy: options.teacher,
        strategyId: teacherId,
      },
      playerTwo: {
        fixture: pair.playerTwo.fixture,
        id: pair.playerTwo.id,
        strategy: options.teacher,
        strategyId: teacherId,
      },
    });

    if (records.length > 0) {
      appendFileSync(
        options.outputPath,
        records.map((record) => JSON.stringify(record)).join("\n") + "\n",
        "utf8",
      );
    }
    for (const record of records) {
      const source = record.opponentKnowledgeSource ?? "unknown";
      opponentKnowledgeSourceCounts[source] = (opponentKnowledgeSourceCounts[source] ?? 0) + 1;
      if (source === "full-deck") {
        oracleFullDeckRecords += 1;
      }
    }
    totalRecords += records.length;
    if (summary.endReason === "winner") completed += 1;
    if (summary.deadlock) deadlocks += 1;
    fallback.concede += summary.fallbackCounts.concede;
    fallback.passTurn += summary.fallbackCounts.passTurn;

    games.push({
      index,
      matchId,
      seed,
      playerOneDeckId: pair.playerOne.id,
      playerTwoDeckId: pair.playerTwo.id,
      ...(summary.winner ? { winner: summary.winner } : {}),
      endReason: summary.endReason,
      deadlock: summary.deadlock,
      turns: summary.turns,
      actions: summary.actions,
      records: records.length,
    });
  }

  const elapsedSeconds = (performance.now() - start) / 1000;
  const result: GenerateSelfPlayDatasetResult = {
    outputPath: options.outputPath,
    metadataPath,
    teacherId,
    informationPolicy,
    promotionEligible: informationPolicy === "fair" && oracleFullDeckRecords === 0,
    opponentKnowledgeSourceCounts,
    oracleFullDeckRecords,
    gamesPlayed: options.games,
    totalRecords,
    recordsPerGame: options.games > 0 ? totalRecords / options.games : 0,
    completionRate: options.games > 0 ? completed / options.games : 0,
    deadlockRate: options.games > 0 ? deadlocks / options.games : 0,
    fallback,
    elapsedSeconds,
    gamesPerSecond: elapsedSeconds > 0 ? options.games / elapsedSeconds : 0,
    games,
  };

  writeFileSync(
    metadataPath,
    JSON.stringify(
      {
        seedPrefix: options.seedPrefix,
        deckIds: options.decks.map((deck) => deck.id),
        scheduleSize: schedule.length,
        includeMirrors: options.includeMirrors ?? true,
        searchCaps: options.searchCaps ?? null,
        ...result,
      },
      null,
      2,
    ),
    "utf8",
  );

  return result;
}
