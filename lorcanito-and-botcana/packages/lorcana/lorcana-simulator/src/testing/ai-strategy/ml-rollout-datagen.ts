/**
 * Responsibility: Phase-1.5 counterfactual training data via **1-ply rollout labeling**.
 *
 * The Phase-1 no-go root cause was single-teacher self-play data: the same state is always
 * resolved with the teacher's argmax, so the learner never sees the outcome of a *different*
 * candidate and the game-level reward is mostly seed/seat/deck noise. This module fixes the
 * data signal: at sampled decision points it snapshots the live state and, for each of the
 * top-N engine-validated candidates, restores that snapshot, forces that candidate, then rolls
 * the game out to the end with the baseline policy on both sides. Because Lorcanito is
 * deterministic given state+seed (`ctx.random` is part of the snapshot), one rollout per
 * candidate yields the exact baseline-continuation outcome — a clean per-candidate value.
 *
 * The training label is the argmax-value candidate (a one-step policy improvement over the
 * baseline), and the per-decision advantage is `value(best) - mean(values)`. Trained with
 * `train_policy.py --baseline-mode none`, this is supervised policy improvement, not noisy
 * REINFORCE. Lorcanito remains the sole rules authority; rollouts only re-rank/force its own
 * validated candidates.
 *
 * Pre-Phase-3 hardening: the forced first action is *verified* (via the engine traceSink) to be
 * exactly the intended candidate, executed under the SAME search caps that produced the
 * candidate (`MAIN_SEARCH_CAPS`), so no stableKey mismatch can silently value a different move.
 * A candidate that is missing/blocked/mismatched/failed is counted as a diagnostic and dropped
 * — it never receives a baseline-continuation value. Full counters land in the metadata JSON
 * and a per-decision sidecar (`*.diag.jsonl`). Deterministic game sharding
 * (`gameStart`/`gameStride`) lets Phase 3 split work without overlap or seed drift.
 */
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

import {
  encodeCandidateSummaryFeatures,
  loadLorcanaServerAuthoritativeSnapshot,
  computeAutomatedActionStateFingerprint,
  type AutomatedActionCandidate,
  type AutomatedActionCandidateSummary,
  type AutomatedActionOpponentKnowledgeSource,
  type AutomatedActionPlanningContext,
  type AutomatedActionSearchCaps,
  type AutomatedActionStrategy,
  type CardCatalog,
  type CardsMaps,
  type LorcanaServer,
  type LorcanaServerAuthoritativeSnapshot,
  type PlayerId,
  type StrategyInformationPolicy,
} from "@tcg/lorcana-engine";
import { getLorcanaCardCatalogSync } from "@tcg/lorcana-cards/cards/sync";

import { createStrategyMatchEngine } from "./strategy-suite.js";
import type { DatasetDeckSpec, SelfPlayCandidateRecord } from "./ml-selfplay-datagen.js";

type RolloutMatchState = LorcanaServerAuthoritativeSnapshot["state"];

/**
 * Minimal structural view of the decision trace we read off the engine's traceSink. Using a
 * local shape (rather than importing the engine's full `AutomatedActionDecisionTrace`, which is
 * not re-exported from the package entry) keeps this file strictly typed.
 */
interface MinimalDecisionTrace {
  kind: string;
  actorId?: PlayerId;
  turnNumber: number;
  selectedCandidate?: { stableKey: string };
  orderedCandidates: AutomatedActionCandidateSummary[];
  informationPolicy?: StrategyInformationPolicy;
  opponentKnowledgeSource?: AutomatedActionOpponentKnowledgeSource;
}

// Match the eval harness's caps for main-game decisions so training features match inference.
const MAIN_SEARCH_CAPS: Partial<AutomatedActionSearchCaps> = {
  choiceIndices: 16,
  singerCombinations: 32,
  targetCombinationsPerFamily: 48,
  targetPool: 16,
};
// Smaller caps for the baseline *continuation* after the forced first action (faster; the
// forced action itself uses MAIN_SEARCH_CAPS so its candidate set matches the main decision).
const ROLLOUT_SEARCH_CAPS: Partial<AutomatedActionSearchCaps> = {
  choiceIndices: 8,
  singerCombinations: 16,
  targetCombinationsPerFamily: 16,
  targetPool: 8,
};

/** Why a forced candidate did or did not receive a value. */
export type ForcedCandidateStatus =
  | "selected" // forced candidate present + executed + confirmed as the first action
  | "missing" // forced stableKey not present in the restored decision's candidate list
  | "executionFailed" // the forced action's command failed
  | "blocked" // engine fell back to passTurn/concede instead of acting
  | "mismatch"; // a different candidate was executed than the one forced

/** How a baseline continuation ended (only meaningful when the forced action was "selected"). */
export type RolloutEndStatus =
  | "completed"
  | "noWinner"
  | "stepCap"
  | "blocked"
  | "repeatedStateStop";

export interface RolloutCandidateRecord extends SelfPlayCandidateRecord {
  forcedStatus: ForcedCandidateStatus;
  rolloutEnd?: RolloutEndStatus;
}

export interface RolloutDecisionRecord {
  matchId: string;
  seed: string;
  gameIndex: number;
  moveNumber: number;
  actorId: PlayerId;
  actorSeat: PlayerId;
  turnNumber: number;
  /** Per-decision advantage value(best) - mean(values); always > 0 for emitted records. */
  reward: number;
  selectedStableKey: string;
  /** Information policy this decision was planned under (Fair = competition-legal). */
  informationPolicy?: StrategyInformationPolicy;
  /** Opponent knowledge source ("public-zones"/"none" Fair; "full-deck" Oracle). */
  opponentKnowledgeSource?: AutomatedActionOpponentKnowledgeSource;
  candidates: RolloutCandidateRecord[];
}

export interface RolloutDatasetCounters {
  // Forced-candidate correctness (per candidate evaluated).
  forcedCandidateAttempted: number;
  forcedCandidateSelected: number;
  forcedCandidateMissing: number;
  forcedCandidateExecutionFailed: number;
  forcedCandidateBlocked: number;
  forcedCandidateMismatch: number;
  // Rollout continuation outcomes (per successfully-forced candidate).
  rolloutCompleted: number;
  rolloutNoWinner: number;
  rolloutStepCap: number;
  rolloutBlocked: number;
  rolloutRepeatedStateStop: number;
  // Label-quality (per decision).
  eligibleDecisions: number;
  sampledDecisions: number;
  emittedRecords: number;
  noContrastDecisions: number;
  skippedSingleCandidateDecisions: number;
  skippedNoTrace: number;
  skippedNoActor: number;
  /** Decision dropped because fewer than 2 candidates produced a *verified* forced value. */
  skippedInsufficientVerifiedCandidates: number;
  /** Subset of the above where at least one candidate's forced action missing/blocked/failed/mismatched. */
  skippedForcedCandidateFailed: number;
  /** Emitted records that observed full-deck (Oracle) opponent knowledge. Must be 0 for official Fair data. */
  oracleFullDeckDecisions: number;
}

export interface RolloutDatasetDistributions {
  averageCandidatesPerDecision: number;
  averageRolloutsPerRecord: number;
  valueDistributionByCandidate: Record<string, number>; // "-1" | "0" | "1"
  advantageDistribution: Record<string, number>; // bucketed
  selectedFamilyDistribution: Record<string, number>;
  candidateFamilyDistribution: Record<string, number>;
  recordsByDeckPair: Record<string, number>;
  recordsByActorSeat: Record<string, number>;
  recordsByTurnNumberBucket: Record<string, number>;
}

export interface GenerateRolloutDatasetOptions {
  decks: DatasetDeckSpec[];
  teacher: AutomatedActionStrategy;
  teacherId?: string;
  /** Length of the GLOBAL game schedule (shared across shards). */
  games: number;
  seedPrefix: string;
  outputPath: string;
  metadataPath?: string;
  diagnosticsPath?: string;
  includeMirrors?: boolean;
  candidatesPerDecision?: number;
  maxLabelsPerGame?: number;
  labelProbability?: number;
  rolloutMaxSteps?: number;
  mainMaxSteps?: number;
  /** Deterministic sharding: first global game index this shard plays (default 0). */
  gameStart?: number;
  /** Deterministic sharding: stride over global game indexes (default 1). */
  gameStride?: number;
  /** Optional shard identity for metadata/reporting. */
  shardIndex?: number;
  shardCount?: number;
}

export interface GenerateRolloutDatasetResult {
  outputPath: string;
  metadataPath: string;
  diagnosticsPath: string;
  teacherId: string;
  /** Information policy of the rollout teacher + continuation (Fair = competition-legal). */
  informationPolicy: StrategyInformationPolicy;
  /** Rollout teacher == continuation strategy here (both sides roll out with the teacher). */
  continuationStrategyId: string;
  /** Whether this dataset may be used as competition-legal promotion evidence (Fair only). */
  promotionEligible: boolean;
  /** Per-emitted-record opponent-knowledge-source counts. */
  opponentKnowledgeSourceCounts: Record<string, number>;
  gamesPlayed: number;
  gameIndexes: number[];
  seeds: string[];
  matchIds: string[];
  shardIndex: number;
  shardCount: number;
  gameStart: number;
  gameStride: number;
  totalRecords: number;
  totalRollouts: number;
  recordsPerGame: number;
  completionRate: number;
  elapsedSeconds: number;
  gamesPerSecond: number;
  rolloutsPerSecond: number;
  counters: RolloutDatasetCounters;
  distributions: RolloutDatasetDistributions;
}

function splitmix32(seedValue: number): () => number {
  let state = seedValue >>> 0;
  return () => {
    state = (state + 0x9e3779b9) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 16), 0x21f0aaad);
    z = Math.imul(z ^ (z >>> 15), 0x735a2d97);
    z = z ^ (z >>> 15);
    return (z >>> 0) / 0x100000000;
  };
}

function hashString(value: string): number {
  let hash = 0x811c9dc5;
  for (let index = 0; index < value.length; index += 1) {
    hash = Math.imul(hash ^ value.charCodeAt(index), 0x01000193);
  }
  return hash >>> 0;
}

/** A strategy that forces a target candidate (by stableKey) to the front of the base order. */
function createForcingStrategy(
  base: AutomatedActionStrategy,
  stableKey: string,
): AutomatedActionStrategy {
  return {
    name: "force-candidate",
    // Inherit the base policy so the forced-action enumeration runs under the SAME information
    // boundary as the teacher (Fair must stay Fair — without this, the planner defaults the
    // policy-less forcing strategy to Oracle and would leak hidden deck knowledge into rollouts).
    ...(base.informationPolicy ? { informationPolicy: base.informationPolicy } : {}),
    summarizeCandidates(
      context: AutomatedActionPlanningContext,
      candidates: readonly AutomatedActionCandidate[],
    ): AutomatedActionCandidateSummary[] {
      const ordered = base.summarizeCandidates(context, candidates);
      const index = ordered.findIndex((summary) => summary.stableKey === stableKey);
      if (index <= 0) {
        return ordered;
      }
      const picked = ordered[index]!;
      return [picked, ...ordered.filter((_, position) => position !== index)];
    },
  };
}

interface ForcedRolloutOutcome {
  forcedStatus: ForcedCandidateStatus;
  rolloutEnd?: RolloutEndStatus;
  value: number | null;
  server: LorcanaServer;
}

/**
 * Restore `decisionState`, force `forcedStableKey` as the first action (verified via traceSink
 * under MAIN_SEARCH_CAPS so the candidate set matches the main decision), then play out with
 * the baseline. Returns a value only when the forced candidate was actually the executed move.
 * Deterministic: identical inputs reproduce the exact same outcome.
 */
function rolloutForcedCandidate(args: {
  rolloutServer: LorcanaServer | undefined;
  decisionState: RolloutMatchState;
  cardsMaps: CardsMaps;
  catalog: CardCatalog;
  actorId: PlayerId;
  forcedStableKey: string;
  baseline: AutomatedActionStrategy;
  maxSteps: number;
}): ForcedRolloutOutcome {
  const { decisionState, cardsMaps, catalog, actorId, forcedStableKey, baseline, maxSteps } = args;
  // Authoritative *state* snapshot WITHOUT the undoStack. Rollout simulation only steps the
  // game forward via takeAutomatedActionForCurrentActor and never calls undo, so the undoStack
  // is irrelevant to rollout determinism (`LorcanaServerAuthoritativeSnapshot.undoStack` is
  // optional — see serialization.ts; we deliberately do not call getLorcanaServerAuthoritativeSnapshot
  // to avoid cloning a growing undoStack per candidate). structuredClone makes a private,
  // mutable copy so the rollout cannot leak state across candidates or mutate the main game;
  // ctx.random is part of `state`, so the restore is exactly deterministic.
  const snapshot: LorcanaServerAuthoritativeSnapshot = {
    state: structuredClone(decisionState),
    cardsMaps,
  };
  const server = loadLorcanaServerAuthoritativeSnapshot(snapshot, catalog, args.rolloutServer);

  // Force the candidate under test under MAIN_SEARCH_CAPS (same enumeration as the main
  // decision) and verify via the trace that it was actually the executed first action.
  const forcedHolder: { trace?: MinimalDecisionTrace } = {};
  const forcedSink = {
    push(trace: MinimalDecisionTrace) {
      forcedHolder.trace = trace;
    },
  };
  const forcedResult = server.takeAutomatedActionForCurrentActor({
    strategy: createForcingStrategy(baseline, forcedStableKey),
    traceSink: forcedSink,
    searchCaps: MAIN_SEARCH_CAPS,
  });

  const forcedTrace: MinimalDecisionTrace | undefined = forcedHolder.trace;
  const present =
    forcedTrace?.orderedCandidates.some((candidate) => candidate.stableKey === forcedStableKey) ===
    true;
  if (!present) {
    return { forcedStatus: "missing", value: null, server };
  }
  if (forcedResult.fallbackTaken || forcedResult.blocked) {
    return { forcedStatus: "blocked", value: null, server };
  }
  if (!forcedResult.finalResult.success) {
    return { forcedStatus: "executionFailed", value: null, server };
  }
  if (forcedTrace?.selectedCandidate?.stableKey !== forcedStableKey) {
    return { forcedStatus: "mismatch", value: null, server };
  }

  // Forced action confirmed. Continue with the baseline on both sides (cheaper caps).
  let rolloutEnd: RolloutEndStatus = "stepCap";
  let lastFingerprint = "";
  let repeats = 0;
  for (let step = 0; step < maxSteps; step += 1) {
    if (server.getWinner()) {
      rolloutEnd = "completed";
      break;
    }
    const result = server.takeAutomatedActionForCurrentActor({
      strategy: baseline,
      searchCaps: ROLLOUT_SEARCH_CAPS,
    });
    if (result.blocked) {
      rolloutEnd = "blocked";
      break;
    }
    const fingerprint = computeAutomatedActionStateFingerprint(server.getState());
    if (fingerprint === lastFingerprint) {
      repeats += 1;
      if (repeats >= 6) {
        rolloutEnd = "repeatedStateStop";
        break;
      }
    } else {
      repeats = 0;
      lastFingerprint = fingerprint;
    }
  }

  const winner = server.getWinner();
  // Preserve step-cap exhaustion as its OWN ending (do not fold it into noWinner). The loop
  // only breaks early for a winner ("completed"), a blocked engine state, or a repeated-state
  // stall, so reaching here with the default means maxSteps was exhausted = "stepCap". A winner
  // detected exactly at the cap boundary (the final step ended the game) is reclassified as
  // completed; blocked / repeatedStateStop set by the loop are left intact.
  if (winner && rolloutEnd !== "blocked" && rolloutEnd !== "repeatedStateStop") {
    rolloutEnd = "completed";
  }
  const value = winner ? (winner === actorId ? 1 : -1) : 0;
  return { forcedStatus: "selected", rolloutEnd, value, server };
}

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

/** Global game indexes this shard plays: [gameStart, games) stepping by gameStride. */
export function resolveShardGameIndexes(
  games: number,
  gameStart: number,
  gameStride: number,
): number[] {
  const indexes: number[] = [];
  for (let g = gameStart; g < games; g += Math.max(1, gameStride)) {
    indexes.push(g);
  }
  return indexes;
}

function turnBucket(turnNumber: number): string {
  if (turnNumber <= 3) return "opening(0-3)";
  if (turnNumber <= 7) return "early(4-7)";
  if (turnNumber <= 12) return "mid(8-12)";
  return "late(13+)";
}

function advantageBucket(advantage: number): string {
  if (advantage <= 0.34) return "(0,0.34]";
  if (advantage <= 0.67) return "(0.34,0.67]";
  if (advantage <= 1.0) return "(0.67,1.0]";
  return "(1.0,2.0]";
}

export function generateRolloutLabeledDataset(
  options: GenerateRolloutDatasetOptions,
): GenerateRolloutDatasetResult {
  const teacherId = options.teacherId ?? options.teacher.name;
  const metadataPath = options.metadataPath ?? `${options.outputPath}.meta.json`;
  const diagnosticsPath = options.diagnosticsPath ?? `${options.outputPath}.diag.jsonl`;
  const candidatesPerDecision = options.candidatesPerDecision ?? 4;
  const maxLabelsPerGame = options.maxLabelsPerGame ?? 12;
  const labelProbability = options.labelProbability ?? 0.25;
  const rolloutMaxSteps = options.rolloutMaxSteps ?? 400;
  const mainMaxSteps = options.mainMaxSteps ?? 400;
  const includeMirrors = options.includeMirrors ?? true;
  const gameStart = options.gameStart ?? 0;
  const gameStride = Math.max(1, options.gameStride ?? 1);
  const shardIndex = options.shardIndex ?? 0;
  const shardCount = options.shardCount ?? 1;
  const schedule = buildBalancedSchedule(options.decks, includeMirrors);
  if (schedule.length === 0) {
    throw new Error("generateRolloutLabeledDataset: empty schedule (need >= 1 deck)");
  }
  const catalog = getLorcanaCardCatalogSync();
  const gameIndexes = resolveShardGameIndexes(options.games, gameStart, gameStride);

  mkdirSync(dirname(options.outputPath), { recursive: true });
  writeFileSync(options.outputPath, "");
  writeFileSync(diagnosticsPath, "");

  const counters: RolloutDatasetCounters = {
    forcedCandidateAttempted: 0,
    forcedCandidateSelected: 0,
    forcedCandidateMissing: 0,
    forcedCandidateExecutionFailed: 0,
    forcedCandidateBlocked: 0,
    forcedCandidateMismatch: 0,
    rolloutCompleted: 0,
    rolloutNoWinner: 0,
    rolloutStepCap: 0,
    rolloutBlocked: 0,
    rolloutRepeatedStateStop: 0,
    eligibleDecisions: 0,
    sampledDecisions: 0,
    emittedRecords: 0,
    noContrastDecisions: 0,
    skippedSingleCandidateDecisions: 0,
    skippedNoTrace: 0,
    skippedNoActor: 0,
    skippedInsufficientVerifiedCandidates: 0,
    skippedForcedCandidateFailed: 0,
    oracleFullDeckDecisions: 0,
  };
  const teacherInformationPolicy: StrategyInformationPolicy =
    options.teacher.informationPolicy ?? "oracle";
  const opponentKnowledgeSourceCounts: Record<string, number> = {};
  const valueDist: Record<string, number> = { "-1": 0, "0": 0, "1": 0 };
  const advantageDist: Record<string, number> = {};
  const selectedFamilyDist: Record<string, number> = {};
  const candidateFamilyDist: Record<string, number> = {};
  const recordsByDeckPair: Record<string, number> = {};
  const recordsByActorSeat: Record<string, number> = {};
  const recordsByTurnNumberBucket: Record<string, number> = {};

  const seeds: string[] = [];
  const matchIds: string[] = [];
  let totalRecords = 0;
  let totalRollouts = 0;
  let candidatesEvaluatedTotal = 0;
  let rolloutsInEmittedRecords = 0;
  let completed = 0;
  const start = performance.now();

  const recordEnd = (end: RolloutEndStatus): void => {
    if (end === "completed") counters.rolloutCompleted += 1;
    else if (end === "noWinner") counters.rolloutNoWinner += 1;
    else if (end === "stepCap") counters.rolloutStepCap += 1;
    else if (end === "blocked") counters.rolloutBlocked += 1;
    else counters.rolloutRepeatedStateStop += 1;
  };
  const recordForcedStatus = (status: ForcedCandidateStatus): void => {
    counters.forcedCandidateAttempted += 1;
    if (status === "selected") counters.forcedCandidateSelected += 1;
    else if (status === "missing") counters.forcedCandidateMissing += 1;
    else if (status === "executionFailed") counters.forcedCandidateExecutionFailed += 1;
    else if (status === "blocked") counters.forcedCandidateBlocked += 1;
    else counters.forcedCandidateMismatch += 1;
  };

  for (const gameIndex of gameIndexes) {
    const pair = schedule[gameIndex % schedule.length]!;
    const seed = `${options.seedPrefix}:${gameIndex}`;
    const matchId = `${options.seedPrefix}-${gameIndex}-${pair.playerOne.id}-vs-${pair.playerTwo.id}`;
    seeds.push(seed);
    matchIds.push(matchId);
    const deckPairKey = `${pair.playerOne.id}__vs__${pair.playerTwo.id}`;

    const engine = createStrategyMatchEngine({
      playerOneCards: pair.playerOne.fixture.cards,
      playerTwoCards: pair.playerTwo.fixture.cards,
      seed,
    });
    const server = engine.asServer();
    const cardsMaps = engine.getCardsMaps();
    const rng = splitmix32(hashString(seed));
    let rolloutServer: LorcanaServer | undefined;
    let labelsThisGame = 0;
    let moveNumber = 0;

    const traceHolder: { trace?: MinimalDecisionTrace } = {};
    const traceSink = {
      push(trace: MinimalDecisionTrace) {
        traceHolder.trace = trace;
      },
    };

    for (let step = 0; step < mainMaxSteps; step += 1) {
      if (server.getWinner()) {
        completed += 1;
        break;
      }

      // Snapshot BEFORE acting so rollouts branch from this exact decision state.
      const decisionState = structuredClone(server.getState()) as RolloutMatchState;
      const willLabel = labelsThisGame < maxLabelsPerGame && rng() < labelProbability;

      traceHolder.trace = undefined as MinimalDecisionTrace | undefined;
      server.takeAutomatedActionForCurrentActor({
        strategy: options.teacher,
        traceSink,
        searchCaps: MAIN_SEARCH_CAPS,
      });
      moveNumber += 1;

      if (!willLabel) {
        continue;
      }
      counters.sampledDecisions += 1;

      const trace = traceHolder.trace;
      if (!trace || trace.kind !== "execution") {
        counters.skippedNoTrace += 1;
        continue;
      }
      if (!trace.actorId) {
        counters.skippedNoActor += 1;
        continue;
      }
      if (trace.orderedCandidates.length < 2) {
        counters.skippedSingleCandidateDecisions += 1;
        continue;
      }
      counters.eligibleDecisions += 1;

      const actorId = trace.actorId;
      const actorSeat = actorId;
      const topN = trace.orderedCandidates.slice(0, candidatesPerDecision);
      candidatesEvaluatedTotal += topN.length;

      // Value only candidates whose forced first action was verified as that exact candidate.
      const valued: Array<{ candidate: AutomatedActionCandidateSummary; value: number }> = [];
      const candidateDiag: Array<{
        stableKey: string;
        family: string;
        forcedStatus: ForcedCandidateStatus;
        rolloutEnd?: RolloutEndStatus;
        value: number | null;
      }> = [];
      let forcedFailureInDecision = false;

      for (const candidate of topN) {
        const outcome = rolloutForcedCandidate({
          rolloutServer,
          decisionState,
          cardsMaps,
          catalog,
          actorId,
          forcedStableKey: candidate.stableKey,
          baseline: options.teacher,
          maxSteps: rolloutMaxSteps,
        });
        rolloutServer = outcome.server;
        totalRollouts += 1;
        recordForcedStatus(outcome.forcedStatus);
        candidateDiag.push({
          stableKey: candidate.stableKey,
          family: candidate.family,
          forcedStatus: outcome.forcedStatus,
          ...(outcome.rolloutEnd ? { rolloutEnd: outcome.rolloutEnd } : {}),
          value: outcome.value,
        });
        if (outcome.forcedStatus === "selected" && outcome.value !== null) {
          if (outcome.rolloutEnd) recordEnd(outcome.rolloutEnd);
          valued.push({ candidate, value: outcome.value });
        } else {
          forcedFailureInDecision = true;
        }
      }

      // Sidecar per-decision candidate-level rollout status (every sampled, eligible decision).
      appendFileSync(
        diagnosticsPath,
        `${JSON.stringify({ matchId, gameIndex, moveNumber, actorId, turnNumber: trace.turnNumber, candidates: candidateDiag })}\n`,
        "utf8",
      );

      labelsThisGame += 1;

      // A decision needs >= 2 *verified* candidate values to define a contrast/advantage.
      if (valued.length < 2) {
        counters.skippedInsufficientVerifiedCandidates += 1;
        if (forcedFailureInDecision) {
          counters.skippedForcedCandidateFailed += 1;
        }
        continue;
      }

      for (const entry of valued) {
        valueDist[String(entry.value)] = (valueDist[String(entry.value)] ?? 0) + 1;
        candidateFamilyDist[entry.candidate.family] =
          (candidateFamilyDist[entry.candidate.family] ?? 0) + 1;
      }

      const meanValue = valued.reduce((sum, entry) => sum + entry.value, 0) / valued.length;
      let bestIndex = 0;
      for (let i = 1; i < valued.length; i += 1) {
        if (valued[i]!.value > valued[bestIndex]!.value) {
          bestIndex = i;
        }
      }
      const advantage = valued[bestIndex]!.value - meanValue;
      if (advantage <= 0) {
        counters.noContrastDecisions += 1;
        continue; // No contrast among verified candidates → no learning signal.
      }

      const bestCandidate = valued[bestIndex]!.candidate;
      const decisionPolicy = trace.informationPolicy ?? teacherInformationPolicy;
      const decisionKnowledgeSource = trace.opponentKnowledgeSource;
      opponentKnowledgeSourceCounts[decisionKnowledgeSource ?? "unknown"] =
        (opponentKnowledgeSourceCounts[decisionKnowledgeSource ?? "unknown"] ?? 0) + 1;
      if (decisionKnowledgeSource === "full-deck") {
        counters.oracleFullDeckDecisions += 1;
      }
      const record: RolloutDecisionRecord = {
        matchId,
        seed,
        gameIndex,
        moveNumber,
        actorId,
        actorSeat,
        turnNumber: trace.turnNumber,
        reward: advantage,
        selectedStableKey: bestCandidate.stableKey,
        ...(decisionPolicy ? { informationPolicy: decisionPolicy } : {}),
        ...(decisionKnowledgeSource ? { opponentKnowledgeSource: decisionKnowledgeSource } : {}),
        candidates: valued.map((entry, i) => ({
          stableKey: entry.candidate.stableKey,
          family: entry.candidate.family,
          features: encodeCandidateSummaryFeatures(entry.candidate),
          selected: i === bestIndex,
          value: entry.value,
          forcedStatus: "selected",
        })),
      };
      appendFileSync(options.outputPath, `${JSON.stringify(record)}\n`, "utf8");
      totalRecords += 1;
      counters.emittedRecords += 1;
      rolloutsInEmittedRecords += valued.length;

      advantageDist[advantageBucket(advantage)] =
        (advantageDist[advantageBucket(advantage)] ?? 0) + 1;
      selectedFamilyDist[bestCandidate.family] =
        (selectedFamilyDist[bestCandidate.family] ?? 0) + 1;
      recordsByDeckPair[deckPairKey] = (recordsByDeckPair[deckPairKey] ?? 0) + 1;
      recordsByActorSeat[actorSeat] = (recordsByActorSeat[actorSeat] ?? 0) + 1;
      recordsByTurnNumberBucket[turnBucket(trace.turnNumber)] =
        (recordsByTurnNumberBucket[turnBucket(trace.turnNumber)] ?? 0) + 1;
    }
  }

  const elapsedSeconds = (performance.now() - start) / 1000;
  const gamesPlayed = gameIndexes.length;
  const distributions: RolloutDatasetDistributions = {
    averageCandidatesPerDecision:
      counters.eligibleDecisions > 0 ? candidatesEvaluatedTotal / counters.eligibleDecisions : 0,
    averageRolloutsPerRecord: totalRecords > 0 ? rolloutsInEmittedRecords / totalRecords : 0,
    valueDistributionByCandidate: valueDist,
    advantageDistribution: advantageDist,
    selectedFamilyDistribution: selectedFamilyDist,
    candidateFamilyDistribution: candidateFamilyDist,
    recordsByDeckPair,
    recordsByActorSeat,
    recordsByTurnNumberBucket,
  };
  const result: GenerateRolloutDatasetResult = {
    outputPath: options.outputPath,
    metadataPath,
    diagnosticsPath,
    teacherId,
    informationPolicy: teacherInformationPolicy,
    continuationStrategyId: teacherId,
    promotionEligible:
      teacherInformationPolicy === "fair" && counters.oracleFullDeckDecisions === 0,
    opponentKnowledgeSourceCounts,
    gamesPlayed,
    gameIndexes,
    seeds,
    matchIds,
    shardIndex,
    shardCount,
    gameStart,
    gameStride,
    totalRecords,
    totalRollouts,
    recordsPerGame: gamesPlayed > 0 ? totalRecords / gamesPlayed : 0,
    completionRate: gamesPlayed > 0 ? completed / gamesPlayed : 0,
    elapsedSeconds,
    gamesPerSecond: elapsedSeconds > 0 ? gamesPlayed / elapsedSeconds : 0,
    rolloutsPerSecond: elapsedSeconds > 0 ? totalRollouts / elapsedSeconds : 0,
    counters,
    distributions,
  };

  writeFileSync(
    metadataPath,
    JSON.stringify(
      {
        schemaVersion: "lorcana-rollout-dataset-v3",
        seedPrefix: options.seedPrefix,
        rolloutTeacherStrategyId: teacherId,
        deckIds: options.decks.map((deck) => deck.id),
        candidatesPerDecision,
        maxLabelsPerGame,
        labelProbability,
        rolloutMaxSteps,
        mainSearchCaps: MAIN_SEARCH_CAPS,
        rolloutSearchCaps: ROLLOUT_SEARCH_CAPS,
        ...result,
      },
      null,
      2,
    ),
    "utf8",
  );
  writeFileSync(`${metadataPath}.report.md`, renderRolloutDatasetReport(result), "utf8");

  return result;
}

/** Human-readable shard report: is this shard's data useful before training? */
export function renderRolloutDatasetReport(result: GenerateRolloutDatasetResult): string {
  const c = result.counters;
  const d = result.distributions;
  const lines: string[] = [];
  lines.push(`# Rollout dataset shard ${result.shardIndex}/${result.shardCount}`);
  lines.push("");
  lines.push(`- Teacher: ${result.teacherId}`);
  lines.push(
    `- Information policy: **${result.informationPolicy}** ` +
      `(promotionEligible=${result.promotionEligible}, ` +
      `oracleFullDeckDecisions=${result.counters.oracleFullDeckDecisions})`,
  );
  lines.push(
    `- Opponent knowledge sources: ${JSON.stringify(result.opponentKnowledgeSourceCounts)}`,
  );
  lines.push(`- Games: ${result.gamesPlayed} (indexes ${result.gameIndexes.join(", ")})`);
  lines.push(`- gameStart=${result.gameStart} gameStride=${result.gameStride}`);
  lines.push(`- Records: **${result.totalRecords}** (${result.recordsPerGame.toFixed(2)}/game)`);
  lines.push(`- Rollouts: ${result.totalRollouts} (${result.rolloutsPerSecond.toFixed(2)}/s)`);
  lines.push(`- Completion rate: ${(result.completionRate * 100).toFixed(0)}%`);
  lines.push("");
  lines.push("## Forced-candidate correctness");
  lines.push(`- attempted ${c.forcedCandidateAttempted}, selected ${c.forcedCandidateSelected}`);
  lines.push(
    `- missing ${c.forcedCandidateMissing}, mismatch ${c.forcedCandidateMismatch}, ` +
      `executionFailed ${c.forcedCandidateExecutionFailed}, blocked ${c.forcedCandidateBlocked}`,
  );
  const integrity =
    c.forcedCandidateMissing + c.forcedCandidateMismatch + c.forcedCandidateExecutionFailed;
  lines.push(`- **forced-action integrity: ${integrity === 0 ? "CLEAN" : "DEGRADED"}**`);
  lines.push("");
  lines.push("## Rollout endings");
  lines.push(
    `- completed ${c.rolloutCompleted}, noWinner ${c.rolloutNoWinner}, ` +
      `stepCap ${c.rolloutStepCap}, blocked ${c.rolloutBlocked}, ` +
      `repeatedStateStop ${c.rolloutRepeatedStateStop}`,
  );
  lines.push("");
  lines.push("## Label quality");
  lines.push(
    `- sampled ${c.eligibleDecisions} eligible / ${c.sampledDecisions} drawn; ` +
      `emitted ${c.emittedRecords}; noContrast ${c.noContrastDecisions}`,
  );
  lines.push(
    `- skipped: singleCandidate ${c.skippedSingleCandidateDecisions}, noTrace ${c.skippedNoTrace}, ` +
      `noActor ${c.skippedNoActor}, insufficientVerified ${c.skippedInsufficientVerifiedCandidates}, ` +
      `forcedFailed ${c.skippedForcedCandidateFailed}`,
  );
  lines.push(`- avg candidates/decision: ${d.averageCandidatesPerDecision.toFixed(2)}`);
  lines.push(`- value dist (candidate): ${JSON.stringify(d.valueDistributionByCandidate)}`);
  lines.push(`- advantage dist: ${JSON.stringify(d.advantageDistribution)}`);
  lines.push(`- selected family dist: ${JSON.stringify(d.selectedFamilyDistribution)}`);
  lines.push(`- records by seat: ${JSON.stringify(d.recordsByActorSeat)}`);
  lines.push(`- records by turn bucket: ${JSON.stringify(d.recordsByTurnNumberBucket)}`);
  lines.push("");
  return lines.join("\n");
}
