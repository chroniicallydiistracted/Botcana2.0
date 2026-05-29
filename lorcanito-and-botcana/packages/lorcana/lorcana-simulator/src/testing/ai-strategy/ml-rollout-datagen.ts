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
 */
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

import {
  encodeCandidateSummaryFeatures,
  getLorcanaServerAuthoritativeSnapshot,
  loadLorcanaServerAuthoritativeSnapshot,
  computeAutomatedActionStateFingerprint,
  type AutomatedActionCandidate,
  type AutomatedActionCandidateSummary,
  type AutomatedActionPlanningContext,
  type AutomatedActionSearchCaps,
  type AutomatedActionStrategy,
  type LorcanaServer,
  type PlayerId,
} from "@tcg/lorcana-engine";
import { getLorcanaCardCatalogSync } from "@tcg/lorcana-cards/cards/sync";

import { createStrategyMatchEngine } from "./strategy-suite.js";
import type { DatasetDeckSpec, SelfPlayCandidateRecord } from "./ml-selfplay-datagen.js";

/**
 * Minimal structural view of the decision trace we read off the engine's traceSink. Using a
 * local shape (rather than importing the engine's full `AutomatedActionDecisionTrace`, which is
 * not re-exported from the package entry) keeps this file strictly typed.
 */
interface MinimalDecisionTrace {
  kind: string;
  actorId?: PlayerId;
  turnNumber: number;
  orderedCandidates: AutomatedActionCandidateSummary[];
}

// Match the eval harness's caps for main-game decisions so training features match inference.
const MAIN_SEARCH_CAPS: Partial<AutomatedActionSearchCaps> = {
  choiceIndices: 16,
  singerCombinations: 32,
  targetCombinationsPerFamily: 48,
  targetPool: 16,
};
// Smaller caps for rollout valuation (faster baseline continuation; value is still consistent).
const ROLLOUT_SEARCH_CAPS: Partial<AutomatedActionSearchCaps> = {
  choiceIndices: 8,
  singerCombinations: 16,
  targetCombinationsPerFamily: 16,
  targetPool: 8,
};

export interface RolloutDecisionRecord {
  matchId: string;
  seed: string;
  moveNumber: number;
  actorId: PlayerId;
  turnNumber: number;
  /** Per-decision advantage value(best) - mean(values); always > 0 for emitted records. */
  reward: number;
  selectedStableKey: string;
  candidates: SelfPlayCandidateRecord[];
}

export interface GenerateRolloutDatasetOptions {
  decks: DatasetDeckSpec[];
  teacher: AutomatedActionStrategy;
  teacherId?: string;
  games: number;
  seedPrefix: string;
  outputPath: string;
  metadataPath?: string;
  includeMirrors?: boolean;
  /** Candidates evaluated per labeled decision (top-N by teacher order). */
  candidatesPerDecision?: number;
  /** Max labeled decisions per game (bounds rollout cost). */
  maxLabelsPerGame?: number;
  /** Probability of labeling each eligible decision (deterministic, seeded). */
  labelProbability?: number;
  /** Step cap for a single rollout continuation. */
  rolloutMaxSteps?: number;
  /** Step cap for the main game. */
  mainMaxSteps?: number;
}

export interface GenerateRolloutDatasetResult {
  outputPath: string;
  metadataPath: string;
  teacherId: string;
  gamesPlayed: number;
  totalRecords: number;
  totalRollouts: number;
  recordsPerGame: number;
  completionRate: number;
  elapsedSeconds: number;
  gamesPerSecond: number;
  rolloutsPerSecond: number;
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

/**
 * Value of forcing `forcedStableKey` at `decisionState`, then baseline play to the end.
 * Returns +1 if `actorId` wins, -1 if it loses, 0 if no winner within the step cap.
 * Deterministic: identical inputs reproduce the exact same rollout.
 */
function rolloutCandidateValue(args: {
  rolloutServer: LorcanaServer | undefined;
  decisionState: unknown;
  cardsMaps: unknown;
  catalog: unknown;
  actorId: PlayerId;
  forcedStableKey: string;
  baseline: AutomatedActionStrategy;
  maxSteps: number;
}): { value: number; server: LorcanaServer } {
  const { decisionState, cardsMaps, catalog, actorId, forcedStableKey, baseline, maxSteps } = args;
  // Restore the decision state into the (reused) rollout server.
  const server = loadLorcanaServerAuthoritativeSnapshot(
    { state: structuredClone(decisionState), cardsMaps } as never,
    catalog as never,
    args.rolloutServer,
  );

  // Force the candidate under test, then play out with the baseline on both sides.
  server.takeAutomatedActionForCurrentActor({
    strategy: createForcingStrategy(baseline, forcedStableKey),
    searchCaps: ROLLOUT_SEARCH_CAPS,
  });

  let lastFingerprint = "";
  let repeats = 0;
  for (let step = 0; step < maxSteps; step += 1) {
    if (server.getWinner()) {
      break;
    }
    const result = server.takeAutomatedActionForCurrentActor({
      strategy: baseline,
      searchCaps: ROLLOUT_SEARCH_CAPS,
    });
    if (result.blocked) {
      break;
    }
    // Cheap repeated-state guard so a stalled line can't spin to the step cap.
    const fingerprint = computeAutomatedActionStateFingerprint(server.getState());
    if (fingerprint === lastFingerprint) {
      repeats += 1;
      if (repeats >= 6) {
        break;
      }
    } else {
      repeats = 0;
      lastFingerprint = fingerprint;
    }
  }

  const winner = server.getWinner();
  const value = winner ? (winner === actorId ? 1 : -1) : 0;
  return { value, server };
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

export function generateRolloutLabeledDataset(
  options: GenerateRolloutDatasetOptions,
): GenerateRolloutDatasetResult {
  const teacherId = options.teacherId ?? options.teacher.name;
  const metadataPath = options.metadataPath ?? `${options.outputPath}.meta.json`;
  const candidatesPerDecision = options.candidatesPerDecision ?? 4;
  const maxLabelsPerGame = options.maxLabelsPerGame ?? 12;
  const labelProbability = options.labelProbability ?? 0.25;
  const rolloutMaxSteps = options.rolloutMaxSteps ?? 400;
  const mainMaxSteps = options.mainMaxSteps ?? 400;
  const includeMirrors = options.includeMirrors ?? true;
  const schedule = buildBalancedSchedule(options.decks, includeMirrors);
  const catalog = getLorcanaCardCatalogSync();

  mkdirSync(dirname(options.outputPath), { recursive: true });
  writeFileSync(options.outputPath, "");

  let totalRecords = 0;
  let totalRollouts = 0;
  let completed = 0;
  const start = performance.now();

  for (let gameIndex = 0; gameIndex < options.games; gameIndex += 1) {
    const pair = schedule[gameIndex % schedule.length]!;
    const seed = `${options.seedPrefix}:${gameIndex}`;
    const matchId = `${options.seedPrefix}-${gameIndex}-${pair.playerOne.id}-vs-${pair.playerTwo.id}`;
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

    // Holder object (not a bare `let`) so TS keeps the union type after the closure mutates it.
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
      const decisionState = structuredClone(server.getState());
      const willLabel =
        labelsThisGame < maxLabelsPerGame && rng() < labelProbability;

      // Reset carries the union type so the post-call read isn't narrowed to `undefined`
      // (the engine writes the trace via the sink closure, which CFA can't see).
      traceHolder.trace = undefined as MinimalDecisionTrace | undefined;
      server.takeAutomatedActionForCurrentActor({
        strategy: options.teacher,
        traceSink,
        searchCaps: MAIN_SEARCH_CAPS,
      });
      moveNumber += 1;

      const trace = traceHolder.trace;
      if (
        !willLabel ||
        !trace ||
        trace.kind !== "execution" ||
        !trace.actorId ||
        trace.orderedCandidates.length < 2
      ) {
        continue;
      }

      const actorId = trace.actorId;
      const topN = trace.orderedCandidates.slice(0, candidatesPerDecision);
      const values: number[] = [];
      for (const candidate of topN) {
        const outcome = rolloutCandidateValue({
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
        values.push(outcome.value);
        totalRollouts += 1;
      }

      const meanValue = values.reduce((sum, value) => sum + value, 0) / values.length;
      let bestIndex = 0;
      for (let i = 1; i < values.length; i += 1) {
        if (values[i]! > values[bestIndex]!) {
          bestIndex = i;
        }
      }
      const advantage = values[bestIndex]! - meanValue;
      labelsThisGame += 1;
      if (advantage <= 0) {
        continue; // No contrast among candidates → no learning signal.
      }

      const record: RolloutDecisionRecord = {
        matchId,
        seed,
        moveNumber,
        actorId,
        turnNumber: trace.turnNumber,
        reward: advantage,
        selectedStableKey: topN[bestIndex]!.stableKey,
        candidates: topN.map((candidate, i) => ({
          stableKey: candidate.stableKey,
          family: candidate.family,
          features: encodeCandidateSummaryFeatures(candidate),
          selected: i === bestIndex,
          value: values[i]!,
        })),
      };
      appendFileSync(options.outputPath, `${JSON.stringify(record)}\n`, "utf8");
      totalRecords += 1;
    }
  }

  const elapsedSeconds = (performance.now() - start) / 1000;
  const result: GenerateRolloutDatasetResult = {
    outputPath: options.outputPath,
    metadataPath,
    teacherId,
    gamesPlayed: options.games,
    totalRecords,
    totalRollouts,
    recordsPerGame: options.games > 0 ? totalRecords / options.games : 0,
    completionRate: options.games > 0 ? completed / options.games : 0,
    elapsedSeconds,
    gamesPerSecond: elapsedSeconds > 0 ? options.games / elapsedSeconds : 0,
    rolloutsPerSecond: elapsedSeconds > 0 ? totalRollouts / elapsedSeconds : 0,
  };

  writeFileSync(
    metadataPath,
    JSON.stringify(
      {
        seedPrefix: options.seedPrefix,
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

  return result;
}
