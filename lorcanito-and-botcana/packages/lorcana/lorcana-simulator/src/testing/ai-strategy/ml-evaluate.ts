/**
 * Responsibility: deck-balanced, seat-swapped head-to-head evaluation of a learned linear
 * candidate policy vs the current champion/baseline strategy, using the real Lorcanito game
 * loop (`simulateAutomatedDeckMatch`). Produces the Phase-1 go/no-go report.
 *
 * Confound removal (the Phase-0 weakness): for every deck pair (X, Y) and repeat, we play a
 * *balanced cell* in which each strategy pilots each deck and occupies each seat, all sharing
 * the SAME seed so only the strategy/seat assignment differs:
 *   1. learned=X(P1) vs champion=Y(P2)
 *   2. champion=X(P1) vs learned=Y(P2)
 *   3. learned=Y(P1) vs champion=X(P2)
 *   4. champion=Y(P1) vs learned=X(P2)
 * Mirror cells (X==Y) collapse to games 1 & 2. This guarantees deck-balance and seat-balance
 * with zero deck/seat confound.
 *
 * Lorcanito remains the sole rules authority; both strategies only re-rank engine candidates.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

import type {
  AutomatedActionSearchCaps,
  AutomatedActionStrategy,
  PlayerId,
  StrategyInformationPolicy,
} from "@tcg/lorcana-engine";

import { simulateAutomatedDeckMatch } from "./strategy-suite.js";
import type { StrategyMatchSummary } from "./strategy-suite.js";
import type { DatasetDeckSpec } from "./ml-selfplay-datagen.js";

export interface EvalStrategySpec {
  id: string;
  strategy: AutomatedActionStrategy;
}

/** Per-game diagnostic rates used as a regression baseline (e.g. from a baseline-mirror run). */
export interface DiagnosticRates {
  completionRate: number;
  deadlockRate: number;
  fallbackPassTurnPerGame: number;
  fallbackConcedePerGame: number;
  validationRejectsPerGame: number;
  unsupportedSkipsPerGame: number;
}

export type DiagnosticGateMode = "off" | "absolute" | "baseline";

export interface DiagnosticGateConfig {
  /** off = smoke (not enforced), absolute = fixed thresholds, baseline = compare to a control. */
  mode?: DiagnosticGateMode;
  /** Required when mode === "baseline": the control's per-game diagnostic rates. */
  baseline?: DiagnosticRates;
  /** Minimum acceptable completion rate (absolute floor in both absolute/baseline modes). */
  minCompletionRate?: number;
  /** Allowed completion-rate drop vs baseline (baseline mode). */
  completionTolerance?: number;
  /** Multiplicative tolerance on per-game diagnostic rates vs baseline (e.g. 0.25 = +25%). */
  rateTolerance?: number;
  /** Additive per-game slack so tiny absolute counts don't trip the multiplicative test. */
  rateSlackPerGame?: number;
  /** Absolute per-game ceilings used in absolute mode. */
  absolute?: Partial<{
    fallbackConcedePerGame: number;
    fallbackPassTurnPerGame: number;
    validationRejectsPerGame: number;
    unsupportedSkipsPerGame: number;
  }>;
}

export interface RunBalancedEvaluationOptions {
  learned: EvalStrategySpec;
  champion: EvalStrategySpec;
  decks: DatasetDeckSpec[];
  /** Repeats per balanced cell (each cell = 2 or 4 games). Total games derived from this. */
  repeatsPerCell?: number;
  seedPrefix: string;
  artifactRoot?: string;
  searchCaps?: Partial<AutomatedActionSearchCaps>;
  actionLimit?: number;
  turnLimit?: number;
  winRateGate?: number;
  minGamesGate?: number;
  /** Diagnostic-regression gate (off by default for cheap smoke runs). */
  diagnostics?: DiagnosticGateConfig;
  /**
   * When true (official promotion runs), the gate FAILS if either strategy is Oracle or if any
   * decision observed full-deck (Oracle) opponent knowledge. Guarantees competition-legal eval.
   */
  requireFair?: boolean;
  outputJsonPath?: string;
  outputMarkdownPath?: string;
  /** Optional progress callback (gameIndex, totalGames). */
  onGame?: (gameIndex: number, totalGames: number) => void;
}

interface GameAssignment {
  cellKey: string;
  seed: string;
  /** Deck id + strategy occupying each seat. */
  p1DeckId: string;
  p2DeckId: string;
  learnedSeat: "player_one" | "player_two";
  learnedDeckId: string;
}

export interface BalancedEvaluationGameResult extends GameAssignment {
  winner?: PlayerId;
  learnedWon: boolean;
  decisive: boolean;
  endReason: string;
  deadlock: boolean;
  turns: number;
  actions: number;
}

export interface BalancedEvaluationReport {
  learnedId: string;
  championId: string;
  /** Information policy of the learned strategy ("fair" = competition-legal). */
  learnedStrategyPolicy: StrategyInformationPolicy;
  /** Information policy of the champion/baseline strategy ("fair" = competition-legal). */
  championStrategyPolicy: StrategyInformationPolicy;
  /** True when both strategies are Fair (competition-legal eval). */
  fairEvaluation: boolean;
  /** Per-decision opponent-knowledge-source tally read from the game traces. */
  opponentKnowledgeSourceCounts: Record<string, number>;
  /** Decisions that observed full-deck (Oracle) knowledge. Must be 0 in an official Fair eval. */
  oracleFullDeckDecisions: number;
  seedPrefix: string;
  deckIds: string[];
  totalGames: number;
  learnedWins: number;
  championWins: number;
  draws: number;
  learnedWinRate: number; // wins / totalGames (draws count against)
  learnedWinRateDecisive: number; // wins / decisive games
  seatBreakdown: {
    asPlayerOne: { games: number; wins: number; winRate: number };
    asPlayerTwo: { games: number; wins: number; winRate: number };
  };
  fixtureBreakdown: Record<string, { games: number; wins: number; winRate: number }>;
  diagnostics: {
    completionRate: number;
    deadlockRate: number;
    fallbackPassTurn: number;
    fallbackConcede: number;
    validationRejects: number;
    unsupportedSkips: number;
    actorResolution: number;
    totalDiagnostics: number;
  };
  speed: { elapsedSeconds: number; gamesPerSecond: number; secondsPerGame: number };
  /** Learned policy's own per-game diagnostic rates (publishable as a future baseline). */
  diagnosticRates: DiagnosticRates;
  gate: {
    winRateGate: number;
    minGamesGate: number;
    winRatePass: boolean;
    minGamesPass: boolean;
    noDeadlockPass: boolean;
    completionPass: boolean;
    fairnessPass: boolean;
    diagnosticsMode: DiagnosticGateMode;
    diagnosticsChecked: boolean;
    diagnosticsPass: boolean;
    diagnosticComparison?: Record<
      string,
      { learned: number; baseline?: number; limit: number; pass: boolean }
    >;
    pass: boolean;
    reasons: string[];
  };
  games: BalancedEvaluationGameResult[];
}

export function extractDiagnosticRates(report: BalancedEvaluationReport): DiagnosticRates {
  return report.diagnosticRates;
}

/**
 * Resolve the diagnostic-gate config from CLI flags. In `promotion` mode an official run MUST
 * enforce diagnostics: it requires either a baseline (baseline mode) or strict (absolute mode),
 * and throws otherwise so a Phase-3 promotion eval can never silently skip diagnostics. Smoke
 * runs (promotion=false) default to "off".
 */
export function resolveEvalDiagnosticsConfig(args: {
  promotion: boolean;
  strictDiagnostics: boolean;
  baseline?: DiagnosticRates;
}): DiagnosticGateConfig {
  if (args.baseline) {
    return { mode: "baseline", baseline: args.baseline };
  }
  if (args.strictDiagnostics) {
    return { mode: "absolute" };
  }
  if (args.promotion) {
    throw new Error(
      "PROMOTION=1 requires diagnostic enforcement: set DIAGNOSTIC_BASELINE=<baseline-eval.json> " +
        "or STRICT_DIAGNOSTICS=1. Refusing to run an official promotion eval with diagnostics off.",
    );
  }
  return { mode: "off" };
}

function buildBalancedSchedule(
  decks: DatasetDeckSpec[],
  repeatsPerCell: number,
  seedPrefix: string,
): GameAssignment[] {
  const assignments: GameAssignment[] = [];
  for (let i = 0; i < decks.length; i += 1) {
    for (let j = i; j < decks.length; j += 1) {
      const deckX = decks[i]!;
      const deckY = decks[j]!;
      const isMirror = i === j;
      for (let r = 0; r < repeatsPerCell; r += 1) {
        const cellKey = `${deckX.id}__${deckY.id}__r${r}`;
        const seed = `${seedPrefix}:${cellKey}`;
        // Game 1: learned=X(P1) vs champion=Y(P2)
        assignments.push({
          cellKey,
          seed,
          p1DeckId: deckX.id,
          p2DeckId: deckY.id,
          learnedSeat: "player_one",
          learnedDeckId: deckX.id,
        });
        // Game 2: champion=X(P1) vs learned=Y(P2)
        assignments.push({
          cellKey,
          seed,
          p1DeckId: deckX.id,
          p2DeckId: deckY.id,
          learnedSeat: "player_two",
          learnedDeckId: deckY.id,
        });
        if (!isMirror) {
          // Game 3: learned=Y(P1) vs champion=X(P2)
          assignments.push({
            cellKey,
            seed,
            p1DeckId: deckY.id,
            p2DeckId: deckX.id,
            learnedSeat: "player_one",
            learnedDeckId: deckY.id,
          });
          // Game 4: champion=Y(P1) vs learned=X(P2)
          assignments.push({
            cellKey,
            seed,
            p1DeckId: deckY.id,
            p2DeckId: deckX.id,
            learnedSeat: "player_two",
            learnedDeckId: deckX.id,
          });
        }
      }
    }
  }
  return assignments;
}

export function runBalancedEvaluation(
  options: RunBalancedEvaluationOptions,
): BalancedEvaluationReport {
  const winRateGate = options.winRateGate ?? 0.55;
  const minGamesGate = options.minGamesGate ?? 200;
  const repeatsPerCell = options.repeatsPerCell ?? 1;
  const deckById = new Map(options.decks.map((deck) => [deck.id, deck]));
  const schedule = buildBalancedSchedule(options.decks, repeatsPerCell, options.seedPrefix);

  const games: BalancedEvaluationGameResult[] = [];
  let learnedWins = 0;
  let championWins = 0;
  let draws = 0;
  let completed = 0;
  let deadlocks = 0;
  let fallbackPassTurn = 0;
  let fallbackConcede = 0;
  let validationRejects = 0;
  let unsupportedSkips = 0;
  let actorResolution = 0;
  let totalDiagnostics = 0;
  const seat = {
    player_one: { games: 0, wins: 0 },
    player_two: { games: 0, wins: 0 },
  };
  const fixture: Record<string, { games: number; wins: number }> = {};
  const opponentKnowledgeSourceCounts: Record<string, number> = {};
  let oracleFullDeckDecisions = 0;

  const start = performance.now();

  for (let index = 0; index < schedule.length; index += 1) {
    const assignment = schedule[index]!;
    const p1Deck = deckById.get(assignment.p1DeckId)!;
    const p2Deck = deckById.get(assignment.p2DeckId)!;
    const learnedIsP1 = assignment.learnedSeat === "player_one";

    const summary: StrategyMatchSummary = simulateAutomatedDeckMatch({
      matchId: `${assignment.cellKey}-${assignment.learnedSeat}`,
      seed: assignment.seed,
      ...(options.artifactRoot ? { artifactRoot: options.artifactRoot } : {}),
      ...(options.searchCaps ? { searchCaps: options.searchCaps } : {}),
      ...(options.actionLimit !== undefined ? { actionLimit: options.actionLimit } : {}),
      ...(options.turnLimit !== undefined ? { turnLimit: options.turnLimit } : {}),
      playerOne: {
        fixture: p1Deck.fixture,
        id: p1Deck.id,
        strategy: learnedIsP1 ? options.learned.strategy : options.champion.strategy,
        strategyId: learnedIsP1 ? options.learned.id : options.champion.id,
      },
      playerTwo: {
        fixture: p2Deck.fixture,
        id: p2Deck.id,
        strategy: learnedIsP1 ? options.champion.strategy : options.learned.strategy,
        strategyId: learnedIsP1 ? options.champion.id : options.learned.id,
      },
    });

    const decisive = Boolean(summary.winner);
    const learnedWon = decisive && summary.winner === assignment.learnedSeat;
    if (!decisive) {
      draws += 1;
    } else if (learnedWon) {
      learnedWins += 1;
    } else {
      championWins += 1;
    }
    if (summary.endReason === "winner") completed += 1;
    if (summary.deadlock) deadlocks += 1;
    fallbackPassTurn += summary.fallbackCounts.passTurn;
    fallbackConcede += summary.fallbackCounts.concede;
    validationRejects += summary.diagnosticCounts.validation;
    unsupportedSkips += summary.diagnosticCounts.unsupported;
    actorResolution += summary.diagnosticCounts.actorResolution;
    totalDiagnostics += summary.diagnosticCounts.total;

    // Tally opponent-knowledge-source from this game's decision traces (auditability: prove no
    // full-deck/Oracle access leaks into an official Fair eval).
    try {
      const traceContent = readFileSync(summary.artifactPaths.strategyDecisions, "utf8").trim();
      if (traceContent) {
        for (const line of traceContent.split("\n")) {
          if (!line) continue;
          const trace = JSON.parse(line) as { opponentKnowledgeSource?: string };
          const source = trace.opponentKnowledgeSource ?? "unknown";
          opponentKnowledgeSourceCounts[source] =
            (opponentKnowledgeSourceCounts[source] ?? 0) + 1;
          if (source === "full-deck") oracleFullDeckDecisions += 1;
        }
      }
    } catch {
      // Trace file may be absent (no artifactRoot); tallies stay best-effort.
    }

    seat[assignment.learnedSeat].games += 1;
    if (learnedWon) seat[assignment.learnedSeat].wins += 1;
    const fixtureRecord = (fixture[assignment.learnedDeckId] ??= { games: 0, wins: 0 });
    fixtureRecord.games += 1;
    if (learnedWon) fixtureRecord.wins += 1;

    games.push({
      ...assignment,
      ...(summary.winner ? { winner: summary.winner } : {}),
      learnedWon,
      decisive,
      endReason: summary.endReason,
      deadlock: summary.deadlock,
      turns: summary.turns,
      actions: summary.actions,
    });

    options.onGame?.(index + 1, schedule.length);
  }

  const totalGames = games.length;
  const decisiveGames = learnedWins + championWins;
  const elapsedSeconds = (performance.now() - start) / 1000;
  const learnedWinRate = totalGames > 0 ? learnedWins / totalGames : 0;

  const perGame = (total: number): number => (totalGames > 0 ? total / totalGames : 0);
  const diagnosticRates: DiagnosticRates = {
    completionRate: totalGames > 0 ? completed / totalGames : 0,
    deadlockRate: totalGames > 0 ? deadlocks / totalGames : 0,
    fallbackPassTurnPerGame: perGame(fallbackPassTurn),
    fallbackConcedePerGame: perGame(fallbackConcede),
    validationRejectsPerGame: perGame(validationRejects),
    unsupportedSkipsPerGame: perGame(unsupportedSkips),
  };

  const diagConfig = options.diagnostics ?? {};
  const diagnosticsMode: DiagnosticGateMode = diagConfig.mode ?? "off";
  const minCompletionRate = diagConfig.minCompletionRate ?? 0.98;
  const completionTolerance = diagConfig.completionTolerance ?? 0.02;
  const rateTolerance = diagConfig.rateTolerance ?? 0.25;
  const rateSlack = diagConfig.rateSlackPerGame ?? 0.5;

  const learnedStrategyPolicy: StrategyInformationPolicy =
    options.learned.strategy.informationPolicy ?? "oracle";
  const championStrategyPolicy: StrategyInformationPolicy =
    options.champion.strategy.informationPolicy ?? "oracle";
  const fairEvaluation =
    learnedStrategyPolicy === "fair" &&
    championStrategyPolicy === "fair" &&
    oracleFullDeckDecisions === 0;

  const winRatePass = learnedWinRate >= winRateGate;
  const minGamesPass = totalGames >= minGamesGate;
  const noDeadlockPass = deadlocks === 0;
  // Competition-legal gate: official promotion runs MUST be Fair end-to-end.
  const fairnessPass = options.requireFair !== true || fairEvaluation;

  // Completion gate: absolute floor, and (baseline mode) no material drop vs control.
  const completionFloor =
    diagnosticsMode === "baseline" && diagConfig.baseline
      ? Math.min(minCompletionRate, diagConfig.baseline.completionRate - completionTolerance)
      : minCompletionRate;
  const completionPass =
    diagnosticsMode === "off" ? true : diagnosticRates.completionRate >= completionFloor;

  // Diagnostic-regression comparison (per-game rates vs baseline or absolute ceilings).
  const diagnosticComparison: Record<
    string,
    { learned: number; baseline?: number; limit: number; pass: boolean }
  > = {};
  let diagnosticsPass = true;
  if (diagnosticsMode !== "off") {
    const checks: Array<{ key: keyof DiagnosticRates; absoluteDefault: number }> = [
      { key: "fallbackConcedePerGame", absoluteDefault: 0.05 },
      { key: "fallbackPassTurnPerGame", absoluteDefault: 30 },
      { key: "validationRejectsPerGame", absoluteDefault: 40 },
      { key: "unsupportedSkipsPerGame", absoluteDefault: 1 },
    ];
    for (const { key, absoluteDefault } of checks) {
      const learnedValue = diagnosticRates[key];
      let limit: number;
      let baselineValue: number | undefined;
      if (diagnosticsMode === "baseline" && diagConfig.baseline) {
        baselineValue = diagConfig.baseline[key];
        limit = baselineValue * (1 + rateTolerance) + rateSlack;
      } else {
        const absKey = key as keyof NonNullable<DiagnosticGateConfig["absolute"]>;
        limit = diagConfig.absolute?.[absKey] ?? absoluteDefault;
      }
      const pass = learnedValue <= limit;
      diagnosticComparison[key] = {
        learned: learnedValue,
        ...(baselineValue !== undefined ? { baseline: baselineValue } : {}),
        limit,
        pass,
      };
      if (!pass) diagnosticsPass = false;
    }
  }
  const diagnosticsChecked = diagnosticsMode !== "off";

  const reasons: string[] = [];
  if (!winRatePass)
    reasons.push(
      `win rate ${(learnedWinRate * 100).toFixed(1)}% < gate ${(winRateGate * 100).toFixed(0)}%`,
    );
  if (!minGamesPass) reasons.push(`games ${totalGames} < required ${minGamesGate}`);
  if (!noDeadlockPass) reasons.push(`${deadlocks} deadlocked game(s) detected`);
  if (!completionPass)
    reasons.push(
      `completion ${(diagnosticRates.completionRate * 100).toFixed(1)}% < floor ${(completionFloor * 100).toFixed(1)}%`,
    );
  if (diagnosticsChecked && !diagnosticsPass) {
    for (const [key, cmp] of Object.entries(diagnosticComparison)) {
      if (!cmp.pass) {
        reasons.push(
          `diagnostic regression ${key}: ${cmp.learned.toFixed(2)}/game > limit ${cmp.limit.toFixed(2)}` +
            (cmp.baseline !== undefined ? ` (baseline ${cmp.baseline.toFixed(2)})` : ""),
        );
      }
    }
  }
  if (!fairnessPass) {
    reasons.push(
      `not competition-legal: learned=${learnedStrategyPolicy}, champion=${championStrategyPolicy}, ` +
        `fullDeckDecisions=${oracleFullDeckDecisions} (PROMOTION requires Fair end-to-end)`,
    );
  }
  if (reasons.length === 0) reasons.push("all gate conditions satisfied");

  const gatePass =
    winRatePass &&
    minGamesPass &&
    noDeadlockPass &&
    completionPass &&
    diagnosticsPass &&
    fairnessPass;

  const fixtureBreakdown: BalancedEvaluationReport["fixtureBreakdown"] = {};
  for (const [deckId, record] of Object.entries(fixture)) {
    fixtureBreakdown[deckId] = {
      games: record.games,
      wins: record.wins,
      winRate: record.games > 0 ? record.wins / record.games : 0,
    };
  }

  const report: BalancedEvaluationReport = {
    learnedId: options.learned.id,
    championId: options.champion.id,
    learnedStrategyPolicy,
    championStrategyPolicy,
    fairEvaluation,
    opponentKnowledgeSourceCounts,
    oracleFullDeckDecisions,
    seedPrefix: options.seedPrefix,
    deckIds: options.decks.map((deck) => deck.id),
    totalGames,
    learnedWins,
    championWins,
    draws,
    learnedWinRate,
    learnedWinRateDecisive: decisiveGames > 0 ? learnedWins / decisiveGames : 0,
    seatBreakdown: {
      asPlayerOne: {
        games: seat.player_one.games,
        wins: seat.player_one.wins,
        winRate: seat.player_one.games > 0 ? seat.player_one.wins / seat.player_one.games : 0,
      },
      asPlayerTwo: {
        games: seat.player_two.games,
        wins: seat.player_two.wins,
        winRate: seat.player_two.games > 0 ? seat.player_two.wins / seat.player_two.games : 0,
      },
    },
    fixtureBreakdown,
    diagnostics: {
      completionRate: totalGames > 0 ? completed / totalGames : 0,
      deadlockRate: totalGames > 0 ? deadlocks / totalGames : 0,
      fallbackPassTurn,
      fallbackConcede,
      validationRejects,
      unsupportedSkips,
      actorResolution,
      totalDiagnostics,
    },
    speed: {
      elapsedSeconds,
      gamesPerSecond: elapsedSeconds > 0 ? totalGames / elapsedSeconds : 0,
      secondsPerGame: totalGames > 0 ? elapsedSeconds / totalGames : 0,
    },
    diagnosticRates,
    gate: {
      winRateGate,
      minGamesGate,
      winRatePass,
      minGamesPass,
      noDeadlockPass,
      completionPass,
      fairnessPass,
      diagnosticsMode,
      diagnosticsChecked,
      diagnosticsPass,
      ...(diagnosticsChecked ? { diagnosticComparison } : {}),
      pass: gatePass,
      reasons,
    },
    games,
  };

  if (options.outputJsonPath) {
    mkdirSync(dirname(options.outputJsonPath), { recursive: true });
    writeFileSync(options.outputJsonPath, JSON.stringify(report, null, 2), "utf8");
  }
  if (options.outputMarkdownPath) {
    mkdirSync(dirname(options.outputMarkdownPath), { recursive: true });
    writeFileSync(options.outputMarkdownPath, renderEvaluationMarkdown(report), "utf8");
  }

  return report;
}

export function renderEvaluationMarkdown(report: BalancedEvaluationReport): string {
  const pct = (value: number): string => `${(value * 100).toFixed(1)}%`;
  const lines: string[] = [];
  lines.push(`# Phase 1 Balanced Evaluation — ${report.learnedId} vs ${report.championId}`);
  lines.push("");
  lines.push(`- Decks: ${report.deckIds.join(", ")}`);
  lines.push(`- Seed prefix: \`${report.seedPrefix}\``);
  lines.push(`- Total games: **${report.totalGames}** (deck-balanced, seat-swapped)`);
  lines.push("");
  lines.push("## Information policy (competition-legal audit)");
  lines.push(`- Learned strategy policy: **${report.learnedStrategyPolicy}**`);
  lines.push(`- Champion strategy policy: **${report.championStrategyPolicy}**`);
  lines.push(`- Fair (competition-legal) evaluation: **${report.fairEvaluation ? "YES" : "NO"}**`);
  lines.push(
    `- Opponent knowledge sources: ${JSON.stringify(report.opponentKnowledgeSourceCounts)}`,
  );
  lines.push(`- Full-deck (Oracle) decisions: ${report.oracleFullDeckDecisions}`);
  lines.push("");
  lines.push("## Result");
  lines.push("");
  lines.push(`| Metric | Value |`);
  lines.push(`| --- | --- |`);
  lines.push(`| Learned wins | ${report.learnedWins} |`);
  lines.push(`| Champion wins | ${report.championWins} |`);
  lines.push(`| Draws/no-winner | ${report.draws} |`);
  lines.push(`| **Learned win rate (of all games)** | **${pct(report.learnedWinRate)}** |`);
  lines.push(`| Learned win rate (decisive only) | ${pct(report.learnedWinRateDecisive)} |`);
  lines.push("");
  lines.push("## Seat breakdown (learned)");
  lines.push(`- As P1: ${report.seatBreakdown.asPlayerOne.wins}/${report.seatBreakdown.asPlayerOne.games} (${pct(report.seatBreakdown.asPlayerOne.winRate)})`);
  lines.push(`- As P2: ${report.seatBreakdown.asPlayerTwo.wins}/${report.seatBreakdown.asPlayerTwo.games} (${pct(report.seatBreakdown.asPlayerTwo.winRate)})`);
  lines.push("");
  lines.push("## Fixture breakdown (learned piloting deck)");
  for (const [deckId, record] of Object.entries(report.fixtureBreakdown)) {
    lines.push(`- ${deckId}: ${record.wins}/${record.games} (${pct(record.winRate)})`);
  }
  lines.push("");
  lines.push("## Diagnostics");
  lines.push(`- Completion rate: ${pct(report.diagnostics.completionRate)}`);
  lines.push(`- Deadlock rate: ${pct(report.diagnostics.deadlockRate)}`);
  lines.push(`- Fallback passTurn / concede: ${report.diagnostics.fallbackPassTurn} / ${report.diagnostics.fallbackConcede}`);
  lines.push(`- Validation rejects: ${report.diagnostics.validationRejects}`);
  lines.push(`- Unsupported skips: ${report.diagnostics.unsupportedSkips}`);
  lines.push(`- Actor-resolution diagnostics: ${report.diagnostics.actorResolution}`);
  lines.push("");
  lines.push("## Speed");
  lines.push(`- ${report.speed.secondsPerGame.toFixed(2)} s/game, ${report.speed.gamesPerSecond.toFixed(3)} games/s, ${report.speed.elapsedSeconds.toFixed(1)}s total`);
  lines.push("");
  lines.push("## Promotion gate");
  lines.push(`- Win-rate gate (≥ ${pct(report.gate.winRateGate)}): ${report.gate.winRatePass ? "PASS" : "FAIL"}`);
  lines.push(`- Min-games gate (≥ ${report.gate.minGamesGate}): ${report.gate.minGamesPass ? "PASS" : "FAIL"}`);
  lines.push(`- No-deadlock gate: ${report.gate.noDeadlockPass ? "PASS" : "FAIL"}`);
  lines.push(`- Completion gate: ${report.gate.completionPass ? "PASS" : "FAIL"}`);
  lines.push(`- Competition-legal (Fair) gate: ${report.gate.fairnessPass ? "PASS" : "FAIL"}`);
  lines.push(
    `- Diagnostic-regression gate (mode=${report.gate.diagnosticsMode}): ` +
      (report.gate.diagnosticsChecked ? (report.gate.diagnosticsPass ? "PASS" : "FAIL") : "not enforced"),
  );
  if (report.gate.diagnosticComparison) {
    for (const [key, cmp] of Object.entries(report.gate.diagnosticComparison)) {
      lines.push(
        `  - ${key}: learned ${cmp.learned.toFixed(2)}/game vs limit ${cmp.limit.toFixed(2)}` +
          (cmp.baseline !== undefined ? ` (baseline ${cmp.baseline.toFixed(2)})` : "") +
          ` → ${cmp.pass ? "ok" : "REGRESSION"}`,
      );
    }
  }
  lines.push(`- **Overall: ${report.gate.pass ? "PASS — promote" : "FAIL — do not promote"}**`);
  lines.push(`- Reasons: ${report.gate.reasons.join("; ")}`);
  lines.push("");
  return lines.join("\n");
}
