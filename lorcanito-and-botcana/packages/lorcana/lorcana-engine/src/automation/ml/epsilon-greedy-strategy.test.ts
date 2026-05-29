import { describe, expect, it } from "bun:test";

import type {
  AutomatedActionCandidate,
  AutomatedActionCandidateSummary,
  AutomatedActionPlanningContext,
  AutomatedActionStrategy,
} from "../types";
import { createEpsilonGreedyStrategy } from "./epsilon-greedy-strategy";

function summary(stableKey: string): AutomatedActionCandidateSummary {
  return {
    candidate: { family: "quest" } as unknown as AutomatedActionCandidate,
    family: "quest",
    heuristics: [],
    stableKey,
  };
}

function baseStrategyReturning(
  summaries: AutomatedActionCandidateSummary[],
): AutomatedActionStrategy {
  return { name: "fixture-base", informationPolicy: "fair", summarizeCandidates: () => summaries };
}

const base = [summary("a"), summary("b"), summary("c"), summary("d")];
const ctx = { turnNumber: 3, phase: "main", step: "play" } as unknown as AutomatedActionPlanningContext;
const noCandidates: readonly AutomatedActionCandidate[] = [];

describe("createEpsilonGreedyStrategy", () => {
  it("returns the base order unchanged when epsilon is 0", () => {
    const strategy = createEpsilonGreedyStrategy({
      baseStrategy: baseStrategyReturning([...base]),
      epsilon: 0,
      seed: 1,
    });
    expect(strategy.summarizeCandidates(ctx, noCandidates).map((s) => s.stableKey)).toEqual([
      "a",
      "b",
      "c",
      "d",
    ]);
  });

  it("always promotes a non-top candidate when epsilon is 1", () => {
    const strategy = createEpsilonGreedyStrategy({
      baseStrategy: baseStrategyReturning([...base]),
      epsilon: 1,
      seed: 42,
    });
    const ordered = strategy.summarizeCandidates(ctx, noCandidates);
    expect(ordered[0]!.stableKey).not.toBe("a"); // explored, not the base top
    // No candidate dropped or duplicated.
    expect(new Set(ordered.map((s) => s.stableKey))).toEqual(new Set(["a", "b", "c", "d"]));
    expect(ordered.length).toBe(4);
  });

  it("is deterministic for a fixed seed + context", () => {
    const make = () =>
      createEpsilonGreedyStrategy({
        baseStrategy: baseStrategyReturning([...base]),
        epsilon: 1,
        seed: 7,
      }).summarizeCandidates(ctx, noCandidates);
    expect(make().map((s) => s.stableKey)).toEqual(make().map((s) => s.stableKey));
  });

  it("never explores a single-candidate decision", () => {
    const strategy = createEpsilonGreedyStrategy({
      baseStrategy: baseStrategyReturning([summary("only")]),
      epsilon: 1,
      seed: 9,
    });
    expect(strategy.summarizeCandidates(ctx, noCandidates).map((s) => s.stableKey)).toEqual([
      "only",
    ]);
  });
});
