import { describe, expect, it } from "bun:test";

import type {
  AutomatedActionCandidate,
  AutomatedActionCandidateSummary,
  AutomatedActionPlanningContext,
  AutomatedActionStrategy,
} from "../types";
import {
  createLinearCandidatePolicyStrategy,
  encodeCandidateSummaryFeatures,
  scoreCandidateFeatures,
  DEFAULT_LINEAR_CANDIDATE_POLICY_WEIGHTS,
} from "./linear-candidate-policy";

function summary(
  family: AutomatedActionCandidateSummary["family"],
  stableKey: string,
  heuristics: AutomatedActionCandidateSummary["heuristics"] = [],
): AutomatedActionCandidateSummary {
  return {
    candidate: { family } as unknown as AutomatedActionCandidate,
    family,
    heuristics,
    stableKey,
  };
}

/** A base strategy that returns a fixed, pre-ordered list regardless of inputs. */
function baseStrategyReturning(
  summaries: AutomatedActionCandidateSummary[],
): AutomatedActionStrategy {
  return {
    name: "fixture-base",
    informationPolicy: "fair",
    summarizeCandidates: () => summaries,
  };
}

const emptyContext = {} as unknown as AutomatedActionPlanningContext;
const noCandidates: readonly AutomatedActionCandidate[] = [];

describe("encodeCandidateSummaryFeatures", () => {
  it("produces a stable family one-hot and heuristic/presence features", () => {
    const features = encodeCandidateSummaryFeatures(
      summary("quest", "quest:c1", [{ direction: "desc", key: "questLore", value: 2 }]),
    );

    expect(features["family:quest"]).toBe(1);
    expect(features["family:challenge"]).toBe(0);
    expect(features["h:questLore"]).toBe(2);
    expect(features["hp:questLore"]).toBe(1);
    // Absent heuristic -> value 0, presence 0.
    expect(features["h:challengeLoreSwing"]).toBe(0);
    expect(features["hp:challengeLoreSwing"]).toBe(0);
  });

  it("aggregates contributors by axis and source", () => {
    const withContributors: AutomatedActionCandidateSummary = {
      ...summary("playCard", "playCard:c1"),
      contributors: [
        { key: "a", source: "role", axis: "play", value: 3 },
        { key: "b", source: "role", axis: "play", value: 2 },
        { key: "c", source: "card-profile", value: -1 },
      ],
    };
    const features = encodeCandidateSummaryFeatures(withContributors);
    expect(features["axis:play"]).toBe(5);
    expect(features["csrc:role"]).toBe(5);
    expect(features["csrc:card-profile"]).toBe(-1);
    expect(features["axis:none"]).toBe(-1);
  });

  it("coerces boolean and string heuristic values deterministically", () => {
    const features = encodeCandidateSummaryFeatures(
      summary("putCardIntoInkwell", "ink:c1", [
        { direction: "preferTrue", key: "inkUnplayable", value: true },
        { direction: "asc", key: "resolvePolicyId", value: "whatever" },
      ]),
    );
    expect(features["h:inkUnplayable"]).toBe(1);
  });
});

describe("scoreCandidateFeatures", () => {
  it("computes a linear dot product plus bias", () => {
    const score = scoreCandidateFeatures(
      { "family:quest": 1, "h:questLore": 2 },
      { bias: 0.5, features: { "family:quest": 10, "h:questLore": 3 } },
    );
    expect(score).toBe(0.5 + 10 * 1 + 3 * 2);
  });
});

describe("createLinearCandidatePolicyStrategy", () => {
  const base = [
    summary("putCardIntoInkwell", "ink:c1"),
    summary("playCard", "play:c2"),
    summary("quest", "quest:c3", [{ direction: "desc", key: "questLore", value: 2 }]),
    summary("challenge", "chal:c4"),
  ];

  it("reproduces the base ordering exactly with default weights + positive baseRankWeight", () => {
    const policy = createLinearCandidatePolicyStrategy({
      baseStrategy: baseStrategyReturning([...base]),
      weights: DEFAULT_LINEAR_CANDIDATE_POLICY_WEIGHTS,
      baseRankWeight: 1,
    });

    const ordered = policy.summarizeCandidates(emptyContext, noCandidates);
    expect(ordered.map((s) => s.stableKey)).toEqual([
      "ink:c1",
      "play:c2",
      "quest:c3",
      "chal:c4",
    ]);
  });

  it("re-ranks toward a family the weights favor", () => {
    const policy = createLinearCandidatePolicyStrategy({
      baseStrategy: baseStrategyReturning([...base]),
      // Strongly favor quest; keep a weak base-order prior.
      weights: { features: { "family:quest": 100 } },
      baseRankWeight: 1,
    });

    const ordered = policy.summarizeCandidates(emptyContext, noCandidates);
    expect(ordered[0]!.stableKey).toBe("quest:c3");
    // Attaches an explainability heuristic.
    expect(ordered[0]!.heuristics.some((h) => h.key === "mlPolicyScore")).toBe(true);
  });

  it("inherits the base strategy information policy when not overridden", () => {
    const policy = createLinearCandidatePolicyStrategy({
      baseStrategy: baseStrategyReturning([...base]),
      weights: DEFAULT_LINEAR_CANDIDATE_POLICY_WEIGHTS,
    });
    expect(policy.informationPolicy).toBe("fair");
  });

  it("only re-ranks — never invents, drops, or duplicates a candidate", () => {
    // Even with extreme weights, the output must be a permutation of the base candidate set.
    const policy = createLinearCandidatePolicyStrategy({
      baseStrategy: baseStrategyReturning([...base]),
      weights: { bias: 5, features: { "family:quest": 999, "family:challenge": -999 } },
      baseRankWeight: 3,
    });
    const ordered = policy.summarizeCandidates(emptyContext, noCandidates);
    const baseKeys = base.map((s) => s.stableKey).sort();
    const outKeys = ordered.map((s) => s.stableKey).sort();
    expect(outKeys).toEqual(baseKeys); // same set, no additions/removals
    expect(ordered.length).toBe(base.length); // no duplicates
  });
});
