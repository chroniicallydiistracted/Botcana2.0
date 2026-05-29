import { describe, expect, it } from "bun:test";

import type {
  AutomatedActionCandidate,
  AutomatedActionCandidateSummary,
  AutomatedActionPlanningContext,
  AutomatedActionStrategy,
} from "../types";
import {
  LINEAR_POLICY_FEATURE_SCHEMA_VERSION,
  createLinearPolicyStrategyFromWeightsFile,
  parseLinearPolicyWeightsFile,
} from "./weights-file";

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

function baseStrategyReturning(
  summaries: AutomatedActionCandidateSummary[],
): AutomatedActionStrategy {
  return { name: "fixture-base", informationPolicy: "fair", summarizeCandidates: () => summaries };
}

const ctx = {} as unknown as AutomatedActionPlanningContext;
const noCandidates: readonly AutomatedActionCandidate[] = [];

describe("parseLinearPolicyWeightsFile", () => {
  it("accepts a valid weights file", () => {
    const parsed = parseLinearPolicyWeightsFile({
      schemaVersion: LINEAR_POLICY_FEATURE_SCHEMA_VERSION,
      bias: 0,
      features: { "family:quest": 1.5, "h:questLore": -0.25 },
      baseRankWeight: 0.5,
      metadata: { trainer: "train_policy.py" },
    });
    expect(parsed.features["family:quest"]).toBe(1.5);
    expect(parsed.baseRankWeight).toBe(0.5);
  });

  it("rejects non-object input", () => {
    expect(() => parseLinearPolicyWeightsFile(null)).toThrow(/expected a JSON object/);
    expect(() => parseLinearPolicyWeightsFile([])).toThrow(/expected a JSON object/);
  });

  it("rejects a schema-version mismatch", () => {
    expect(() =>
      parseLinearPolicyWeightsFile({ schemaVersion: "wrong-v9", features: {} }),
    ).toThrow(/schemaVersion/);
  });

  it("rejects missing or malformed features", () => {
    expect(() => parseLinearPolicyWeightsFile({})).toThrow(/`features` must be an object/);
    expect(() =>
      parseLinearPolicyWeightsFile({ features: { bad: "nope" } }),
    ).toThrow(/not a finite number/);
    expect(() =>
      parseLinearPolicyWeightsFile({ features: { bad: Number.POSITIVE_INFINITY } }),
    ).toThrow(/not a finite number/);
  });

  it("rejects non-finite bias / baseRankWeight", () => {
    expect(() =>
      parseLinearPolicyWeightsFile({ features: {}, bias: Number.NaN }),
    ).toThrow(/`bias` must be a finite number/);
    expect(() =>
      parseLinearPolicyWeightsFile({ features: {}, baseRankWeight: "x" }),
    ).toThrow(/`baseRankWeight` must be a finite number/);
  });
});

describe("createLinearPolicyStrategyFromWeightsFile", () => {
  const base = [
    summary("putCardIntoInkwell", "ink:c1"),
    summary("playCard", "play:c2"),
    summary("quest", "quest:c3", [{ direction: "desc", key: "questLore", value: 2 }]),
  ];

  it("reproduces base order with empty features + positive baseRankWeight", () => {
    const strategy = createLinearPolicyStrategyFromWeightsFile({
      baseStrategy: baseStrategyReturning([...base]),
      weightsFile: parseLinearPolicyWeightsFile({ features: {}, baseRankWeight: 1 }),
    });
    expect(strategy.summarizeCandidates(ctx, noCandidates).map((s) => s.stableKey)).toEqual([
      "ink:c1",
      "play:c2",
      "quest:c3",
    ]);
  });

  it("re-ranks by learned weights and supports a baseRankWeight override", () => {
    const weightsFile = parseLinearPolicyWeightsFile({
      features: { "family:quest": 100 },
      baseRankWeight: 1,
    });
    const strategy = createLinearPolicyStrategyFromWeightsFile({
      baseStrategy: baseStrategyReturning([...base]),
      weightsFile,
      baseRankWeight: 0, // let learned features fully drive
    });
    const ordered = strategy.summarizeCandidates(ctx, noCandidates);
    expect(ordered[0]!.stableKey).toBe("quest:c3");
    expect(ordered[0]!.heuristics.some((h) => h.key === "mlPolicyScore")).toBe(true);
  });
});
