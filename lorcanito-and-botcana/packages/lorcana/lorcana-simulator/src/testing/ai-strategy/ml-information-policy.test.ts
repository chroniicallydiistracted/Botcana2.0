import { describe, expect, it } from "bun:test";

import {
  assertWeightsPromotionEligible,
  readWeightsPolicyProvenance,
  resolveMlInformationPolicy,
} from "./ml-information-policy.js";
import { parseLinearPolicyWeightsFile } from "@tcg/lorcana-engine";

describe("resolveMlInformationPolicy — Fair-only by default", () => {
  it("defaults to Fair when INFORMATION_POLICY is unset", () => {
    const resolved = resolveMlInformationPolicy({ env: {} });
    expect(resolved.informationPolicy).toBe("fair");
    expect(resolved.baseStrategy.informationPolicy).toBe("fair");
    expect(resolved.baseStrategyId).toBe("deck-aware-lore-race-fair");
    expect(resolved.artifactSegment).toBe("fair");
    expect(resolved.promotionEligible).toBe(true);
  });

  it("resolves Fair explicitly", () => {
    const resolved = resolveMlInformationPolicy({ env: { INFORMATION_POLICY: "fair" } });
    expect(resolved.informationPolicy).toBe("fair");
    expect(resolved.baseStrategy.informationPolicy).toBe("fair");
  });

  it("rejects an unknown INFORMATION_POLICY value", () => {
    expect(() => resolveMlInformationPolicy({ env: { INFORMATION_POLICY: "wibble" } })).toThrow(
      /Invalid INFORMATION_POLICY/,
    );
  });

  it("rejects Oracle without an explicit ORACLE_RESEARCH=1 opt-in", () => {
    expect(() => resolveMlInformationPolicy({ env: { INFORMATION_POLICY: "oracle" } })).toThrow(
      /requires an explicit ORACLE_RESEARCH=1/,
    );
  });

  it("allows Oracle ONLY with explicit research opt-in, and marks it non-promotable", () => {
    const resolved = resolveMlInformationPolicy({
      env: { INFORMATION_POLICY: "oracle", ORACLE_RESEARCH: "1" },
    });
    expect(resolved.informationPolicy).toBe("oracle");
    expect(resolved.oracleResearch).toBe(true);
    expect(resolved.promotionEligible).toBe(false);
    expect(resolved.artifactSegment).toBe("oracle-research");
    expect(resolved.baseStrategy.informationPolicy).toBe("oracle");
  });

  it("rejects Oracle under PROMOTION=1 even with the research opt-in", () => {
    expect(() =>
      resolveMlInformationPolicy({
        env: { INFORMATION_POLICY: "oracle", ORACLE_RESEARCH: "1", PROMOTION: "1" },
      }),
    ).toThrow(/PROMOTION=1 cannot run with INFORMATION_POLICY=oracle/);
  });

  it("PROMOTION=1 with omitted policy resolves Fair and stays promotion-eligible", () => {
    const resolved = resolveMlInformationPolicy({ env: { PROMOTION: "1" } });
    expect(resolved.informationPolicy).toBe("fair");
    expect(resolved.promotion).toBe(true);
    expect(resolved.promotionEligible).toBe(true);
  });
});

describe("assertWeightsPromotionEligible — Oracle weights cannot be promoted", () => {
  const fairWeights = parseLinearPolicyWeightsFile({
    features: {},
    baseRankWeight: 1,
    metadata: { trainingInformationPolicy: "fair", promotionEligible: true },
  });
  // Each fixture omits `promotionEligible` so the specific provenance branch is exercised; the
  // combined `promotionEligible: false` case has its own dedicated test below.
  const oracleWeights = parseLinearPolicyWeightsFile({
    features: {},
    baseRankWeight: 1,
    metadata: { trainingInformationPolicy: "oracle" },
  });
  const mixedWeights = parseLinearPolicyWeightsFile({
    features: {},
    baseRankWeight: 1,
    metadata: { trainingInformationPolicy: "mixed" },
  });
  const fullDeckWeights = parseLinearPolicyWeightsFile({
    features: {},
    baseRankWeight: 1,
    metadata: {
      trainingInformationPolicy: "fair",
      sawFullDeckOpponentKnowledge: true,
    },
  });
  const noProvenanceWeights = parseLinearPolicyWeightsFile({ features: {}, baseRankWeight: 1 });

  it("reads provenance from weights metadata", () => {
    expect(readWeightsPolicyProvenance(oracleWeights).trainingInformationPolicy).toBe("oracle");
    expect(readWeightsPolicyProvenance(noProvenanceWeights)).toEqual({});
  });

  it("does nothing outside promotion mode", () => {
    expect(() =>
      assertWeightsPromotionEligible({ weightsFile: oracleWeights, promotion: false }),
    ).not.toThrow();
  });

  it("PROMOTION rejects Oracle-trained weights", () => {
    expect(() =>
      assertWeightsPromotionEligible({ weightsFile: oracleWeights, promotion: true }),
    ).toThrow(/trainingInformationPolicy=oracle/);
  });

  it("PROMOTION rejects mixed Fair/Oracle weights", () => {
    expect(() =>
      assertWeightsPromotionEligible({ weightsFile: mixedWeights, promotion: true }),
    ).toThrow(/MIXED/);
  });

  it("PROMOTION rejects full-deck-tainted weights", () => {
    expect(() =>
      assertWeightsPromotionEligible({ weightsFile: fullDeckWeights, promotion: true }),
    ).toThrow(/full-deck/);
  });

  it("PROMOTION rejects weights explicitly marked promotionEligible=false", () => {
    const flagged = parseLinearPolicyWeightsFile({
      features: {},
      metadata: { promotionEligible: false },
    });
    expect(() =>
      assertWeightsPromotionEligible({ weightsFile: flagged, promotion: true }),
    ).toThrow(/promotionEligible=false/);
  });

  it("PROMOTION allows Fair weights without throwing", () => {
    expect(() =>
      assertWeightsPromotionEligible({ weightsFile: fairWeights, promotion: true }),
    ).not.toThrow();
    expect(assertWeightsPromotionEligible({ weightsFile: fairWeights, promotion: true })).toEqual(
      {},
    );
  });

  it("PROMOTION HARD-rejects pre-provenance / missing-provenance weights", () => {
    expect(() =>
      assertWeightsPromotionEligible({ weightsFile: noProvenanceWeights, promotion: true }),
    ).toThrow(/no\/unknown training information-policy provenance/);
  });

  it("PROMOTION rejects weights with trainingInformationPolicy=unknown", () => {
    const unknownWeights = parseLinearPolicyWeightsFile({
      features: {},
      metadata: { trainingInformationPolicy: "unknown" },
    });
    expect(() =>
      assertWeightsPromotionEligible({ weightsFile: unknownWeights, promotion: true }),
    ).toThrow(/no\/unknown training information-policy provenance/);
  });

  it("outside promotion, missing provenance only WARNS (does not throw)", () => {
    const result = assertWeightsPromotionEligible({
      weightsFile: noProvenanceWeights,
      promotion: false,
    });
    expect(result.warning).toMatch(/no\/unknown training information-policy provenance/);
  });

  it("outside promotion, Fair provenance is silent (no warning)", () => {
    expect(
      assertWeightsPromotionEligible({ weightsFile: fairWeights, promotion: false }),
    ).toEqual({});
  });
});
