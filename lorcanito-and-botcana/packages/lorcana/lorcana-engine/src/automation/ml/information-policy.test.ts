import { describe, expect, it } from "bun:test";

import {
  bestDeckAwareLoreRaceAutomatedActionStrategy,
  createEpsilonGreedyStrategy,
  createLinearPolicyStrategyFromWeightsFile,
  deckAwareLoreRaceAutomatedActionStrategy,
  deckAwareLoreRaceFairAutomatedActionStrategy,
  parseLinearPolicyWeightsFile,
  AUTOMATED_ACTION_STRATEGIES,
  DECK_AWARE_LORE_RACE_FAIR_STRATEGY_ID,
  LINEAR_POLICY_FEATURE_SCHEMA_VERSION,
} from "../../index";

describe("competition-legal Fair information policy — engine strategies", () => {
  it("the official Fair baseline strategy is registered and is Fair", () => {
    expect(deckAwareLoreRaceFairAutomatedActionStrategy.informationPolicy).toBe("fair");
    expect(deckAwareLoreRaceFairAutomatedActionStrategy.name).toBe("deck-aware-lore-race-fair");

    const option = AUTOMATED_ACTION_STRATEGIES.find(
      (entry) => entry.id === DECK_AWARE_LORE_RACE_FAIR_STRATEGY_ID,
    );
    expect(option).toBeDefined();
    expect(option?.strategy.informationPolicy).toBe("fair");
  });

  it("the original deck-aware-lore-race is Oracle (research baseline only)", () => {
    expect(deckAwareLoreRaceAutomatedActionStrategy.informationPolicy).toBe("oracle");
  });

  it("the bestDeckAware fair strategy is Fair (alternative, but changes scoring too)", () => {
    expect(bestDeckAwareLoreRaceAutomatedActionStrategy.informationPolicy).toBe("fair");
  });

  it("a learned strategy built on the Fair base + explicit Fair policy is Fair", () => {
    const weightsFile = parseLinearPolicyWeightsFile({
      schemaVersion: LINEAR_POLICY_FEATURE_SCHEMA_VERSION,
      features: {},
      baseRankWeight: 1,
    });
    const learned = createLinearPolicyStrategyFromWeightsFile({
      baseStrategy: deckAwareLoreRaceFairAutomatedActionStrategy,
      weightsFile,
      name: "linear-policy-learned",
      informationPolicy: "fair",
    });
    expect(learned.informationPolicy).toBe("fair");
  });

  it("a learned strategy inherits the base policy when not overridden (so the base MUST be Fair)", () => {
    const weightsFile = parseLinearPolicyWeightsFile({ features: {}, baseRankWeight: 1 });
    const inheritedFair = createLinearPolicyStrategyFromWeightsFile({
      baseStrategy: deckAwareLoreRaceFairAutomatedActionStrategy,
      weightsFile,
    });
    expect(inheritedFair.informationPolicy).toBe("fair");

    // A learned policy wrapping the Oracle base WITHOUT an override would inherit Oracle — which is
    // exactly why official construction passes a Fair base + explicit Fair policy.
    const inheritedOracle = createLinearPolicyStrategyFromWeightsFile({
      baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
      weightsFile,
    });
    expect(inheritedOracle.informationPolicy).toBe("oracle");
  });

  it("an explicit Fair override beats an Oracle base strategy", () => {
    const weightsFile = parseLinearPolicyWeightsFile({ features: {}, baseRankWeight: 1 });
    const overridden = createLinearPolicyStrategyFromWeightsFile({
      baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
      weightsFile,
      informationPolicy: "fair",
    });
    expect(overridden.informationPolicy).toBe("fair");
  });

  it("the epsilon wrapper inherits the (Fair) base policy", () => {
    const epsilon = createEpsilonGreedyStrategy({
      baseStrategy: deckAwareLoreRaceFairAutomatedActionStrategy,
      epsilon: 0.1,
      seed: 1,
    });
    expect(epsilon.informationPolicy).toBe("fair");
  });
});
