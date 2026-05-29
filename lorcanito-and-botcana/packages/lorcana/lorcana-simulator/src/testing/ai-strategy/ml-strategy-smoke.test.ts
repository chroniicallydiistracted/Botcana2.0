import { describe, expect, it } from "bun:test";
import { join } from "node:path";
import { tmpdir } from "node:os";

import {
  createLinearCandidatePolicyStrategy,
  deckAwareLoreRaceAutomatedActionStrategy,
} from "@tcg/lorcana-engine";

import {
  steelSapphireMidrangeFixture,
  amberAmethystControlFixture,
} from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import { generateSelfPlayMatchData } from "./ml-selfplay-datagen.js";

const ARTIFACT_ROOT = join(tmpdir(), "lorcana-ml-smoke");

// A v0 policy that mirrors the strong hand-tuned baseline (empty weights + base-order prior).
const baselineMirrorPolicy = createLinearCandidatePolicyStrategy({
  name: "linear-policy-baseline-mirror",
  baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
  weights: { features: {} },
  baseRankWeight: 1,
});

// A re-weighted policy that aggressively prefers questing — proves re-ranking is live.
const questHeavyPolicy = createLinearCandidatePolicyStrategy({
  name: "linear-policy-quest-heavy",
  baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
  weights: { features: { "family:quest": 50, "h:questLore": 5 } },
  baseRankWeight: 1,
});

describe("linear ML candidate policy — headless self-play", () => {
  it("plays a full game to a winner with the baseline-mirror policy", () => {
    const { summary } = generateSelfPlayMatchData({
      matchId: "ml-smoke-mirror",
      seed: "ml-smoke:mirror",
      artifactRoot: ARTIFACT_ROOT,
      playerOne: {
        fixture: steelSapphireMidrangeFixture,
        strategy: baselineMirrorPolicy,
        strategyId: baselineMirrorPolicy.name,
      },
      playerTwo: { fixture: amberAmethystControlFixture },
    });

    expect(summary.endReason).toBe("winner");
    expect(summary.deadlock).toBe(false);
    expect(summary.winner).toBeDefined();
  }, 30_000);

  it("emits candidate-ranking training records with stable inference features", () => {
    const { records } = generateSelfPlayMatchData({
      matchId: "ml-smoke-datagen",
      seed: "ml-smoke:datagen",
      artifactRoot: ARTIFACT_ROOT,
      playerOne: {
        fixture: steelSapphireMidrangeFixture,
        strategy: questHeavyPolicy,
        strategyId: questHeavyPolicy.name,
      },
      playerTwo: {
        fixture: amberAmethystControlFixture,
        strategy: baselineMirrorPolicy,
        strategyId: baselineMirrorPolicy.name,
      },
    });

    expect(records.length).toBeGreaterThan(0);

    // Every record is a valid candidate-ranking example.
    for (const record of records) {
      expect(record.candidates.length).toBeGreaterThanOrEqual(2);
      // Exactly one selected candidate (the executed move).
      expect(record.candidates.filter((c) => c.selected).length).toBe(1);
      // Reward is a valid credit-assignment target.
      expect([-1, 0, 1]).toContain(record.reward);
      // Features are non-empty and include the family one-hot.
      const first = record.candidates[0]!;
      expect(Object.keys(first.features).length).toBeGreaterThan(0);
      expect(first.features[`family:${first.family}`]).toBe(1);
    }
  }, 30_000);

  it("is deterministic for a fixed seed", () => {
    const run = () =>
      generateSelfPlayMatchData({
        matchId: "ml-smoke-determinism",
        seed: "ml-smoke:determinism",
        artifactRoot: ARTIFACT_ROOT,
        playerOne: {
          fixture: steelSapphireMidrangeFixture,
          strategy: baselineMirrorPolicy,
          strategyId: baselineMirrorPolicy.name,
        },
        playerTwo: { fixture: amberAmethystControlFixture },
      }).summary;

    const a = run();
    const b = run();
    expect(a.winner).toBe(b.winner);
    expect(a.turns).toBe(b.turns);
    expect(a.actions).toBe(b.actions);
  }, 30_000);
});
