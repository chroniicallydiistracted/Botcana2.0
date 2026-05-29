/**
 * Responsibility: a learned, variable-candidate-scoring `AutomatedActionStrategy`.
 *
 * Lorcanito enumerates a *variable* list of engine-validated `AutomatedActionCandidate`s
 * per decision point (see `automation/planner.ts`), and a strategy ranks them via
 * `summarizeCandidates`. A fixed action-index policy is therefore the wrong shape; the
 * correct ML shape is a per-candidate scorer. This module implements that scorer as a
 * linear model over features extracted from a *base* strategy's candidate summaries.
 *
 * Design guarantees:
 * - Parity is preserved: every candidate handed to us was already enumerated, validated,
 *   and executed by Lorcanito. We only re-rank — we never invent or mutate candidates.
 * - Strict generalization of the baseline: with empty feature weights and a positive
 *   `baseRankWeight`, the output ordering is identical to the wrapped base strategy, so a
 *   freshly-initialized policy is provably no worse-informed than the hand-tuned baseline.
 * - Browser-safe / pure: no file IO, no Bun/Node APIs. Weights are injected by the caller
 *   (training harness loads them from disk; runtime can hydrate them from ONNX/JSON).
 *
 * The same feature extraction (`encodeCandidateSummaryFeatures`) is reused by the offline
 * data generator so that training features and inference features are identical.
 */
import type {
  AutomatedActionCandidateSummary,
  AutomatedActionFamily,
  AutomatedActionPlanningContext,
  AutomatedActionCandidate,
  AutomatedActionStrategy,
  StrategyInformationPolicy,
} from "../types";

/** All action families, in a fixed order so one-hot features are stable across runs. */
export const LINEAR_POLICY_FAMILY_KEYS: readonly AutomatedActionFamily[] = [
  "chooseWhoGoesFirst",
  "alterHand",
  "resolveBag",
  "resolveEffect",
  "putCardIntoInkwell",
  "playCard",
  "activateAbility",
  "quest",
  "challenge",
  "moveCharacterToLocation",
];

/**
 * Numeric heuristic keys emitted by the deck-aware / family strategies
 * (`automation/strategy/families/*`, `deck-aware-strategy.ts`). Encoded directly as
 * features so the policy can re-weight the exact signals the baseline already computes.
 * Unknown/absent keys encode as 0 with a 0 presence bit.
 */
export const LINEAR_POLICY_HEURISTIC_KEYS: readonly string[] = [
  // play / ink
  "printedLore",
  "inkLore",
  "inkUnplayable",
  "inkDuplicateCount",
  "playCardComplexity",
  "lateCost",
  "duplicateCopy",
  "replacementExpectation",
  "smallHandAllPlayable",
  // quest
  "questLore",
  "lowLore",
  // challenge
  "challengeAttackerLore",
  "challengeDefenderLore",
  "challengeLoreSwing",
  "challengeTradeValueDelta",
  // resolve / ability
  "resolveBenefitScore",
  "resolveComplexity",
  "abilityComplexity",
  // targeting / board read
  "opponentLore",
  "damagedOpponent",
  "damagedAlly",
  "exertedOpponent",
  "lowStrengthOpponent",
  "protectAttackerValue",
  "protectEngine",
  // biases
  "familyBias",
  "bestAiQuestBias",
  "bestAiChallengeBias",
  "selfFirst",
  "planOrder",
  "familyOrder",
];

export interface LinearCandidatePolicyWeights {
  /** Constant added to every candidate score (cancels in argmax, kept for parity w/ trainers). */
  bias?: number;
  /** feature-name -> weight. Feature names match `encodeCandidateSummaryFeatures` keys. */
  features: Record<string, number>;
}

export interface CreateLinearCandidatePolicyArgs {
  baseStrategy: AutomatedActionStrategy;
  weights: LinearCandidatePolicyWeights;
  name?: string;
  informationPolicy?: StrategyInformationPolicy;
  /**
   * Weight applied to the (negated) base-strategy rank. With default weights `{}` and a
   * positive value here, the policy reproduces the base ordering exactly. The trainer can
   * keep a small positive value as a stabilizing prior toward the strong hand-tuned base.
   */
  baseRankWeight?: number;
}

function toFeatureNumber(value: boolean | number | string): number {
  if (typeof value === "number") {
    return Number.isFinite(value) ? value : 0;
  }
  if (typeof value === "boolean") {
    return value ? 1 : 0;
  }
  return 0;
}

/**
 * Encode a single candidate summary into a flat, named feature map. Pure and deterministic:
 * identical summaries always produce identical features. Reused by training and inference.
 */
export function encodeCandidateSummaryFeatures(
  summary: AutomatedActionCandidateSummary,
): Record<string, number> {
  const features: Record<string, number> = {};

  // Family one-hot.
  for (const family of LINEAR_POLICY_FAMILY_KEYS) {
    features[`family:${family}`] = summary.family === family ? 1 : 0;
  }

  // Heuristic values + presence bits.
  const heuristicByKey = new Map(summary.heuristics.map((heuristic) => [heuristic.key, heuristic]));
  for (const key of LINEAR_POLICY_HEURISTIC_KEYS) {
    const heuristic = heuristicByKey.get(key);
    features[`h:${key}`] = heuristic ? toFeatureNumber(heuristic.value) : 0;
    features[`hp:${key}`] = heuristic ? 1 : 0;
  }

  // Contributors aggregated by axis and source (the deck-aware strategy's additive signals).
  for (const contributor of summary.contributors ?? []) {
    const axisKey = `axis:${contributor.axis ?? "none"}`;
    const sourceKey = `csrc:${contributor.source}`;
    features[axisKey] = (features[axisKey] ?? 0) + contributor.value;
    features[sourceKey] = (features[sourceKey] ?? 0) + contributor.value;
  }

  return features;
}

export function scoreCandidateFeatures(
  features: Record<string, number>,
  weights: LinearCandidatePolicyWeights,
): number {
  let score = weights.bias ?? 0;
  for (const [name, weight] of Object.entries(weights.features)) {
    const value = features[name];
    if (value !== undefined && weight !== 0) {
      score += weight * value;
    }
  }
  return score;
}

/**
 * Build a linear candidate-scoring strategy that wraps a base strategy, extracts features
 * from the base summaries, and re-ranks by a learned linear score.
 */
export function createLinearCandidatePolicyStrategy(
  args: CreateLinearCandidatePolicyArgs,
): AutomatedActionStrategy {
  const baseRankWeight = args.baseRankWeight ?? 0;

  return {
    name: args.name ?? "linear-candidate-policy",
    ...(args.informationPolicy ?? args.baseStrategy.informationPolicy
      ? {
          informationPolicy: (args.informationPolicy ??
            args.baseStrategy.informationPolicy) as StrategyInformationPolicy,
        }
      : {}),
    summarizeCandidates(
      context: AutomatedActionPlanningContext,
      candidates: readonly AutomatedActionCandidate[],
    ): AutomatedActionCandidateSummary[] {
      const baseSummaries = args.baseStrategy.summarizeCandidates(context, candidates);

      const scored = baseSummaries.map((summary, baseRank) => {
        const features = encodeCandidateSummaryFeatures(summary);
        // Negated base rank: earlier (better) base candidates get higher feature value.
        const baseRankFeature = -baseRank;
        const score =
          scoreCandidateFeatures(features, args.weights) + baseRankWeight * baseRankFeature;
        return { summary, score, baseRank };
      });

      scored.sort((left, right) => {
        if (right.score !== left.score) {
          return right.score - left.score;
        }
        // Deterministic tie-break: preserve base ordering.
        return left.baseRank - right.baseRank;
      });

      return scored.map(({ summary, score }) => ({
        ...summary,
        heuristics: [
          ...summary.heuristics,
          { direction: "desc", key: "mlPolicyScore", value: score },
        ],
      }));
    },
  };
}

/**
 * Default v0 weights: empty feature map + rely on `baseRankWeight` to reproduce the base
 * strategy ordering exactly. Use as the "no-op / safe" policy and as the trainer's prior.
 */
export const DEFAULT_LINEAR_CANDIDATE_POLICY_WEIGHTS: LinearCandidatePolicyWeights = {
  bias: 0,
  features: {},
};
