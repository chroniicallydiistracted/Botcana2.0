/**
 * Responsibility: a deterministic ε-greedy exploration wrapper around any base
 * `AutomatedActionStrategy`. With probability ε it promotes a non-top candidate to the front
 * (exploration), otherwise it returns the base ordering (exploitation). Pure / browser-safe.
 *
 * Purpose (Phase 1.5 counterfactuals): single-teacher self-play has no counterfactuals — the
 * same state is always resolved with the teacher's argmax. Injecting ε-exploration makes the
 * datagen occasionally try a different candidate and record the resulting game outcome, giving
 * the advantage-weighted trainer some signal about non-baseline actions. This is the cheap
 * counterfactual; `ml-rollout-datagen.ts` provides the stronger 1-ply rollout labels.
 *
 * Determinism: a seeded splitmix32 PRNG keyed by `seed` plus a per-call salt derived from the
 * decision context (turn/phase/step/candidate count), so a given seed reproduces the same
 * exploration decisions across runs. Exploration never invents moves — it only reorders the
 * engine-validated candidate list.
 */
import type {
  AutomatedActionCandidate,
  AutomatedActionCandidateSummary,
  AutomatedActionPlanningContext,
  AutomatedActionStrategy,
  StrategyInformationPolicy,
} from "../types";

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

export interface CreateEpsilonGreedyStrategyArgs {
  baseStrategy: AutomatedActionStrategy;
  /** Exploration probability in [0, 1]. */
  epsilon: number;
  /** Integer seed for reproducible exploration. */
  seed: number;
  name?: string;
  informationPolicy?: StrategyInformationPolicy;
}

export function createEpsilonGreedyStrategy(
  args: CreateEpsilonGreedyStrategyArgs,
): AutomatedActionStrategy {
  const epsilon = Math.max(0, Math.min(1, args.epsilon));

  return {
    name: args.name ?? "epsilon-greedy",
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
      const ordered = args.baseStrategy.summarizeCandidates(context, candidates);
      if (epsilon <= 0 || ordered.length < 2) {
        return ordered;
      }

      // Deterministic per-decision salt so the same state explores the same way.
      const salt = `${context.turnNumber}:${context.phase ?? ""}:${context.step ?? ""}:${ordered.length}:${ordered[0]?.stableKey ?? ""}`;
      const rng = splitmix32((args.seed >>> 0) ^ hashString(salt));

      if (rng() >= epsilon) {
        return ordered;
      }

      // Explore: promote a uniformly-chosen non-top candidate to the front.
      const pick = 1 + Math.floor(rng() * (ordered.length - 1));
      const index = Math.min(ordered.length - 1, pick);
      const explored = ordered[index]!;
      const rest = ordered.filter((_, position) => position !== index);
      return [explored, ...rest];
    },
  };
}
