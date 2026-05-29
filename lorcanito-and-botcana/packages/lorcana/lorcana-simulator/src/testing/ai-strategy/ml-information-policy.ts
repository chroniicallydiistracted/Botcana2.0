/**
 * Responsibility: the single source of truth for **information-policy selection** across every
 * official Botcana ML command (datagen, rollout, eval, promotion).
 *
 * The Botcana vision is a *competition-legal* ML Lorcana champion: it must be held to the same
 * information limits as an organic Disney Lorcana TCG player. A real player never sees the
 * opponent's hidden deck, hand, or unrevealed cards — only what has become public through game
 * actions. Therefore the official training/baseline/champion/learned/rollout/eval/promotion path
 * MUST run in **Fair** mode (`informationPolicy: "fair"`), which reconstructs opponent deck
 * knowledge from public zones only (see `buildAutomatedActionDeckPlanningMetadata` in
 * deck-profile.ts → `opponentKnowledgeSource: "public-zones" | "none"`, never `"full-deck"`).
 *
 * **Oracle** mode (full hidden opponent deck knowledge → `opponentKnowledgeSource: "full-deck"`)
 * exists ONLY for research / debug / upper-bound analysis. It requires an explicit `ORACLE_RESEARCH=1`
 * opt-in, writes to a separate artifact segment (`oracle-research`), and can NEVER be promoted.
 *
 * This resolver:
 *   - parses `INFORMATION_POLICY` (default `fair`), `ORACLE_RESEARCH`, `PROMOTION`;
 *   - selects the matching Fair/Oracle deck-aware base strategy + its id;
 *   - throws fast on any illegal combination (oracle without opt-in, oracle under promotion);
 *   - exposes the artifact path segment and `promotionEligible` flag;
 *   - validates loaded weights-file metadata so Oracle-trained weights cannot be promoted.
 *
 * Lorcanito remains the sole rules authority; the policy only controls which *information* the
 * candidate-ranking strategy may read, never which candidates are legal.
 */
import {
  deckAwareLoreRaceAutomatedActionStrategy,
  deckAwareLoreRaceFairAutomatedActionStrategy,
  DECK_AWARE_LORE_RACE_STRATEGY_ID,
  DECK_AWARE_LORE_RACE_FAIR_STRATEGY_ID,
  type AutomatedActionStrategy,
  type LinearCandidatePolicyWeightsFile,
  type StrategyInformationPolicy,
} from "@tcg/lorcana-engine";

export type MlInformationPolicy = StrategyInformationPolicy;

export interface ResolvedMlInformationPolicy {
  /** The resolved policy. `fair` for every official run; `oracle` only with explicit opt-in. */
  informationPolicy: MlInformationPolicy;
  /** Whether this run was marked PROMOTION=1. */
  promotion: boolean;
  /** Whether artifacts from this run may be used as competition-legal promotion evidence. */
  promotionEligible: boolean;
  /** Whether the explicit ORACLE_RESEARCH=1 opt-in was provided. */
  oracleResearch: boolean;
  /** Artifact path segment to keep Fair and Oracle outputs from ever mixing. */
  artifactSegment: "fair" | "oracle-research";
  /** The deck-aware base strategy matching the resolved policy (Fair clone or Oracle original). */
  baseStrategy: AutomatedActionStrategy;
  /** Stable id of {@link baseStrategy}. */
  baseStrategyId: string;
  /** Human-readable explanation for logs/reports. */
  reason: string;
}

export interface ResolveMlInformationPolicyArgs {
  /** Defaults to `process.env`. Injectable for tests. */
  env?: Record<string, string | undefined>;
}

function parsePolicy(raw: string | undefined): MlInformationPolicy {
  const normalized = (raw ?? "fair").trim().toLowerCase();
  if (normalized === "" || normalized === "fair") {
    return "fair";
  }
  if (normalized === "oracle") {
    return "oracle";
  }
  throw new Error(
    `Invalid INFORMATION_POLICY="${raw}". Expected "fair" (default, competition-legal) or "oracle" (research-only).`,
  );
}

/**
 * Resolve the information policy for an official Botcana ML command from env/config.
 *
 * Defaults to Fair. Oracle requires `ORACLE_RESEARCH=1` and is rejected under `PROMOTION=1`.
 * Throws fast on any illegal combination so no official command can silently use Oracle.
 */
export function resolveMlInformationPolicy(
  args: ResolveMlInformationPolicyArgs = {},
): ResolvedMlInformationPolicy {
  const env = args.env ?? process.env;
  const policy = parsePolicy(env.INFORMATION_POLICY);
  const oracleResearch = env.ORACLE_RESEARCH === "1";
  const promotion = env.PROMOTION === "1";

  if (policy === "oracle") {
    if (promotion) {
      throw new Error(
        "PROMOTION=1 cannot run with INFORMATION_POLICY=oracle. Oracle (hidden full-deck) knowledge " +
          "is research-only and is never competition-legal promotion evidence. Use the Fair path " +
          "(omit INFORMATION_POLICY or set it to 'fair').",
      );
    }
    if (!oracleResearch) {
      throw new Error(
        "INFORMATION_POLICY=oracle requires an explicit ORACLE_RESEARCH=1 opt-in. Oracle uses hidden " +
          "opponent deck knowledge and must never be used by default. Set ORACLE_RESEARCH=1 to run a " +
          "clearly-marked research-only experiment, or use the default Fair path.",
      );
    }
    return {
      informationPolicy: "oracle",
      promotion: false,
      promotionEligible: false,
      oracleResearch: true,
      artifactSegment: "oracle-research",
      baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
      baseStrategyId: DECK_AWARE_LORE_RACE_STRATEGY_ID,
      reason:
        "ORACLE research mode (explicit ORACLE_RESEARCH=1 opt-in). NOT promotion-eligible; artifacts " +
        "are written under the oracle-research segment.",
    };
  }

  return {
    informationPolicy: "fair",
    promotion,
    promotionEligible: true,
    oracleResearch: false,
    artifactSegment: "fair",
    baseStrategy: deckAwareLoreRaceFairAutomatedActionStrategy,
    baseStrategyId: DECK_AWARE_LORE_RACE_FAIR_STRATEGY_ID,
    reason: promotion
      ? "Fair (competition-legal) mode under PROMOTION=1. Public-zone opponent knowledge only."
      : "Fair (competition-legal) mode. Public-zone opponent knowledge only.",
  };
}

export interface WeightsPolicyProvenance {
  trainingInformationPolicy?: string;
  promotionEligible?: boolean;
  sawOracle?: boolean;
  sawFullDeckOpponentKnowledge?: boolean;
}

/**
 * Read the policy provenance that `train_policy.py` stamps into `weights.json` → `metadata`.
 * Missing provenance is reported as `undefined` fields (older artifacts predate provenance).
 */
export function readWeightsPolicyProvenance(
  weightsFile: LinearCandidatePolicyWeightsFile,
): WeightsPolicyProvenance {
  const metadata = weightsFile.metadata;
  if (!metadata || typeof metadata !== "object") {
    return {};
  }
  const record = metadata as Record<string, unknown>;
  const result: WeightsPolicyProvenance = {};
  if (typeof record.trainingInformationPolicy === "string") {
    result.trainingInformationPolicy = record.trainingInformationPolicy;
  }
  if (typeof record.promotionEligible === "boolean") {
    result.promotionEligible = record.promotionEligible;
  }
  if (typeof record.sawOracle === "boolean") {
    result.sawOracle = record.sawOracle;
  }
  if (typeof record.sawFullDeckOpponentKnowledge === "boolean") {
    result.sawFullDeckOpponentKnowledge = record.sawFullDeckOpponentKnowledge;
  }
  return result;
}

/**
 * Throw if the given weights file may not be promoted.
 *
 * Under `PROMOTION=1` this is a HARD gate — it rejects weights whose provenance is Oracle /
 * mixed / full-deck / `promotionEligible:false`, **and also rejects weights with missing or
 * unknown provenance**. The missing-provenance rejection is the safety-critical case: old
 * Oracle-trained weights predate provenance stamping, so "no provenance" must be treated as
 * untrusted and blocked, never silently promoted.
 *
 * Outside promotion (smoke / research) the same missing/unknown provenance only produces a
 * non-fatal `warning` so exploratory runs are not blocked.
 */
export function assertWeightsPromotionEligible(args: {
  weightsFile: LinearCandidatePolicyWeightsFile;
  promotion: boolean;
}): { warning?: string } {
  const provenance = readWeightsPolicyProvenance(args.weightsFile);
  const hasProvenance =
    provenance.trainingInformationPolicy !== undefined ||
    provenance.promotionEligible !== undefined ||
    provenance.sawOracle !== undefined ||
    provenance.sawFullDeckOpponentKnowledge !== undefined;
  const missingOrUnknownPolicy =
    provenance.trainingInformationPolicy === undefined ||
    provenance.trainingInformationPolicy === "unknown";

  if (!args.promotion) {
    if (!hasProvenance || missingOrUnknownPolicy) {
      return {
        warning:
          "weights metadata has no/unknown training information-policy provenance (pre-provenance " +
          "or research artifact). Treat as unverified: re-train on Fair shards to obtain " +
          "promotion-eligible provenance before any PROMOTION=1 run.",
      };
    }
    return {};
  }

  // --- PROMOTION=1: hard gate ---
  if (provenance.promotionEligible === false) {
    throw new Error(
      "PROMOTION=1 rejected: weights metadata marks promotionEligible=false (trained from " +
        `${provenance.trainingInformationPolicy ?? "non-Fair"} data).`,
    );
  }
  if (provenance.trainingInformationPolicy === "oracle") {
    throw new Error(
      "PROMOTION=1 rejected: weights were trained under trainingInformationPolicy=oracle " +
        "(hidden full-deck knowledge). Oracle-trained weights are never competition-legal.",
    );
  }
  if (provenance.trainingInformationPolicy === "mixed") {
    throw new Error(
      "PROMOTION=1 rejected: weights were trained on a MIXED Fair/Oracle dataset. Re-train on " +
        "Fair-only shards before promotion.",
    );
  }
  if (provenance.sawOracle === true || provenance.sawFullDeckOpponentKnowledge === true) {
    throw new Error(
      "PROMOTION=1 rejected: weights training data contained Oracle / full-deck opponent " +
        "knowledge records. Re-train on Fair-only shards before promotion.",
    );
  }
  if (!hasProvenance || missingOrUnknownPolicy) {
    throw new Error(
      "PROMOTION=1 rejected: weights have no/unknown training information-policy provenance " +
        "(missing trainingInformationPolicy). Old Oracle-trained weights predate provenance " +
        "stamping and must be re-trained on Fair shards before they can be promoted.",
    );
  }
  // trainingInformationPolicy === "fair" with no disqualifier → eligible.
  return {};
}
