/**
 * Responsibility: validate and load `weights.json` produced by `train_policy.py`, and build a
 * runtime `AutomatedActionStrategy` from it. Pure / browser-safe (no fs); callers read the file
 * and pass the parsed JSON here.
 *
 * The feature schema is shared with the trainer (`FEATURE_SCHEMA_VERSION` in train_policy.py
 * and `encodeCandidateSummaryFeatures` in linear-candidate-policy.ts). A schema-version
 * mismatch is a hard error: training-time and inference-time features must be identical.
 */
import type { AutomatedActionStrategy, StrategyInformationPolicy } from "../types";
import {
  createLinearCandidatePolicyStrategy,
  type LinearCandidatePolicyWeights,
} from "./linear-candidate-policy";

/** Must match `FEATURE_SCHEMA_VERSION` in train_policy.py. */
export const LINEAR_POLICY_FEATURE_SCHEMA_VERSION = "lorcana-linear-candidate-v1";

export interface LinearCandidatePolicyWeightsFile {
  schemaVersion?: string;
  bias?: number;
  features: Record<string, number>;
  baseRankWeight?: number;
  metadata?: unknown;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * Validate parsed weights-file JSON. Throws a clear error on any malformed field so a bad
 * artifact fails fast instead of silently degrading play.
 */
export function parseLinearPolicyWeightsFile(input: unknown): LinearCandidatePolicyWeightsFile {
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    throw new Error("Invalid weights file: expected a JSON object");
  }
  const record = input as Record<string, unknown>;

  if (record.schemaVersion !== undefined) {
    if (typeof record.schemaVersion !== "string") {
      throw new Error("Invalid weights file: schemaVersion must be a string");
    }
    if (record.schemaVersion !== LINEAR_POLICY_FEATURE_SCHEMA_VERSION) {
      throw new Error(
        `Invalid weights file: schemaVersion "${record.schemaVersion}" does not match ` +
          `expected "${LINEAR_POLICY_FEATURE_SCHEMA_VERSION}"`,
      );
    }
  }

  if (!record.features || typeof record.features !== "object" || Array.isArray(record.features)) {
    throw new Error("Invalid weights file: `features` must be an object map");
  }
  const features: Record<string, number> = {};
  for (const [name, value] of Object.entries(record.features as Record<string, unknown>)) {
    if (!isFiniteNumber(value)) {
      throw new Error(`Invalid weights file: feature "${name}" weight is not a finite number`);
    }
    features[name] = value;
  }

  if (record.bias !== undefined && !isFiniteNumber(record.bias)) {
    throw new Error("Invalid weights file: `bias` must be a finite number");
  }
  if (record.baseRankWeight !== undefined && !isFiniteNumber(record.baseRankWeight)) {
    throw new Error("Invalid weights file: `baseRankWeight` must be a finite number");
  }

  return {
    ...(typeof record.schemaVersion === "string" ? { schemaVersion: record.schemaVersion } : {}),
    ...(isFiniteNumber(record.bias) ? { bias: record.bias } : {}),
    features,
    ...(isFiniteNumber(record.baseRankWeight) ? { baseRankWeight: record.baseRankWeight } : {}),
    ...(record.metadata !== undefined ? { metadata: record.metadata } : {}),
  };
}

/**
 * Build a learned linear `AutomatedActionStrategy` from a parsed/validated weights file.
 * The strategy re-ranks Lorcanito-generated candidates only (it never creates moves) and
 * emits an `mlPolicyScore` heuristic for trace explainability.
 */
export function createLinearPolicyStrategyFromWeightsFile(args: {
  baseStrategy: AutomatedActionStrategy;
  weightsFile: LinearCandidatePolicyWeightsFile;
  name?: string;
  informationPolicy?: StrategyInformationPolicy;
  /** Override the file's baseRankWeight (e.g. for ablations). */
  baseRankWeight?: number;
}): AutomatedActionStrategy {
  const weights: LinearCandidatePolicyWeights = {
    ...(args.weightsFile.bias !== undefined ? { bias: args.weightsFile.bias } : {}),
    features: args.weightsFile.features,
  };

  return createLinearCandidatePolicyStrategy({
    baseStrategy: args.baseStrategy,
    weights,
    name: args.name ?? "linear-policy-learned",
    ...(args.informationPolicy ? { informationPolicy: args.informationPolicy } : {}),
    baseRankWeight: args.baseRankWeight ?? args.weightsFile.baseRankWeight ?? 0,
  });
}
