#!/usr/bin/env python3
"""Phase-1 learner for the Lorcanito ML candidate policy.

Reads self-play decision records (JSONL, produced by `ml-selfplay-datagen.ts`) and fits a
linear **softmax-over-candidates** policy with advantage-weighted cross-entropy. The output
`weights.json` is consumed directly by `createLinearCandidatePolicyStrategy` /
`parseLinearPolicyWeightsFile` in the TypeScript engine (feature names match
`encodeCandidateSummaryFeatures`).

Pure NumPy (no PyTorch) so it runs anywhere NumPy is installed. The model is intentionally
linear in Phase 1; Phase 2 swaps in a neural scorer exported to ONNX.

Two record provenances share ONE JSONL schema; only the meaning of `reward` differs, which is
selected by `--baseline-mode`:

  (1) Self-play / REINFORCE-style records (ml-selfplay-datagen.ts):
      `reward` is the GAME OUTCOME from the acting player's perspective (-1 | 0 | 1).
      Train with `--baseline-mode mean` → the script subtracts the dataset-mean reward to form
      the advantage A_i = reward_i - mean_reward (constant value baseline).

  (2) Rollout-labeled counterfactual records (ml-rollout-datagen.ts, Phase 1.5):
      `reward` is ALREADY a positive per-decision advantage = value(best) - mean(values), where
      each candidate's value is a deterministic 1-ply baseline-rollout outcome. Candidates also
      carry a `value` field. Train with `--baseline-mode none` → the script uses A_i = reward_i
      directly (no re-centering), so this is supervised one-step policy improvement.

Shared schema (one JSON object per line):
  {
    "matchId": "...",
    "reward": <number>,                   # see provenance above; meaning set by --baseline-mode
    "selectedStableKey": "...",           # the label candidate (executed, or rollout-best)
    "candidates": [
      {"stableKey": "...", "family": "...",
       "features": {"family:quest": 1, "h:questLore": 2, ...},
       "selected": true|false,
       "value": -1|0|1}                   # present for rollout-labeled records
    ]
  }

Objective (per decision i with candidate features x_{i,j}, weights w):
  p_{i,j} = softmax_j(w · x_{i,j})
  loss    = - mean_i A_i * log p_{i, sel(i)}  +  (l2/2) * ||w||^2
The L2 term pulls feature weights toward the **zero vector**, which is the "baseline-mirror
prior": with empty feature weights and a positive `baseRankWeight`,
`createLinearCandidatePolicyStrategy` reproduces the hand-tuned base strategy's ordering
exactly. So regularizing toward 0 == regularizing toward the strong baseline. Only decisions
with >= 2 candidates and a known selected candidate contribute. Gradient is exact for the
linear softmax, optimized with Adam. Training is deterministic given --seed.

Usage (smoke):
  python train_policy.py --data shard1.jsonl [shard2.jsonl ...] \
      --out weights.json --metrics metrics.json \
      --baseline-mode mean --epochs 200 --lr 0.05 --l2 1e-3 --base-rank-weight 0.5

OFFICIAL Phase 3 training (rollout-labeled shards) MUST use:
  python train_policy.py --data shards/rollout-*.jsonl \
      --out weights.json --metrics metrics.json \
      --baseline-mode none --min-records <meaningful, e.g. 2000> \
      --l2 0.1 --base-rank-weight 2 --val-fraction 0.2 --seed 7
  (multi-shard --data, baseline-mode none, and a real --min-records floor.)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.stderr.write("This script requires numpy (pip install numpy).\n")
    raise

FEATURE_SCHEMA_VERSION = "lorcana-linear-candidate-v1"

Decision = Tuple[np.ndarray, int, float, float]  # (X, selected_idx, advantage, reward)


def load_records(paths: List[str]) -> List[dict]:
    records: List[dict] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
    return records


def validate_record(record: dict) -> Optional[str]:
    """Return an error string if the record is malformed, else None."""
    if not isinstance(record, dict):
        return "record is not an object"
    candidates = record.get("candidates")
    if not isinstance(candidates, list) or len(candidates) == 0:
        return "missing/empty candidates"
    for candidate in candidates:
        if not isinstance(candidate, dict):
            return "candidate is not an object"
        if not isinstance(candidate.get("features"), dict):
            return "candidate missing features map"
        if "stableKey" not in candidate:
            return "candidate missing stableKey"
    if "reward" not in record:
        return "missing reward"
    return None


def build_feature_index(records: List[dict]) -> Dict[str, int]:
    """Deterministic: collect every feature name, sort, assign stable indices."""
    names = set()
    for record in records:
        for candidate in record["candidates"]:
            names.update(candidate["features"].keys())
    return {name: idx for idx, name in enumerate(sorted(names))}


def vectorize(
    records: List[dict], feature_index: Dict[str, int], baseline_mode: str = "mean"
) -> Tuple[List[Decision], List[float], int]:
    """Return (decisions, rewards_used, skipped). Each decision = (X, sel_idx, adv, reward).

    baseline_mode:
      - "mean": advantage = reward - mean_reward (REINFORCE with constant value baseline).
      - "none": advantage = reward (use when `reward` is already a per-decision advantage,
                e.g. rollout-labeled counterfactual data from ml-rollout-datagen.ts).
    """
    rewards = [
        float(r.get("reward", 0))
        for r in records
        if isinstance(r.get("candidates"), list) and len(r["candidates"]) >= 2
    ]
    baseline = (float(np.mean(rewards)) if rewards else 0.0) if baseline_mode == "mean" else 0.0

    decisions: List[Decision] = []
    num_features = len(feature_index)
    skipped = 0
    for record in records:
        candidates = record["candidates"]
        if len(candidates) < 2:
            skipped += 1
            continue
        selected_idx = next(
            (i for i, c in enumerate(candidates) if c.get("selected")), None
        )
        if selected_idx is None:
            skipped += 1
            continue
        matrix = np.zeros((len(candidates), num_features), dtype=np.float64)
        for row, candidate in enumerate(candidates):
            for name, value in candidate["features"].items():
                col = feature_index.get(name)
                if col is not None:
                    matrix[row, col] = value
        reward = float(record.get("reward", 0))
        decisions.append((matrix, selected_idx, reward - baseline, reward))
    return decisions, rewards, skipped


def split_by_match(
    records: List[dict], val_fraction: float, seed: int
) -> Tuple[List[dict], List[dict]]:
    """Split at the match level (no decision leakage between train/val)."""
    if val_fraction <= 0:
        return records, []
    match_ids = sorted({str(r.get("matchId", idx)) for idx, r in enumerate(records)})
    rng = random.Random(seed)
    rng.shuffle(match_ids)
    val_count = max(1, int(round(len(match_ids) * val_fraction))) if len(match_ids) > 1 else 0
    val_set = set(match_ids[:val_count])
    train = [r for r in records if str(r.get("matchId", "")) not in val_set]
    val = [r for r in records if str(r.get("matchId", "")) in val_set]
    # Guard against degenerate splits.
    if not train:
        return records, []
    return train, val


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def weighted_ce_loss(decisions: List[Decision], weights: np.ndarray, l2: float) -> float:
    if not decisions:
        return 0.0
    total = 0.0
    for matrix, selected_idx, advantage, _reward in decisions:
        probs = softmax(matrix @ weights)
        total += -advantage * math.log(max(probs[selected_idx], 1e-12))
    # Mean over decisions so the L2 term is on a comparable scale to the data term.
    return total / len(decisions) + 0.5 * l2 * float(weights @ weights)


def accuracy_at_k(decisions: List[Decision], weights: np.ndarray, k: int) -> float:
    if not decisions:
        return 0.0
    hits = 0
    for matrix, selected_idx, _adv, _reward in decisions:
        scores = matrix @ weights
        # top-k indices by score (descending).
        topk = np.argsort(-scores)[: max(1, k)]
        if selected_idx in topk:
            hits += 1
    return hits / len(decisions)


def train(
    decisions: List[Decision],
    num_features: int,
    epochs: int,
    lr: float,
    l2: float,
    seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(num_features, dtype=np.float64)
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n_decisions = max(1, len(decisions))
    for epoch in range(epochs):
        grad = np.zeros_like(weights)
        for matrix, selected_idx, advantage, _reward in decisions:
            probs = softmax(matrix @ weights)
            onehot = np.zeros_like(probs)
            onehot[selected_idx] = 1.0
            # d(-A*log p_sel)/d logits = A * (probs - onehot)
            grad += advantage * (matrix.T @ (probs - onehot))
        # Mean over decisions so L2 (added next) is on a comparable scale to the data term.
        grad /= n_decisions
        grad += l2 * weights  # L2 toward zero == toward the baseline-mirror prior.

        step = epoch + 1
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad * grad)
        m_hat = m / (1 - beta1**step)
        v_hat = v / (1 - beta2**step)
        weights -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            sys.stderr.write(
                f"epoch {epoch}: train_loss={weighted_ce_loss(decisions, weights, l2):.4f}\n"
            )
    return weights


def reward_distribution(rewards: List[float]) -> Dict[str, int]:
    dist = {"-1": 0, "0": 0, "1": 0, "other": 0}
    for reward in rewards:
        if reward == -1:
            dist["-1"] += 1
        elif reward == 0:
            dist["0"] += 1
        elif reward == 1:
            dist["1"] += 1
        else:
            dist["other"] += 1
    return dist


def information_policy_provenance(records: List[dict]) -> Dict[str, object]:
    """Aggregate the competition-legal information-policy provenance of the training data.

    Each record (from ml-selfplay-datagen.ts / ml-rollout-datagen.ts) carries `informationPolicy`
    ("fair" | "oracle") and `opponentKnowledgeSource` ("public-zones" | "none" | "full-deck").
    Fair is the only competition-legal policy. We collapse the observed set into a single
    `trainingInformationPolicy` ("fair" | "oracle" | "mixed" | "unknown") and compute a
    `promotionEligible` flag the TS eval gate enforces before promotion.
    """
    policies = set()
    knowledge_counts: Dict[str, int] = {}
    saw_full_deck = False
    for record in records:
        policy = record.get("informationPolicy")
        if isinstance(policy, str):
            policies.add(policy)
        source = record.get("opponentKnowledgeSource")
        if isinstance(source, str):
            knowledge_counts[source] = knowledge_counts.get(source, 0) + 1
            if source == "full-deck":
                saw_full_deck = True

    if not policies:
        training_policy = "unknown"
    elif len(policies) == 1:
        training_policy = next(iter(policies))
    else:
        training_policy = "mixed"

    saw_oracle = "oracle" in policies
    promotion_eligible = (
        training_policy == "fair" and not saw_oracle and not saw_full_deck
    )
    return {
        "trainingInformationPolicy": training_policy,
        "observedInformationPolicies": sorted(policies),
        "opponentKnowledgeSourceCounts": knowledge_counts,
        "sawOracle": saw_oracle,
        "sawFullDeckOpponentKnowledge": saw_full_deck,
        "promotionEligible": promotion_eligible,
    }


def selected_family_distribution(records: List[dict]) -> Dict[str, int]:
    dist: Dict[str, int] = {}
    for record in records:
        if len(record.get("candidates", [])) < 2:
            continue
        selected = next((c for c in record["candidates"] if c.get("selected")), None)
        family = selected.get("family") if selected else None
        if isinstance(family, str):
            dist[family] = dist.get(family, 0) + 1
    return dist


def weight_summary(
    feature_index: Dict[str, int], weights: np.ndarray, top: int = 12
) -> Dict[str, List[Tuple[str, float]]]:
    pairs = [(name, float(weights[idx])) for name, idx in feature_index.items()]
    pairs.sort(key=lambda kv: kv[1])
    most_negative = pairs[:top]
    most_positive = list(reversed(pairs[-top:]))
    return {"topPositive": most_positive, "topNegative": most_negative}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, help="JSONL shard paths")
    parser.add_argument("--out", default="weights.json")
    parser.add_argument("--metrics", default=None, help="optional metrics JSON output path")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--baseline-mode",
        choices=["mean", "none"],
        default="mean",
        help=(
            "'mean' (self-play records): reward is a game outcome; subtract dataset-mean reward "
            "(REINFORCE). 'none' (rollout-labeled records): reward is already a per-decision "
            "advantage value(best)-mean(values); use it directly. Official Phase 3 uses 'none'."
        ),
    )
    parser.add_argument(
        "--base-rank-weight",
        type=float,
        default=0.5,
        help="Prior toward the baseline ordering, written into weights.json for the TS strategy.",
    )
    parser.add_argument(
        "--min-records",
        type=int,
        default=200,
        help="Refuse to train on fewer valid records than this unless --allow-small-data is set.",
    )
    parser.add_argument(
        "--allow-small-data",
        action="store_true",
        help="Permit training below --min-records (smoke runs / deliberately tiny datasets).",
    )
    args = parser.parse_args()

    raw_records = load_records(args.data)
    invalid = 0
    records = []
    for record in raw_records:
        error = validate_record(record)
        if error is not None:
            invalid += 1
            continue
        records.append(record)
    sys.stderr.write(
        f"loaded {len(raw_records)} records ({invalid} invalid dropped, {len(records)} valid) "
        f"from {len(args.data)} shard(s)\n"
    )

    if len(records) < args.min_records and not args.allow_small_data:
        sys.stderr.write(
            f"ERROR: only {len(records)} valid records (< --min-records {args.min_records}). "
            f"Pass --allow-small-data to train anyway.\n"
        )
        sys.exit(2)

    feature_index = build_feature_index(records)
    train_records, val_records = split_by_match(records, args.val_fraction, args.seed)
    train_decisions, _train_rewards, train_skipped = vectorize(
        train_records, feature_index, args.baseline_mode
    )
    val_decisions, _val_rewards, _ = vectorize(val_records, feature_index, args.baseline_mode)
    all_decisions, all_rewards, _ = vectorize(records, feature_index, args.baseline_mode)

    total_candidates = sum(len(r["candidates"]) for r in records)
    sys.stderr.write(
        f"train decisions={len(train_decisions)} val decisions={len(val_decisions)} "
        f"features={len(feature_index)} candidates={total_candidates}\n"
    )
    if not train_decisions:
        sys.stderr.write("No usable training decisions; aborting.\n")
        sys.exit(1)

    weights = train(
        train_decisions, len(feature_index), args.epochs, args.lr, args.l2, args.seed
    )

    features = {
        name: float(weights[idx])
        for name, idx in feature_index.items()
        if abs(weights[idx]) > 1e-9
    }
    provenance = information_policy_provenance(records)
    sys.stderr.write(
        f"information policy: trainingInformationPolicy={provenance['trainingInformationPolicy']} "
        f"promotionEligible={provenance['promotionEligible']} "
        f"opponentKnowledge={provenance['opponentKnowledgeSourceCounts']}\n"
    )
    weights_file = {
        "schemaVersion": FEATURE_SCHEMA_VERSION,
        "bias": 0.0,
        "features": features,
        "baseRankWeight": args.base_rank_weight,
        "metadata": {
            "trainer": "train_policy.py",
            "config": {
                "epochs": args.epochs,
                "lr": args.lr,
                "l2": args.l2,
                "valFraction": args.val_fraction,
                "seed": args.seed,
                "baseRankWeight": args.base_rank_weight,
                "baselineMode": args.baseline_mode,
            },
            "featureCount": len(feature_index),
            "nonZeroFeatureCount": len(features),
            # Competition-legal provenance consumed by ml-information-policy.ts /
            # assertWeightsPromotionEligible: Oracle / mixed / full-deck data can never be promoted.
            "trainingInformationPolicy": provenance["trainingInformationPolicy"],
            "promotionEligible": provenance["promotionEligible"],
            "sawOracle": provenance["sawOracle"],
            "sawFullDeckOpponentKnowledge": provenance["sawFullDeckOpponentKnowledge"],
            "observedInformationPolicies": provenance["observedInformationPolicies"],
            "opponentKnowledgeSourceCounts": provenance["opponentKnowledgeSourceCounts"],
            "trainingDataPaths": list(args.data),
        },
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(weights_file, handle, indent=2, sort_keys=True)
    sys.stderr.write(f"wrote {len(features)} non-zero weights to {args.out}\n")

    metrics = {
        "schemaVersion": FEATURE_SCHEMA_VERSION,
        "records": {
            "loaded": len(raw_records),
            "invalid": invalid,
            "valid": len(records),
            "trainSkipped": train_skipped,
        },
        "decisions": {
            "train": len(train_decisions),
            "val": len(val_decisions),
            "all": len(all_decisions),
        },
        "candidates": total_candidates,
        "featureCount": len(feature_index),
        "nonZeroFeatureCount": len(features),
        "loss": {
            "train": weighted_ce_loss(train_decisions, weights, args.l2),
            "val": weighted_ce_loss(val_decisions, weights, args.l2) if val_decisions else None,
        },
        "accuracy": {
            "trainTop1": accuracy_at_k(train_decisions, weights, 1),
            "trainTop3": accuracy_at_k(train_decisions, weights, 3),
            "valTop1": accuracy_at_k(val_decisions, weights, 1) if val_decisions else None,
            "valTop3": accuracy_at_k(val_decisions, weights, 3) if val_decisions else None,
        },
        "rewardDistribution": reward_distribution(all_rewards),
        "informationPolicyProvenance": provenance,
        "selectedFamilyDistribution": selected_family_distribution(records),
        "weightSummary": weight_summary(feature_index, weights),
        "shards": list(args.data),
        "minRecords": args.min_records,
        "allowSmallData": args.allow_small_data,
        "config": weights_file["metadata"]["config"],
    }
    metrics_path = args.metrics or (args.out.rsplit(".", 1)[0] + ".metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True, default=float)
    sys.stderr.write(f"wrote metrics to {metrics_path}\n")

    sys.stderr.write(
        "summary: "
        f"trainTop1={metrics['accuracy']['trainTop1']:.3f} "
        f"valTop1={metrics['accuracy']['valTop1']} "
        f"reward={metrics['rewardDistribution']}\n"
    )


if __name__ == "__main__":
    main()
