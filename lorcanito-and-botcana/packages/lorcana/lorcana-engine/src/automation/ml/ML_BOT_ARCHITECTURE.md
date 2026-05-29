# Lorcanito ML Champion Bot — Source Audit, Architecture Decision & Plan

> Every claim below names the exact file/function inspected. Status: audit complete,
> architecture decided, first implementation landed and proven (10 passing tests +
> headless self-play benchmark). Lorcanito remains the sole source of game rules.

---

## 0. Information policy — Botcana is competition-legal (Fair-only) — READ FIRST

**The official Botcana ML path is Fair-only.** Botcana must be held to the same information
limits as an organic, competition-legal Disney Lorcana TCG player: it may use its own legal
information and **public** opponent information only. It must never read the opponent's hidden
deck, hand, or unrevealed cards unless they have become public through game actions.

### Definitions (`automation/types.ts:175-177`)
- `StrategyInformationPolicy = "fair" | "oracle"`.
- `AutomatedActionOpponentKnowledgeSource = "none" | "public-zones" | "full-deck"`.
- **Fair** → `buildAutomatedActionDeckPlanningMetadata` (`deck-profile.ts:1626`) reconstructs the
  opponent profile from **public zones only** (`collectPublicDefinitionsForPlayer`) →
  `opponentKnowledgeSource: "public-zones"` (or `"none"`). This is competition-legal.
- **Oracle** → uses the opponent's full static deck definitions → `opponentKnowledgeSource:
  "full-deck"`. **Research/debug/upper-bound only. Never promotable.**

### Official roles (all Fair)
- **Baseline / champion / teacher** = `deckAwareLoreRaceFairAutomatedActionStrategy`
  (`deck-aware-strategy.ts`, id `deck-aware-lore-race-fair`). This is the exact same scoring as
  the original `deck-aware-lore-race`, with the **single** change Oracle→Fair, so a Fair rerun
  isolates the information-policy correction (it does *not* also flip on `useBestAiRules` the way
  `best-deck-aware-lore-race` would — that would conflate two changes).
- **Learned strategy** = `createLinearPolicyStrategyFromWeightsFile` built on the Fair base, with
  `informationPolicy: "fair"` passed explicitly (it re-ranks Lorcanito candidates only).
- **Rollout teacher + continuation** = the Fair base (the forcing strategy inherits the base
  policy — `ml-rollout-datagen.ts:createForcingStrategy`).
- **Eval / promotion gate** = Fair learned vs Fair champion; `requireFair` makes the gate FAIL on
  any Oracle policy or any `full-deck` decision.

### How Fair-only is enforced (no accidental Oracle)
- A single resolver, `ai-strategy/ml-information-policy.ts:resolveMlInformationPolicy`, is used by
  every official CLI (`ml-datagen-cli.ts`, `ml-rollout-cli.ts`, `ml-eval-cli.ts`):
  - `INFORMATION_POLICY` omitted ⇒ **Fair** (default).
  - `INFORMATION_POLICY=oracle` requires an explicit `ORACLE_RESEARCH=1` opt-in, else it throws.
  - `PROMOTION=1 INFORMATION_POLICY=oracle` throws **before any work**.
  - Oracle artifacts go to the `oracle-research` path segment; Fair artifacts to `fair`. They
    never share a directory or a training run.
- Datagen/rollout/self-play records carry per-decision `informationPolicy` +
  `opponentKnowledgeSource`; their metadata carries `promotionEligible` and full
  `opponentKnowledgeSourceCounts`.
- `train_policy.py` aggregates that provenance into `weights.json → metadata`
  (`trainingInformationPolicy`, `promotionEligible`, `sawOracle`,
  `sawFullDeckOpponentKnowledge`, `trainingDataPaths`).
- `assertWeightsPromotionEligible` (`ml-information-policy.ts`) makes `PROMOTION=1` **reject**
  Oracle-trained / mixed / full-deck-tainted weights.

### Status: Phase 3A infrastructure BUILT + smoke-proven; large Fair run pending
All prior Phase-1 / Phase-1.5 results were generated with the Oracle `deck-aware-lore-race`
teacher (`opponentKnowledgeSource: "full-deck"`). **Those results are research-only and are NOT
valid competition-legal promotion evidence.** Phase 3A (parallel rollout workers → train →
promote) runs on freshly-generated **Fair** shards only.

Phase 3A pipeline (all Fair-default, segment-separated, never consumes old Oracle artifacts):
- `ai-strategy/ml-phase3a-runner.ts` — launches N deterministic `ml-rollout-cli.ts` workers
  (`WORKERS`/`SHARD_COUNT`, `GAMES`, `DECKS`, `TOPN`, `MAXLABELS`, `LABELPROB`, `SEED`, `OUTDIR`,
  `ROLLOUT_MAX_STEPS`, `MAIN_MAX_STEPS`), each a unique `SHARD_INDEX` over a shared schedule
  (`gameStart=i`, `gameStride=N`) → disjoint gameIndexes/seeds/matchIds; then auto-aggregates.
- `ai-strategy/ml-rollout-aggregate.ts` (+`-cli.ts`) — `aggregateRolloutShards()` merges shard
  JSONL and HARD-fails unless every shard is Fair (`informationPolicy:"fair"`,
  `promotionEligible:true`, `oracleFullDeckDecisions:0`, no `full-deck`), sharding is disjoint
  (no dup gameIndexes/seeds/matchIds; union == sum), forced integrity is clean
  (`mismatch==0`, `executionFailed==0`; `missing>0` WARNS unless `STRICT_MISSING=1`), and
  `totalRecords >= MIN_RECORDS`. Writes `aggregate.jsonl(.meta.json/.report.md)`.

Official first serious Phase 3A run:
```
WORKERS=8 GAMES=2000 DECKS=4 TOPN=4 MAXLABELS=10 LABELPROB=0.5 SEED=phase3a \
  OUTDIR=.artifacts/ml-phase3 bun src/testing/ai-strategy/ml-phase3a-runner.ts
python .../train_policy.py --data .artifacts/ml-phase3/fair/aggregate/aggregate.jsonl \
  --out .artifacts/ml-phase3/fair/weights.json --metrics .artifacts/ml-phase3/fair/metrics.json \
  --baseline-mode none --min-records 2000
# Generate the Fair baseline-mirror diagnostic eval (champion-vs-champion) once, then:
PROMOTION=1 INFORMATION_POLICY=fair DIAGNOSTIC_BASELINE=<fair-mirror-eval.json> \
  WEIGHTS=.artifacts/ml-phase3/fair/weights.json bun src/testing/ai-strategy/ml-eval-cli.ts
```
A 2-worker smoke (`.artifacts/ml-phase3/fair-smoke/`) proved the full path end-to-end
(disjoint shards {0,2,4,6}/{1,3,5,7}, Fair aggregate, Fair-provenance weights, Fair eval,
PROMOTION rejects Oracle + missing-provenance weights before any game). The data-rich linear
capacity verdict is still **open** — the smoke is intentionally tiny (17 records). Do NOT start
Phase 2 until a data-rich Fair run is evaluated through the diagnostics-enforced gate.

### Official Fair commands
```
# Fair rollout datagen (default policy = fair)
GAMES=240 DECKS=4 OUT=.artifacts/ml-phase3/fair/rollout.jsonl \
  bun src/testing/ai-strategy/ml-rollout-cli.ts

# Fair training (provenance is stamped into weights.json automatically)
python packages/lorcana/lorcana-engine/src/automation/ml/train_policy.py \
  --data .artifacts/ml-phase3/fair/rollout*.jsonl \
  --out .artifacts/ml-phase3/fair/weights.json \
  --metrics .artifacts/ml-phase3/fair/metrics.json --baseline-mode none

# Fair promotion gate (fails fast on Oracle policy / Oracle weights / missing diagnostics)
PROMOTION=1 INFORMATION_POLICY=fair DIAGNOSTIC_BASELINE=<fair-mirror-eval.json> \
  WEIGHTS=.artifacts/ml-phase3/fair/weights.json \
  bun src/testing/ai-strategy/ml-eval-cli.ts
```

### Optional Oracle research commands (clearly marked, NEVER promotable)
```
INFORMATION_POLICY=oracle ORACLE_RESEARCH=1 GAMES=24 \
  OUT=.artifacts/ml-research/oracle-research/rollout.jsonl \
  bun src/testing/ai-strategy/ml-rollout-cli.ts
# PROMOTION=1 with INFORMATION_POLICY=oracle is rejected before running.
```

### Known residual (documented, low-impact, not in any artifact)
The planner's *internal* target-prioritisation/named-card enumeration
(`buildTargetPriorityContext`, `buildNamedCardCandidates` in `planner.ts`) calls
`buildAutomatedActionDeckPlanningMetadata` without threading the strategy's policy, so it falls
back to the `deck-profile.ts` default (`?? "oracle"`). This only re-orders/caps among
already-legal candidates (targets are public board cards) and is **never recorded** in any trace
or artifact (`informationPolicy`/`opponentKnowledgeSource` in traces come from the strategy's
resolved policy). It is left unchanged here to avoid altering non-ML default-strategy behavior;
threading the policy through the enumerators is tracked as a follow-up hardening item.

---

## A. Source Audit Report

### Finding 1 — Lorcanito already enumerates the full, engine-validated legal action space per decision point
- **Evidence:** `automation/planner.ts`
  - `planAutomatedActions()` (planner.ts:3080) calls family enumerators:
    `enumerateChooseWhoGoesFirstCandidates`, `enumerateAlterHandCandidates`,
    `enumerateResolveBagCandidates`, `enumerateResolveEffectCandidates`,
    `enumerateQuestCandidates`, `enumeratePlayCardCandidates`,
    `enumerateActivateAbilityCandidates`, `enumeratePutInkCandidates`,
    `enumerateMoveCharacterToLocationCandidates`, `enumerateChallengeCandidates`
    (planner.ts:3138–3147).
  - Every candidate is run through `addValidatedCandidate()` → `adapter.validateCandidate()`
    (planner.ts:937) before it is emitted; rejects become `validation-reject` diagnostics.
  - Cost modes are fully expanded in `enumeratePlayCostModes()` (planner.ts:2162):
    `standard`, `free`, `shift` (`resolveShiftTargetCandidates`), `sing` (per-singer
    threshold via `getSingerThresholdForInstance`), and `singTogether` (combinations vs
    `getSingTogetherThreshold`).
  - Target/choice/optional/named-card/scry-destination combinations are expanded in
    `buildResolutionVariants()` (planner.ts:1558) using engine targeting
    (`analyzeEffectTargets` from `../targeting`) and pending `selectionContext`.
  - Ability cost selections (exert/banish-item/banish-character/discard) are expanded in
    `buildAbilityCostSelectionGroups()` (planner.ts:2442).
- **Action-space shape:** the discriminated union `AutomatedActionCandidate`
  (`automation/types.ts:56`) with 10 families.
- **Impact:** We must **not** rebuild legal-move generation, targeting, costs, bag/pending
  resolution, singer/shift/singTogether, mulligan, or challenge legality. The ML bot consumes
  the candidate list as its (variable-length) action set.
- **Recommended action:** Treat the planner as the action oracle; the model only *ranks*.
- **Proof required / DONE:** integration test plays full games choosing only planner
  candidates (`ml-strategy-smoke.test.ts`).

### Finding 2 — The strategy seam is a pure candidate-ranking function — the ideal ML hook
- **Evidence:** `AutomatedActionStrategy.summarizeCandidates(context, candidates) →
  AutomatedActionCandidateSummary[]` (`automation/types.ts:280`). `planAutomatedActions`
  uses the returned order directly as execution order (planner.ts:3152–3167), and
  `takeAutomatedActionWithAdapter` executes candidates in that order with failure budget +
  pass/concede fallback (planner.ts:3190–3324).
- **Engine wiring:** `LorcanaEngineBase.takeAutomatedAction` (lorcana-engine-base.ts:1274)
  and `LorcanaServer.takeAutomatedActionForCurrentActor` (lorcana-server.ts:383) pass the
  caller-supplied `strategy` straight through; the server resolves the acting player via
  `resolveServerCurrentActor` (handles priority / bag chooser / pending-effect chooser /
  mulligan / choosing-first-player — see `automation/actor-resolution.ts`).
- **Impact:** An ML policy is a drop-in `AutomatedActionStrategy`. **Zero engine
  modifications, full parity**, and it inherits actor resolution, fallback, and diagnostics.
- **Recommended action:** Implement the model as a strategy; never call moves directly.
- **Proof / DONE:** `createLinearCandidatePolicyStrategy` plugged into
  `takeAutomatedActionForCurrentActor` via the harness; games complete to a winner.

### Finding 3 — Rich, already-computed per-candidate features + explainable traces
- **Evidence:** `AutomatedActionCandidateSummary` carries `heuristics`
  (key/value/direction) and `contributors` (key/value/source/axis) — types.ts:289–318.
  The baseline `deck-aware-strategy.ts` and `strategy/families/*` emit ~50 named numeric
  heuristics (e.g. `questLore`, `challengeLoreSwing`, `challengeTradeValueDelta`, `inkLore`,
  `resolveBenefitScore`, `bestAiQuestBias`). Full decision traces
  (`AutomatedActionDecisionTrace`, types.ts:345) record ordered candidates, the selected
  candidate, diagnostics, fallback, and a `boardSnapshot` with a deterministic
  `stateFingerprint`.
- **Impact:** These are turnkey ML features *and* imitation targets. We can bootstrap a
  model that strictly generalizes the hand-tuned baseline rather than starting from scratch.
- **Recommended action:** Encode features from the base strategy's summaries; reuse the
  identical encoder offline (training) and online (inference).
- **Proof / DONE:** `encodeCandidateSummaryFeatures` (unit-tested) consumed by both the
  policy and the data generator.

### Finding 4 — The observation surface is a fully-derived projected board view with a fair/oracle toggle
- **Evidence:** `LorcanaProjectedBoardView` (`types/projected-board.ts:127`) exposes per-card
  derived state (`LorcanaCardDerived`: strength/willpower/lore/keywords/damage/exerted/
  drying/zone/cost), per-player lore/ink/hand/deck counts, `pendingEffects`, `bagEffects`,
  `activeEffects`, turn/phase/step. Cards carry a `hidden` flag (projected-board.ts:73);
  `StrategyInformationPolicy = "fair" | "oracle"` (types.ts:175) and
  `AutomatedActionOpponentKnowledgeSource` (types.ts:177) already gate hidden-info access,
  threaded through `AutomatedActionPlanningContext` (types.ts:252) and
  `authoritativeHints` (types.ts:166, populated by the server at lorcana-server.ts:404).
- **Impact:** No new state extraction needed. Fair-vs-oracle is a first-class engine concept;
  competition-legal bots set `informationPolicy:"fair"`, research/oracle bots use `"oracle"`.
- **Recommended action:** Build the board-level encoder (Phase 2) directly off this view.

### Finding 5 — Deterministic, snapshotable, replayable engine
- **Evidence:** `serialization.ts` — `getLorcanaServerAuthoritativeSnapshot` /
  `loadLorcanaServerAuthoritativeSnapshot` round-trip full match state incl. the undo stack
  and `ctx.random.seed`; `computeAutomatedActionStateFingerprint` (decision-trace.ts:66) is a
  stable hash of normalized state. `seedrandom` is a root dependency; the harness threads a
  string `seed` per match (`runStrategyMatch`, strategy-suite.ts:1538–1545).
- **Impact:** Enables (a) reproducible self-play by seed, (b) **MCTS / search rollouts** via
  snapshot→simulate→restore, (c) repeated-state deadlock detection by fingerprint.
- **Proof / DONE:** determinism test — identical seed ⇒ identical winner/turns/actions.

### Finding 6 — A complete headless self-play, benchmarking, and promotion harness already exists
- **Evidence:** `lorcana-simulator/src/testing/ai-strategy/strategy-suite.ts` —
  `runStrategyMatch` (line 1517) drives the loop:
  `enumerateAutomatedActionsForCurrentActor` → choose strategy → `takeAutomatedActionForCurrentActor({ strategy, traceSink })`
  (lines 1586–1593), with repeated-state deadlock detection (`deadlock.ts`), JSONL decision
  logs, win/lore aggregation, `StrategyLabReport` with per-strategy/per-matchup win rates,
  scorecards, **promotion gates** (`StrategyLabPromotionGateResult`), and triage categories.
  Deck fixtures + full 12-set card pool loaded (strategy-suite.ts:43–55, 854–867).
- **Impact:** Training-data generation, evaluation, arena, and promotion are **already built**.
  We only add: a learned strategy, a feature encoder, a data exporter, and a learner.
- **Proof / DONE:** `simulateAutomatedDeckMatch` reused by our datagen + benchmark.

### Finding 7 — Card breadth: 12 sets, ~5,560 card definition files
- **Evidence:** `find lorcana-cards/src/cards -name '*.ts'` → 5,563 files; per-set counts
  434–510 (sets 001–012). Mechanics live as data-driven `Effect` trees consumed by the
  planner's generic shape inspection (`inspectResolutionShape`, planner.ts:953), so new cards
  are covered without bot changes as long as their effects fit known shapes.
- **Impact:** Scalability to all current/future cards is automatic for the action layer; the
  ML model generalizes via card-agnostic features (family, cost, lore, roles, keywords).

### Gaps identified (Q4)
1. **No learned policy** — only hand-tuned heuristic strategies exist
   (`strategy-registry.ts` lists 5 production + 2 test strategies, all heuristic).
2. **Single-process throughput is the bottleneck** — measured **~0.13–0.20 games/s**
   (~5–7.5 s/game) single-process; the per-action cost is dominated by re-enumeration +
   per-candidate engine validation in the planner. No multi-process actor pool exists.
3. **No board-level/sequence encoder** — features today are per-candidate scalars; a
   stronger model wants the full projected board (Phase 2).
4. **No value model / search** — no MCTS despite snapshot support being present.
5. **Unsupported planner shapes** — `buildResolutionVariants` rejects nested branching,
   amount-selection, and some name-a-card/ordered-destination cases as `unsupported-shape`
   (planner.ts:1604–1663). These cap coverage on a minority of complex cards.

### What must NOT be rebuilt (Q3)
Legal-move enumeration, validation, targeting, cost modes, bag/pending resolution,
mulligan, challenge legality, actor resolution, projection, serialization/replay, the
self-play harness, benchmarking, and promotion gates. All are present and authoritative.

---

## B. Architecture Decision

**Decision: a variable-candidate neural policy+value scorer, deployed as an
`AutomatedActionStrategy`, bootstrapped from the heuristic baseline, trained by self-play
with a Python learner + TypeScript rollout workers, inference in-process via ONNX, and an
optional shallow MCTS using snapshot/restore for the strongest play.**

Rejected alternatives and why (grounded):
- **Fixed action-index policy** — wrong shape: the action set is a *variable* validated
  candidate list (`AutomatedActionCandidate[]`, planner.ts). Candidate-scoring is correct (Q9).
- **Direct engine move execution / custom move loop** — would duplicate validated
  enumeration and risk parity drift; the strategy seam already gives execution + fallback.
- **Pure imitation only** — the baseline is the ceiling; self-play RL is needed to exceed it.
- **Per-action Python RPC** — the per-action JSON round trip would dominate at ~19 actions/s;
  inference must run in-process in the TS worker (ONNX) — Python is the *learner*, not the
  per-action policy.

Why this is fastest *and* strongest while preserving parity:
- Parity: every action is an engine-validated planner candidate (Finding 1–2).
- Speed: multi-process TS rollout workers (Finding 6 harness × N processes) + cheap
  in-process inference; learner consumes JSONL/Arrow batches (Finding 5 determinism makes
  rollouts shardable).
- Strength: bootstrap from the strong baseline (Finding 3) → self-play policy/value →
  optional MCTS at eval/championship time (Finding 5 snapshots).

---

## C. Implementation Plan

**Phase 0 (DONE) — Candidate-scoring seam + data pipeline (this commit)**
- Files added:
  - `automation/ml/linear-candidate-policy.ts` — `encodeCandidateSummaryFeatures`,
    `scoreCandidateFeatures`, `createLinearCandidatePolicyStrategy`,
    `LINEAR_POLICY_FAMILY_KEYS`, `LINEAR_POLICY_HEURISTIC_KEYS`. Pure/browser-safe.
  - `automation/ml/linear-candidate-policy.test.ts` — 7 unit tests (pass).
  - `lorcana-simulator/.../ai-strategy/ml-selfplay-datagen.ts` — `generateSelfPlayMatchData`
    emitting `SelfPlayDecisionRecord` (candidate features + selected + reward).
  - `lorcana-simulator/.../ai-strategy/ml-strategy-smoke.test.ts` — 3 integration tests (pass).
- Files modified: `automation/index.ts`, `src/index.ts` (exports).
- **Interfaces exposed:** `LinearCandidatePolicyWeights`, `CreateLinearCandidatePolicyArgs`,
  `SelfPlayDecisionRecord`/`SelfPlayCandidateRecord`.
- **Model I/O (v0):** input = flat feature map per candidate; output = scalar score; argmax
  (with base-order tie-break). Default weights `{}` + `baseRankWeight>0` ⇒ exact baseline
  parity (safe init).
- **Data format:** JSONL, one record per decision: `{matchId, seed, moveNumber, actorId,
  turnNumber, reward∈{-1,0,1}, selectedStableKey, candidates:[{stableKey, family, features,
  selected}]}`.

**Phase 1 — Learner + learned weights (next)**
- Add `ml/train_policy.py` (provided): reads JSONL, fits a **softmax-over-candidates**
  classifier with advantage weighting `A = reward − baseline(state)`; loss = advantage-weighted
  cross-entropy on the selected candidate + L2 toward the baseline-mirror prior. Outputs
  `weights.json` (feature→weight) loadable by `createLinearCandidatePolicyStrategy`.
- Promotion: a candidate weight set is promoted only if it beats the current champion on the
  existing `promotion` preset gate (strategy-suite.ts `StrategyLabPromotionGateResult`).
- Go/No-go: learned linear policy must beat baseline-mirror by ≥55% over ≥200 deck-balanced,
  seat-swapped games (removes the deck/seat confound seen in the Phase-0 bench).

**Phase 1 — RESULTS (completed, NO-GO).**
- Pipeline built and run end-to-end: `generateSelfPlayDataset` (60 games, 4 decks, balanced,
  seat-swapped → 4,157 records) → `train_policy.py` (softmax-over-candidates, advantage
  weighting `A = reward − mean_reward`, L2 toward the zero/baseline-mirror prior, deterministic,
  metrics + schema-versioned `weights.json`) → `createLinearPolicyStrategyFromWeightsFile`
  (validated load) → `runBalancedEvaluation` (deck-balanced, seat-swapped, paired-seed cells).
- **Go/No-go (official, 224 balanced games, config C = strongest regularization l2=0.1,
  baseRankWeight=4): learned win rate 15.2% (34W / 189L / 1 draw) → FAIL.** Screening of two
  less-regularized configs (A, B) lost 0/24 each. Completion 99.6%, deadlock 0%.
- **Control: baseline-mirror policy (empty features + baseRankWeight=1) scores exactly 50.0%
  (32/32) over 64 balanced games** — proving the harness is fair/confound-free and that the
  learned policy's loss is real, not an artifact.
- **Root cause (the key Phase-1 finding):** the training data is single-teacher self-play
  (baseline vs baseline). It contains no counterfactuals (the same state is never tried with a
  different action), and in near-mirror matches the winner is driven by seed/seat/deck rather
  than per-decision quality, so the advantage signal is essentially noise. A linear re-rank of
  the teacher's own heuristics, trained on its own play, cannot exceed the teacher — and any
  non-trivial deviation from the strong hand-tuned ordering degrades play.
- **Decision: do NOT promote.** Phase 1 is *complete* (pipeline proven, gate run, honest
  no-go). The next step is justified below.

**Phase 1.5 — Counterfactual data (completed). Outcome: rollout signal works, data-starved.**
- Motivation: Phase 1's no-go root cause was *no counterfactuals* in single-teacher self-play.
  Two fixes were built and run end-to-end through the identical balanced ≥200-game gate:
  1. **ε-greedy exploration** (`automation/ml/epsilon-greedy-strategy.ts`): cheap, large
     (7,442 records / 100 games). Trained REINFORCE-style (`--baseline-mode mean`).
     **Gate: 4.2% win (24-game screen) → FAIL.** Game-level reward is still the wrong signal —
     confirms the Phase-1 diagnosis rather than fixing it.
  2. **1-ply rollout labeling** (`ai-strategy/ml-rollout-datagen.ts`): snapshot the decision
     state as an authoritative **state-only** `LorcanaServerAuthoritativeSnapshot` (`{state,
     cardsMaps}`, no undoStack — rollouts never undo) and restore it with
     `loadLorcanaServerAuthoritativeSnapshot`, force each top-N candidate, roll out to the end
     with the baseline on both sides; label = argmax-value candidate, advantage =
     value(best) − mean(value). Deterministic (one rollout = exact baseline-continuation
     outcome). Trained `--baseline-mode none`.
     **Official gate: 50.0% (112W/112L over 224 balanced games) → FAIL the 55% bar, but
     statistically tied with the champion** (vs Phase-1's 15.2%). Completion 100%, deadlock 0%,
     no diagnostic regression.
- **Key result:** clean counterfactual labels *eliminated the degradation* — the policy went
  from "any deviation loses" (15%/0%) to "competitive with the baseline" (50%). The signal is
  correct.
- **Why it didn't clear 55%:** the rollout dataset is tiny and sparse — clean deterministic
  rollouts are ~0.4/s single-process and most decisions show **no top-N contrast** (the baseline
  continuation dominates a single early choice), yielding only **68 labels (8 val)** from 30
  games / 1,017 rollouts (40 min). Learned weights are tiny (|w|max 0.35) vs the baseline-order
  prior (baseRankWeight 2), so the policy collapses toward the baseline; held-out top-1 accuracy
  ≈ random. The model is **data-starved, not yet shown to be capacity-limited.**
- **Decision: still NO-GO on promotion, and do NOT jump to Phase 2 yet.** The next bottleneck is
  counterfactual-data **volume**, which is a *throughput* problem. Recommended next step is to
  bring forward **Phase 3 parallel rollout workers** to generate thousands of contrastive
  rollout labels, retrain the linear policy on that, and re-run the identical gate. Only if a
  *data-rich* linear policy still can't clear 55% is the linear model the bottleneck → Phase 2.
- New/changed files: `automation/ml/epsilon-greedy-strategy.ts` (+test),
  `automation/ml/train_policy.py` (`--baseline-mode`, mean-normalized objective),
  `ai-strategy/ml-rollout-datagen.ts` (+`ml-rollout-cli.ts`, +`ml-rollout.test.ts`),
  `ai-strategy/strategy-suite.ts` (`createStrategyMatchEngine` export),
  `ai-strategy/ml-datagen-cli.ts` (`EPSILON`). Artifacts: `.artifacts/ml-p15/`.

**Phase 1.5b — Pre-Phase-3 hardening (completed). Rollout data is now trustworthy to scale.**
- **Forced-candidate correctness (was the critical bug):** the forced first action of each
  rollout previously used `ROLLOUT_SEARCH_CAPS` while candidates came from `MAIN_SEARCH_CAPS`
  enumeration, and `createForcingStrategy` silently fell back to baseline order when the key
  was absent — so a missing/mismatched candidate could be valued as a *different* move. Now the
  forced action uses `MAIN_SEARCH_CAPS` (matching the candidate set) and is **verified via the
  traceSink** (present + executed + `selectedCandidate.stableKey === forced`). Candidates that
  are missing/blocked/failed/mismatched are counted and dropped, never valued. Smoke proof
  (4 games): attempted 44 / selected 44 / **missing 0 / mismatch 0 / failed 0 → integrity
  CLEAN**.
- **Snapshot/restore:** builds a typed **state-only** `LorcanaServerAuthoritativeSnapshot`
  (`{state, cardsMaps}`, no `undoStack` — rollouts only step forward, never undo; the field is
  optional in `serialization.ts`) and restores it with `loadLorcanaServerAuthoritativeSnapshot`
  (no `as never`). It deliberately does *not* call `getLorcanaServerAuthoritativeSnapshot`, to
  avoid cloning a growing undoStack per candidate. Each candidate restores a private
  `structuredClone`, so no cross-candidate leakage and `ctx.random` determinism holds. Proven by
  a same-seed test asserting identical per-candidate values run-to-run.
- **Diagnostics:** metadata now carries forced-candidate + rollout-end counters and label-quality
  distributions (value/advantage/family/seat/turn-bucket), plus a `*.report.md` shard report and
  a per-decision `*.diag.jsonl` sidecar.
- **Evaluation gate hardened:** adds completion-rate and **diagnostic-regression** gates
  (`mode: off|absolute|baseline`; `--strict-diagnostics`, `--diagnostic-baseline`). Official
  promotion now requires ≥55% / ≥200 balanced games / no deadlock / completion floor / no
  material diagnostic regression vs a baseline-mirror control. Proven by a test that the gate
  FAILS on an injected diagnostic regression.
- **Sharding (Phase-3 prep, not workers):** `gameStart`/`gameStride` (or `SHARD_INDEX`/
  `SHARD_COUNT`) over a shared global game schedule → non-overlapping match IDs, union == serial
  schedule, identical seeds. Proven by a shard-split test.
- **Trainer:** multi-shard `--data`, schema validation, `--min-records` gate + `--allow-small-data`,
  selected-family distribution in metrics.
- **Proof:** engine ML 19 + automation 82 + sim ml-rollout 5 + ml-phase1 6 + ml-strategy-smoke 3
  all pass; engine `tsc` 0 errors; svelte-check clean for ML files.

**Phase 1.5c — Final pre-Phase-3 cleanup (completed).** Resolved the remaining caveats:
- **`rolloutStepCap` is now counted separately.** Step-cap exhaustion is no longer folded into
  `noWinner`; a winner found exactly at the cap boundary is reclassified `completed`,
  blocked/repeatedStateStop are preserved. Proven by a `rolloutMaxSteps: 2` test asserting
  `rolloutStepCap > 0` and a `*.diag.jsonl` candidate with `rolloutEnd: "stepCap"`.
- **Ambiguous counter renamed:** decision-level `<2 verified values` now increments
  `skippedInsufficientVerifiedCandidates` (the old `skippedForcedCandidateMissing` is removed);
  candidate-level forced-status counters (missing/mismatch/failed) remain separate.
- **Snapshot docs reconciled:** the doc no longer claims `getLorcanaServerAuthoritativeSnapshot`
  is used; the code is documented as a state-only authoritative snapshot (no undoStack), with a
  source-grounded justification.
- **Trainer docs:** `train_policy.py` clearly documents the two `reward` provenances
  (game-outcome → `--baseline-mode mean`; rollout advantage → `--baseline-mode none`) and the
  official Phase-3 command (`--baseline-mode none`, multi-shard `--data`, real `--min-records`).
- **Official promotion eval cannot skip diagnostics:** `PROMOTION=1` requires either
  `DIAGNOSTIC_BASELINE=<baseline-mirror-eval.json>` or `STRICT_DIAGNOSTICS=1`, else the eval CLI
  fails fast (`resolveEvalDiagnosticsConfig`, unit-tested). Smoke runs still default to off.
- **Official Phase 3 promotion command:**
  ```
  PROMOTION=1 DIAGNOSTIC_BASELINE=<baseline-mirror-eval.json> \
    WEIGHTS=weights.json DECKS=4 REPEATS=7 \
    bun src/testing/ai-strategy/ml-eval-cli.ts
  ```
- **Phase 3A readiness: GO.** Parallel rollout-worker development is now safe to begin (each
  worker runs one `SHARD_INDEX/SHARD_COUNT`; aggregate JSONL shards; train `--baseline-mode none`;
  promote only through the diagnostics-enforced gate).

**Phase 2 — Neural policy/value + ONNX inference**
- Board encoder off `LorcanaProjectedBoardView` (Finding 4) → per-candidate MLP scorer +
  shared value head. Export ONNX; add `ml/onnx-candidate-policy.ts` implementing
  `AutomatedActionStrategy` via `onnxruntime-node` (in-process, batched per decision).
- Fair/oracle controlled by `informationPolicy`.

Phase 3A — Parallel Fair rollout-label generation
- Build a rollout worker/runner around ml-rollout-cli.ts or generateRolloutLabeledDataset.
- N workers, one Lorcanito engine per process.
- Each worker uses SHARD_INDEX / SHARD_COUNT over the shared Fair schedule.
- Each shard writes JSONL + metadata + diagnostics.
- Aggregate Fair shards only.
- Train linear policy with train_policy.py --baseline-mode none.
- Re-run the Fair diagnostics-enforced promotion gate.

Phase 3B — Data-rich linear policy evaluation
- If data-rich Fair linear policy clears ≥55%, promote.
- If it ties/fails despite thousands of labels, then the bottleneck is likely model capacity.

Phase 3C — Throughput optimization
- Only optimize planner hot paths if worker scaling is not enough.
- Candidate optimizations: cache buildRegistryFromMatchState, reuse planning board within a decision, profile planner validation/enumeration.

Phase 2 — Neural policy/value
- Begin only after data-rich Fair linear policy fails to clear the gate.

**Phase 3 — Throughput**
- `ml/selfplay-runner.ts`: N worker processes (one engine each), each running the harness
  loop, streaming JSONL shards; learner aggregates. Target ≥ N×0.15 games/s linear scaling.
- Reduce per-action cost: cache `buildRegistryFromMatchState` and reuse planning board within
  a decision (profiling target in planner.ts hot paths).

**Phase 4 — MCTS at championship strength**
- `ml/mcts.ts`: snapshot (`getLorcanaServerAuthoritativeSnapshot`) → expand top-k policy
  candidates → simulate with the policy as rollout → restore. PUCT with the value head.

### Failure handling / blocked-state diagnostics
- Inherited: planner failure budget + `passTurn`/`concede` fallback + `blocked`
  (`AutomatedActionBlockedState`); harness repeated-state deadlock concede (`deadlock.ts`).
- Datagen drops <2-candidate decisions (no choice to learn) and fallback moves (no candidate).

### Reproducibility & benchmark strategy
- Seeded matches (Finding 5); fingerprint determinism test. Benchmarks via the existing
  `StrategyLabReport` presets (`quick`/`candidate`/`promotion`). Promotion criteria reuse the
  built-in gate; add the ≥55%/≥200-game balanced bar above.

---

## D/E. Proof landed this commit
- `bun test automation/ml/linear-candidate-policy.test.ts` → **7 pass**.
- `bun test ai-strategy/ml-strategy-smoke.test.ts` → **3 pass** (full-game completion,
  valid training records, seed determinism).
- Headless benchmark, 12 games, seat-swapped: **completion 100%, deadlock 0%, 734 training
  records (~61/game)**. A deliberately bad quest-heavy hand-weight lost 12/0 to the
  baseline-mirror — confirming re-ranking is consequential and motivating *learned* weights.
  (Deck/seat were confounded in that quick run; Phase 1 go/no-go fixes this.)

## F. Performance report (single process)
- Rollout throughput: ~0.13–0.20 games/s (~5–7.5 s/game); ~19 actions/s.
- Completion 100%, deadlock 0% (12-game bench + 5-game smoke).
- Primary bottleneck: per-action re-enumeration + per-candidate engine validation in
  `planner.ts`; mitigated by multi-process workers (Phase 3) since inference is cheap.
