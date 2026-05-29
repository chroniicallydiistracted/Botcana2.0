You are acting as a senior ML systems architect, game-engine integration
engineer, and competitive Disney Lorcana AI researcher.

Your task is to gain full contextual understanding of the Lorcanito Lorcana
Simulator / Rules Engine source code and begin designing and building the
strongest, fastest, most rules-accurate ML Champion Player Bot possible using
Lorcanito as the authoritative rules/game engine in a non-UI, headless
environment.

You must decide the best architecture entirely from the Lorcanito source code.
Do not assume any existing external ML project, Python environment, training
stack, bot wrapper, or previous implementation exists. Your job is to inspect
Lorcanito from first principles and determine the best possible ML bot
architecture based only on what the source code supports.

Core objective: Build the absolute best possible ML Lorcana Champion Player Bot
with maximum rules parity, training efficiency, runtime speed, and long-term
scalability, while keeping Lorcanito as the single source of truth for game
rules, legal actions, card behavior, targeting, costs, pending effects, and
state transitions.

Lorcanito source root: ~/~Botcana2.0/lorcana-simulator-main

Expected source areas to inspect:

- packages/lorcana/lorcana-engine
- packages/lorcana/lorcana-cards
- packages/lorcana/lorcana-simulator
- any shared/core packages imported by these packages

Non-negotiable requirements:

1. Do not reimplement Lorcana rules outside Lorcanito. Lorcanito must remain the
   authoritative rules/game engine.

2. Do not assume the ML architecture in advance. You must research first, then
   decide whether the best path is reinforcement learning, imitation learning,
   self-play, MCTS-assisted learning, candidate ranking, actor-learner rollout,
   neural policy/value, heuristic bootstrapping, ONNX inference, hybrid search,
   or another architecture.

3. Do not build around the browser UI. The bot, training, evaluation, and
   rollout systems must run in a non-UI, headless environment.

4. Do not optimize for “smallest patch that passes.” Optimize for the best
   long-term ML bot architecture, even if the correct answer is a larger
   refactor or new headless subsystem.

5. Preserve full Lorcanito parity. Every legal action, target, cost mode,
   optional effect, pending effect, bag resolution, challenge, quest, inkwell
   action, play action, activated ability, movement action, singer payment,
   shift payment, and mulligan must be generated, validated, and executed by
   Lorcanito.

6. Your conclusions must be grounded in source code. Every architectural claim
   must name the exact files and functions you inspected.

7. Do not give a generic ML explanation. You must inspect the actual Lorcanito
   implementation and build the plan from source evidence.

Required source inspection process:

You must inspect the Lorcanito source line by line for every relevant path.
Start with the highest-level game, engine, automation, strategy, and simulator
entry points, then follow imports recursively until you fully understand the
implementation.

At minimum, inspect and understand:

A. Automation planning and execution

- packages/lorcana/lorcana-engine/src/automation/planner.ts
- packages/lorcana/lorcana-engine/src/automation/types.ts
- packages/lorcana/lorcana-engine/src/automation/move-adapter.ts
- packages/lorcana/lorcana-engine/src/automation/actor-resolution.ts
- packages/lorcana/lorcana-engine/src/automation/deadlock.ts
- packages/lorcana/lorcana-engine/src/automation/decision-trace.ts

B. Existing bot strategies and strategy data

- packages/lorcana/lorcana-engine/src/automation/strategy-registry.ts
- packages/lorcana/lorcana-engine/src/automation/deck-aware-strategy.ts
- packages/lorcana/lorcana-engine/src/automation/default-strategy.ts
- packages/lorcana/lorcana-engine/src/automation/deck-profile.ts
- packages/lorcana/lorcana-engine/src/automation/target-priority.ts
- packages/lorcana/lorcana-engine/src/automation/effect-polarity.ts
- packages/lorcana/lorcana-engine/src/automation/strategy/*
- packages/lorcana/lorcana-engine/src/automation/strategy/families/*
- packages/lorcana/lorcana-engine/src/automation/strategy-data/*

C. Core game/server execution

- packages/lorcana/lorcana-engine/src/lorcana-server.ts
- packages/lorcana/lorcana-engine/src/lorcana-engine-base.ts
- packages/lorcana/lorcana-engine/src/runtime-game.ts
- packages/lorcana/lorcana-engine/src/runtime-moves/*
- packages/lorcana/lorcana-engine/src/core/*
- packages/lorcana/lorcana-engine/src/serialization.ts

D. Card catalog and card mechanics

- packages/lorcana/lorcana-cards/src/cards/catalog-data.ts
- packages/lorcana/lorcana-cards/src/cards/*
- all card sets currently present
- all mechanics relevant to current Lorcana gameplay

E. Strategy benchmark and simulator harness

- packages/lorcana/lorcana-simulator/package.json
- packages/lorcana/lorcana-simulator/src/testing/ai-strategy/*
- packages/lorcana/lorcana-engine/src/automation/REFINEMENT_PROMPT.md, if
  present

Recursive inspection rule: If any relevant file imports or calls another
file/function, inspect that imported/called file too. Continue this process
until the full execution path is understood.

You must answer these questions before choosing an architecture:

1. What is the true best integration point for an ML bot in Lorcanito? Evaluate,
   but do not assume:
   - AutomatedActionStrategy
   - direct engine move execution
   - native headless worker
   - simulator strategy harness
   - custom actor/learner interface
   - snapshot/serialization-based self-play
   - hybrid search + neural policy architecture

2. What exactly does Lorcanito already provide? Include:
   - legal candidate enumeration
   - move validation
   - action-family support
   - pending effect handling
   - bag resolution
   - cost modes
   - target combinations
   - optional decisions
   - singer/shift/singTogether support
   - decision traces
   - strategy benchmarking
   - serialization/snapshot support
   - deterministic/replay support
   - existing bot strategies

3. What should not be rebuilt?

4. What gaps exist in Lorcanito’s current automation or strategy framework?

5. What architecture will produce the highest long-term training speed while
   preserving Lorcanito parity?

6. What architecture will produce the strongest long-term Champion-level player?

7. How should training data be generated? Evaluate:
   - self-play
   - heuristic baseline games
   - existing strategy trace data
   - MCTS/search-generated labels
   - candidate-ranking data
   - outcome/value targets
   - policy targets
   - rollout fragments
   - arena/promotion data

8. How should the model observe the game? Evaluate the actual Lorcanito
   board/projected state structures before choosing:
   - board encoding
   - candidate encoding
   - hidden information handling
   - fair vs oracle information policy
   - deck profile features
   - matchup features
   - card identity/role/profile features
   - pending effect / bag state
   - available candidate metadata

9. How should the model choose actions? Evaluate whether a fixed action-index
   policy is sufficient or whether a variable candidate-scoring model is
   superior.

10. How should speed be maximized? Evaluate:

- single-process headless simulation
- multi-process Lorcanito workers
- batched inference
- rollout chunking
- custom actor/learner training
- ONNX runtime
- TypeScript-native inference
- Python learner with TypeScript rollout workers
- serialization/snapshot reuse
- avoiding browser/UI overhead
- avoiding per-action JSON round trips when possible

Required deliverables:

A. Source audit report Provide a grounded source audit with exact
files/functions inspected and your conclusions.

Use this format for each major finding:

1. Finding
2. Source evidence with file path and function/line reference
3. Impact on ML bot architecture
4. Recommended action
5. Test/proof required

B. Architecture decision Choose the best architecture after research. Do not ask
the user to choose the architecture. You are responsible for deciding the best
path based on the source code.

C. Implementation plan Provide the complete implementation plan for the chosen
architecture, including:

- files to add
- files to modify
- interfaces to expose
- training loop design
- evaluation design
- data format
- model input/output format
- failure handling
- blocked-state diagnostics
- reproducibility strategy
- benchmark strategy
- promotion criteria

D. Begin implementation After the audit and design, begin implementing the
architecture directly. Do not stop at theory if implementation is possible.

E. Tests and proof Every implementation must include proof:

- direct unit tests
- headless smoke test
- 100+ game stability test where practical
- blocked/deadlock diagnostics
- speed/FPS benchmark
- comparison against Lorcanito default strategy
- reproducibility by seed
- clear pass/fail criteria

F. Performance report Report:

- training FPS or rollout FPS
- game completion rate
- blocked/deadlock rate
- win rate against existing Lorcanito strategies
- strategy benchmark results
- CPU/GPU utilization observations where practical
- primary bottlenecks discovered

G. Go/no-go checkpoints For every major architectural assumption, define the
test that proves it true or false.

Quality bar:

The final bot should be designed to become a true Champion-level Lorcana player,
not merely a toy bot. Prioritize:

- Lorcanito rules parity
- legal-action correctness
- training speed
- strategic strength
- reproducibility
- explainability through traces
- scalability to all current and future Lorcana cards
- non-UI headless operation
- measurable improvement against existing Lorcanito strategies

Do not give a broad conceptual answer. Do the source audit, make the
architecture decision, and start building the best possible Lorcanito-native ML
Champion Player Bot.
