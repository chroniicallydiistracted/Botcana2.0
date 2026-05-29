// Phase 1.5 rollout-labeled datagen CLI.
//
// Usage:
//   GAMES=24 DECKS=4 OUT=/tmp/lorcana-ml/p15/rollout.jsonl \
//     MAXLABELS=10 TOPN=4 LABELPROB=0.3 \
//     bun src/testing/ai-strategy/ml-rollout-cli.ts
import { tmpdir } from "node:os";
import { join } from "node:path";

import { deckAwareLoreRaceAutomatedActionStrategy } from "@tcg/lorcana-engine";

import { DECK_FIXTURES } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import { generateRolloutLabeledDataset } from "./ml-rollout-datagen.js";
import type { DatasetDeckSpec } from "./ml-selfplay-datagen.js";

const games = Number(process.env.GAMES ?? "24");
const deckCount = Number(process.env.DECKS ?? "4");
const seedPrefix = process.env.SEED ?? "p15-rollout";
const outputPath = process.env.OUT ?? join(tmpdir(), "lorcana-ml", "p15", "rollout.jsonl");
const candidatesPerDecision = Number(process.env.TOPN ?? "4");
const maxLabelsPerGame = Number(process.env.MAXLABELS ?? "10");
const labelProbability = Number(process.env.LABELPROB ?? "0.3");

const decks: DatasetDeckSpec[] = DECK_FIXTURES.slice(0, Math.max(1, deckCount)).map((fixture) => ({
  id: fixture.id,
  fixture,
}));

// eslint-disable-next-line no-console
console.log(`[rollout] games=${games} decks=${decks.length} topN=${candidatesPerDecision} out=${outputPath}`);

const result = generateRolloutLabeledDataset({
  decks,
  teacher: deckAwareLoreRaceAutomatedActionStrategy,
  teacherId: "deck-aware-lore-race",
  games,
  seedPrefix,
  outputPath,
  candidatesPerDecision,
  maxLabelsPerGame,
  labelProbability,
});

// eslint-disable-next-line no-console
console.log(
  `[rollout] done: records=${result.totalRecords} rollouts=${result.totalRollouts} ` +
    `recordsPerGame=${result.recordsPerGame.toFixed(1)} completion=${(result.completionRate * 100).toFixed(0)}% ` +
    `elapsed=${result.elapsedSeconds.toFixed(1)}s games/s=${result.gamesPerSecond.toFixed(3)} ` +
    `rollouts/s=${result.rolloutsPerSecond.toFixed(2)} meta=${result.metadataPath}`,
);
