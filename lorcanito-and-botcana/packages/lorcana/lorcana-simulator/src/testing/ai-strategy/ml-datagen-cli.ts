// Phase 1 datagen CLI: generate a deck-balanced, seat-swapped self-play dataset (JSONL).
//
// Usage:
//   GAMES=40 DECKS=4 OUT=/tmp/lorcana-ml/phase1/data.jsonl SEED=phase1-datagen \
//     bun src/testing/ai-strategy/ml-datagen-cli.ts
//
// The teacher is the registry champion (deck-aware lore race). Both seats use it, so records
// capture the strong baseline's choices with game-outcome rewards (advantage-weighted training).
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  createEpsilonGreedyStrategy,
  deckAwareLoreRaceAutomatedActionStrategy,
} from "@tcg/lorcana-engine";

import { DECK_FIXTURES } from "../../lib/features/simulator-devtools/deck-fixtures/index.js";
import { generateSelfPlayDataset, type DatasetDeckSpec } from "./ml-selfplay-datagen.js";

const games = Number(process.env.GAMES ?? "40");
const deckCount = Number(process.env.DECKS ?? "4");
const seedPrefix = process.env.SEED ?? "phase1-datagen";
// Optional ε-greedy exploration teacher (Phase 1.5 cheap counterfactuals).
const epsilon = Number(process.env.EPSILON ?? "0");
const outputPath =
  process.env.OUT ?? join(tmpdir(), "lorcana-ml", "phase1", "train-data.jsonl");
const artifactRoot = process.env.ARTIFACTS ?? join(tmpdir(), "lorcana-ml", "phase1", "datagen-artifacts");

const decks: DatasetDeckSpec[] = DECK_FIXTURES.slice(0, Math.max(1, deckCount)).map((fixture) => ({
  id: fixture.id,
  fixture,
}));

// eslint-disable-next-line no-console
console.log(
  `[datagen] games=${games} decks=${decks.map((d) => d.id).join(",")} out=${outputPath}`,
);

const teacher =
  epsilon > 0
    ? createEpsilonGreedyStrategy({
        baseStrategy: deckAwareLoreRaceAutomatedActionStrategy,
        epsilon,
        seed: 1234,
        name: `epsilon-greedy-${epsilon}`,
      })
    : deckAwareLoreRaceAutomatedActionStrategy;

const result = generateSelfPlayDataset({
  decks,
  teacher,
  teacherId: epsilon > 0 ? `epsilon-greedy-${epsilon}` : "deck-aware-lore-race",
  games,
  seedPrefix,
  outputPath,
  artifactRoot,
});

// eslint-disable-next-line no-console
console.log(
  `[datagen] done: records=${result.totalRecords} recordsPerGame=${result.recordsPerGame.toFixed(1)} ` +
    `completion=${(result.completionRate * 100).toFixed(0)}% deadlock=${(result.deadlockRate * 100).toFixed(0)}% ` +
    `elapsed=${result.elapsedSeconds.toFixed(1)}s games/s=${result.gamesPerSecond.toFixed(3)} ` +
    `meta=${result.metadataPath}`,
);
