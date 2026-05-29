# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive
- Seed prefix: `p15-screen-epsilon`
- Total games: **24** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 1 |
| Champion wins | 23 |
| Draws/no-winner | 0 |
| **Learned win rate (of all games)** | **4.2%** |
| Learned win rate (decisive only) | 4.2% |

## Seat breakdown (learned)
- As P1: 0/12 (0.0%)
- As P2: 1/12 (8.3%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 0/12 (0.0%)
- steel-sapphire-aggressive: 1/12 (8.3%)

## Diagnostics
- Completion rate: 100.0%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 413 / 0
- Validation rejects: 1429
- Unsupported skips: 0
- Actor-resolution diagnostics: 2485

## Speed
- 3.77 s/game, 0.265 games/s, 90.5s total

## Phase 1 go/no-go gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): FAIL
- No-deadlock gate: PASS
- **Overall: FAIL — do not promote**
- Reasons: win rate 4.2% < gate 55%; games 24 < required 200
