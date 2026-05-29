# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive
- Seed prefix: `phase1-screen-A`
- Total games: **24** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 0 |
| Champion wins | 24 |
| Draws/no-winner | 0 |
| **Learned win rate (of all games)** | **0.0%** |
| Learned win rate (decisive only) | 0.0% |

## Seat breakdown (learned)
- As P1: 0/12 (0.0%)
- As P2: 0/12 (0.0%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 0/12 (0.0%)
- steel-sapphire-aggressive: 0/12 (0.0%)

## Diagnostics
- Completion rate: 100.0%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 406 / 0
- Validation rejects: 1322
- Unsupported skips: 0
- Actor-resolution diagnostics: 2411

## Speed
- 3.64 s/game, 0.275 games/s, 87.3s total

## Phase 1 go/no-go gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): FAIL
- No-deadlock gate: PASS
- **Overall: FAIL — do not promote**
- Reasons: win rate 0.0% < gate 55%; games 24 < required 200
