# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive
- Seed prefix: `p15-screen-rollout`
- Total games: **24** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 12 |
| Champion wins | 12 |
| Draws/no-winner | 0 |
| **Learned win rate (of all games)** | **50.0%** |
| Learned win rate (decisive only) | 50.0% |

## Seat breakdown (learned)
- As P1: 7/12 (58.3%)
- As P2: 5/12 (41.7%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 6/12 (50.0%)
- steel-sapphire-aggressive: 6/12 (50.0%)

## Diagnostics
- Completion rate: 100.0%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 410 / 0
- Validation rejects: 2050
- Unsupported skips: 0
- Actor-resolution diagnostics: 2886

## Speed
- 5.19 s/game, 0.193 games/s, 124.5s total

## Phase 1 go/no-go gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): FAIL
- No-deadlock gate: PASS
- **Overall: FAIL — do not promote**
- Reasons: win rate 50.0% < gate 55%; games 24 < required 200
