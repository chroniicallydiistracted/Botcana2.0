# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive, amber-steel-goofy-lilo, amber-steel-lilo-rapunzel
- Seed prefix: `phase1-eval-C`
- Total games: **224** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 34 |
| Champion wins | 189 |
| Draws/no-winner | 1 |
| **Learned win rate (of all games)** | **15.2%** |
| Learned win rate (decisive only) | 15.2% |

## Seat breakdown (learned)
- As P1: 25/112 (22.3%)
- As P2: 9/112 (8.0%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 0/56 (0.0%)
- steel-sapphire-aggressive: 1/56 (1.8%)
- amber-steel-goofy-lilo: 17/56 (30.4%)
- amber-steel-lilo-rapunzel: 16/56 (28.6%)

## Diagnostics
- Completion rate: 99.6%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 3426 / 0
- Validation rejects: 6133
- Unsupported skips: 0
- Actor-resolution diagnostics: 20388

## Speed
- 3.62 s/game, 0.276 games/s, 810.4s total

## Phase 1 go/no-go gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): PASS
- No-deadlock gate: PASS
- **Overall: FAIL — do not promote**
- Reasons: win rate 15.2% < gate 55%
