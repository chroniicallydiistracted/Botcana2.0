# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive, amber-steel-goofy-lilo, amber-steel-lilo-rapunzel
- Seed prefix: `p15-eval-rollout`
- Total games: **224** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 112 |
| Champion wins | 112 |
| Draws/no-winner | 0 |
| **Learned win rate (of all games)** | **50.0%** |
| Learned win rate (decisive only) | 50.0% |

## Seat breakdown (learned)
- As P1: 65/112 (58.0%)
- As P2: 47/112 (42.0%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 19/56 (33.9%)
- steel-sapphire-aggressive: 19/56 (33.9%)
- amber-steel-goofy-lilo: 39/56 (69.6%)
- amber-steel-lilo-rapunzel: 35/56 (62.5%)

## Diagnostics
- Completion rate: 100.0%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 3194 / 0
- Validation rejects: 6296
- Unsupported skips: 0
- Actor-resolution diagnostics: 20764

## Speed
- 3.58 s/game, 0.279 games/s, 802.6s total

## Phase 1 go/no-go gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): PASS
- No-deadlock gate: PASS
- **Overall: FAIL — do not promote**
- Reasons: win rate 50.0% < gate 55%
