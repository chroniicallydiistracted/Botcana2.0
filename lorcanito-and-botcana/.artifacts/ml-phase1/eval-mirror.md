# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive, amber-steel-goofy-lilo, amber-steel-lilo-rapunzel
- Seed prefix: `phase1-eval-mirror`
- Total games: **64** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 32 |
| Champion wins | 32 |
| Draws/no-winner | 0 |
| **Learned win rate (of all games)** | **50.0%** |
| Learned win rate (decisive only) | 50.0% |

## Seat breakdown (learned)
- As P1: 17/32 (53.1%)
- As P2: 15/32 (46.9%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 5/16 (31.3%)
- steel-sapphire-aggressive: 6/16 (37.5%)
- amber-steel-goofy-lilo: 10/16 (62.5%)
- amber-steel-lilo-rapunzel: 11/16 (68.8%)

## Diagnostics
- Completion rate: 100.0%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 938 / 0
- Validation rejects: 1822
- Unsupported skips: 0
- Actor-resolution diagnostics: 6156

## Speed
- 3.76 s/game, 0.266 games/s, 240.8s total

## Phase 1 go/no-go gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): FAIL
- No-deadlock gate: PASS
- **Overall: FAIL — do not promote**
- Reasons: win rate 50.0% < gate 55%; games 64 < required 200
