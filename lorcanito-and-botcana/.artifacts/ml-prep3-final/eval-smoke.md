# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive
- Seed prefix: `prep3f-eval`
- Total games: **8** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 3 |
| Champion wins | 5 |
| Draws/no-winner | 0 |
| **Learned win rate (of all games)** | **37.5%** |
| Learned win rate (decisive only) | 37.5% |

## Seat breakdown (learned)
- As P1: 2/4 (50.0%)
- As P2: 1/4 (25.0%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 3/4 (75.0%)
- steel-sapphire-aggressive: 0/4 (0.0%)

## Diagnostics
- Completion rate: 100.0%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 139 / 0
- Validation rejects: 538
- Unsupported skips: 0
- Actor-resolution diagnostics: 962

## Speed
- 4.63 s/game, 0.216 games/s, 37.0s total

## Promotion gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): FAIL
- No-deadlock gate: PASS
- Completion gate: PASS
- Diagnostic-regression gate (mode=off): not enforced
- **Overall: FAIL — do not promote**
- Reasons: win rate 37.5% < gate 55%; games 8 < required 200
