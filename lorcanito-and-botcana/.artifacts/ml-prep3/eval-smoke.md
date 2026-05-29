# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive
- Seed prefix: `prep3-eval`
- Total games: **8** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 0 |
| Champion wins | 8 |
| Draws/no-winner | 0 |
| **Learned win rate (of all games)** | **0.0%** |
| Learned win rate (decisive only) | 0.0% |

## Seat breakdown (learned)
- As P1: 0/4 (0.0%)
- As P2: 0/4 (0.0%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 0/4 (0.0%)
- steel-sapphire-aggressive: 0/4 (0.0%)

## Diagnostics
- Completion rate: 100.0%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 152 / 0
- Validation rejects: 339
- Unsupported skips: 0
- Actor-resolution diagnostics: 840

## Speed
- 3.65 s/game, 0.274 games/s, 29.2s total

## Promotion gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): FAIL
- No-deadlock gate: PASS
- Completion gate: PASS
- Diagnostic-regression gate (mode=off): not enforced
- **Overall: FAIL — do not promote**
- Reasons: win rate 0.0% < gate 55%; games 8 < required 200
