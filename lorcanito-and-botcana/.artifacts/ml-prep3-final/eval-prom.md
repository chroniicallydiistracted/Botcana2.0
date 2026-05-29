# Phase 1 Balanced Evaluation — linear-policy-learned vs deck-aware-lore-race

- Decks: steel-sapphire-midrange, steel-sapphire-aggressive
- Seed prefix: `prep3f-prom`
- Total games: **8** (deck-balanced, seat-swapped)

## Result

| Metric | Value |
| --- | --- |
| Learned wins | 4 |
| Champion wins | 4 |
| Draws/no-winner | 0 |
| **Learned win rate (of all games)** | **50.0%** |
| Learned win rate (decisive only) | 50.0% |

## Seat breakdown (learned)
- As P1: 1/4 (25.0%)
- As P2: 3/4 (75.0%)

## Fixture breakdown (learned piloting deck)
- steel-sapphire-midrange: 2/4 (50.0%)
- steel-sapphire-aggressive: 2/4 (50.0%)

## Diagnostics
- Completion rate: 100.0%
- Deadlock rate: 0.0%
- Fallback passTurn / concede: 134 / 0
- Validation rejects: 398
- Unsupported skips: 0
- Actor-resolution diagnostics: 914

## Speed
- 4.49 s/game, 0.223 games/s, 35.9s total

## Promotion gate
- Win-rate gate (≥ 55.0%): FAIL
- Min-games gate (≥ 200): FAIL
- No-deadlock gate: PASS
- Completion gate: PASS
- Diagnostic-regression gate (mode=absolute): FAIL
  - fallbackConcedePerGame: learned 0.00/game vs limit 0.05 → ok
  - fallbackPassTurnPerGame: learned 16.75/game vs limit 30.00 → ok
  - validationRejectsPerGame: learned 49.75/game vs limit 40.00 → REGRESSION
  - unsupportedSkipsPerGame: learned 0.00/game vs limit 1.00 → ok
- **Overall: FAIL — do not promote**
- Reasons: win rate 50.0% < gate 55%; games 8 < required 200; diagnostic regression validationRejectsPerGame: 49.75/game > limit 40.00
