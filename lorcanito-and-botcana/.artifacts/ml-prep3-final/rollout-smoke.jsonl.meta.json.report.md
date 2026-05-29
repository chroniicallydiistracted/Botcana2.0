# Rollout dataset shard 0/1

- Teacher: deck-aware-lore-race
- Games: 4 (indexes 0, 1, 2, 3)
- gameStart=0 gameStride=1
- Records: **6** (1.50/game)
- Rollouts: 44 (0.28/s)
- Completion rate: 100%

## Forced-candidate correctness
- attempted 44, selected 44
- missing 0, mismatch 0, executionFailed 0, blocked 0
- **forced-action integrity: CLEAN**

## Rollout endings
- completed 44, noWinner 0, blocked 0, repeatedStateStop 0

## Label quality
- sampled 16 eligible / 16 drawn; emitted 6; noContrast 10
- skipped: singleCandidate 0, noTrace 0, noActor 0, insufficientVerified 0, forcedFailed 0
- avg candidates/decision: 2.75
- value dist (candidate): {"0":0,"1":28,"-1":16}
- advantage dist: {"(1.0,2.0]":4,"(0.67,1.0]":2}
- selected family dist: {"alterHand":4,"chooseWhoGoesFirst":2}
- records by seat: {"player_one":4,"player_two":2}
- records by turn bucket: {"opening(0-3)":6}
