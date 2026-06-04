# Fast-Lap Results Log

Record every timed run here so A/B comparisons stay honest. Use the same
benchmark protocol each time (see `../README_fastlap.md` -> Benchmark protocol).

## Test conditions (fill once per session)
- Date / time:
- Track / layout:
- Lighting:
- Battery band (e.g. 60-90%):
- Power mode: m0 (10W)   Fan: on

## Runs

| #  | config name      | model file                | max_speed | throttle_gain | corner_caution | conf_thr | conf_fb | lap time (s) | crashes/offs | notes |
|----|------------------|---------------------------|-----------|---------------|----------------|----------|---------|--------------|--------------|-------|
| 1  | baseline         | ../road_following/*.pth   | n/a       | n/a           | n/a            | n/a      | n/a     |              |              | stock fixed-speed reference |
| 2  | safe_consistent  | models/safe_consistent.pth| 0.25      | 0.8           | 0.6            | 0.35     | 0.5     |              |              |       |
| 3  | aggressive       | models/aggressive_fastlap.pth | 0.45  | 1.2           | 0.4            | 0.25     | 0.5     |              |              |       |

## Tuning order (fix the biggest time loss first)
1. Corner entry stability (raise corner_caution / steering kd until no wobble)
2. Apex speed carry (lower corner_caution a touch, retest)
3. Corner exit acceleration (raise throttle_gain)
4. Straight-line top speed (raise max_speed)

Stop when lap time stops improving or crashes start appearing. Use:

```
python3 telemetry/analyze_telemetry.py telemetry/run_<config>_*.csv   # find slow segment
python3 telemetry/ab_compare.py --a "telemetry/run_safe_*.csv" --b "telemetry/run_aggr_*.csv"
```
