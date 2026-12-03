# 03 — Simulation Testing

This guide covers running the R54 policy in the simulation test environments — including the real-world-scenario test (DARPA Tunnel Tile 5 geometry) and cross-validation.

---

## Test Scripts

All scripts are in `Final Results/testing/`.

| Script | Purpose |
|---|---|
| `run_test_r54_realworld.py` | 10-episode test in real-world tunnel geometry |
| `run_test_r54.py` | Test in the held-out world (`tunnel_100m_dynamic_20`); retries until one success (up to 16 attempts) |
| `run_crossval_r54.py` | 5-level noise cross-validation |
| `run_demo_10flights.py` | Visual demonstration run (publishes to RViz) |

---

## Real-World Scenario Test (Primary)

This is the main test — it evaluates the policy in a tunnel geometry matching the DARPA Subterranean Challenge Tunnel Tile 5 (5 m wide corridor, 100 m long).

```bash
# Terminal 1 — launch Gazebo (real-world world)
ros2 launch uav_simulator start.launch world:=tunnel_basic_static

# Terminal 2 — run 10-episode test
source .venv/bin/activate
python3 "Final Results/testing/run_test_r54_realworld.py" \
    --policy src/tunnel_drl/results_r54/r54_best.pth \
    --episodes 10
```

Results are saved to `Final Results/testing/R54_RealWorld_TunnelTile5_20260905/`.

### Results (2026-09-05)

Values below are copied from `test_r54_realworld_10ep_summary_20260905_111452.json`.

| Metric | Value |
|---|---|
| Success rate | **6 / 10 = 60%** (Wilson 95% CI 31–83%) |
| Mean speed, successful runs | 1.78 m/s (logged mean speed) |
| Closest obstacle approach | 0.051 m (A05) |
| Near-miss events | 855 total across 10 episodes |

| Episode | Result | Duration (s) | Mean speed (m/s) | Collision steps | Min depth (m) |
|---|---|---|---|---|---|
| A01 | SUCCESS | 101.5 | 1.73 | 16 | 0.194 |
| A02 | SUCCESS | 100.2 | 1.82 | 5 | 0.186 |
| A03 | STUCK | 59.9 | 1.12 | 217 | 0.052 |
| A04 | SUCCESS | 110.0 | 1.68 | 53 | 0.179 |
| A05 | STUCK | 100.4 | 1.12 | 407 | 0.051 |
| A06 | SUCCESS | 99.7 | 1.83 | 4 | 0.192 |
| A07 | SUCCESS | 100.7 | 1.81 | 20 | 0.183 |
| A08 | TIMEOUT | 120.1 | 0.86 | 41 | 0.076 |
| A09 | CRASH_ALT | 116.0 | 0.14 | 421 | 0.084 |
| A10 | SUCCESS | 99.9 | 1.82 | 6 | 0.183 |

A05's logged peak speed (21.3 m/s) is a single-sample artefact during a stuck episode, not a real flight speed.

Result plots are in `Final Results/testing/R54_RealWorld_TunnelTile5_20260905/`:

![Summary dashboard](../Final%20Results/testing/R54_RealWorld_TunnelTile5_20260905/09_summary_dashboard.png)

---

## Observation-withholding test (training world)

`run_crossval_r54.py` runs the policy once under each of five observation conditions, with selected state dimensions set to zero (L0 full state; L1 no vertical depth; L2 no velocity; L3 horizontal depth sectors only; L4 no depth).

```bash
python3 "Final Results/testing/run_crossval_r54.py"
```

Results (`Final Results/testing/cross_validation/crossval_summary_20260824_172337.json`): **all five episodes, including L0 full observation, timed out at 200 s** without completing the mission. With one episode per condition, this test cannot rank the conditions.

## K-fold spawn-offset test (training world)

`Actual Cross validation/run_proper_crossval_r54.py`: 5 folds × 3 episodes with different starting lateral offsets, 90 s timeout. Result: 0/15 complete missions. Because the fastest successful training mission took 97 s, no episode could finish within 90 s, so the useful measures are forward progress (47.4 ± 29.1 m of 95 m) and time to first stall (31 ± 25 s). Raw data: `Actual Cross validation/run_20260824_173821/`.

---

## Analysing Results

After a test run, generate plots with:

```bash
python3 "Final Results/build_final_results.py"
```

This reads `src/tunnel_drl/results_r54/training_history_r54.log` and `monitor_r54.log` and regenerates the six training plots, the dashboard and `R54_Cleaned_5000_Episodes.xlsx` in `Final Results/`. Test results are plotted by the test scripts themselves.

---

## Notes for Reuse

- The test scripts expect a ROS 2 node to be running (`ros2 run ...` or `ros2 launch ...`).
- Set `ROS_DOMAIN_ID=42` to match the simulator.
- The policy is loaded from `--policy` path; default is `src/tunnel_drl/results_r54/r54_best.pth`.
- Each episode writes a CSV log to the output directory. The summary JSON is written at the end.
