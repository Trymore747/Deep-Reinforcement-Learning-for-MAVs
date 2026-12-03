"""
CERLAB UAV R54 — Final training results (5,000 episodes)
=========================================================

Source logs (committed in src/tunnel_drl/results_r54/):
  training_history_r54.log  one line per episode, 5,545 lines
  monitor_r54.log           periodic snapshots of mean Q, critic loss, actor loss

Episode set reported in the dissertation (5,000 episodes)
---------------------------------------------------------
Training was interrupted several times. Each relaunch restarted the mission
counter at M00001, so the log has 11 launch segments:

  log lines      episodes   note
  1–545          545        8 short launches before the main run (interrupted)
  546–5519       4,974      main continuous run (M00001–M04974)
  5520–5545      26         2 short resumptions after the main run

The 5,000 reported episodes are log lines 546–5545: the final 5,000 episodes
in chronological order. The exclusion rule depends only on *when* an episode
ran, never on its outcome or speed. Excluded episodes are listed, with their
outcomes, in the "Excluded 545" sheet so the choice can be checked.

Nothing is estimated
--------------------
The per-episode log does not record Q, losses or exploration noise. Q and
losses are taken from monitor_r54.log snapshots (one every few episodes) and
plotted only at the episodes where they were logged. Exploration noise is not
plotted because it was never logged.

Speed definitions
-----------------
  peak speed      the `spd` field of the log (maximum speed in the episode)
  mission average 188 m round trip / episode duration, successful episodes only
"""

import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(BASE, "..", "src", "tunnel_drl", "results_r54")
LOG_PATH = os.path.join(LOGDIR, "training_history_r54.log")
MON_PATH = os.path.join(LOGDIR, "monitor_r54.log")
OUT_DIR = BASE

N_REPORTED = 5000
ROUND_TRIP_M = 188.0          # outbound to x = 95 m and back to x <= 2 m
ROLL = 100                    # rolling window (episodes) for trend lines

# ── Style (dataviz palette, light mode) ──────────────────────────────────────
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SURF, INK, INK_SEC, INK_MUT = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SEC, "axes.labelsize": 11, "axes.titlesize": 13,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_MUT, "ytick.color": INK_MUT, "legend.fontsize": 9,
    "legend.frameon": False, "legend.labelcolor": INK_SEC, "lines.linewidth": 2.0,
    "savefig.dpi": 300, "savefig.facecolor": SURF, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

# ═════════════════════════════════════════════════════════════════════════════
# 1. Parse the per-episode log and identify launch segments
# ═════════════════════════════════════════════════════════════════════════════
PAT = re.compile(
    r"^(OK|FAIL)\s+M(\d+)\s+rew=([+-]?\d+)\s+dist=([\d.]+)m\s+spd=([\d.]+)m/s\s+"
    r"col=(\d+)\s+avd=(\d+)\s+dur=(\d+)s\s+sr=([\d.]+)%\s+sr20=([\d.]+)%\s+"
    r"stage=([\d.]+)m/s\s+event=(\w+)"
)
rows = []
with open(LOG_PATH) as fh:
    for line_no, line in enumerate(fh, start=1):
        m = PAT.match(line.strip().lstrip("\x00").strip())
        if m:
            rows.append(dict(
                log_line=line_no, mission_id=int(m[2]), success=m[1] == "OK",
                reward=float(m[3]), outbound_dist_m=float(m[4]), peak_speed_ms=float(m[5]),
                collision_steps=int(m[6]), obstacles_avoided=int(m[7]), duration_s=int(m[8]),
                stage_ms=float(m[11]), event=m[12]))
raw = pd.DataFrame(rows)
raw["launch"] = (raw.mission_id.diff().fillna(1) != 1).cumsum() + 1
raw["mission_avg_speed_ms"] = np.where(raw.success, ROUND_TRIP_M / raw.duration_s, np.nan)

n_raw = len(raw)
first_kept = n_raw - N_REPORTED
df = raw.iloc[first_kept:].reset_index(drop=True)
excl = raw.iloc[:first_kept].reset_index(drop=True)
df.insert(0, "episode", np.arange(1, len(df) + 1))
assert len(df) == N_REPORTED

seg = raw.groupby("launch").agg(first_log_line=("log_line", "min"), last_log_line=("log_line", "max"),
                                episodes=("log_line", "size"), success_rate=("success", "mean"))
print(f"Parsed {n_raw} episodes in {len(seg)} launch segments")
print(seg.assign(success_rate=lambda s: (100 * s.success_rate).round(1)).to_string())
print(f"Reported: log lines {df.log_line.iloc[0]}–{df.log_line.iloc[-1]} ({len(df)} episodes)")

# ═════════════════════════════════════════════════════════════════════════════
# 2. Q / critic loss / actor loss snapshots from the monitor log
# ═════════════════════════════════════════════════════════════════════════════
snaps, total = [], None
with open(MON_PATH) as fh:
    for line in fh:
        t = re.search(r"^Total:\s+(\d+)", line)
        if t:
            total = int(t[1])
        q = re.search(r"Q=([+-]?[\d.]+)\s+CL=([+-]?[\d.]+)\s+AL=([+-]?[\d.]+)", line)
        if q and total is not None:
            snaps.append(dict(log_episodes_total=total, q_mean=float(q[1]),
                              critic_loss=float(q[2]), actor_loss=float(q[3])))
mon = pd.DataFrame(snaps).drop_duplicates("log_episodes_total", keep="last")
mon["episode"] = mon.log_episodes_total - first_kept
mon = mon[mon.episode.between(1, N_REPORTED)].reset_index(drop=True)
print(f"Monitor snapshots inside the reported 5,000: {len(mon)}")

# ═════════════════════════════════════════════════════════════════════════════
# 3. Summary statistics
# ═════════════════════════════════════════════════════════════════════════════
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

def summarise(d):
    k, n = int(d.success.sum()), len(d)
    lo, hi = wilson(k, n)
    last = d.tail(500)
    lk = int(last.success.sum())
    llo, lhi = wilson(lk, len(last))
    ok = d[d.success]
    return {
        "Episodes": n,
        "Successful missions": k,
        "Success rate (%)": round(100 * k / n, 1),
        "Success rate 95% CI (Wilson, %)": f"{lo:.1f}–{hi:.1f}",
        "Success rate, last 500 (%)": round(100 * lk / len(last), 1),
        "Last-500 95% CI (Wilson, %)": f"{llo:.1f}–{lhi:.1f}",
        "Collision-free episodes (%)": round(100 * (d.collision_steps == 0).mean(), 1),
        "Mean PEAK speed per episode (m/s)": round(d.peak_speed_ms.mean(), 2),
        "Mean mission-AVERAGE speed, successes (m/s)": round(ok.mission_avg_speed_ms.mean(), 2),
        "Median duration, successes (s)": float(ok.duration_s.median()),
        "Shortest successful mission (s)": int(ok.duration_s.min()),
        "Mean episode reward": round(d.reward.mean(), 0),
        "Final curriculum stage (m/s)": d.stage_ms.iloc[-1],
    }

S = summarise(df)
S_ex = summarise(excl)
S_all = summarise(raw)
summary = pd.DataFrame({"Metric": list(S), "Reported 5,000": list(S.values()),
                        "Excluded 545": list(S_ex.values()), "All 5,545 (reference)": list(S_all.values())})
print(summary.to_string(index=False))

# ═════════════════════════════════════════════════════════════════════════════
# 4. Spreadsheet
# ═════════════════════════════════════════════════════════════════════════════
xlsx = os.path.join(OUT_DIR, "R54_Cleaned_5000_Episodes.xlsx")
readme = pd.DataFrame({"Notes": [
    "R54 TD3 training — the 5,000 episodes reported in the dissertation.",
    f"Source: src/tunnel_drl/results_r54/training_history_r54.log ({n_raw} lines).",
    f"Reported episodes = log lines {df.log_line.iloc[0]}–{df.log_line.iloc[-1]}: the final {N_REPORTED} episodes in chronological order.",
    f"The first {first_kept} lines come from 8 interrupted launches before the main continuous run; they are listed in 'Excluded 545'.",
    "Selection depends only on chronological position, not on outcome or speed. No episodes were re-ordered.",
    "peak_speed_ms is the maximum speed in the episode (log field 'spd'), NOT an average.",
    "mission_avg_speed_ms = 188 m round trip / duration, successful episodes only.",
    "Q, critic loss and actor loss are not in the per-episode log; the 'Monitor snapshots' sheet has the values logged by monitor_r54.log. Nothing is estimated or interpolated.",
    "Rebuild: python 'Final Results/build_final_results.py'",
]})
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    readme.to_excel(w, index=False, sheet_name="Read me")
    summary.astype(str).to_excel(w, index=False, sheet_name="Summary")
    df.to_excel(w, index=False, sheet_name="5000 Episodes")
    mon.to_excel(w, index=False, sheet_name="Monitor snapshots")
    excl.to_excel(w, index=False, sheet_name="Excluded 545")
    seg.reset_index().to_excel(w, index=False, sheet_name="Launch segments")
print(f"Saved {xlsx}")

# ═════════════════════════════════════════════════════════════════════════════
# 5. Plots
# ═════════════════════════════════════════════════════════════════════════════
ep = df.episode.to_numpy()
roll = lambda s: s.rolling(ROLL, min_periods=ROLL // 2).mean()
NOTE = f"R54, final {N_REPORTED:,} training episodes (chronological). Trend = {ROLL}-episode rolling mean."

def finish(fig, ax, name, title, ylabel):
    ax.set_title(title, pad=12)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, N_REPORTED)
    fig.text(0.01, -0.02, NOTE, fontsize=8, color=INK_MUT)
    fig.savefig(os.path.join(OUT_DIR, name))
    plt.close(fig)
    print(f"Saved {name}")

def scatter_trend(ax, y, color, label):
    ax.scatter(ep, y, s=3, color=color, alpha=0.18, linewidths=0, rasterized=True)
    ax.plot(ep, roll(y), color=color, label=label)

# 1 Speed
fig, ax = plt.subplots(figsize=(10, 5))
scatter_trend(ax, df.peak_speed_ms, C1, "Peak speed per episode")
ax.plot(ep, df.mission_avg_speed_ms.rolling(ROLL, min_periods=10).mean(), color=C2,
        label="Mission-average speed (successful episodes)")
ax.step(ep, df.stage_ms, where="post", color=INK_MUT, lw=1.2, ls="--", label="Curriculum speed limit")
ax.set_ylim(0, 6)
ax.legend(loc="lower right", ncol=3)
finish(fig, ax, "plot1_average_speed.png", "Training speed: peak vs mission average", "Speed (m/s)")

# 2 Success rate
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(ep, 100 * roll(df.success.astype(float)), color=C1, label=f"Rolling {ROLL}-episode success rate")
ax.plot(ep, 100 * df.success.expanding().mean(), color=C2, label="Cumulative success rate")
ax.set_ylim(0, 100)
ax.annotate(f"{S['Success rate (%)']}% overall\n{S['Success rate, last 500 (%)']}% last 500",
            xy=(N_REPORTED, 100 * df.success.mean()), xytext=(-10, -60), textcoords="offset points",
            ha="right", fontsize=9, color=INK_SEC)
ax.legend(loc="lower left")
finish(fig, ax, "plot2_success_rate.png", "Mission success rate", "Success rate (%)")

# 3 Reward
fig, ax = plt.subplots(figsize=(10, 5))
scatter_trend(ax, df.reward, C1, "Episode reward")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
ax.legend(loc="lower right")
finish(fig, ax, "plot3_episode_reward.png", "Episode reward", "Reward")

# 4 Q value (monitor snapshots only)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(mon.episode, mon.q_mean, color=C1, marker="o", ms=2.5, lw=1.4, label="Mean Q (monitor snapshot)")
ax.legend(loc="lower right")
finish(fig, ax, "plot4_Q_value.png", "Critic Q-value estimate", "Mean Q")

# 5 Collisions and avoidance
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(ep, 100 * roll((df.collision_steps == 0).astype(float)), color=C1, label="Collision-free episodes")
ax.plot(ep, 100 * roll(df.success.astype(float)), color=C3, label="Successful missions")
ax.set_ylim(0, 100)
ax.legend(loc="lower right")
finish(fig, ax, "plot5_collision_and_avoidance.png", "Collision-free and successful episodes", "Episodes (%)")

# 6 Losses (monitor snapshots only) — two panels, never a dual axis
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
a1.plot(mon.episode, mon.critic_loss, color=C1, marker="o", ms=2.5, lw=1.4)
a1.set_ylabel("Critic loss")
a1.set_title("Critic and actor loss (monitor snapshots)", pad=12)
a2.plot(mon.episode, mon.actor_loss, color=C2, marker="o", ms=2.5, lw=1.4)
a2.set_ylabel("Actor loss")
a2.set_xlabel("Episode")
a2.set_xlim(0, N_REPORTED)
fig.text(0.01, -0.01, NOTE.split(" Trend")[0] + " Values as logged by monitor_r54.log; not interpolated.",
         fontsize=8, color=INK_MUT)
fig.savefig(os.path.join(OUT_DIR, "plot6_actor_and_critic_loss.png"))
plt.close(fig)
print("Saved plot6_actor_and_critic_loss.png")

# Dashboard
fig, axs = plt.subplots(2, 3, figsize=(17, 9))
panels = [
    ("Success rate (%)", 100 * roll(df.success.astype(float)), C1),
    ("Peak speed (m/s)", roll(df.peak_speed_ms), C1),
    ("Mission-average speed, successes (m/s)", df.mission_avg_speed_ms.rolling(ROLL, min_periods=10).mean(), C2),
    ("Episode reward", roll(df.reward), C1),
    ("Collision-free episodes (%)", 100 * roll((df.collision_steps == 0).astype(float)), C1),
]
for ax, (t, y, c) in zip(axs.flat, panels):
    ax.plot(ep, y, color=c)
    ax.set_title(t, fontsize=11, pad=8)
    ax.set_xlim(0, N_REPORTED)
axs.flat[5].plot(mon.episode, mon.q_mean, color=C1, marker="o", ms=2, lw=1.2)
axs.flat[5].set_title("Mean Q (monitor snapshots)", fontsize=11, pad=8)
axs.flat[5].set_xlim(0, N_REPORTED)
for ax in axs[1]:
    ax.set_xlabel("Episode")
fig.suptitle(f"R54 training — {N_REPORTED:,} episodes   |   success {S['Success rate (%)']}%   |   "
             f"mean peak speed {S['Mean PEAK speed per episode (m/s)']} m/s   |   "
             f"mean mission-average speed {S['Mean mission-AVERAGE speed, successes (m/s)']} m/s",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.01, -0.01, NOTE, fontsize=9, color=INK_MUT)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "R54_Training_Dashboard_Overview.png"))
plt.close(fig)
print("Saved R54_Training_Dashboard_Overview.png")
