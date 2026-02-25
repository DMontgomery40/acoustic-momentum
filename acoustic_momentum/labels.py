"""
Label generation — maps goal timestamps to spectrogram window labels.

Two sources:
  1. StatsBomb open data (real matches, free, ~50 competitions)
  2. Manual / synthetic (dict of {match_id: [goal_sec, ...]})

Label scheme (binary):
  1 = pre-goal momentum window (within PRE_GOAL_SEC before a goal)
  0 = everything else

Why not label the goal itself or post-goal? The signal we want to detect is the
acoustic BUILD-UP, not the celebration. The model should fire ~30-60 seconds before
the goal, which is when it's useful for in-play pricing.
"""

from __future__ import annotations
import numpy as np
from acoustic_momentum.audio import WINDOW_SEC

PRE_GOAL_SEC  = 60   # seconds of build-up to label as pre-goal (measured from window END)
POST_GOAL_SEC = 20   # blackout after goal (crowd still celebrating, not informative)


def label_windows(
    timestamps:  np.ndarray,    # (n_windows,) window START times, seconds from audio start
    goal_times:  list[float],   # goal timestamps in same time base
    pre_goal_sec:  float = PRE_GOAL_SEC,
    post_goal_sec: float = POST_GOAL_SEC,
) -> np.ndarray:
    """
    Assign binary labels to each window, gating on window END time to avoid label leakage.

    A window covers audio [timestamps[i], timestamps[i] + WINDOW_SEC].
    Labeling on window START (timestamps[i] < goal_t) would include windows whose audio
    extends past the goal — those windows contain goal/celebration audio and must not
    be labeled as pre-goal build-up.

    Fix: a window is pre-goal only if its END time is strictly before the goal.

    Returns
    -------
    labels : np.ndarray int64 shape (n_windows,)
        1 = pre-goal momentum window (END time in [goal - PRE_GOAL_SEC, goal))
        0 = baseline
       -1 = blackout (excluded from training: post-goal celebration)
    """
    window_end = timestamps + WINDOW_SEC   # actual end time of each window's audio
    labels = np.zeros(len(timestamps), dtype=np.int64)

    for goal_t in goal_times:
        # pre-goal: window ends within PRE_GOAL_SEC before the goal (no future audio leaks in)
        mask_pre  = (window_end >= goal_t - pre_goal_sec) & (window_end < goal_t)
        labels[mask_pre] = 1

        # blackout: window contains or follows the goal moment
        mask_post = (window_end >= goal_t) & (timestamps < goal_t + post_goal_sec)
        labels[mask_post] = -1

    return labels


def get_statsbomb_goal_times(match_id: int) -> list[float]:
    """
    Fetch goal timestamps (seconds from kickoff) from StatsBomb open data.

    Uses statsbombpy — falls back gracefully if not installed or match not in open data.
    """
    try:
        from statsbombpy import sb
        events = sb.events(match_id=match_id, fmt="dataframe")
        goals  = events[
            (events["type"] == "Shot") &
            (events["shot_outcome"] == "Goal")
        ]
        times = [(row["minute"] * 60 + row["second"]) for _, row in goals.iterrows()]
        return sorted(float(t) for t in times)
    except Exception as exc:
        print(f"[labels] StatsBomb fetch failed for match {match_id}: {exc}")
        return []


def list_open_data_matches() -> list[dict]:
    """Return list of all StatsBomb open-data matches with id/competition/season."""
    try:
        from statsbombpy import sb
        comps   = sb.competitions()
        matches = []
        for _, comp in comps.iterrows():
            try:
                m = sb.matches(
                    competition_id=comp["competition_id"],
                    season_id=comp["season_id"],
                    fmt="dataframe",
                )
                for _, row in m.iterrows():
                    matches.append({
                        "match_id":       int(row["match_id"]),
                        "competition":    comp["competition_name"],
                        "season":         comp["season_name"],
                        "home":           row["home_team"],
                        "away":           row["away_team"],
                        "home_score":     row.get("home_score"),
                        "away_score":     row.get("away_score"),
                    })
            except Exception:
                continue
        return matches
    except Exception as exc:
        print(f"[labels] Could not list StatsBomb matches: {exc}")
        return []
