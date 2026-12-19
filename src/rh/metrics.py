"""Dataset quality metrics (definitions in METRICS.md)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


def _measured(v: pd.DataFrame, rule: str, key: str, uids: set[str]) -> list[float]:
    rows = v[(v.rule_id == rule) & v.episode_uid.isin(uids)]
    out = []
    for m in rows.measured:
        x = json.loads(m).get(key)
        if x is not None:
            out.append(float(x))
    return out


def _median(x: list[float]) -> float | None:
    return float(np.median(x)) if x else None


def compute(episodes: pd.DataFrame, verdicts: pd.DataFrame, admitted: set[str]) -> dict[str, Any]:
    """Metrics for one group of episodes (a dataset, an embodiment or everything)."""
    uids = set(episodes.episode_uid)
    adm = episodes[episodes.episode_uid.isin(admitted)]
    adm_uids = set(adm.episode_uid)
    n_ing, n_adm = len(episodes), len(adm)
    frames_adm = int(adm.n_frames.sum())
    v = verdicts[verdicts.episode_uid.isin(uids) | verdicts.episode_uid.str.endswith(":*")]
    if len(episodes):
        ds_ids = set(episodes.dataset_id)
        v = v[v.dataset_id.isin(ds_ids)]

    viol = _measured(v, "V-UNIT-01", "n_frames_violating", adm_uids)
    vid = v[(v.rule_id == "V-TIME-05") & v.episode_uid.isin(uids)]
    drift = [json.loads(m).get("max_drift_std") for m in v[v.rule_id == "V-META-06"].measured]
    drift = [d for d in drift if d is not None]
    contain = v[(v.rule_id == "V-META-06")]
    la = v[(v.rule_id == "V-FRAME-03") & v.episode_uid.isin(adm_uids)]
    warned = v[(~v.passed) & (v.severity == "WARN") & v.episode_uid.isin(adm_uids)].episode_uid.nunique()
    return {
        "episodes_ingested": n_ing,
        "episodes_admitted": n_adm,
        "frames_admitted": frames_adm,
        "admit_rate": n_adm / n_ing if n_ing else None,
        "task_coverage": float(adm.task_text.notna().mean()) if n_adm else None,
        "success_label_coverage": float(adm.success.notna().mean()) if n_adm else None,
        "limit_violation_rate": (sum(viol) / frames_adm) if (viol and frames_adm) else None,
        "action_state_r2": _median(_measured(v, "V-FRAME-01", "r2", adm_uids)),
        "lookahead_match_rate": float(la.passed.mean()) if len(la) else None,
        "fk_residual_mm_p95": None,  # V-FRAME-02 not applicable: no pinned dataset has joints AND EE pose
        "rate_error_pct": _median(_measured(v, "V-TIME-03", "rate_error_pct", adm_uids)),
        "timing_jitter_cv": _median(_measured(v, "V-TIME-04", "dt_cv", adm_uids)),
        "stats_drift": max(drift) if drift else None,
        "stats_containment_ok": bool(contain.passed.all()) if len(contain) else None,
        "video_alignment_rate": float(vid.passed.mean()) if len(vid) else None,
        "warn_episode_rate": warned / n_adm if n_adm else None,
    }


def _has(v: pd.DataFrame, rule: str) -> bool:
    return bool((v.rule_id == rule).any())


def compute_all(episodes: pd.DataFrame, verdicts: pd.DataFrame, admitted: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"overall": compute(episodes, verdicts, admitted), "by_dataset": {}, "by_embodiment": {}}
    for d, g in episodes.groupby("dataset_id", sort=True):
        out["by_dataset"][d] = compute(g, verdicts, admitted)
    for e, g in episodes.groupby("embodiment_id", sort=True):
        out["by_embodiment"][e] = compute(g, verdicts, admitted)
    return out
