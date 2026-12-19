"""Measure the validators: recall on injected corruptions, false positives on negative controls.

Method (see docs/VALIDATOR_EVAL.md):
  * clean episodes = admitted episodes of a snapshot (no ERROR verdict);
  * deterministic dev/test split by sha256(episode_uid); thresholds are tuned on dev only;
  * a rule "fires" when it fails (WARN or ERROR); only NEW firings relative to the clean
    episode's own baseline count, and recall for a (corruption, rule) pair is computed only
    over episodes where the expected rule did not already fire at baseline;
  * negative controls (identity, sub-noise perturbation, quaternion sign flips) must not
    fire anything new: their new-firing rate is the false-positive rate.
"""

from __future__ import annotations

import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from inject.corruptions import BY_ID, CORRUPTIONS, benign_noise
from rh.registry import load_registry
from rh.validators import RuleConfig
from rh.validators.base import DatasetView, EpisodeView, run_dataset_rules, run_episode_rules
from rh.validators.views import episode_views


def split_of(uid: str) -> str:
    return "dev" if int(hashlib.sha256(uid.encode()).hexdigest(), 16) % 2 == 0 else "test"


def _seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _read(snap: Path, area: str, table: str) -> pd.DataFrame:
    ds = pads.dataset((snap / area / table).as_posix(), format="parquet", partitioning="hive")
    df = ds.to_table().to_pandas()
    for c in ("embodiment_id", "dataset_id"):
        if c in df and str(df[c].dtype) == "category":
            df[c] = df[c].astype(str)
    return df


def load_clean(snap: Path) -> tuple[dict[str, tuple[Any, dict[str, Any], list[EpisodeView]]], RuleConfig]:
    reg = load_registry(snap / "registry")
    rules = RuleConfig(snap / "rules")
    eps, frames, vi = _read(snap, "canonical", "episodes"), _read(snap, "canonical", "frames"), _read(snap, "canonical", "video_index")
    out = {}
    for ds_id, g in eps.groupby("dataset_id", sort=True):
        ctx = json.loads((snap / "context" / f"{ds_id}.json").read_text())
        emb = reg[g.embodiment_id.iloc[0]]
        uids = set(g.episode_uid)
        views = episode_views(g.reset_index(drop=True), frames[frames.episode_uid.isin(uids)],
                              vi[vi.episode_uid.isin(uids)], ctx, emb)
        src = pads.dataset((snap / "canonical" / "source_frames" / f"embodiment_id={emb.id}" / f"dataset_id={ds_id}").as_posix(),
                           format="parquet").to_table(columns=["observation.state", "action"])
        ctx["_source"] = (np.stack(src.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64),
                          np.stack(src.column("action").to_numpy(zero_copy_only=False)).astype(np.float64))
        out[ds_id] = (emb, ctx, views)
    return out, rules


def _fired(verdicts: list[Any]) -> tuple[set[str], set[str]]:
    failed = {v.rule_id for v in verdicts if not v.passed and v.severity in ("WARN", "ERROR")}
    errors = {v.rule_id for v in verdicts if not v.passed and v.severity == "ERROR"}
    return failed, errors


def _episode_trials(args: tuple[str, list[EpisodeView], RuleConfig, str]) -> list[dict[str, Any]]:
    ds_id, views, rules, corr_id = args
    c = BY_ID[corr_id]
    rows = []
    for v in views:
        base, _ = _fired(run_episode_rules(v, rules))
        for sev in c.severities:
            rng = np.random.default_rng(_seed(v.uid, corr_id, sev))
            cv = c.apply(v, sev, rng)
            if cv is None:
                continue
            fired, errors = _fired(run_episode_rules(cv, rules))
            new = fired - base
            evaluable = bool(c.expected) and not (c.expected & base)
            rows.append({
                "dataset_id": ds_id, "embodiment_id": v.emb.id, "episode_uid": v.uid, "split": split_of(v.uid),
                "corruption": corr_id, "severity": str(sev), "is_default": sev == c.default,
                "negative_control": c.negative_control, "expected": ",".join(sorted(c.expected)),
                "evaluable": evaluable, "detected": bool(c.expected & fired) if evaluable else None,
                "new_rules": ",".join(sorted(new)), "any_new": bool(new),
                "quarantined": bool(errors),
            })
    return rows


def _dataset_trials(clean: dict[str, Any], rules: RuleConfig) -> list[dict[str, Any]]:
    rows = []
    # stale stats.json: shift every claimed mean by delta x the recomputed std
    for ds_id, (emb, ctx, views) in clean.items():
        for delta in (0.01, 0.1, 0.5):
            src_s, src_a = ctx["_source"]
            ctx2 = copy.deepcopy({k: v for k, v in ctx.items() if k not in ("ref", "_source")})
            for key, arr in (("observation.state", src_s), ("action", src_a)):
                st = ctx2.get("stats_claimed", {}).get(key)
                if not st:
                    continue
                std = arr.std(0)
                if ctx2.get("is_subset"):  # subset mode checks containment: shrink the claimed range
                    st["max"] = (np.asarray(st["max"]) - delta * np.maximum(std, 1e-6)).tolist()
                else:
                    st["mean"] = (np.asarray(st["mean"]) + delta * np.maximum(std, 1e-6)).tolist()
            base = run_dataset_rules(DatasetView(ds_id, emb, ctx, views, src_s, src_a), rules, {"V-META-06"})
            cor = run_dataset_rules(DatasetView(ds_id, emb, ctx2, views, src_s, src_a), rules, {"V-META-06"})
            rows.append({"dataset_id": ds_id, "embodiment_id": emb.id, "episode_uid": f"{ds_id}:*", "split": "test",
                         "corruption": "stale_stats", "severity": str(delta), "is_default": delta == 0.1,
                         "negative_control": False, "expected": "V-META-06",
                         "evaluable": all(v.passed for v in base),
                         "detected": any(not v.passed for v in cor) if all(v.passed for v in base) else None,
                         "new_rules": "V-META-06" if any(not v.passed for v in cor) else "", "any_new": any(not v.passed for v in cor),
                         "quarantined": False})
    # near-duplicate upload: episode X replaced by a lightly perturbed copy of episode Y
    for ds_id, (emb, _ctx, views) in clean.items():
        for v in views:
            others = [o for o in views if o.uid != v.uid and o.episode.get("task_text") == v.episode.get("task_text")]
            if not others:
                continue
            for sev in (0.01, 0.2):
                rng = np.random.default_rng(_seed(v.uid, "near_duplicate", sev))
                y = others[int(rng.integers(len(others)))]
                dup = benign_noise(y, sev, rng)
                assert dup is not None
                dup.uid, dup.episode = v.uid, dict(v.episode)
                before = {x.rule_id for x in run_episode_rules(v, rules, {"V-DIST-03"}) if not x.passed}
                fired = {x.rule_id for x in run_episode_rules(dup, rules, {"V-DIST-03"}) if not x.passed}
                ev = not before
                rows.append({"dataset_id": ds_id, "embodiment_id": emb.id, "episode_uid": v.uid, "split": split_of(v.uid),
                             "corruption": "near_duplicate", "severity": str(sev), "is_default": sev == 0.01,
                             "negative_control": False, "expected": "V-DIST-03", "evaluable": ev,
                             "detected": bool(fired) if ev else None, "new_rules": ",".join(sorted(fired - before)),
                             "any_new": bool(fired - before), "quarantined": False})
    return rows


def evaluate(snap: Path, workers: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean, rules = load_clean(snap)
    tasks = [(ds_id, views, rules, c.id) for ds_id, (_e, _c, views) in clean.items() for c in CORRUPTIONS]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(_episode_trials, tasks):
            rows += part
    rows += _dataset_trials(clean, rules)
    trials = pd.DataFrame(rows)
    # baseline fire rate of each rule on clean episodes (real-data properties, not injected)
    base = []
    for ds_id, (emb, _ctx, views) in clean.items():
        for v in views:
            fired, _ = _fired(run_episode_rules(v, rules))
            base.append({"dataset_id": ds_id, "embodiment_id": emb.id, "episode_uid": v.uid, "split": split_of(v.uid),
                         "fired": ",".join(sorted(fired))})
    return trials, pd.DataFrame(base)


def run(snap: Path, out: Path, split: str = "test") -> None:
    from inject.report import write_report

    out.mkdir(parents=True, exist_ok=True)
    trials, base = evaluate(Path(snap))
    trials.to_csv(out / "trials.csv.gz", index=False)
    base.to_csv(out / "baseline.csv", index=False)
    write_report(trials, base, out, split, snapshot_id=Path(snap).name)
