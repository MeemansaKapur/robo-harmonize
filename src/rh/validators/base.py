"""Rule model: registered functions with metadata; thresholds live in rules/*.yaml.

Every verdict stores the MEASURED value and the THRESHOLD, not just pass/fail: a verdict
without its evidence is not auditable.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from rh.hashing import sha256_file
from rh.registry import Embodiment

Severity = Literal["ERROR", "WARN", "INFO"]
Scope = Literal["episode", "dataset"]
MAX_FRAMES_REPORTED = 20


@dataclass
class EpisodeView:
    uid: str
    dataset_id: str
    emb: Embodiment
    episode: dict[str, Any]
    frame_index: np.ndarray
    t_ns: np.ndarray
    state: np.ndarray | None  # (N, D) float64, None if ragged / wrong width
    action: np.ndarray | None
    ee_pos: np.ndarray | None
    ee_quat: np.ndarray | None
    gripper: np.ndarray | None
    videos: list[dict[str, Any]]
    ctx: dict[str, Any]  # dataset context (source claims) + "ref" (dataset references)

    @property
    def n(self) -> int:
        return len(self.frame_index)

    @property
    def dt_s(self) -> np.ndarray:
        return np.diff(self.t_ns).astype(np.float64) / 1e9


@dataclass
class DatasetView:
    dataset_id: str
    emb: Embodiment
    ctx: dict[str, Any]
    episodes: list[EpisodeView]
    source_state: np.ndarray | None  # stacked source vectors of all selected episodes
    source_action: np.ndarray | None


@dataclass
class Result:
    passed: bool
    measured: dict[str, Any]
    threshold: dict[str, Any]
    message: str = ""
    frames: list[int] = field(default_factory=list)
    severity: Severity | None = None  # overrides the rule's default (e.g. WARN -> ERROR)
    episode_uid: str | None = None  # dataset-scope rules may target one episode


@dataclass(frozen=True)
class Verdict:
    episode_uid: str
    dataset_id: str
    rule_id: str
    rule_version: int
    family: str
    severity: Severity
    passed: bool
    measured: str  # JSON
    threshold: str  # JSON
    message: str
    frame_indices: list[int]


@dataclass(frozen=True)
class RuleSpec:
    id: str
    family: str
    severity: Severity
    scope: Scope
    doc: str
    version: int
    fn: Callable[..., Any]


RULES: dict[str, RuleSpec] = {}


def rule(id: str, family: str, severity: Severity, scope: Scope, doc: str,
         version: int = 1) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        if id in RULES:
            raise ValueError(f"duplicate rule id {id}")
        RULES[id] = RuleSpec(id, family, severity, scope, doc, version, fn)
        return fn
    return deco


class RuleConfig:
    """Thresholds from rules/*.yaml: defaults per rule + per-embodiment overrides."""

    def __init__(self, directory: str | Path):
        self.defaults: dict[str, dict[str, Any]] = {}
        self.overrides: dict[str, dict[str, dict[str, Any]]] = {}
        self.file_hashes: dict[str, str] = {}
        self.versions: dict[str, int] = {}
        for p in sorted(Path(directory).glob("*.yaml")):
            raw = yaml.safe_load(p.read_text()) or {}
            self.file_hashes[p.name] = sha256_file(p)
            self.versions[p.stem] = int(raw.get("version", 1))
            for rid, cfg in (raw.get("rules") or {}).items():
                self.defaults[rid] = dict(cfg or {})
            for emb_id, rules in (raw.get("overrides") or {}).items():
                for rid, cfg in rules.items():
                    self.overrides.setdefault(emb_id, {}).setdefault(rid, {}).update(cfg)

    def get(self, rule_id: str, embodiment_id: str) -> dict[str, Any]:
        cfg = dict(self.defaults.get(rule_id, {}))
        cfg.update(self.overrides.get(embodiment_id, {}).get(rule_id, {}))
        return cfg

    def enabled(self, rule_id: str, embodiment_id: str) -> bool:
        return bool(self.get(rule_id, embodiment_id).get("enabled", True))


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    return x


def to_json(x: Any) -> str:
    return json.dumps(_jsonable(x), sort_keys=True, separators=(",", ":"))


def make_verdict(spec: RuleSpec, uid: str, dataset_id: str, res: Result) -> Verdict:
    return Verdict(
        episode_uid=res.episode_uid or uid,
        dataset_id=dataset_id,
        rule_id=spec.id,
        rule_version=spec.version,
        family=spec.family,
        severity=res.severity or spec.severity,
        passed=bool(res.passed),
        measured=to_json(res.measured),
        threshold=to_json(res.threshold),
        message=res.message,
        frame_indices=[int(i) for i in res.frames[:MAX_FRAMES_REPORTED]],
    )


def run_episode_rules(view: EpisodeView, cfg: RuleConfig, only: set[str] | None = None) -> list[Verdict]:
    out: list[Verdict] = []
    for spec in RULES.values():
        if spec.scope != "episode" or (only is not None and spec.id not in only):
            continue
        if not cfg.enabled(spec.id, view.emb.id):
            continue
        res = spec.fn(view, cfg.get(spec.id, view.emb.id))
        if res is None:  # not applicable to this embodiment / data
            continue
        out.append(make_verdict(spec, view.uid, view.dataset_id, res))
    return out


def run_dataset_rules(ds: DatasetView, cfg: RuleConfig, only: set[str] | None = None) -> list[Verdict]:
    out: list[Verdict] = []
    for spec in RULES.values():
        if spec.scope != "dataset" or (only is not None and spec.id not in only):
            continue
        if not cfg.enabled(spec.id, ds.emb.id):
            continue
        results = spec.fn(ds, cfg.get(spec.id, ds.emb.id))
        for res in results or []:
            out.append(make_verdict(spec, f"{ds.dataset_id}:*", ds.dataset_id, res))
    return out


# -- small numeric helpers shared by rule modules ---------------------------------------
def runs_of_true(mask: np.ndarray) -> int:
    """Length of the longest run of True values."""
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def safe_corr(x: np.ndarray, y: np.ndarray, min_std: float = 1e-9) -> float | None:
    if len(x) < 3 or np.std(x) <= min_std or np.std(y) <= min_std:
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    return float(np.corrcoef(x, y)[0, 1])
