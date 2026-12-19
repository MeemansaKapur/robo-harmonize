"""Build pipeline: verify lock -> adapt -> probe video -> validate -> route -> snapshot.

Plain Python with idempotent stages. Each stage writes to a directory keyed by the hash of
its inputs plus a `_SUCCESS` marker; a re-run skips completed stages. No orchestrator: the
DAG is linear and runs on one machine (see DECISIONS.md).
"""

from __future__ import annotations

import pickle
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rh import video
from rh.adapters import lerobot
from rh.adapters.base import AdaptedDataset
from rh.config import BuildConfig, DatasetConfig, load_build_config, load_lock
from rh.fetch import source_root, verify_source
from rh.hashing import code_hash, sha256_json
from rh.registry import Registry, load_registry
from rh.validators import RuleConfig
from rh.validators.base import Verdict, run_dataset_rules, run_episode_rules
from rh.validators.views import dataset_view, episode_views


def log(msg: str) -> None:
    print(f"[rh] {msg}", flush=True)


def _stage(dirpath: Path, fn: Any) -> Any:
    """Run `fn` once per input hash; cache its pickled result next to a _SUCCESS marker."""
    out = dirpath / "result.pkl"
    if (dirpath / "_SUCCESS").exists():
        return pickle.loads(out.read_bytes())
    dirpath.mkdir(parents=True, exist_ok=True)
    res = fn()
    out.write_bytes(pickle.dumps(res))
    (dirpath / "_SUCCESS").write_text("")
    return res


@dataclass
class DatasetResult:
    ds: DatasetConfig
    adapted: AdaptedDataset
    verdicts: list[Verdict]


def snapshot_inputs(cfg: BuildConfig, cfg_path: Path, registry: Registry, rules: RuleConfig,
                    root: Path) -> dict[str, Any]:
    lock = load_lock(cfg.lock_file)
    used = sorted({d.embodiment for d in cfg.datasets})
    # Identity is content, not location: paths (and config comments) are excluded; what they
    # point at is captured by the lock, registry and rule hashes below.
    locations = {"data_dir", "snapshots_dir", "registry_dir", "rules_dir", "lock_file", "policy_file"}
    build_config = cfg.model_dump(exclude=locations)
    for d in build_config["datasets"]:
        d.pop("local_root", None)
    return {
        "build_config": build_config,
        "sources": {d.dataset_id: lock[d.dataset_id].model_dump() for d in cfg.datasets},
        "registry": {e: {"version": registry[e].version, "sha256": registry.file_hashes[f"{e}.yaml"]} for e in used},
        "rules": {"versions": rules.versions, "sha256": rules.file_hashes},
        "adapters": dict(sorted(lerobot.ADAPTER_VERSIONS.items())),
        "code_sha256": code_hash(root),
    }


def _git_sha(root: Path) -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src"], cwd=root, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def run_dataset(cfg: BuildConfig, ds: DatasetConfig, registry: Registry, rules: RuleConfig,
                code: str) -> DatasetResult:
    lock = load_lock(cfg.lock_file)[ds.dataset_id]
    emb = registry[ds.embodiment]
    root = source_root(cfg, ds)
    work = Path(cfg.data_dir) / "work"
    akey = sha256_json({"lock": lock.model_dump(), "emb": registry.file_hashes[f"{emb.id}.yaml"],
                        "ds": ds.model_dump(), "code": code})[:16]
    adapted: AdaptedDataset = _stage(work / "adapt" / f"{ds.dataset_id}-{akey}",
                                     lambda: lerobot.adapt(ds, root, lock, emb))
    pkey = sha256_json({"lock": lock.model_dump(), "akey": akey})[:16]
    adapted.video_index = _stage(work / "probe" / f"{ds.dataset_id}-{pkey}",
                                 lambda: video.probe_index(root, adapted.video_index))
    vkey = sha256_json({"akey": akey, "pkey": pkey, "rules": rules.file_hashes})[:16]

    def validate() -> list[Verdict]:
        ctx = dict(adapted.context)
        views = episode_views(adapted.episodes, adapted.frames, adapted.video_index, ctx, emb)
        out: list[Verdict] = []
        for v in views:
            out += run_episode_rules(v, rules)
        out += run_dataset_rules(dataset_view(views, ctx, emb, adapted.source_frames), rules)
        return out

    verdicts = _stage(work / "validate" / f"{ds.dataset_id}-{vkey}", validate)
    return DatasetResult(ds, adapted, verdicts)


def verdict_frame(verdicts: list[Verdict]) -> pd.DataFrame:
    df = pd.DataFrame([v.__dict__ for v in verdicts])
    return df.sort_values(["dataset_id", "episode_uid", "rule_id", "measured"], kind="stable").reset_index(drop=True)


def route(verdicts: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """ERROR -> quarantine (episode-scope only). Returns uid -> [(rule_id, message)]."""
    bad = verdicts[(~verdicts.passed) & (verdicts.severity == "ERROR") & ~verdicts.episode_uid.str.endswith(":*")]
    out: dict[str, list[tuple[str, str]]] = {}
    for r in bad.itertuples():
        out.setdefault(r.episode_uid, []).append((r.rule_id, r.message))
    return out


def build(config_path: str | Path, root: str | Path = ".") -> str:
    from rh.snapshot import write_snapshot

    t0 = time.time()
    root = Path(root)
    cfg_path = Path(config_path)
    cfg = load_build_config(cfg_path)
    registry = load_registry(cfg.registry_dir)
    rules = RuleConfig(cfg.rules_dir)
    lock = load_lock(cfg.lock_file)
    for ds in cfg.datasets:
        if ds.dataset_id not in lock:
            raise RuntimeError(f"{ds.dataset_id} not in {cfg.lock_file}; run `rh fetch` first")
        verify_source(cfg, ds, lock[ds.dataset_id])
    log(f"sources verified against {cfg.lock_file}")
    inputs = snapshot_inputs(cfg, cfg_path, registry, rules, root)
    snapshot_id = sha256_json(inputs)
    final = Path(cfg.snapshots_dir) / snapshot_id[:16]
    if (final / "manifest.json").exists():
        log(f"snapshot {snapshot_id[:16]} already built (inputs unchanged)")
        return snapshot_id[:16]
    results = []
    for ds in cfg.datasets:
        log(f"{ds.dataset_id}: adapt / probe / validate")
        results.append(run_dataset(cfg, ds, registry, rules, inputs["code_sha256"]))
    build_info = {"build_time_unix": int(time.time()), "git_sha": _git_sha(root),
                  "python": platform.python_version(), "duration_s": None}
    sid = write_snapshot(cfg, registry, rules, inputs, snapshot_id, results, build_info)
    log(f"built snapshot {sid} in {time.time() - t0:.1f}s")
    return sid
