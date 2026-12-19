"""Content-addressed, immutable snapshots.

snapshot_id = sha256(canonical JSON of {build config, source lock, registry versions +
hashes, rule versions + hashes, adapter versions, code hash}). The id IS the provenance:
the same inputs give the same id; any change gives a new one. Human tags (v0, v1) point at
ids in releases/, they never replace them.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rh import metrics
from rh.canonical import schema as S
from rh.canonical.writer import to_table, write
from rh.config import BuildConfig
from rh.hashing import sha256_file, sha256_json
from rh.registry import Registry
from rh.validators import RULES, RuleConfig

if TYPE_CHECKING:
    from rh.pipeline import DatasetResult


def _part(base: Path, table: str, emb: str, ds: str) -> Path:
    return base / table / f"embodiment_id={emb}" / f"dataset_id={ds}" / "part-0.parquet"


def _context_json(ctx: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ctx.items() if k != "ref"}


def write_snapshot(cfg: BuildConfig, registry: Registry, rules: RuleConfig, inputs: dict[str, Any],
                   snapshot_id: str, results: list[DatasetResult], build_info: dict[str, Any]) -> str:
    from rh.pipeline import route, verdict_frame

    sid = snapshot_id[:16]
    snaps = Path(cfg.snapshots_dir)
    final = snaps / sid
    tmp = snaps / f".tmp-{sid}-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    all_verdicts = verdict_frame([v for r in results for v in r.verdicts])
    quarantine = route(all_verdicts)
    all_eps = pd.concat([r.adapted.episodes for r in results], ignore_index=True)
    admitted = set(all_eps.episode_uid) - set(quarantine)

    for r in results:
        a, emb, ds = r.adapted, r.adapted.embodiment_id, r.ds.dataset_id
        for area, keep in (("canonical", True), ("quarantine", False)):
            base = tmp / area
            ep_mask = a.episodes.episode_uid.isin(admitted) == keep
            uids = set(a.episodes.episode_uid[ep_mask])
            write(to_table(a.episodes[ep_mask], S.EPISODES), _part(base, "episodes", emb, ds))
            write(to_table(a.frames[a.frames.episode_uid.isin(uids)], S.FRAMES), _part(base, "frames", emb, ds))
            sf = a.source_frames
            sf = sf.filter(pa.compute.is_in(sf.column("episode_uid"), pa.array(sorted(uids), pa.string())))
            write(sf, _part(base, "source_frames", emb, ds))
            vi = a.video_index[a.video_index.episode_uid.isin(uids)] if len(a.video_index) else a.video_index
            write(to_table(vi, S.VIDEO_INDEX), _part(base, "video_index", emb, ds))
        (tmp / "context").mkdir(exist_ok=True)
        (tmp / "context" / f"{ds}.json").write_text(json.dumps(_context_json(a.context), indent=1, sort_keys=True))

    write(to_table(all_verdicts, S.VERDICTS), tmp / "verdicts" / "verdicts.parquet")
    reasons = pd.DataFrame([
        {"episode_uid": u, "dataset_id": u.split(":")[0], "rule_ids": sorted({x[0] for x in rs}),
         "messages": [f"{x[0]}: {x[1]}" for x in rs]} for u, rs in sorted(quarantine.items())
    ], columns=["episode_uid", "dataset_id", "rule_ids", "messages"])
    write(to_table(reasons, S.QUARANTINE_REASONS), tmp / "quarantine" / "reasons.parquet")

    # self-contained: the exact registry entries, rules and lock this snapshot was validated against
    for e in inputs["registry"]:
        (tmp / "registry").mkdir(exist_ok=True)
        shutil.copy(Path(cfg.registry_dir) / f"{e}.yaml", tmp / "registry" / f"{e}.yaml")
    shutil.copytree(cfg.rules_dir, tmp / "rules")
    (tmp / "rules_catalog.json").write_text(json.dumps(
        {k: {"family": s.family, "severity": s.severity, "scope": s.scope, "version": s.version, "doc": s.doc}
         for k, s in sorted(RULES.items())}, indent=1))

    m = metrics.compute_all(all_eps, all_verdicts, admitted)
    (tmp / "metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True, default=_num))
    (tmp / "DATASHEET.md").write_text(datasheet(sid, cfg, registry, results, m, reasons, all_verdicts))

    outputs = []
    for p in sorted(tmp.rglob("*")):
        if p.is_file():
            rel = p.relative_to(tmp).as_posix()
            rows = pq.ParquetFile(p).metadata.num_rows if p.suffix == ".parquet" else None
            outputs.append({"path": rel, "sha256": sha256_file(p), "bytes": p.stat().st_size, "rows": rows})
    counts = {
        d: {"ingested": int((all_eps.dataset_id == d).sum()),
            "admitted": int(((all_eps.dataset_id == d) & all_eps.episode_uid.isin(admitted)).sum()),
            "quarantined": int(((all_eps.dataset_id == d) & ~all_eps.episode_uid.isin(admitted)).sum())}
        for d in sorted(set(all_eps.dataset_id))
    }
    manifest = {"snapshot_id": sid, "snapshot_id_full": snapshot_id, "inputs": inputs,
                "outputs": outputs, "counts": counts}
    manifest["content_sha256"] = sha256_json(manifest)  # excludes build info (wall clock)
    manifest["build"] = build_info
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))

    for p in tmp.rglob("*"):
        if p.is_file():
            p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    if final.exists():  # another build finished first with identical inputs
        shutil.rmtree(tmp, onerror=_force_rm)
    else:
        os.rename(tmp, final)  # atomic on the same filesystem
    return sid


def _force_rm(func: Any, path: str, _exc: Any) -> None:
    os.chmod(path, stat.S_IWUSR | stat.S_IRUSR)
    func(path)


def _num(x: Any) -> Any:
    return float(x)


def _fmt(x: Any) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def datasheet(sid: str, cfg: BuildConfig, registry: Registry, results: list[DatasetResult],
              m: dict[str, Any], reasons: pd.DataFrame, verdicts: pd.DataFrame) -> str:
    """Generated 'Datasheets for Datasets'-style summary, so it cannot drift from the data."""
    L = [f"# DATASHEET — snapshot `{sid}`", "",
         "Generated by `rh build`. Do not edit by hand.", "", "## Composition", "",
         "| dataset | source @ revision | embodiment (v) | sim | ingested | admitted | quarantined | frames admitted |",
         "|---|---|---|---|---|---|---|---|"]
    for r in results:
        d = m["by_dataset"][r.ds.dataset_id]
        e = registry[r.ds.embodiment]
        L.append(f"| {r.ds.dataset_id} | `{r.ds.repo_id}` @ `{r.ds.revision[:10]}` | {e.id} (v{e.version}) | "
                 f"{r.ds.is_sim} | {d['episodes_ingested']} | {d['episodes_admitted']} | "
                 f"{d['episodes_ingested'] - d['episodes_admitted']} | {d['frames_admitted']} |")
    L += ["", "## Licenses (card vs. upstream)", "", "| dataset | card says | upstream | consistent |", "|---|---|---|---|"]
    for r in results:
        card, up = r.ds.license_card or "?", r.ds.license_upstream or "?"
        same = (card.lower() in up.lower()) if card != "?" and up != "?" else None
        L.append(f"| {r.ds.dataset_id} | {card} | {up} | {'yes' if same else 'NO' if same is False else '?'} |")
    L += ["", "## Tasks", ""]
    for r in results:
        t = r.adapted.episodes.task_text
        L.append(f"- **{r.ds.dataset_id}**: {t.nunique()} distinct task strings; "
                 f"{int(t.isna().sum())}/{len(t)} episodes without task text")
    L += ["", "## Quality metrics", "", "| metric | " + " | ".join(m["by_dataset"]) + " |",
          "|---|" + "---|" * len(m["by_dataset"])]
    for key in ("admit_rate", "task_coverage", "success_label_coverage", "limit_violation_rate", "action_state_r2",
                "lookahead_match_rate", "rate_error_pct", "timing_jitter_cv", "stats_drift", "video_alignment_rate",
                "warn_episode_rate"):
        L.append(f"| `{key}` | " + " | ".join(_fmt(v[key]) for v in m["by_dataset"].values()) + " |")
    L += ["", "## Known issues (failed checks)", "", "| rule | severity | dataset | episodes / scope |", "|---|---|---|---|"]
    f = verdicts[~verdicts.passed]
    for (rid, sev, ds), g in f.groupby(["rule_id", "severity", "dataset_id"], sort=True):
        L.append(f"| {rid} | {sev} | {ds} | {g.episode_uid.nunique()} |")
    L += ["", f"Quarantined episodes and reasons: `quarantine/reasons.parquet` ({len(reasons)} rows). "
          "Quarantine is kept, never deleted.", ""]
    return "\n".join(L)
