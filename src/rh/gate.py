"""Independent release gate (`rh release`).

Independence is the point: this module runs in a fresh process, reads ONLY from disk, and
must not import the build's validators, adapters, pipeline or snapshot code (enforced by
import-linter in pyproject.toml). Where the build used pandas/numpy, the gate recomputes in
DuckDB SQL. Two implementations that agree are stronger evidence than one run twice: a
parity-gated release.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import yaml

from rh.hashing import sha256_file, sha256_json

PARITY_ABS_TOL = 1e-6
PARITY_REL_TOL = 1e-4


class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: Any = None) -> None:
        self.items.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"[gate] {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail not in (None, "") else ""))

    @property
    def ok(self) -> bool:
        return all(i["ok"] for i in self.items)


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= max(PARITY_ABS_TOL, PARITY_REL_TOL * max(abs(a), abs(b)))


def _glob(snap: Path, area: str, table: str) -> str:
    return (snap / area / table / "**" / "*.parquet").as_posix()


def check_integrity(snap: Path, manifest: dict[str, Any], c: Checks) -> None:
    listed = {o["path"]: o for o in manifest["outputs"]}
    on_disk = {p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file()} - {"manifest.json"}
    c.add("no unlisted files", not (on_disk - set(listed)), sorted(on_disk - set(listed))[:5] or None)
    c.add("no missing files", not (set(listed) - on_disk), sorted(set(listed) - on_disk)[:5] or None)
    bad = [p for p, o in listed.items() if p in on_disk and sha256_file(snap / p) != o["sha256"]]
    c.add("every file sha256 matches manifest", not bad, bad[:5] or None)
    body = {k: v for k, v in manifest.items() if k not in ("content_sha256", "build")}
    c.add("manifest content hash", sha256_json(body) == manifest.get("content_sha256"))
    con = duckdb.connect()
    wrong = []
    for p, o in listed.items():
        if o.get("rows") is not None and p in on_disk:
            n = con.execute("SELECT count(*) FROM read_parquet(?)", [(snap / p).as_posix()]).fetchone()[0]  # type: ignore[index]
            if n != o["rows"]:
                wrong.append(f"{p}: {n} != {o['rows']}")
    c.add("row counts re-counted with DuckDB match manifest", not wrong, wrong[:5] or None)


def _sql_episode_checks(con: duckdb.DuckDBPyConnection, snap: Path, gap_factor: float) -> dict[str, Any]:
    frames, eps = _glob(snap, "canonical", "frames"), _glob(snap, "canonical", "episodes")
    q = f"""
    WITH f AS (
      SELECT episode_uid, frame_index, t_ns,
             t_ns - lag(t_ns) OVER (PARTITION BY episode_uid ORDER BY frame_index) AS dt,
             len(list_filter(state, lambda x: isnan(x) OR isinf(x))) + len(list_filter(action, lambda x: isnan(x) OR isinf(x))) AS n_bad
      FROM read_parquet('{frames}', hive_partitioning = true)),
    per AS (
      SELECT episode_uid, count(*) AS n, min(frame_index) AS lo, max(frame_index) AS hi,
             count(DISTINCT frame_index) AS nd, sum(CASE WHEN dt <= 0 THEN 1 ELSE 0 END) AS nonmono,
             max(dt) AS max_dt, median(dt) AS med_dt, sum(n_bad) AS n_bad
      FROM f GROUP BY episode_uid)
    SELECT
      count(*) FILTER (WHERE lo <> 0 OR hi <> n - 1 OR nd <> n)        AS not_contiguous,
      count(*) FILTER (WHERE nonmono > 0)                               AS non_monotonic,
      count(*) FILTER (WHERE max_dt > {gap_factor} * med_dt)            AS gaps,
      count(*) FILTER (WHERE n_bad > 0)                                 AS nonfinite,
      (SELECT count(*) FROM read_parquet('{eps}', hive_partitioning = true) e
         LEFT JOIN per p USING (episode_uid) WHERE p.n IS NULL OR p.n <> e.n_frames) AS nframes_mismatch
    FROM per"""
    row = con.execute(q).fetchone()
    assert row is not None
    return dict(zip(["not_contiguous", "non_monotonic", "gaps", "nonfinite", "nframes_mismatch"], row, strict=True))


def _sql_routing(con: duckdb.DuckDBPyConnection, snap: Path) -> tuple[int, int]:
    v = (snap / "verdicts" / "verdicts.parquet").as_posix()
    adm, qua = _glob(snap, "canonical", "episodes"), _glob(snap, "quarantine", "episodes")
    errs = f"SELECT DISTINCT episode_uid FROM read_parquet('{v}') WHERE NOT passed AND severity = 'ERROR'"
    admitted_with_error = con.execute(
        f"SELECT count(*) FROM read_parquet('{adm}', hive_partitioning = true) WHERE episode_uid IN ({errs})").fetchone()[0]  # type: ignore[index]
    quarantined_without = con.execute(
        f"SELECT count(*) FROM read_parquet('{qua}', hive_partitioning = true) WHERE episode_uid NOT IN ({errs})").fetchone()[0]  # type: ignore[index]
    return int(admitted_with_error), int(quarantined_without)


def _sql_metrics(con: duckdb.DuckDBPyConnection, snap: Path, dataset: str, expected_hz: float,
                 fps_claimed: float | None, required_cams: list[str], tol: int) -> dict[str, Any]:
    adm, qua = _glob(snap, "canonical", "episodes"), _glob(snap, "quarantine", "episodes")
    frames = _glob(snap, "canonical", "frames")
    vids = [_glob(snap, "canonical", "video_index"), _glob(snap, "quarantine", "video_index")]
    n_adm, task, succ = con.execute(f"""
        SELECT count(*), avg(CASE WHEN task_text IS NOT NULL THEN 1.0 ELSE 0.0 END),
               avg(CASE WHEN success IS NOT NULL THEN 1.0 ELSE 0.0 END)
        FROM read_parquet('{adm}', hive_partitioning = true) WHERE dataset_id = ?""", [dataset]).fetchone()  # type: ignore[misc]
    n_qua = con.execute(f"SELECT count(*) FROM read_parquet('{qua}', hive_partitioning = true) WHERE dataset_id = ?",
                        [dataset]).fetchone()[0]  # type: ignore[index]
    rate = con.execute(f"""
        WITH f AS (SELECT episode_uid, t_ns - lag(t_ns) OVER (PARTITION BY episode_uid ORDER BY frame_index) AS dt
                   FROM read_parquet('{frames}', hive_partitioning = true) WHERE dataset_id = ?),
             e AS (SELECT episode_uid, abs(1e9 / median(dt) - ?) / ? * 100 AS err FROM f WHERE dt IS NOT NULL
                   GROUP BY episode_uid HAVING count(*) >= 2)
        SELECT median(err) FROM e""", [dataset, expected_hz, expected_hz]).fetchone()[0]  # type: ignore[index]
    # video alignment, recomputed from the video index + episode lengths
    all_eps = f"(SELECT episode_uid, n_frames FROM read_parquet('{adm}', hive_partitioning = true) WHERE dataset_id = '{dataset}' " \
              f"UNION ALL SELECT episode_uid, n_frames FROM read_parquet('{qua}', hive_partitioning = true) WHERE dataset_id = '{dataset}')"
    vid_union = " UNION ALL ".join(f"SELECT * FROM read_parquet('{g}', hive_partitioning = true)" for g in vids)
    req = ", ".join(f"'{c}'" for c in required_cams) or "''"
    fps = fps_claimed or expected_hz
    va = con.execute(f"""
        WITH v AS ({vid_union}), e AS {all_eps},
        per AS (
          SELECT e.episode_uid,
                 bool_and(CASE WHEN NOT v.present THEN v.camera_key NOT IN ({req})
                               WHEN NOT v.probed OR v.n_frames_container IS NULL THEN TRUE
                               ELSE abs(v.n_frames_container - e.n_frames) <= {tol}
                                    AND abs((v.to_timestamp_s - v.from_timestamp_s) * {fps} - e.n_frames) <= {tol} + 0.5 END) AS ok,
                 bool_or(v.probed AND v.n_frames_container IS NOT NULL) OR bool_or(NOT v.present AND v.camera_key IN ({req})) AS checked
          FROM e JOIN v USING (episode_uid) GROUP BY e.episode_uid)
        SELECT avg(CASE WHEN ok THEN 1.0 ELSE 0.0 END) FROM per WHERE checked""").fetchone()[0]  # type: ignore[index]
    n_ing = int(n_adm) + int(n_qua)
    return {
        "admit_rate": n_adm / n_ing if n_ing else None,
        "task_coverage": float(task) if n_adm else None,
        "success_label_coverage": float(succ) if n_adm else None,
        "rate_error_pct": float(rate) if rate is not None else None,
        "video_alignment_rate": float(va) if va is not None else None,
    }


def check_policy(metrics: dict[str, Any], policy: dict[str, Any], c: Checks) -> list[str]:
    failures = []
    for ds, vals in metrics["by_dataset"].items():
        rules = {k: dict(v) for k, v in (policy.get("defaults") or {}).items()}
        for k, v in ((policy.get("overrides") or {}).get(ds) or {}).items():
            rules.setdefault(k, {}).update(v)
        for metric, r in sorted(rules.items()):
            val = vals.get(metric)
            if val is None:
                continue  # not applicable to this dataset
            bad = None
            if r.get("min") is not None and val < r["min"]:
                bad = f"{val:.4g} < min {r['min']}"
            if r.get("max") is not None and val > r["max"]:
                bad = f"{val:.4g} > max {r['max']}"
            if "equals" in r and r["equals"] is not None and val != r["equals"]:
                bad = f"{val} != {r['equals']}"
            if bad:
                failures.append(f"{ds}.{metric}: {bad}")
    c.add("release policy", not failures, failures or None)
    return failures


def _previous(releases: Path) -> dict[str, Any] | None:
    idx = releases / "index.json"
    if not idx.exists():
        return None
    entries = json.loads(idx.read_text())
    return entries[-1] if entries else None


def _changelog(snap: Path, record: dict[str, Any], prev: dict[str, Any] | None, policy_text: str,
               snapshots_dir: Path, releases: Path) -> str:
    m = json.loads((snap / "metrics.json").read_text())
    man = json.loads((snap / "manifest.json").read_text())
    regs = ", ".join(f"{k} v{v['version']}" for k, v in man["inputs"]["registry"].items())
    lines = [f"## {record['tag']} -> snapshot `{record['snapshot_id']}`", "",
             f"Released {time.strftime('%Y-%m-%d', time.gmtime(record['released_at_unix']))}. "
             f"Registry: {regs}. "
             f"Policy v{record['policy_version']} (`{record['policy_sha256'][:12]}`).", ""]
    lines += ["| dataset | ingested | admitted | quarantined |", "|---|---|---|---|"]
    for d, cnt in man["counts"].items():
        lines.append(f"| {d} | {cnt['ingested']} | {cnt['admitted']} | {cnt['quarantined']} |")
    if prev is None:
        lines += ["", "First release.", ""]
        return "\n".join(lines)
    prev_snap = snapshots_dir / prev["snapshot_id"]
    lines += ["", f"Changes since {prev['tag']} (`{prev['snapshot_id']}`):", ""]
    if prev_snap.exists():
        con = duckdb.connect()

        def uids(s: Path, area: str) -> set[str]:
            return {r[0] for r in con.execute(f"SELECT episode_uid FROM read_parquet('{_glob(s, area, 'episodes')}', hive_partitioning=true)").fetchall()}

        a_new, a_old = uids(snap, "canonical"), uids(prev_snap, "canonical")
        q_new, q_old = uids(snap, "quarantine"), uids(prev_snap, "quarantine")
        lines.append(f"- episodes admitted: +{len(a_new - a_old)} / -{len(a_old - a_new)}; "
                     f"newly quarantined: {len(q_new - q_old)}; released from quarantine: {len(q_old - q_new)}")
        pm = json.loads((prev_snap / "metrics.json").read_text())
        pman = json.loads((prev_snap / "manifest.json").read_text())
        for e, v in man["inputs"]["registry"].items():
            old = pman["inputs"]["registry"].get(e)
            if old is None or old["sha256"] != v["sha256"]:
                lines.append(f"- registry `{e}`: v{old['version'] if old else '-'} -> v{v['version']}")
        if pman["inputs"]["rules"]["sha256"] != man["inputs"]["rules"]["sha256"]:
            lines.append("- rule thresholds changed (rules/*.yaml)")
        for d, vals in m["by_dataset"].items():
            for k in ("admit_rate", "lookahead_match_rate", "action_state_r2", "task_coverage"):
                a, b = (pm["by_dataset"].get(d) or {}).get(k), vals.get(k)
                if a is not None and b is not None and abs(a - b) > 1e-9:
                    lines.append(f"- {d}.{k}: {a:.4g} -> {b:.4g}")
    if prev.get("policy_sha256") != record["policy_sha256"]:
        old_policy = (releases / prev["tag"] / "release_policy.yaml")
        lines.append(f"- **release policy changed** (v{prev.get('policy_version')} -> v{record['policy_version']}); "
                     f"previous copy: `{old_policy.as_posix()}`")
        if old_policy.exists():
            old = yaml.safe_load(old_policy.read_text())
            new = yaml.safe_load(policy_text)
            for sec in ("defaults", "overrides"):
                if (old.get(sec) or {}) != (new.get(sec) or {}):
                    lines.append(f"  - `{sec}`: {json.dumps(old.get(sec))} -> {json.dumps(new.get(sec))}")
    lines.append("")
    return "\n".join(lines)


def run_gate(snap: Path, tag: str, policy_path: Path, releases: Path) -> bool:
    snap = Path(snap)
    c = Checks()
    manifest = json.loads((snap / "manifest.json").read_text())
    sid = manifest["snapshot_id"]
    print(f"[gate] snapshot {sid} -> tag {tag}")
    check_integrity(snap, manifest, c)
    if not c.ok:
        return _finish(c, snap, tag, sid, policy_path, releases, manifest, released=False)

    con = duckdb.connect()
    time_rules = yaml.safe_load((snap / "rules" / "time.yaml").read_text())["rules"]
    gap_factor = float(time_rules.get("V-TIME-02", {}).get("gap_factor", 1.5))
    tol = int(time_rules.get("V-TIME-05", {}).get("frame_tolerance", 1))
    sql = _sql_episode_checks(con, snap, gap_factor)
    c.add("SQL: admitted frame_index contiguous", sql["not_contiguous"] == 0, sql["not_contiguous"] or None)
    c.add("SQL: admitted timestamps strictly increasing", sql["non_monotonic"] == 0, sql["non_monotonic"] or None)
    c.add(f"SQL: admitted episodes have no gap > {gap_factor}x median dt", sql["gaps"] == 0, sql["gaps"] or None)
    c.add("SQL: no NaN/Inf in admitted state/action", sql["nonfinite"] == 0, sql["nonfinite"] or None)
    c.add("SQL: episodes.n_frames equals frame rows", sql["nframes_mismatch"] == 0, sql["nframes_mismatch"] or None)
    a_err, q_none = _sql_routing(con, snap)
    c.add("SQL: no admitted episode carries a failed ERROR verdict", a_err == 0, a_err or None)
    c.add("SQL: every quarantined episode carries a failed ERROR verdict", q_none == 0, q_none or None)

    metrics = json.loads((snap / "metrics.json").read_text())
    mismatches = []
    for ds in metrics["by_dataset"]:
        ctx = json.loads((snap / "context" / f"{ds}.json").read_text())
        emb_id = next(iter(con.execute(
            f"SELECT DISTINCT embodiment_id FROM read_parquet('{_glob(snap, 'canonical', 'episodes')}', hive_partitioning=true) "
            f"WHERE dataset_id = ? UNION SELECT DISTINCT embodiment_id FROM read_parquet('{_glob(snap, 'quarantine', 'episodes')}', "
            f"hive_partitioning=true) WHERE dataset_id = ?", [ds, ds]).fetchone() or [None]))
        reg = yaml.safe_load((snap / "registry" / f"{emb_id}.yaml").read_text())
        req = [cam["key"] for cam in reg.get("cameras", []) if cam.get("required", True)]
        recomputed = _sql_metrics(con, snap, ds, float(reg["control"]["expected_rate_hz"]), ctx.get("fps_claimed"), req, tol)
        for k, v in recomputed.items():
            if not _close(v, metrics["by_dataset"][ds].get(k)):
                mismatches.append(f"{ds}.{k}: build {metrics['by_dataset'][ds].get(k)} vs SQL {v}")
    c.add("metric parity: build (pandas) vs gate (SQL)", not mismatches, mismatches or None)

    policy_text = Path(policy_path).read_text()
    check_policy(metrics, yaml.safe_load(policy_text), c)
    return _finish(c, snap, tag, sid, policy_path, releases, manifest, released=c.ok)


def _finish(c: Checks, snap: Path, tag: str, sid: str, policy_path: Path, releases: Path,
            manifest: dict[str, Any], released: bool) -> bool:
    releases.mkdir(parents=True, exist_ok=True)
    policy_text = Path(policy_path).read_text()
    policy = yaml.safe_load(policy_text)
    reports = releases / "gate_reports"
    reports.mkdir(exist_ok=True)
    (reports / f"{tag}-{sid}-policy-{sha256_file(policy_path)[:8]}.json").write_text(json.dumps(
        {"tag": tag, "snapshot_id": sid, "released": released, "policy_sha256": sha256_file(policy_path),
         "checks": c.items}, indent=1))
    if not released:
        print(f"[gate] REJECTED: {sid} is not released as {tag}")
        return False
    existing = releases / f"{tag}.json"
    if existing.exists() and json.loads(existing.read_text())["snapshot_id"] != sid:
        print(f"[gate] REJECTED: tag {tag} already points at another snapshot; tags are immutable")
        return False
    prev = _previous(releases)
    record = {"tag": tag, "snapshot_id": sid, "content_sha256": manifest["content_sha256"],
              "policy_sha256": sha256_file(policy_path), "policy_version": policy.get("version"),
              "released_at_unix": int(time.time())}
    existing.write_text(json.dumps(record, indent=1))
    out = releases / tag
    out.mkdir(exist_ok=True)
    for f in ("manifest.json", "metrics.json", "DATASHEET.md"):
        dst = out / f
        if dst.exists():
            dst.chmod(0o644)
        shutil.copy(snap / f, dst)
        dst.chmod(0o644)
    (out / "release_policy.yaml").write_text(policy_text)
    entry = _changelog(snap, record, prev if (prev or {}).get("tag") != tag else None, policy_text,
                       snap.parent, releases)
    log = releases / "CHANGELOG.md"
    log.write_text((log.read_text() if log.exists() else "# Release changelog\n\nWritten by the release gate.\n\n") + entry + "\n")
    idx = releases / "index.json"
    entries = json.loads(idx.read_text()) if idx.exists() else []
    entries = [e for e in entries if e["tag"] != tag] + [{"tag": tag, "snapshot_id": sid,
                                                         "policy_sha256": record["policy_sha256"],
                                                         "policy_version": record["policy_version"]}]
    idx.write_text(json.dumps(entries, indent=1))
    print(f"[gate] RELEASED {sid} as {tag}")
    return True
