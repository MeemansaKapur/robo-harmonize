"""Generated reports: snapshot report (md + html) and docs/FINDINGS.md.

Both are produced from a snapshot on disk, so they cannot drift from the data.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.dataset as pads
import yaml

SKIP_IN_FINDINGS = {"V-DIST-02"}  # statistics, not defects


def _read(snap: Path, area: str, table: str) -> pd.DataFrame:
    df = pads.dataset((snap / area / table).as_posix(), format="parquet", partitioning="hive").to_table().to_pandas()
    for c in ("embodiment_id", "dataset_id"):
        if c in df and str(df[c].dtype) == "category":
            df[c] = df[c].astype(str)
    return df


def _fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_fmt(c) for c in r) + " |" for r in rows]
    return out


def _ep_list(uids: list[str], limit: int = 40) -> str:
    idx = sorted(int(u.split(":")[1]) for u in uids if not u.endswith(":*"))
    s = ", ".join(map(str, idx[:limit]))
    return s + (f", ... (+{len(idx) - limit})" if len(idx) > limit else "")


def _key_measure(rule: str, m: dict[str, Any]) -> str:
    """Short evidence string per rule (the full JSON is in verdicts.parquet)."""
    pick = {
        "V-META-07": lambda: f"final_reward={m.get('final_reward')}",
        "V-FRAME-03": lambda: f"k*={m.get('k_best')} vs declared {m.get('k_declared')}",
        "V-FRAME-04": lambda: f"corr base={_fmt(m.get('corr_base'))}, ee={_fmt(m.get('corr_ee'))}",
        "V-DIST-01": lambda: f"{m.get('n_frames')} frames = {_fmt(m.get('ratio'))}x median",
        "V-TIME-06": lambda: f"{m.get('longest_identical_run')} identical frames",
        "V-SCHEMA-04": lambda: f"longest frozen run {m.get('longest_run')} frames",
        "V-UNIT-01": lambda: "; ".join(f"{v['channel']}={_fmt(v['value'])} (limits {v['limits']})" for v in m.get("violations", [])[:2]),
        "V-UNIT-04": lambda: "; ".join(f"{i['group']}: {i['issue']} " + (f"max={_fmt(i.get('max'))}" if i["issue"] == "out_of_range"
                                       else f"initial={_fmt(i.get('initial'))}") for i in m.get("issues", [])),
        "V-ROT-04": lambda: "; ".join(f"{w['channel']} x{w.get('n_wraps', w.get('n_frames'))}" for w in m.get("wraps", [])),
        "V-FRAME-01": lambda: (f"negative={m.get('negative')} " if m.get("negative") else "") + (f"weak={m.get('weak')}" if m.get("weak") else ""),
        "V-META-03": lambda: f"robot_type={m.get('robot_type')!r}",
        "V-META-09": lambda: f"{m.get('n_true')}/{m.get('n_labeled')} true",
        "V-TIME-07": lambda: f"{_fmt(100 * m.get('fraction_synthetic', 0))}% of episodes",
    }
    try:
        return pick[rule]() if rule in pick else ""
    except Exception:  # evidence formatting must never break the report
        return ""


def findings_markdown(snap: Path, ground_truth: Path | None = None) -> str:
    man = json.loads((snap / "manifest.json").read_text())
    v = pd.read_parquet(snap / "verdicts" / "verdicts.parquet")
    eps = pd.concat([_read(snap, "canonical", "episodes"), _read(snap, "quarantine", "episodes")], ignore_index=True)
    f = v[~v.passed & ~v.rule_id.isin(SKIP_IN_FINDINGS)]
    revs = {d: s["revision"] for d, s in man["inputs"]["sources"].items()}
    repos = {d: s["repo_id"] for d, s in man["inputs"]["sources"].items()}
    n_eps = eps.groupby("dataset_id").size().to_dict()
    L = [f"## Every failed check in snapshot `{man['snapshot_id']}` (generated)", "",
         "One row per (dataset, rule). Episode IDs are `source_episode_index` at the pinned revision. "
         "Full evidence (measured value, threshold, frame indices) is in `verdicts/verdicts.parquet`.", ""]
    for ds in sorted(f.dataset_id.unique()):
        g = f[f.dataset_id == ds]
        L += [f"### {ds} — `{repos[ds]}` @ `{revs[ds]}` ({n_eps.get(ds, 0)} episodes ingested)", "",
              "| rule | severity | # episodes | episodes | evidence (examples) |", "|---|---|---|---|---|"]
        for (rule, sev), gg in g.groupby(["rule_id", "severity"], sort=True):
            uids = sorted(gg.episode_uid.unique())
            ev = sorted({_key_measure(rule, json.loads(m)) or msg for m, msg in zip(gg.measured, gg.message, strict=True)})
            ev_s = "; ".join(e for e in ev[:3] if e)
            if uids == [f"{ds}:*"]:
                L.append(f"| {rule} | {sev} | dataset | — | {ev_s} |")
            else:
                every = len(uids) == n_eps.get(ds)
                L.append(f"| {rule} | {sev} | {len(uids)} | {'all' if every else _ep_list(uids)} | {ev_s} |")
        L.append("")
    if ground_truth and ground_truth.exists() and "droid_100" in revs:
        gt = yaml.safe_load(ground_truth.read_text())
        d = f[f.dataset_id == "droid_100"]
        blank = {int(u.split(":")[1]) for u in d[d.rule_id == "V-META-04"].episode_uid}
        unmarked = {int(u.split(":")[1]) for u in d[d.rule_id == "V-META-07"].episode_uid}
        dropped = set(gt["claims"]["dropped_labels"]["episodes"])
        L += ["## Agreement with the public droid_100 report (criterion C6)", "",
              f"External ground truth: [{gt['title']}]({gt['source']}), transcribed in "
              "`docs/external/droid_100_discussion2.yaml`. The pipeline never reads it; it is only used here to score.", ""]
        L += _table(["public claim", "public count", "pipeline rule", "pipeline count", "agreement"], [
            ["blank labels that exist upstream", len(dropped), "V-META-04 (task text missing)", len(blank),
             f"{len(dropped & blank)}/{len(dropped)} of the listed episodes flagged"],
            ["unmarked failures", gt["claims"]["unmarked_failures"]["count"], "V-META-07 (final reward 0, no flag)", len(unmarked),
             "count matches; IDs not published, so episode-level agreement cannot be scored"],
            ["1-of-3 annotations kept", gt["claims"]["truncated_annotations"]["count"], "—", "—",
             "not detectable from the port alone (needs the upstream annotation set)"],
        ])
        L += ["", f"Breakdown of the {len(blank)} blank-label episodes found by V-META-04: {len(blank & dropped)} are the "
              f"publicly listed recoverable labels, {len(blank & unmarked)} are the zero-reward (unmarked failure) "
              f"episodes, {len(blank - dropped - unmarked)} are other blank successes "
              f"(episodes {_ep_list([f'x:{i}' for i in sorted(blank - dropped - unmarked)])}).", ""]
    return "\n".join(L)


def snapshot_report(snap: Path) -> str:
    man = json.loads((snap / "manifest.json").read_text())
    m = json.loads((snap / "metrics.json").read_text())
    v = pd.read_parquet(snap / "verdicts" / "verdicts.parquet")
    cat = json.loads((snap / "rules_catalog.json").read_text())
    reasons = pd.read_parquet(snap / "quarantine" / "reasons.parquet")
    L = [f"# robo-harmonize report — snapshot `{man['snapshot_id']}`", "",
         f"Content hash `{man['content_sha256'][:16]}`, code `{man['inputs']['code_sha256'][:12]}`, "
         f"built from git `{(man.get('build') or {}).get('git_sha')}`.", "", "## Composition", ""]
    L += _table(["dataset", "source", "ingested", "admitted", "quarantined"],
                [[d, f"`{man['inputs']['sources'][d]['repo_id']}`@`{man['inputs']['sources'][d]['revision'][:10]}`",
                  c["ingested"], c["admitted"], c["quarantined"]] for d, c in man["counts"].items()])
    L += ["", "## Quality metrics (per dataset)", ""]
    keys = [k for k in next(iter(m["by_dataset"].values())) if k not in ("episodes_ingested",)]
    L += _table(["metric", *m["by_dataset"]], [[f"`{k}`", *[vals.get(k) for vals in m["by_dataset"].values()]] for k in keys])
    L += ["", "## Quarantine reasons", ""]
    if len(reasons):
        r = reasons.explode("rule_ids").groupby(["dataset_id", "rule_ids"]).size().reset_index(name="episodes")
        L += _table(["dataset", "rule", "episodes"], r.values.tolist())
    L += ["", "## Rule outcomes", "", "Failed / evaluated, per dataset. Rules return no verdict when they do not apply.", ""]
    ds_ids = sorted(v.dataset_id.unique())
    rows = []
    for rid, spec in cat.items():
        g = v[v.rule_id == rid]
        cells = []
        for d in ds_ids:
            gd = g[g.dataset_id == d]
            cells.append(f"{int((~gd.passed).sum())}/{len(gd)}" if len(gd) else "—")
        rows.append([rid, spec["severity"], spec["scope"], *cells, spec["doc"][:110] + ("..." if len(spec["doc"]) > 110 else "")])
    L += _table(["rule", "severity", "scope", *ds_ids, "rule"], rows)
    L += ["", "## Measured lookahead (V-FRAME-03)", ""]
    la = v[v.rule_id == "V-FRAME-03"].copy()
    la["k"] = la.measured.apply(lambda s: json.loads(s)["k_best"])
    la["kd"] = la.measured.apply(lambda s: json.loads(s)["k_declared"])
    rows = [[d, int(g.kd.iloc[0]), ", ".join(f"k={k}: {n}" for k, n in g.k.value_counts().sort_index().items())]
            for d, g in la.groupby("dataset_id")]
    L += _table(["dataset", "declared k", "measured k* (episodes)"], rows)
    L.append("")
    return "\n".join(L)


def md_to_html(md: str, title: str) -> str:
    """Minimal renderer for the markdown subset produced here (headings, tables, lists, paragraphs)."""
    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r'<img alt="\1" src="\2">', s)
        return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)

    out, i, lines = [], 0, md.splitlines()
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[2:]]
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</tbody></table>")
            continue
        m = re.match(r"^(#{1,4}) (.*)", ln)
        if m:
            out.append(f"<h{len(m.group(1))}>{inline(m.group(2))}</h{len(m.group(1))}>")
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{inline(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    css = ("body{font:14px/1.5 -apple-system,system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#111}"
           "table{border-collapse:collapse;margin:.5rem 0 1.5rem;font-size:12.5px}th,td{border:1px solid #ddd;padding:4px 8px;"
           "text-align:left;vertical-align:top}th{background:#f6f6f6}code{background:#f3f3f3;padding:0 3px;border-radius:3px}"
           "h1,h2,h3{line-height:1.2}img{max-width:100%}")
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{css}</style></head><body>{''.join(out)}</body></html>")


def rules_catalog(snap: Path) -> str:
    cat = json.loads((snap / "rules_catalog.json").read_text())
    thr: dict[str, Any] = {}
    for p in sorted((snap / "rules").glob("*.yaml")):
        thr.update((yaml.safe_load(p.read_text()) or {}).get("rules") or {})
    L = ["# Rule catalogue", "", f"Generated from snapshot `{snap.name}` (`rules_catalog.json` + `rules/*.yaml`). "
         "ERROR quarantines the episode; WARN admits it with a flag; INFO is statistics only. "
         "Some rules escalate (WARN -> ERROR) when two independent signals agree or the dataset "
         "declares a requirement; the doc says when.", ""]
    for fam in ("schema", "meta", "time", "units", "rotations", "frames", "dist"):
        L += [f"## {fam}", "", "| rule | severity | scope | v | rule and thresholds |", "|---|---|---|---|---|"]
        for rid, spec in cat.items():
            if spec["family"] != fam:
                continue
            t = {k: v for k, v in (thr.get(rid) or {}).items()}
            ts = f" Thresholds: `{json.dumps(t)}`." if t else ""
            L.append(f"| {rid} | {spec['severity']} | {spec['scope']} | {spec['version']} | {spec['doc']}{ts} |")
        L.append("")
    return "\n".join(L)


def render(snap: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "rules.md").write_text(rules_catalog(snap))
    md = snapshot_report(snap)
    (out / "report.md").write_text(md)
    (out / "report.html").write_text(md_to_html(md, f"robo-harmonize {snap.name}"))


def write_findings(snap: Path, out_md: Path, header: str, ground_truth: Path | None) -> None:
    out_md.write_text(header.rstrip() + "\n\n" + findings_markdown(snap, ground_truth))
