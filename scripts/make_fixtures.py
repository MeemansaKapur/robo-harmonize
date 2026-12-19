"""Slice 2 episodes of each pinned dataset into tests/fixtures/ (same on-disk layout).

Run once after `rh fetch`; the output is committed so tests never touch the network.
Videos are not copied (size); fixture builds use `video_probe: none`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

RAW = Path("data/raw")
OUT = Path("tests/fixtures/datasets")
PICK = {  # dataset dir -> (revision, episodes); DROID 5 has no task text and final reward 0
    "lerobot__pusht": ("7628202a2180972f291ba1bc6723834921e72c19", [0, 1]),
    "lerobot__aloha_sim_transfer_cube_human": ("6a43d500f101255823a9d2b9dc244eeb01a2cd31", [0, 1]),
    "lerobot__droid_100": ("87301a2d2e99340e2010c9ef0f1d8e780b08aaf9", [0, 5]),
    "IPEC-COMMUNITY__bridge_orig_lerobot": ("0e9d76d07e9df3ea3eba257b2520d4913833fad2", None),
}


def take(table: pa.Table, eps: list[int]) -> pa.Table:
    return table.filter(pc.is_in(table.column("episode_index"), pa.array(eps, table.schema.field("episode_index").type)))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for name, (rev, eps) in PICK.items():
        src, dst = RAW / name / rev, OUT / name
        (dst / "meta").mkdir(parents=True)
        info = json.loads((src / "meta/info.json").read_text())
        for f in ("info.json", "stats.json"):
            shutil.copy(src / "meta" / f, dst / "meta" / f)
        if info["codebase_version"].startswith("v3"):
            shutil.copy(src / "meta/tasks.parquet", dst / "meta/tasks.parquet")
            for p in sorted((src / "meta/episodes").rglob("*.parquet")):
                t = take(pq.read_table(p), eps)
                if t.num_rows:
                    out = dst / p.relative_to(src)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(t, out)
            for p in sorted((src / "data").rglob("*.parquet")):
                t = take(pq.read_table(p), eps)
                if t.num_rows:
                    out = dst / p.relative_to(src)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(t, out)
        else:
            lines = (src / "meta/episodes.jsonl").read_text().splitlines()
            have = sorted(int(p.stem.split("_")[1]) for p in (src / "data").rglob("*.parquet"))[:2]
            keep = [ln for ln in lines if json.loads(ln)["episode_index"] in have]
            (dst / "meta/episodes.jsonl").write_text("\n".join(keep) + "\n")
            tasks = {t for ln in keep for t in json.loads(ln)["tasks"]}
            tl = [ln for ln in (src / "meta/tasks.jsonl").read_text().splitlines() if json.loads(ln)["task"] in tasks]
            (dst / "meta/tasks.jsonl").write_text("\n".join(tl) + "\n")
            cs = info["chunks_size"]
            for e in have:
                rel = info["data_path"].format(episode_chunk=e // cs, episode_index=e)
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src / rel, dst / rel)
        print(name, "->", dst)


if __name__ == "__main__":
    main()
