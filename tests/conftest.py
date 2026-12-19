from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "datasets"

DATASETS = [
    dict(dataset_id="pusht", repo_id="lerobot/pusht", revision="7628202a2180972f291ba1bc6723834921e72c19",
         adapter="lerobot_v3", embodiment="pusht_planar", is_sim=True, success_source="next.success_any",
         local_root=str(FIX / "lerobot__pusht")),
    dict(dataset_id="aloha_transfer_cube", repo_id="lerobot/aloha_sim_transfer_cube_human",
         revision="6a43d500f101255823a9d2b9dc244eeb01a2cd31", adapter="lerobot_v3",
         embodiment="aloha_vx300s_bimanual", is_sim=True, local_root=str(FIX / "lerobot__aloha_sim_transfer_cube_human")),
    dict(dataset_id="droid_100", repo_id="lerobot/droid_100", revision="87301a2d2e99340e2010c9ef0f1d8e780b08aaf9",
         adapter="lerobot_v3", embodiment="franka_droid", is_sim=False, language="required",
         local_root=str(FIX / "lerobot__droid_100")),
    dict(dataset_id="bridge_orig", repo_id="IPEC-COMMUNITY/bridge_orig_lerobot",
         revision="0e9d76d07e9df3ea3eba257b2520d4913833fad2", adapter="lerobot_v2", embodiment="widowx_bridge",
         is_sim=False, language="required", local_root=str(FIX / "IPEC-COMMUNITY__bridge_orig_lerobot")),
]

LENIENT_POLICY = {"version": 1, "defaults": {"admit_rate": {"min": 0.0}}, "overrides": {}}


def write_config(tmp: Path) -> Path:
    from rh.config import dump_lock, load_build_config
    from rh.fetch import lock_local

    tmp.mkdir(parents=True, exist_ok=True)
    cfg = {
        "name": "fixtures",
        "data_dir": str(tmp / "data"),
        "snapshots_dir": str(tmp / "snapshots"),
        "registry_dir": str(ROOT / "registry" / "embodiments"),
        "rules_dir": str(ROOT / "rules"),
        "lock_file": str(tmp / "sources.lock.yaml"),
        "policy_file": str(tmp / "policy.yaml"),
        "datasets": [dict(d, video_probe="none") for d in DATASETS],
    }
    path = tmp / "build.yaml"
    path.write_text(yaml.safe_dump(cfg))
    bc = load_build_config(path)
    dump_lock(bc.lock_file, {d.dataset_id: lock_local(bc, d) for d in bc.datasets})
    (tmp / "policy.yaml").write_text(yaml.safe_dump(LENIENT_POLICY))
    return path


@pytest.fixture
def fixture_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(ROOT)
    return write_config(tmp_path)
