"""`rh` command line interface."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="robo-harmonize: canonicalise, validate and release robot datasets.")


@app.command()
def fetch(config: Path = typer.Option(..., "--config", "-c"),
          update_lock: bool = typer.Option(False, help="Rewrite lock entries instead of verifying them.")) -> None:
    """Download every source at its pinned revision and write / verify sources.lock.yaml."""
    from rh.config import dump_lock, load_build_config, load_lock
    from rh.fetch import LockMismatch, fetch_dataset, lock_local

    cfg = load_build_config(config)
    lock = load_lock(cfg.lock_file)
    for ds in cfg.datasets:
        new = lock_local(cfg, ds) if ds.local_root else fetch_dataset(cfg, ds)
        old = lock.get(ds.dataset_id)
        if old is not None and not update_lock and old != new:
            raise LockMismatch(f"{ds.dataset_id}: downloaded files differ from {cfg.lock_file}; "
                               "pass --update-lock to accept the new revision deliberately")
        lock[ds.dataset_id] = new
        typer.echo(f"{ds.dataset_id}: {len(new.files)} files locked, {len(new.missing_files)} missing")
    dump_lock(cfg.lock_file, lock)


@app.command()
def build(config: Path = typer.Option(..., "--config", "-c")) -> None:
    """Verify sources, adapt, validate, route and write an immutable snapshot."""
    from rh.pipeline import build as run

    typer.echo(run(config))


@app.command()
def release(snapshot_id: str, tag: str = typer.Option(..., "--tag"),
            policy: Path = typer.Option(Path("configs/release_policy.yaml"), "--policy"),
            snapshots_dir: Path = typer.Option(Path("snapshots")),
            releases_dir: Path = typer.Option(Path("releases"))) -> None:
    """Independent release gate: re-read from disk, re-hash, recompute in SQL, apply policy."""
    from rh.gate import run_gate

    ok = run_gate(snapshots_dir / snapshot_id, tag, policy, releases_dir)
    raise typer.Exit(0 if ok else 1)


@app.command()
def report(snapshot_id: str, out: Path = typer.Option(Path("docs/report"), "--out"),
           snapshots_dir: Path = typer.Option(Path("snapshots"))) -> None:
    """Render report.md + report.html for a snapshot."""
    from rh.report.render import render

    render(snapshots_dir / snapshot_id, out)
    typer.echo(f"wrote {out}/report.md and {out}/report.html")


@app.command()
def evaluate(snapshot_id: str, out: Path = typer.Option(Path("docs/validator_eval"), "--out"),
             split: str = typer.Option("test", help="dev | test | both"),
             snapshots_dir: Path = typer.Option(Path("snapshots"))) -> None:
    """Corruption-injection evaluation of the validators on clean episodes of a snapshot."""
    from inject.evaluate import run

    run(snapshots_dir / snapshot_id, out, split)


if __name__ == "__main__":
    app()
