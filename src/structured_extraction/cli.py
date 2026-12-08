"""sx: data stats, baseline + training + evaluation runs, model card, publishing and the demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from .config import Config, load_config


def run_dir_for(cfg: Config, runs: Path) -> Path:
    """One directory per config (name + hash): re-running resumes it, a changed config gets a new one."""
    d = runs / f"{cfg.name}-{cfg.config_hash()}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False))
    return d


def cmd_validate(args) -> int:  # type: ignore[no-untyped-def]
    cfg = load_config(args.config)
    print(f"{args.config}: ok  config_hash={cfg.config_hash()}")
    return 0


def cmd_stats(args) -> int:  # type: ignore[no-untyped-def]  # pragma: no cover - needs the dataset
    from .data import load_examples

    cfg = load_config(args.config)
    ex = load_examples("test", cfg.data.n_test, cfg.data.seed, cfg.data.revision)
    ents = [(t, s, e.text) for e in ex for t, v in e.entities.by_type().items() for s in v]
    print(f"{len(ex)} examples, {len(ents)} entities, {sum(s in text for _, s, text in ents) / len(ents):.4f} verbatim")
    return 0


def cmd_run(args) -> int:  # type: ignore[no-untyped-def]  # pragma: no cover - needs a GPU
    from .data import load_examples
    from .evaluate import evaluate_model

    cfg = load_config(args.config)
    d = run_dir_for(cfg, Path(args.runs_dir))
    print(f"[sx] run dir {d}")
    test = load_examples("test", cfg.data.n_test, cfg.data.seed, cfg.data.revision)
    results = json.loads((d / "results.json").read_text()) if (d / "results.json").exists() else {"models": {}}
    stages = args.stages.split(",")
    if "baseline" in stages and "base" not in results["models"]:
        print("[sx] baseline (zero-shot) evaluation", flush=True)
        evaluate_model(cfg, "base", cfg.train.base_model, cfg.train.base_model_revision, test, d)
    adapter = d / "adapter"
    if "train" in stages and not (adapter / "adapter_config.json").exists():
        from .train import train

        print("[sx] training", flush=True)
        train_set = load_examples("train", cfg.data.n_train, cfg.data.seed, cfg.data.revision)
        val_set = load_examples("validation", cfg.data.n_val, cfg.data.seed, cfg.data.revision)
        train(cfg, train_set, val_set, d)
    results = json.loads((d / "results.json").read_text()) if (d / "results.json").exists() else {"models": {}}
    if "finetuned" in stages and "finetuned" not in results["models"]:
        print("[sx] fine-tuned evaluation", flush=True)
        evaluate_model(cfg, "finetuned", str(adapter), None, test, d)
    return cmd_card(argparse.Namespace(run_dir=str(d), config=args.config))


def cmd_card(args) -> int:  # type: ignore[no-untyped-def]
    from .card import render_card

    d = Path(args.run_dir)
    cfg = load_config(args.config)
    results = json.loads((d / "results.json").read_text())
    if not {"base", "finetuned"} <= set(results["models"]):
        print("[sx] card needs both base and finetuned results", file=sys.stderr)
        return 0
    results["config_hash"] = cfg.config_hash()
    (d / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    summary_path = d / "train_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    (d / "MODEL_CARD.md").write_text(render_card(cfg, results, summary))
    for label, m in results["models"].items():
        mm = m["metrics"]
        print(
            f"[sx] {label}: micro F1 {mm['micro_f1']['value']}  exact {mm['exact_match']['value']}  "
            f"valid schema {mm['valid_schema']}"
        )
    return 0


def cmd_publish(args) -> int:  # type: ignore[no-untyped-def]  # pragma: no cover - uploads
    from huggingface_hub import HfApi

    d = Path(args.run_dir)
    cfg = load_config(args.config)
    api = HfApi()
    api.create_repo(cfg.publish.repo_id, exist_ok=True)
    api.upload_folder(folder_path=d / "adapter", repo_id=cfg.publish.repo_id, commit_message="Upload adapter")
    for name, target in [
        ("MODEL_CARD.md", "README.md"),
        ("results.json", "results.json"),
        ("train_summary.json", "train_summary.json"),
        ("config.yaml", "config.yaml"),
    ]:
        if (d / name).exists():
            api.upload_file(path_or_fileobj=d / name, path_in_repo=target, repo_id=cfg.publish.repo_id)
    print(f"https://huggingface.co/{cfg.publish.repo_id}")
    return 0


def cmd_demo(args) -> int:  # type: ignore[no-untyped-def]  # pragma: no cover - UI
    from .app import launch

    launch(args.model, share=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sx", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check a config")
    v.add_argument("config")
    v.set_defaults(fn=cmd_validate)
    s = sub.add_parser("stats", help="test-set statistics")
    s.add_argument("config")
    s.set_defaults(fn=cmd_stats)
    r = sub.add_parser("run", help="baseline evaluation, training, fine-tuned evaluation, model card (resumable)")
    r.add_argument("config")
    r.add_argument("--runs-dir", default="runs")
    r.add_argument("--stages", default="baseline,train,finetuned")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("card", help="render MODEL_CARD.md from a run's results")
    c.add_argument("run_dir")
    c.add_argument("--config", required=True)
    c.set_defaults(fn=cmd_card)
    u = sub.add_parser("publish", help="upload adapter, model card and results to the Hub")
    u.add_argument("run_dir")
    u.add_argument("--config", required=True)
    u.set_defaults(fn=cmd_publish)
    g = sub.add_parser("demo", help="Gradio demo")
    g.add_argument("--model", required=True, help="adapter directory or Hub repo id")
    g.set_defaults(fn=cmd_demo)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
