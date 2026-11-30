#!/usr/bin/env python3
"""
compare_experiments.py
-----------------------
Compara métricas e metadados de múltiplos experimentos UniTR.

Uso:
    # Listar todos os runs de um modelo:
    python tools/compare_experiments.py output/custom_models/bev_record_unitr/

    # Comparar experimentos específicos:
    python tools/compare_experiments.py \\
        output/custom_models/bev_record_unitr/finetune_v1 \\
        output/custom_models/bev_record_unitr/finetune_v2

    # Saída em CSV:
    python tools/compare_experiments.py output/custom_models/bev_record_unitr/ --csv

    # Suporta caminhos antigos (output/cfgs/...):
    python tools/compare_experiments.py output/cfgs/custom_models/bev_record_unitr/
"""

import argparse
import sys
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    print("[ERRO] pandas não encontrado. Instale com: pip install pandas")
    sys.exit(1)

try:
    import yaml
except ImportError:
    yaml = None


# ---------------------------------------------------------------------------
# Carregamento de dados por experimento
# ---------------------------------------------------------------------------

def _load_meta(exp_dir: Path) -> dict:
    """Lê experiment_meta.yaml se existir."""
    if yaml is None:
        return {}
    meta_file = exp_dir / "experiment_meta.yaml"
    if not meta_file.exists():
        return {}
    try:
        with open(meta_file, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _load_loss_csv(exp_dir: Path) -> dict:
    """Lê loss_history.csv e extrai métricas da última época."""
    csv_file = exp_dir / "loss_history.csv"
    if not csv_file.exists():
        return {}
    try:
        df = pd.read_csv(csv_file)
        if df.empty:
            return {}
        last = df.iloc[-1]
        result = {}
        for col in df.columns:
            val = last[col]
            try:
                result[col] = round(float(val), 4)
            except (ValueError, TypeError):
                result[col] = val
        return result
    except Exception:
        return {}


def _count_checkpoints(exp_dir: Path) -> int:
    ckpt_dir = exp_dir / "ckpt"
    if not ckpt_dir.exists():
        return 0
    return len(list(ckpt_dir.glob("*.pth")))


def load_experiment(exp_dir: Path) -> dict:
    """Agrega todos os dados de um experimento em um dict plano."""
    row = {"name": exp_dir.name, "path": str(exp_dir)}

    meta = _load_meta(exp_dir)
    if meta:
        exp = meta.get("experiment", {})
        train = meta.get("training", {})
        env = meta.get("environment", {})
        git = env.get("git", {})

        row["started_at"] = exp.get("started_at", "")
        row["model"] = exp.get("model_name", "")
        row["cfg_file"] = exp.get("cfg_file", "")
        row["epochs_cfg"] = train.get("epochs", "")
        row["batch_size"] = train.get("batch_size", "")
        row["lr"] = train.get("lr", "")
        row["pretrained"] = Path(train.get("pretrained_model") or "").name or ""
        row["resume"] = Path(train.get("resume_ckpt") or "").name or ""
        row["hostname"] = env.get("hostname", "")
        row["git_hash"] = git.get("hash", "")
        row["git_branch"] = git.get("branch", "")
        row["git_dirty"] = git.get("dirty", "")

    loss = _load_loss_csv(exp_dir)
    if loss:
        row["epoch_final"] = int(loss.get("epoch", 0))
        for key in ["loss", "loss_heatmap", "loss_bbox", "loss_iou", "loss_iou_reg"]:
            if key in loss:
                row[key] = loss[key]

    row["checkpoints"] = _count_checkpoints(exp_dir)

    return row


# ---------------------------------------------------------------------------
# Descoberta de experimentos
# ---------------------------------------------------------------------------

def discover_experiments(paths: list[str]) -> list[dict]:
    rows = []
    for arg in paths:
        p = Path(arg)
        if not p.exists():
            print(f"[AVISO] Não encontrado: {p}", file=sys.stderr)
            continue

        # Verifica se o caminho é diretamente um experimento ou um diretório pai
        is_experiment = (
            (p / "loss_history.csv").exists()
            or (p / "experiment_meta.yaml").exists()
            or (p / "ckpt").exists()
        )

        if is_experiment:
            rows.append(load_experiment(p))
        else:
            # Lista filhos que parecem experimentos
            children = sorted(
                [c for c in p.iterdir() if c.is_dir()],
                key=lambda c: c.stat().st_mtime
            )
            if not children:
                print(f"[AVISO] Nenhum experimento encontrado em: {p}", file=sys.stderr)
                continue
            for child in children:
                rows.append(load_experiment(child))

    return rows


# ---------------------------------------------------------------------------
# Exibição
# ---------------------------------------------------------------------------

DISPLAY_COLS_ORDERED = [
    "name", "started_at", "model", "epochs_cfg", "epoch_final",
    "loss", "loss_heatmap", "loss_bbox", "loss_iou",
    "batch_size", "lr", "pretrained", "resume",
    "checkpoints", "git_hash", "git_branch", "hostname",
]


def print_table(rows: list[dict], csv_mode: bool = False):
    if not rows:
        print("Nenhum experimento encontrado.")
        return

    df = pd.DataFrame(rows)

    # Ordena colunas: primeiro as conhecidas, depois o resto
    existing_ordered = [c for c in DISPLAY_COLS_ORDERED if c in df.columns]
    extra_cols = [c for c in df.columns if c not in DISPLAY_COLS_ORDERED and c != "path"]
    cols = existing_ordered + extra_cols
    df = df[cols]

    if csv_mode:
        print(df.to_csv(index=False))
    else:
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 200)
        pd.set_option("display.max_colwidth", 40)
        print(df.to_string(index=False))
        print(f"\n{len(rows)} experimento(s) encontrado(s).")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compara experimentos UniTR — lê loss_history.csv e experiment_meta.yaml",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Diretório de experimento ou diretório pai contendo múltiplos experimentos",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Imprime saída em formato CSV (útil para redirecionar para arquivo)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rows = discover_experiments(args.paths)
    print_table(rows, csv_mode=args.csv)


if __name__ == "__main__":
    main()
