import csv
from pathlib import Path


def save_epoch_history_csv(epoch_history, csv_path):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not epoch_history:
        return None

    fieldnames = []
    for item in epoch_history:
        for key in item.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in epoch_history:
            writer.writerow(item)
    return csv_path


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def plot_epoch_losses(csv_path, output_png_path, keys=None):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None, "matplotlib not available"

    csv_path = Path(csv_path)
    output_png_path = Path(output_png_path)
    if not csv_path.exists():
        return None, f"csv not found: {csv_path}"

    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if len(rows) == 0:
        return None, "empty csv"

    epochs = [_safe_float(r.get("epoch")) for r in rows]
    if any(e is None for e in epochs):
        epochs = list(range(1, len(rows) + 1))

    if keys is None or len(keys) == 0:
        keys = [k for k in rows[0].keys() if k.startswith("loss")]
        if "loss" in rows[0].keys() and "loss" not in keys:
            keys = ["loss"] + keys

    if len(keys) == 0:
        return None, "no loss keys found"

    plt.figure(figsize=(10, 6))
    has_any_series = False
    for key in keys:
        vals = [_safe_float(r.get(key)) for r in rows]
        if all(v is None for v in vals):
            continue
        vals = [float("nan") if v is None else v for v in vals]
        plt.plot(epochs, vals, marker="o", linewidth=1.5, label=key)
        has_any_series = True

    if not has_any_series:
        plt.close()
        return None, "no plottable series"

    plt.title("Training Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(loc="best")
    plt.tight_layout()
    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png_path, dpi=150)
    plt.close()
    return output_png_path, None
