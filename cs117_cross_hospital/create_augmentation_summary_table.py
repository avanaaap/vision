import json
from pathlib import Path

RUNS_DIR = Path("results/runs")
SUMMARY_PATH = Path("results/augmentation_summary.json")
OUT_MD = Path("results/runs/figs/table1.md")

LEVELS = [("baseline", "Baseline"), ("mild", "Mild"), ("strong", "Strong")]
SEEDS = [42, 43, 44]
ADABN_MODES = [("off", "OFF"), ("on", "ON")]


def get_seed_nih_auroc(run_data: dict, adabn_key: str) -> float:
  # Handles either nested adabn keys or direct scores structure
  if adabn_key in run_data:
    return run_data[adabn_key]["nih_test"]["macro_auroc"]
  if f"adabn_{adabn_key}" in run_data:
    return run_data[f"adabn_{adabn_key}"]["nih_test"]["macro_auroc"]
  return run_data["scores"]["nih_test"]["macro_auroc"]


def main():
  with open(SUMMARY_PATH) as f:
    summary = json.load(f)

  rows = []
  for level_key, level_label in LEVELS:
    for adabn_key, adabn_label in ADABN_MODES:
      seed_vals = []
      for seed in SEEDS:
        run_path = RUNS_DIR / f"{level_key}_seed{seed}.json"
        with open(run_path) as rf:
          run_data = json.load(rf)
        val = get_seed_nih_auroc(run_data, adabn_key)
        seed_vals.append(f"{val:.3f}")

      agg = summary[f"{level_key}/adabn_{adabn_key}"]["nih_test_macro"]
      mean_std = f"{agg['mean']:.3f} ± {agg['std']:.3f}"
      rows.append([level_label, adabn_label, *seed_vals, mean_std])

  headers = [
      "NIH test AUROC",
      "AdaBN",
      "Seed 42",
      "Seed 43",
      "Seed 44",
      "Mean ± std",
  ]

  # Save Markdown
  md_lines = [
      "| " + " | ".join(headers) + " |",
      "| " + " | ".join([":---"] * 2 + [":---:"] * 4) + " |",
  ]
  for r in rows:
    md_lines.append("| " + " | ".join(r) + " |")
  OUT_MD.write_text("\n".join(md_lines) + "\n")

  print("\n".join(md_lines))


if __name__ == "__main__":
  main()