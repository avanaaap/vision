import glob
import os
import matplotlib.pyplot as plt
from PIL import Image


def locate_nih_image(fname: str) -> str:
  for search_dir in ("data/nih_images", "data/sample"):
    matches = glob.glob(os.path.join(search_dir, "**", fname), recursive=True)
    if matches:
      return matches[0]
  raise FileNotFoundError(
      f"Could not find {fname} under data/nih_images or data/sample"
  )


def main():
  # Representative error cases identified from Strong Seed 42 NIH test predictions
  cases = [
      (
          "00025997_004.png",
          (
              "False Positive: Pleural Effusion\nTrue: Negative [0,0,0] | Pred:"
              " 0.99 -> 1.00"
          ),
      ),
      (
          "00012045_032.png",
          (
              "False Negative: Pneumothorax\nTrue: Pneumothorax [0,0,1] | Pred:"
              " 0.02 -> 0.05"
          ),
      ),
      (
          "00010568_002.png",
          (
              "False Negative: Co-occurring Case\nTrue: Effusion + Pneumo"
              " [0,1,1] | Pred: 0.04 -> 0.06"
          ),
      ),
  ]

  out_dir = "results/runs/figs"
  os.makedirs(out_dir, exist_ok=True)
  fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), dpi=200)

  for ax, (fname, title) in zip(axes, cases):
    img = Image.open(locate_nih_image(fname)).convert("L")
    ax.imshow(img, cmap="gray")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.axis("off")

  plt.tight_layout()
  panel_path = os.path.join(out_dir, "errors.png")
  plt.savefig(panel_path, dpi=200, bbox_inches="tight")
  plt.close(fig)
  print(f"Saved error panel to: {panel_path}")


if __name__ == "__main__":
  main()