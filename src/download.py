"""Download the Nutrition5k overhead RGB + raw depth image for every dish in
the paper's depth split (about 3,265 dishes).

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the author. See ATTRIBUTION.md.

Usage: python src/download.py
"""
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
URL = ("https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
       "/imagery/realsense_overhead/{}/{}")


def fetch(dish):
    """Fetch both images for one dish; return the dish id if either failed."""
    d = RAW / "imagery" / dish
    d.mkdir(parents=True, exist_ok=True)
    bad = None
    for name in ("rgb.png", "depth_raw.png"):
        out = d / name
        if out.exists() and out.stat().st_size > 0:
            continue
        for _ in range(3):
            try:
                urllib.request.urlretrieve(URL.format(dish, name), out)
                break
            except Exception:
                out.unlink(missing_ok=True)
        else:
            bad = dish
    return bad


def main():
    ids = (RAW / "all_depth_ids.txt").read_text().split()
    with ThreadPoolExecutor(32) as ex:
        failed = [b for b in ex.map(fetch, ids) if b]
    print("dishes", len(ids), "failed", len(failed), failed[:10])
    (RAW / "download.done").write_text("DONE\n")


if __name__ == "__main__":
    main()
