"""Download Nutrition5k overhead images from the dataset's public bucket.

Default: the RGB photo + raw depth image for every dish in the paper's depth
split (about 3,265 dishes, 1.8 GB). With --cafe2: the RGB photo of every dish
from the second cafeteria, which is in none of the paper's splits and is used
here only as an out-of-distribution test.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage: python src/download.py [--cafe2]
"""
import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from data import RAW, image_path

URL = ("https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
       "/imagery/realsense_overhead/{}/{}")


def fetch(dish, names=("rgb.png", "depth_raw.png")):
    """Fetch the images for one dish; return the dish id if any failed."""
    image_path(dish).parent.mkdir(parents=True, exist_ok=True)
    bad = None
    for name in names:
        out = image_path(dish, name)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--cafe2", action="store_true")
    args = ap.parse_args()
    if args.cafe2:
        rows = (RAW / "metadata" / "dish_metadata_cafe2.csv").read_text().splitlines()
        ids = [r.split(",")[0] for r in rows]
        job = partial(fetch, names=("rgb.png",))
    else:
        ids = (RAW / "all_depth_ids.txt").read_text().split()
        job = fetch
    with ThreadPoolExecutor(32) as ex:
        failed = {b for b in ex.map(job, ids) if b}
    print("dishes", len(ids), "failed", len(failed), sorted(failed)[:10])
    if args.cafe2:
        (RAW / "cafe2_ids.txt").write_text("\n".join(i for i in ids if i not in failed) + "\n")


if __name__ == "__main__":
    main()
