import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def resize_one(src: Path, dst_dir: Path, size: int):
    out = dst_dir / src.name
    if out.exists():
        return
    img = Image.open(src).convert("L")
    img.resize((size, size), Image.BILINEAR).save(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", default="data/images_512")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.src).glob("*.png"))
    with ThreadPoolExecutor(args.workers) as ex:
        list(tqdm(ex.map(lambda f: resize_one(f, dst, args.size), files), total=len(files)))
    print(f"Done: {len(files)} images -> {dst}")


if __name__ == "__main__":
    main()
