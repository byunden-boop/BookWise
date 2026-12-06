"""Download the Goodbooks-10k dataset into data/raw/."""
from pathlib import Path

import requests

BASE = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
FILES = ["books.csv", "ratings.csv", "book_tags.csv", "tags.csv", "to_read.csv"]
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = OUT / name
        if target.exists() and target.stat().st_size > 0:
            print(f"skip {name} (exists)")
            continue
        print(f"downloading {name} ...")
        with requests.get(BASE + name, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(target, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        print(f"  saved {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
