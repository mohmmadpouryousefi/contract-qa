"""Fetch the raw data into data/raw/ (gitignored). Free downloads, no API calls. Run from the project root.

- CUAD from the Hugging Face dataset theatticusproject/cuad, pinned to a revision: master_clauses.csv, the 200
  full-contract texts and the README with the official category descriptions -> data/raw/cuad/
- The extractor's data at the pinned commit (the same commit as the installed package): gold.jsonl and the v2
  run-1 extractions with their review flags -> data/raw/extractor/

Downloaded files are untrusted data: archives are extracted with tarfile's "data" filter, only named members.
"""

import argparse
import io
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

CUAD_REPO = "theatticusproject/cuad"
CUAD_REVISION = "a3c393f5d103fd0c516374e4fdff676c8176dcb1"  # dataset_info sha, last modified 2023-01-02
CUAD_PATTERNS = [
    "CUAD_v1/master_clauses.csv",
    "CUAD_v1/full_contract_txt/*",
    "CUAD_v1/CUAD v1 ReadMe _ Datasheet/CUAD_v1_README.txt",
]

EXTRACTOR_REPO = "mohmmadpouryousefi/contract_extractor"
EXTRACTOR_COMMIT = "c29bc49fd37c8d3e96d0896dccf1ee49d55d22d4"  # must equal the pin in pyproject.toml / uv.lock
EXTRACTOR_RUN = "gemini-3.5-flash-lite__v2"
# path inside the repo -> path under data/raw/extractor/
EXTRACTOR_PREFIXES = {
    "data/processed/gold.jsonl": "processed/gold.jsonl",
    f"data/runs/{EXTRACTOR_RUN}/": f"runs/{EXTRACTOR_RUN}/",
}


def fetch_cuad(out: Path) -> None:
    path = snapshot_download(repo_id=CUAD_REPO, repo_type="dataset", revision=CUAD_REVISION,
                             allow_patterns=CUAD_PATTERNS, local_dir=out)
    n = len(list((out / "CUAD_v1/full_contract_txt").rglob("*.txt")))
    print(f"CUAD -> {path} ({n} texts)")


def check_pin() -> None:
    lock = Path("uv.lock").read_text(encoding="utf-8")
    if f"#{EXTRACTOR_COMMIT}" not in lock:
        raise SystemExit(f"uv.lock does not pin contract-extractor at {EXTRACTOR_COMMIT}; update this script "
                         "together with the pin")


def fetch_extractor(out: Path) -> None:
    check_pin()
    url = f"https://codeload.github.com/{EXTRACTOR_REPO}/tar.gz/{EXTRACTOR_COMMIT}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = resp.read()
    n = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            inner = member.name.split("/", 1)[1] if "/" in member.name else ""  # drop "<repo>-<sha>/"
            for prefix, target in EXTRACTOR_PREFIXES.items():
                if inner == prefix or (prefix.endswith("/") and inner.startswith(prefix)):
                    member.name = target + inner[len(prefix):]
                    tar.extract(member, out, filter="data")
                    n += 1
    runs = len(list((out / "runs" / EXTRACTOR_RUN).glob("*.json")))
    print(f"extractor @ {EXTRACTOR_COMMIT[:7]} -> {out} ({n} files, {runs} extractions)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["cuad", "extractor"], help="fetch only one source")
    args = parser.parse_args()
    if args.only in (None, "cuad"):
        fetch_cuad(Path("data/raw/cuad"))
    if args.only in (None, "extractor"):
        fetch_extractor(Path("data/raw/extractor"))


if __name__ == "__main__":
    main()
