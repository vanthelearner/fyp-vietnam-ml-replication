from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "private_archive_manifest/private_handover_manifest.csv"
PRIVATE_ROOTS = [
    ROOT / "data/raw/ml_ready",
    ROOT / "data/reference",
    ROOT / "data/processed/vietnam/macro_2008_2024_vn1y",
    ROOT / "outputs/vietnam/macro_2008_2024_vn1y",
    ROOT / "outputs/benchmarks/vn30_sp500_2016_2024",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def category_for(path: Path) -> str:
    rel = path.relative_to(ROOT)
    if rel.parts[:3] == ("data", "raw", "ml_ready"):
        return "raw_input"
    if rel.parts[:2] == ("data", "reference"):
        return "reference_input"
    if rel.parts[:2] == ("data", "processed"):
        return "processed_panel"
    if rel.parts[:3] == ("outputs", "vietnam", "macro_2008_2024_vn1y"):
        return "full_model_output"
    if rel.parts[:2] == ("outputs", "benchmarks"):
        return "benchmark_output"
    return "other"


def main() -> None:
    rows = []
    for root in PRIVATE_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.name == ".gitkeep":
                continue
            rows.append(
                {
                    "relative_path": str(path.relative_to(ROOT)),
                    "category": category_for(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "git_status": "ignored_private_file",
                }
            )

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["relative_path", "category", "size_bytes", "sha256", "git_status"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} private-file manifest rows to {MANIFEST_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
