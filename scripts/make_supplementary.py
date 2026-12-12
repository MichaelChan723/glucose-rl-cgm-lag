"""Build the supplementary zip for submission (and, optionally, a separate zip of trained models).

    python scripts/make_supplementary.py --name FirstName_LastName [--models]

Outputs: submission/<name>_supplementary.zip and, with --models, submission/trained_models.zip
(for a GitHub release; the coursework brief asks for checkpoints to be linked, not included).
Paper files, checkpoints, TensorBoard logs and caches are never added to the supplementary zip.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["README.md", "THIRD_PARTY_LICENSES.md", "requirements.txt", "pyproject.toml", ".gitignore"]
DIRS = ["src", "configs", "scripts", "tests", "results/raw", "results/processed", "results/figures",
        "results/logs", "figures"]
SKIP_PARTS = {"__pycache__", "tb", "paper", ".pytest_cache"}


def wanted(p: Path) -> bool:
    parts = p.relative_to(ROOT).parts
    return (p.is_file() and p.name != "model.zip" and p.suffix != ".pyc"
            and not SKIP_PARTS & set(parts) and not any(x.endswith(".egg-info") for x in parts))


def write(dest: Path, files: list[Path], top: str) -> None:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            z.write(f, (f"{top}/" if top else "") + f.relative_to(ROOT).as_posix())
    print(f"{dest.relative_to(ROOT)}: {len(files)} files, {dest.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="FirstName_LastName")
    ap.add_argument("--models", action="store_true", help="also zip the trained models")
    a = ap.parse_args()
    out = ROOT / "submission"
    out.mkdir(exist_ok=True)
    files = [ROOT / f for f in FILES]
    files += sorted(p for d in DIRS for p in (ROOT / d).rglob("*") if wanted(p))
    write(out / f"{a.name}_supplementary.zip", files, f"{a.name}_supplementary")
    if a.models:
        write(out / "trained_models.zip", sorted((ROOT / "results/raw").rglob("model.zip")), "")
    if "TODO" in (ROOT / "README.md").read_text(encoding="utf-8"):
        print("WARNING: README.md still contains TODO placeholders; fill them in and rebuild.")


if __name__ == "__main__":
    main()
