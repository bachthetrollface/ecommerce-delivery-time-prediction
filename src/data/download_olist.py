"""Download and verify the official Olist Brazilian E-Commerce dataset from Kaggle."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from src.config import get_settings
from src.data.olist_prep import REQUIRED_TABLES, validate_raw_tables

KAGGLE_DATASET_SLUG = "olistbr/brazilian-ecommerce"


def _all_required_files_exist(output_dir: Path) -> bool:
    return all((output_dir / fname).exists() for fname in REQUIRED_TABLES)


def _download_with_kagglehub(output_dir: Path) -> bool:
    try:
        import kagglehub  # type: ignore[import-not-found]
    except ImportError:
        return False

    print(f"Downloading '{KAGGLE_DATASET_SLUG}' via kagglehub...")
    cached_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    output_dir.mkdir(parents=True, exist_ok=True)
    for csv_file in cached_dir.glob("*.csv"):
        shutil.copy2(csv_file, output_dir / csv_file.name)
    return True


def _download_with_kaggle_cli(output_dir: Path) -> bool:
    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        return False

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading '{KAGGLE_DATASET_SLUG}' via Kaggle CLI...")
    cmd = [
        kaggle_exe,
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET_SLUG,
        "-p",
        str(output_dir),
        "--unzip",
    ]
    subprocess.run(cmd, check=True)
    return True


def download_olist(output_dir: Path, force: bool = False) -> Path:
    """Download Olist CSV tables into output_dir and validate their schemas."""
    if not force and _all_required_files_exist(output_dir):
        print(f"All required Olist CSV files already exist in {output_dir}. Use --force to re-download.")
    else:
        downloaded = _download_with_kagglehub(output_dir) or _download_with_kaggle_cli(output_dir)
        if not downloaded:
            raise RuntimeError(
                "Neither 'kagglehub' nor the 'kaggle' CLI is installed.\n"
                "Install one of them first:\n"
                "  pip install kagglehub\n"
                "or:\n"
                "  pip install kaggle\n"
                "And make sure your Kaggle API token is configured (~/.kaggle/kaggle.json "
                "or KAGGLE_USERNAME & KAGGLE_KEY environment variables)."
            )

    # Validate downloaded files against expected schema
    tables = validate_raw_tables(output_dir)
    print(f"Verified {len(tables)} required Olist tables in {output_dir}:")
    for fname, df in tables.items():
        print(f"  - {fname}: {len(df):,} rows, {len(df.columns)} columns")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Olist Brazilian E-Commerce dataset from Kaggle.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_settings().data_raw_dir,
        help="Target directory for raw Olist CSV files (default: data/raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if CSV files already exist.",
    )
    args = parser.parse_args()

    try:
        download_olist(output_dir=args.output_dir, force=args.force)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
