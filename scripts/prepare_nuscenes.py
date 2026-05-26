from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local folders for a nuScenes mini experiment.")
    parser.add_argument("--dataroot", default="data/nuscenes")
    args = parser.parse_args()

    dataroot = Path(args.dataroot)
    dataroot.mkdir(parents=True, exist_ok=True)
    print(f"Created data directory: {dataroot}")
    print("Download nuScenes mini from https://www.nuscenes.org/download")
    print("Expected structure after extraction:")
    print(f"  {dataroot}/v1.0-mini")
    print(f"  {dataroot}/samples")
    print(f"  {dataroot}/sweeps")


if __name__ == "__main__":
    main()

