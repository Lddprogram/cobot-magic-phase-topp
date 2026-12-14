"""Prepare the pinned client from a separately obtained upstream checkout."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Path to the pinned upstream checkout")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    lock = json.loads((root / "upstream-lock.json").read_text(encoding="utf-8"))
    vendor = root / "vendor" / "mobile_aloha_agilex"
    verified_files = {}
    for entry in lock["files"]:
        relative_path = Path(entry["path"])
        raw = (args.upstream / relative_path).read_bytes()
        # The existing lock was generated from a CRLF checkout.
        original = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if hashlib.sha256(original).hexdigest() != entry["upstream_sha256"]:
            parser.error(f"Upstream content differs from {lock['commit']}: {relative_path}")
        compatible = b"from __future__ import annotations\n" + original
        if hashlib.sha256(compatible).hexdigest() != entry["deployed_sha256"]:
            parser.error(f"Compatibility patch changed the deployment hash: {relative_path}")
        verified_files[relative_path] = compatible

    for relative_path, compatible in verified_files.items():
        destination = vendor / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(compatible)
    print(f"Verified and prepared {len(verified_files)} files from {lock['commit']}")


if __name__ == "__main__":
    main()
