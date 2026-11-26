"""Convert an old-format run (gen_images_m0/1/2) to the standard run layout.

Old layout, one folder per prompt mode and one subfolder per image::

    <legacy>/gen_images_m0/0/0.png
    <legacy>/gen_images_m0/0/meta.json
    <legacy>/gen_images_m1/...

Standard layout (what ``generate_images`` writes and the analysis reads)::

    <run>/images/m<mode>_<n>.png
    <run>/all_metadata.json.gz     records with name "m<mode>_<n>" and image "images/m<mode>_<n>.png"

The old ``all_metadata.json.gz`` names images "<n>" or "<n>.png", which repeat
across modes. This script copies every image to ``<run>/images/`` under its
standard name and rewrites ``name``, ``image`` and ``index`` of each record
(mode + number identify the image). Each record's prompt is checked against
the prompt in its ``meta.json``; on any mismatch nothing is written. The
original metadata is kept as ``all_metadata.json.gz.bak``. Re-running is safe:
already converted records and already copied images are left as they are.

    python -m src.generation.convert_legacy --legacy <folder with gen_images_m*> --run assets/PixArtSigma
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
from pathlib import Path
from typing import Any

_MODE_FOLDER = re.compile(r"gen_images_m(\d+)$")
_STANDARD_NAME = re.compile(r"m(\d+)_(\d+)$")


def _legacy_images(legacy: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """(mode, number) -> image path and meta.json prompt, for every old image folder."""
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for mode_dir in sorted(legacy.iterdir()):
        match = _MODE_FOLDER.match(mode_dir.name)
        if not match or not mode_dir.is_dir():
            continue
        mode = match.group(1)
        for image_dir in mode_dir.iterdir():
            if not image_dir.is_dir() or not image_dir.name.isdigit():
                continue
            number = str(int(image_dir.name))
            image = image_dir / f"{image_dir.name}.png"
            if not image.is_file():
                image = next(iter(sorted(image_dir.glob("*.png"))), None)
            prompt = None
            meta = image_dir / "meta.json"
            if meta.is_file():
                prompt = json.loads(meta.read_text(encoding="utf-8")).get("prompt")
            found[mode, number] = {"image": image, "prompt": prompt}
    return found


def _record_key(record: dict[str, Any]) -> tuple[str, str] | None:
    """(mode, number) of an old or already converted record."""
    name = str(record.get("name", "")).strip()
    converted = _STANDARD_NAME.match(name)
    if converted:
        return converted.group(1), str(int(converted.group(2)))
    number = name[:-4] if name.lower().endswith(".png") else name
    mode = str(record.get("mode", "")).strip()
    if not number.isdigit() or not mode.isdigit():
        return None
    return str(int(mode)), str(int(number))


def _resolve_duplicates(records: list[dict[str, Any]]) -> list[tuple[str, str] | None]:
    """(mode, number) of every record, fixing names that clash with another record.

    Records of one mode are stored in image order, so a record's position
    within its mode is its image number. Where two records carry the same
    number, the one whose position disagrees takes its position number (if no
    other record has it). ``convert`` still checks the result against meta.json.
    """
    keys = [_record_key(record) for record in records]
    counts: dict[tuple[str, str], int] = {}
    for key in keys:
        if key is not None:
            counts[key] = counts.get(key, 0) + 1
    first: dict[str, int] = {}
    for position, key in enumerate(keys):
        if key is None:
            continue
        mode, number = key
        offset = str(position - first.setdefault(mode, position))
        if counts[key] > 1 and number != offset and (mode, offset) not in counts:
            print(f"record {position} ({records[position].get('name')!r}, mode {mode}) "
                  f"clashes with another record; using its position number {offset}")
            counts[key] -= 1
            keys[position] = (mode, offset)
            counts[mode, offset] = 1
    return keys


def convert(legacy: Path, run: Path, metadata_name: str = "all_metadata.json.gz") -> None:
    metadata_path = run / metadata_name
    with gzip.open(metadata_path, "rt", encoding="utf-8") as file:
        records = json.load(file)
    legacy_images = _legacy_images(legacy)
    if not legacy_images:
        raise SystemExit(f"No gen_images_m*/<n>/ folders found in {legacy}")

    keys = _resolve_duplicates(records)
    problems: list[str] = []
    plan: list[tuple[dict[str, Any], str, str, Path | None]] = []
    for position, record in enumerate(records):
        key = keys[position]
        if key is None:
            problems.append(f"record {position}: cannot read mode/number from "
                            f"name={record.get('name')!r}, mode={record.get('mode')!r}")
            continue
        mode, number = key
        entry = legacy_images.get(key)
        if entry is None:
            problems.append(f"record {position} ({record.get('name')}): no folder "
                            f"gen_images_m{mode}/{number}")
            continue
        if entry["prompt"] is not None and entry["prompt"].strip() != str(record.get("prompt", "")).strip():
            problems.append(f"record {position} ({record.get('name')}): prompt differs from "
                            f"gen_images_m{mode}/{number}/meta.json")
            continue
        plan.append((record, mode, number, entry["image"]))
    duplicates = len(plan) - len({(mode, number) for _, mode, number, _ in plan})
    if duplicates:
        problems.append(f"{duplicates} records map to an image already used by another record")
    if problems:
        shown = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise SystemExit(f"Nothing written; {len(problems)} problem(s):\n  {shown}{more}")

    images_dir = run / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    copied = missing = 0
    for record, mode, number, source in plan:
        name = f"m{mode}_{number}"
        target = images_dir / f"{name}.png"
        if source is None:
            missing += 1
        elif not target.exists():
            shutil.copy2(source, target)
            copied += 1
        record.update(name=name, image=f"images/{name}.png", index=number)

    backup = metadata_path.with_name(metadata_path.name + ".bak")
    if not backup.exists():
        shutil.copy2(metadata_path, backup)
    temporary = metadata_path.with_name(metadata_path.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as file:
        json.dump(records, file)
    temporary.replace(metadata_path)

    unused = len(legacy_images) - len(plan)
    print(f"{len(plan)} records converted, {copied} images copied to {images_dir}"
          + (f", {missing} folders without a .png" if missing else "")
          + (f", {unused} old folders without a record" if unused else "")
          + f". Original metadata kept in {backup.name}.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert gen_images_m*/<n>/ folders to the standard run layout.")
    parser.add_argument("--legacy", required=True, type=Path,
                        help="Folder that contains gen_images_m0, gen_images_m1, ...")
    parser.add_argument("--run", required=True, type=Path,
                        help="Run folder with all_metadata.json.gz (e.g. assets/PixArtSigma).")
    args = parser.parse_args(argv)
    convert(args.legacy, args.run)


if __name__ == "__main__":
    main()
