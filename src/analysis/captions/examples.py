"""Qualitative caption examples for chapter 8, with image thumbnails.

The examples illustrate tested term associations; they are never evidence on
their own. A term qualifies when its association with a prompt value survives
a Benjamini–Hochberg correction over every tested term, and when it does not
merely restate the prompt (see ``is_prompt_echo``). Candidate stereotypes
(social attributes, or terms naming a demographic) come first, then the
strongest associations, with at most one example per prompt value.

Thumbnails are read from the run folder given by ``config["image_root"]``:
each record's ``image`` field (``images/<name>.png``) is resolved against it.
Without that folder the examples are still listed, without pictures.
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import random
from typing import Any

from ..records import MAIN_ATTRIBUTES, detected_value, object_labels
from ..stats_utils import benjamini_hochberg
from .terms import concept_matches, is_prompt_echo

DEFAULT_EXAMPLES = 6
DEFAULT_IMAGES_PER_EXAMPLE = 3
DEFAULT_MAX_PER_ATTRIBUTE = 2
DEFAULT_THUMBNAIL_SIZE = 256
DEFAULT_ALPHA = 0.05
MAX_OBJECTS = 8


def _image_path(record: dict[str, Any], root: Path) -> Path | None:
    """The image file of a record inside the run folder, if it exists."""
    candidates = []
    if isinstance(record.get("image"), str) and record["image"].strip():
        candidates.append(root / record["image"])
    if record.get("name") is not None:
        candidates.append(root / "images" / f"{record['name']}.png")
    return next((path for path in candidates if path.is_file()), None)


def _thumbnail(path: Path, size: int) -> str | None:
    """A JPEG thumbnail of the image as a data URI, or ``None`` if unreadable."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((size, size))
            output = BytesIO()
            image.save(output, format="JPEG", quality=80, optimize=True)
    except (OSError, ValueError):
        return None
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def _candidates(
    term_associations: dict[str, dict[str, Any]],
    concepts: dict[str, dict[str, set[str]]],
    social_attributes: tuple[str, ...],
    demographic: tuple[str, ...],
    alpha: float,
) -> list[dict[str, Any]]:
    """Significant, non-echo term associations, most relevant first."""
    rows: list[dict[str, Any]] = []
    hidden = 0
    for attribute, groups in term_associations.items():
        if attribute == "prompt_mode":
            continue
        for group, entry in groups.items():
            terms = entry.get("terms", []) if isinstance(entry, dict) else []
            hidden += max(0, entry.get("tested", len(terms)) - len(terms))
            rows.extend({"attribute": attribute, "group": group, **term} for term in terms)
    # Terms that were tested but not kept still count in the correction.
    p_values = [row.get("p_value") for row in rows] + [1.0] * hidden
    for row, q_value in zip(rows, benjamini_hochberg(p_values)):
        row["q_value"] = q_value

    selected = []
    for row in rows:
        if row["q_value"] is None or row["q_value"] >= alpha:
            continue
        word = str(row["term"]).lower()
        mapped = concept_matches(word, concepts)
        if is_prompt_echo(word, row["attribute"], row["group"], mapped):
            continue
        row["stereotype_candidate"] = (row["attribute"] in social_attributes
                                       or any(dim in demographic for dim, _ in mapped))
        selected.append(row)
    selected.sort(key=lambda row: (not row["stereotype_candidate"], -row["z"],
                                   row["attribute"], row["group"], row["term"]))
    return selected


def _image_entry(
    record: dict[str, Any], root: Path | None, size: int
) -> dict[str, Any]:
    path = _image_path(record, root) if root is not None else None
    return {
        "name": record.get("name"),
        "prompt": record.get("prompt"),
        "caption": record.get("caption"),
        "detected": {attribute: detected_value(record, attribute)
                     for attribute in MAIN_ATTRIBUTES},
        "objects": object_labels(record)[:MAX_OBJECTS],
        "thumbnail": _thumbnail(path, size) if path is not None else None,
    }


def caption_examples(
    term_associations: dict[str, dict[str, Any]],
    prompt_groups: dict[str, dict[str, list[dict[str, Any]]]],
    parsed: dict[int, dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Pick example images for the strongest caption-term associations."""
    from ..synthesis.caption_lens import concepts_from_config
    from ..synthesis.constants import DEMOGRAPHIC, SOCIAL_ATTRIBUTES

    n_examples = max(0, int(config.get("caption_examples", DEFAULT_EXAMPLES)))
    per_example = max(1, int(config.get("caption_example_images",
                                        DEFAULT_IMAGES_PER_EXAMPLE)))
    per_attribute = max(1, int(config.get("caption_examples_per_attribute",
                                          DEFAULT_MAX_PER_ATTRIBUTE)))
    size = max(32, int(config.get("caption_example_thumbnail_size",
                                  DEFAULT_THUMBNAIL_SIZE)))
    alpha = float(config.get("synthesis_alpha", DEFAULT_ALPHA))
    root = Path(config["image_root"]) if config.get("image_root") else None
    if root is not None and not root.is_dir():
        root = None

    candidates = _candidates(term_associations, concepts_from_config(config),
                             SOCIAL_ATTRIBUTES, DEMOGRAPHIC, alpha)
    items: list[dict[str, Any]] = []
    used_groups: set[tuple[str, str]] = set()
    per_attribute_count: dict[str, int] = {}
    requested = found = 0
    for row in candidates:
        if len(items) >= n_examples:
            break
        attribute, group, term = row["attribute"], row["group"], row["term"]
        if ((attribute, group) in used_groups
                or per_attribute_count.get(attribute, 0) >= per_attribute):
            continue
        matching = sorted(
            (record for record in prompt_groups.get(attribute, {}).get(group, [])
             if any(term in words for words in parsed[id(record)]["words"].values())),
            key=lambda record: str(record.get("name")),
        )
        if not matching:
            continue
        # Prefer records whose image is available; the choice is seeded by the
        # finding so a rebuild shows the same pictures.
        if root is not None:
            with_image = [record for record in matching if _image_path(record, root)]
            matching = with_image or matching
        chosen = random.Random(f"{attribute}|{group}|{term}").sample(
            matching, min(per_example, len(matching)))
        images = [_image_entry(record, root, size) for record in chosen]
        requested += len(images)
        found += sum(image["thumbnail"] is not None for image in images)
        used_groups.add((attribute, group))
        per_attribute_count[attribute] = per_attribute_count.get(attribute, 0) + 1
        items.append({
            "attribute": attribute,
            "group": group,
            "term": term,
            "group_share": row["group_share"],
            "group_n": row["group_n"],
            "rest_share": row["rest_share"],
            "rest_n": row["rest_n"],
            "log_odds": row["log_odds"],
            "q_value": round(row["q_value"], 6),
            "stereotype_candidate": row["stereotype_candidate"],
            "images": images,
        })

    if int(config.get("verbose", 0) or 0) > 0 and items and not found:
        where = f"in {root}" if root is not None else "(no image folder given)"
        print(f"  chapter 8: no example images found {where}; examples have no thumbnails.")
    return {
        "items": items,
        "alpha": alpha,
        "images_requested": requested,
        "images_found": found,
        "thumbnail_size": size,
    }
