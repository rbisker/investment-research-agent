"""Utilities for discovering and loading institutional SKILL.md files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[2] / "skills"


def _parse_skill_markdown(content: str, source_path: Path) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and markdown body from a SKILL.md file."""
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n")
    lines = normalized.split("\n")

    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Skill file '{source_path}' is missing opening YAML frontmatter '---'.")

    closing_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break

    if closing_idx is None:
        raise ValueError(f"Skill file '{source_path}' is missing closing YAML frontmatter '---'.")

    raw_frontmatter = "\n".join(lines[1:closing_idx])
    metadata = yaml.safe_load(raw_frontmatter)
    if not isinstance(metadata, dict):
        raise TypeError(f"Skill file '{source_path}' YAML frontmatter must parse to a mapping.")

    for required_key in ("name", "description"):
        value = metadata.get(required_key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Skill file '{source_path}' frontmatter requires a non-empty '{required_key}'."
            )

    body = "\n".join(lines[closing_idx + 1 :]).strip()
    if not body:
        raise ValueError(f"Skill file '{source_path}' must contain a non-empty markdown body.")

    return metadata, body


def load_skill_catalog(skills_dir: Path = DEFAULT_SKILLS_DIR) -> dict[str, dict[str, Any]]:
    """Load all SKILL.md files from subdirectories of ``skills_dir``.

    Returns a dictionary keyed by skill ``name`` containing parsed metadata,
    description, markdown body, and file path.
    """
    resolved_dir = Path(skills_dir)
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Skills directory does not exist: '{resolved_dir}'.")

    catalog: dict[str, dict[str, Any]] = {}
    for skill_file in sorted(resolved_dir.glob("*/SKILL.md")):
        metadata, body = _parse_skill_markdown(
            skill_file.read_text(encoding="utf-8"),
            skill_file,
        )
        skill_name = metadata["name"].strip()
        if skill_name in catalog:
            raise ValueError(f"Duplicate skill name '{skill_name}' found at '{skill_file}'.")

        catalog[skill_name] = {
            "name": skill_name,
            "description": metadata["description"].strip(),
            "metadata": metadata,
            "body": body,
            "path": skill_file,
        }

    return catalog


def get_skill_prompt(skill_name: str, skills_dir: Path = DEFAULT_SKILLS_DIR) -> str:
    """Return the markdown methodology prompt for the named skill."""
    catalog = load_skill_catalog(skills_dir)
    if skill_name not in catalog:
        available = ", ".join(sorted(catalog)) or "<none>"
        raise KeyError(f"Unknown skill '{skill_name}'. Available skills: {available}.")

    return catalog[skill_name]["body"]
