"""Loading and validating community-contributed cases from ``cases/**/*.yaml``.

File layout::

    cases/<language-pair>/<github-handle>-<topic>.yaml

File format (see cases/README.md for the full guide)::

    author: your-github-handle
    language: ml-en
    script: latin
    cases:
      - id: "001"
        task: classification
        instruction: "Is this message positive, negative or neutral? Reply with one word."
        input: "padam kollam pakshe climax onnum manasilayilla"
        choices: [positive, negative, neutral]
        answer: neutral
        tags: [sentiment, movies]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import ValidationError

from .schema import Case

FILE_KEYS = {"author", "language", "script", "license", "validators", "pr", "cases"}
INHERITED = ("language", "script", "author")
MIN_VALIDATORS = 2


@dataclass
class LoadReport:
    cases: list[Case] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def load_file(path: Path) -> LoadReport:
    rep = LoadReport()
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        rep.errors.append(f"{path}: invalid YAML: {e}")
        return rep
    if not isinstance(doc, dict):
        rep.errors.append(f"{path}: top level must be a mapping with a 'cases' list")
        return rep
    unknown = set(doc) - FILE_KEYS
    if unknown:
        rep.errors.append(f"{path}: unknown top-level keys {sorted(unknown)}")
    if not doc.get("author"):
        rep.errors.append(f"{path}: 'author' (your GitHub handle) is required")
    items = doc.get("cases") or []
    if not isinstance(items, list) or not items:
        rep.errors.append(f"{path}: 'cases' must be a non-empty list")
        return rep

    lang = doc.get("language")
    if lang and path.parent.name not in (lang, "_examples"):
        rep.errors.append(f"{path}: file is in '{path.parent.name}/' but language is '{lang}'")

    seen: set[str] = set()
    for n, raw in enumerate(items, 1):
        if not isinstance(raw, dict):
            rep.errors.append(f"{path}: case #{n} must be a mapping")
            continue
        data = {k: doc[k] for k in INHERITED if k in doc} | raw
        local = str(data.get("id", "")).strip()
        if not local:
            rep.errors.append(f"{path}: case #{n} has no id")
            continue
        if local in seen:
            rep.errors.append(f"{path}: duplicate id {local!r}")
            continue
        seen.add(local)
        data["id"] = f"community/{data.get('language', 'xx')}/{path.stem}/{local}".lower()
        data["source"] = "community"
        # File-level validators (recorded by the review bot) apply to every case in the file.
        data["validators"] = sorted({str(v).lower() for v in
                                     (doc.get("validators") or []) + (raw.get("validators") or [])})
        if str(data.get("author", "")).lower() in data["validators"]:
            rep.errors.append(f"{path}: case {local!r}: authors cannot validate their own case")
            continue
        try:
            rep.cases.append(Case(**data))
        except ValidationError as e:
            msgs = "; ".join(err["msg"] for err in e.errors())
            rep.errors.append(f"{path}: case {local!r}: {msgs}")
    return rep


def load_dir(root: Path, include_examples: bool = False) -> LoadReport:
    rep = LoadReport()
    ids: set[str] = set()
    for path in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml")):
        if path.parent.name == "_examples" and not include_examples:
            continue
        sub = load_file(path)
        rep.errors.extend(sub.errors)
        for c in sub.cases:
            if c.id in ids:
                rep.errors.append(f"{path}: id {c.id} already used elsewhere")
            else:
                ids.add(c.id)
                rep.cases.append(c)
    return rep


def is_validated(case: Case) -> bool:
    return len(set(case.validators)) >= MIN_VALIDATORS
