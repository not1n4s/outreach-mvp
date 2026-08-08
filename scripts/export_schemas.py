"""Export JSON Schemas generated from canonical Pydantic models.

Usage:
    python scripts/export_schemas.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
DEFAULT_SCHEMA_DIR = PROJECT_ROOT / "schemas"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from outreach_mvp.models.evidence import evidence_record_json_schema  # noqa: E402
from outreach_mvp.models.niche_pack import NicheKnowledgePack  # noqa: E402


def build_evidence_schema() -> dict:
    return evidence_record_json_schema()


def build_niche_knowledge_pack_schema() -> dict:
    return NicheKnowledgePack.model_json_schema()


def write_schema(schema: dict, output_path: Path) -> Path:
    schema_text = json.dumps(schema, indent=2, sort_keys=True)
    output_path.write_text(f"{schema_text}\n", encoding="utf-8")
    return output_path


def export_schemas(output_dir: Path = DEFAULT_SCHEMA_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        write_schema(build_evidence_schema(), output_dir / "evidence.schema.json"),
        write_schema(
            build_niche_knowledge_pack_schema(),
            output_dir / "niche_knowledge_pack.schema.json",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate JSON Schemas from canonical Pydantic models."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SCHEMA_DIR,
        help="Directory where schema files are written.",
    )
    args = parser.parse_args()

    for output_path in export_schemas(args.output_dir):
        print(output_path)


if __name__ == "__main__":
    main()
