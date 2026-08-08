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


def build_evidence_schema() -> dict:
    return evidence_record_json_schema()


def export_evidence_schema(output_dir: Path = DEFAULT_SCHEMA_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "evidence.schema.json"
    schema_text = json.dumps(build_evidence_schema(), indent=2, sort_keys=True)
    output_path.write_text(f"{schema_text}\n", encoding="utf-8")
    return output_path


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

    output_path = export_evidence_schema(args.output_dir)
    print(output_path)


if __name__ == "__main__":
    main()
