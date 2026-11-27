from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import is_dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from .pipeline import GeminiLLM, RunResult, log, run_pipeline
from .report import render

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "gemini-4-hydrogen"


def _to_jsonable(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if is_dataclass(obj):
        return {k: _to_jsonable(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (Path, datetime)):
        return str(obj)
    return obj


def save(run: RunResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{run.doc_path.stem}_{run.started_at:%Y%m%d-%H%M%S}"
    md_path = out_dir / f"{stem}.md"
    md_path.write_text(render(run), encoding="utf-8")
    raw = {k: _to_jsonable(getattr(run, k)) for k in run.__dataclass_fields__}
    (out_dir / f"{stem}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="Проверка ТЗ по критериям IEEE 830-1998 и ISO/IEC/IEEE 29148 с отчётом на русском языке.",
    )
    parser.add_argument("--doc", type=Path, default=PROJECT_ROOT / "docs" / "requirements.md")
    parser.add_argument("--criteria", type=Path, default=PROJECT_ROOT / "criteria")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "report")
    parser.add_argument("--model", default=None, help=f"модель Gemini (по умолчанию GEMINI_MODEL или {DEFAULT_MODEL})")
    parser.add_argument("--workers", type=int, default=4, help="параллельных запросов при проверке требований")
    parser.add_argument("--list-models", action="store_true", help="показать модели, доступные для ключа, и выйти")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        log("Не задан GEMINI_API_KEY (в .env или переменных окружения).")
        return 2

    if args.list_models:
        from google import genai

        with genai.Client(api_key=api_key) as client:
            for m in client.models.list():
                if "generateContent" in (m.supported_actions or []):
                    print(m.name.removeprefix("models/"))
        return 0

    model = args.model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    source = "--model" if args.model else "GEMINI_MODEL" if os.environ.get("GEMINI_MODEL") else "по умолчанию"
    log(f"Модель: {model} ({source})")

    run = run_pipeline(GeminiLLM(api_key, model), args.doc, args.criteria, PROJECT_ROOT, args.workers)
    path = save(run, args.out)
    log(f"Отчёт сохранён: {path}")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
