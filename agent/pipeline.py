from __future__ import annotations

import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

from . import prompts
from .schemas import (
    CRITERIA_BY_CODE,
    CRITICAL_GROUPS,
    INDIVIDUAL_CRITERIA,
    SET_CRITERIA,
    CriterionCheck,
    ExtractedRequirement,
    FinalVerdict,
    RequirementEvaluation,
    Segmentation,
    SetCriterionCheck,
    SetEvaluation,
)

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    model_name: str
    resolved_model: str | None
    model_note: str

    def generate(self, prompt: str, schema: type[T]) -> T: ...


# Fallback order when the requested model is unavailable for the key.
PREFERRED_MODELS = ("gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-neon", "gemini-3.5-flash-lite")
_NON_TEXT_MARKERS = ("image", "tts", "live", "embedding", "transcribe", "robotics", "omni", "banana", "decision")


def select_model(available: list[str], requested: str) -> tuple[str, str]:
    """Return (model, note). Keeps the requested model if available, otherwise picks a fallback."""
    if not available or requested in available:
        return requested, ""
    fallback = next((m for m in PREFERRED_MODELS if m in available), None)
    if fallback is None:
        text_models = [m for m in available if m.startswith("gemini") and not any(x in m for x in _NON_TEXT_MARKERS)]
        fallback = sorted(text_models, reverse=True)[0] if text_models else available[0]
    return fallback, f"запрошенная модель «{requested}» недоступна для ключа, автоматически выбрана «{fallback}»"


class GeminiLLM:
    def __init__(self, api_key: str, model_name: str, retries: int = 3):
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.requested_model = model_name
        self.model_name, self.model_note = select_model(self.available_models(), model_name)
        if self.model_note:
            log(f"Внимание: {self.model_note}")
        self.resolved_model: str | None = None
        self._retries = retries

    def available_models(self) -> list[str]:
        try:
            return [
                m.name.removeprefix("models/")
                for m in self._client.models.list()
                if m.name and "generateContent" in (m.supported_actions or [])
            ]
        except Exception as exc:  # listing is best-effort; the run itself will surface real errors
            log(f"Не удалось получить список моделей ({exc}); используется «{self.requested_model}»")
            return []

    def generate(self, prompt: str, schema: type[T]) -> T:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=prompts.SYSTEM,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            temperature=0.0,
        )
        last_error: Exception | None = None
        for attempt in range(1, self._retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name, contents=prompt, config=config
                )
                if response.model_version:
                    self.resolved_model = response.model_version
                return schema.model_validate_json(response.text or "")
            except errors.ClientError as exc:
                # 4xx (wrong model, bad key, invalid request) won't succeed on retry; 429 can.
                if exc.code != 429:
                    raise RuntimeError(
                        f"Gemini отклонил запрос к модели «{self.model_name}» ({exc.code}): {exc.message}. "
                        "Проверьте GEMINI_MODEL/--model и ключ; список моделей: python -m agent --list-models"
                    ) from exc
                last_error = exc
                log(f"  попытка {attempt}/{self._retries}: превышен лимит запросов, ожидание")
                time.sleep(2**attempt * 5)
            except Exception as exc:  # network errors, rate limits, invalid JSON
                last_error = exc
                log(f"  попытка {attempt}/{self._retries} не удалась: {exc}")
                time.sleep(2**attempt)
        raise RuntimeError(f"LLM не вернула корректный ответ: {last_error}") from last_error


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ---------- Quote verification ----------

_CHAR_MAP = {"«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "‘": "'", "’": "'",
             "–": "-", "—": "-", "−": "-", "ё": "е", "Ё": "е"}
_DROP = set("*`")


def _normalize(text: str) -> tuple[str, list[int]]:
    """Collapse markdown/whitespace differences; return normalized text and source line per char."""
    out: list[str] = []
    line_of: list[int] = []
    prev_space = True
    for line_no, line in enumerate(text.splitlines(), start=1):
        for ch in line + "\n":
            if ch in _DROP:
                continue
            ch = _CHAR_MAP.get(ch, ch)
            if ch.isspace() or ch == "|":
                if prev_space:
                    continue
                ch, prev_space = " ", True
            else:
                prev_space = False
                lower = ch.lower()
                ch = lower if len(lower) == 1 else ch
            out.append(ch)
            line_of.append(line_no)
    return "".join(out), line_of


class DocIndex:
    def __init__(self, text: str):
        self.text = text
        self._norm, self._line_of = _normalize(text)

    def locate(self, quote: str) -> tuple[int, int] | None:
        """Line range of a verbatim quote (tolerant to markdown/whitespace/ellipsis), or None."""
        fragments = [f.strip() for f in re.split(r"\.\.\.|…", quote)]
        fragments = [_normalize(f)[0].strip() for f in fragments if f]
        fragments = [f for f in fragments if len(f) >= 3]
        if not fragments:
            return None
        pos, first, last = 0, None, None
        for fragment in fragments:
            i = self._norm.find(fragment, pos)
            if i < 0:
                return None
            first = i if first is None else first
            last = i + len(fragment) - 1
            pos = last + 1
        return self._line_of[first], self._line_of[last]


def format_lines(lines: tuple[int, int] | None) -> str:
    if lines is None:
        return "⚠ цитата не найдена в документе"
    start, end = lines
    return f"стр. {start}" if start == end else f"стр. {start}–{end}"


# ---------- Run results ----------

@dataclass
class RequirementRecord:
    item: ExtractedRequirement
    lines: tuple[int, int] | None


@dataclass
class CheckRecord:
    check: CriterionCheck
    lines: tuple[int, int] | None


@dataclass
class SetFindingRecord:
    finding: object  # SetFinding
    lines: tuple[int, int] | None


@dataclass
class SetCheckRecord:
    check: SetCriterionCheck
    findings: list[SetFindingRecord]


@dataclass
class RunResult:
    doc_path: Path
    doc_title: str
    started_at: datetime
    finished_at: datetime | None
    model: str
    agent_version: str
    criteria_files: list[str]
    requirements: list[RequirementRecord]
    individual: dict[str, list[CheckRecord]]
    set_checks: list[SetCheckRecord]
    verdict: FinalVerdict | None = None
    stats: dict = field(default_factory=dict)
    model_note: str = ""


# ---------- Helpers ----------

def agent_version(root: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        version = git("describe", "--tags", "--always", "--abbrev=8")
        dirty = git("status", "--porcelain", "--", "agent", "criteria")
    except (OSError, subprocess.CalledProcessError):
        return "неизвестно (репозиторий git не найден или без коммитов)"
    return f"{version} (есть незакоммиченные изменения агента)" if dirty else version


def load_criteria(criteria_dir: Path) -> dict[str, str]:
    files = sorted(criteria_dir.rglob("*.md"))
    if not files:
        raise FileNotFoundError(f"В папке критериев нет .md файлов: {criteria_dir}")
    standards = {p.relative_to(criteria_dir).as_posix(): p.read_text(encoding="utf-8") for p in files}
    corpus = "\n".join(standards.values())
    missing = sorted({cl for c in CRITERIA_BY_CODE.values() for cl in c.clauses if cl not in corpus})
    if missing:
        raise ValueError(f"В файлах критериев не найдены пункты стандартов: {', '.join(missing)}")
    return standards


def doc_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


_VERDICT_RANK = {"нарушение": 3, "частично": 2, "соответствует": 1, "неприменимо": 0}


def _ordered_checks(checks: list, codes: list[str]) -> tuple[list, list[str]]:
    by_code = {}
    for check in checks:
        check.criterion = check.criterion.strip()
        current = by_code.get(check.criterion)
        # On duplicate answers keep the most severe one so a violation is never hidden.
        if current is None or _VERDICT_RANK[check.verdict] > _VERDICT_RANK[current.verdict]:
            by_code[check.criterion] = check
    return [by_code[c] for c in codes if c in by_code], [c for c in codes if c not in by_code]


def is_defect(verdict: str) -> bool:
    return verdict in ("нарушение", "частично")


# ---------- Pipeline ----------

def segment(llm: LLM, doc_numbered: str, index: DocIndex) -> list[RequirementRecord]:
    log("Шаг 1/4: нарезка документа на требования…")
    result = llm.generate(prompts.segmentation_prompt(doc_numbered), Segmentation)
    records = []
    for n, item in enumerate(result.requirements, start=1):
        item.report_id = f"R-{n:02d}"  # enforce a contiguous numbering regardless of the model
        records.append(RequirementRecord(item, index.locate(item.quote)))
    log(f"  найдено требований: {len(records)}")
    return records


def evaluate_requirement(
    llm: LLM, standards: dict[str, str], doc_numbered: str, req_index: list[dict],
    target: RequirementRecord, index: DocIndex,
) -> list[CheckRecord]:
    codes = [c.code for c in INDIVIDUAL_CRITERIA]
    target_json = {**target.item.model_dump(), "lines": format_lines(target.lines)}
    prompt = prompts.requirement_prompt(standards, doc_numbered, req_index, target_json)
    result = llm.generate(prompt, RequirementEvaluation)
    checks, missing = _ordered_checks(result.checks, codes)
    if missing:
        log(f"  {target.item.report_id}: модель пропустила {missing}, повторный запрос")
        retry = llm.generate(
            prompt + f"\n\nВ прошлом ответе отсутствовали критерии {missing}. Оцени все критерии.",
            RequirementEvaluation,
        )
        checks, missing = _ordered_checks(retry.checks, codes)
    for code in missing:
        checks.append(CriterionCheck(
            criterion=code, verdict="неприменимо", quote="",
            explanation="Модель не вернула оценку по этому критерию — требуется ручная проверка.",
        ))
    checks.sort(key=lambda c: codes.index(c.criterion))
    return [CheckRecord(c, index.locate(c.quote) if c.quote else None) for c in checks]


def evaluate_set(
    llm: LLM, standards: dict[str, str], doc_numbered: str, req_index: list[dict],
    individual: dict[str, list[CheckRecord]], index: DocIndex,
) -> list[SetCheckRecord]:
    log("Шаг 3/4: проверка всего набора требований…")
    digest = [
        {"requirement": rid, "criterion": r.check.criterion, "verdict": r.check.verdict,
         "explanation": r.check.explanation}
        for rid, records in individual.items() for r in records if is_defect(r.check.verdict)
    ]
    result = llm.generate(prompts.set_prompt(standards, doc_numbered, req_index, digest), SetEvaluation)
    codes = [c.code for c in SET_CRITERIA]
    checks, missing = _ordered_checks(result.checks, codes)
    for code in missing:
        checks.append(SetCriterionCheck(
            criterion=code, verdict="неприменимо", findings=[],
            summary="Модель не вернула оценку по этому критерию — требуется ручная проверка.",
        ))
    checks.sort(key=lambda c: codes.index(c.criterion))
    return [
        SetCheckRecord(c, [SetFindingRecord(f, index.locate(f.quote)) for f in c.findings])
        for c in checks
    ]


def collect_defects(run: RunResult) -> list[dict]:
    """Flat list of every defect, used for the summary and the final verdict."""
    defects = []
    for req in run.requirements:
        rid = req.item.report_id
        for rec in run.individual.get(rid, []):
            c = rec.check
            if is_defect(c.verdict):
                defects.append({
                    "scope": "требование", "requirements": [rid], "doc_id": req.item.doc_id,
                    "criterion": c.criterion, "verdict": c.verdict, "severity": c.severity or "существенно",
                    "quote": c.quote, "location": format_lines(rec.lines),
                    "explanation": c.explanation, "fix": c.fix,
                })
    for rec in run.set_checks:
        for f in rec.findings:
            defects.append({
                "scope": "набор", "requirements": f.finding.related_requirements, "doc_id": "",
                "criterion": rec.check.criterion, "verdict": "нарушение", "severity": f.finding.severity,
                "quote": f.finding.quote, "location": format_lines(f.lines),
                "explanation": f.finding.explanation, "fix": f.finding.fix,
            })
    return defects


def critical_defects(defects: list[dict]) -> dict[str, list[dict]]:
    """Group defects into the report's critical categories; other critical-severity defects go last."""
    grouped: dict[str, list[dict]] = {name: [] for name in CRITICAL_GROUPS}
    grouped["Прочие критичные дефекты"] = []
    for d in defects:
        group = next((g for g, codes in CRITICAL_GROUPS.items() if d["criterion"] in codes), None)
        is_critical = d["severity"] == "критично"
        if group and (d["verdict"] == "нарушение" or is_critical):
            grouped[group].append(d)
        elif is_critical:
            grouped["Прочие критичные дефекты"].append(d)
    return grouped


def compute_stats(run: RunResult, defects: list[dict]) -> dict:
    individual = [d for d in defects if d["scope"] == "требование"]
    critical = critical_defects(defects)
    return {
        "requirements_total": len(run.requirements),
        "requirements_with_violations": len({d["requirements"][0] for d in individual}),
        "requirements_without_doc_id": sum(1 for r in run.requirements if not r.item.doc_id.strip()),
        "individual_violations": sum(1 for d in individual if d["verdict"] == "нарушение"),
        "individual_partial": sum(1 for d in individual if d["verdict"] == "частично"),
        "set_criteria_violated": sum(1 for r in run.set_checks if is_defect(r.check.verdict)),
        "set_findings": sum(len(r.findings) for r in run.set_checks),
        "defects_total": len(defects),
        "critical_by_group": {g: len(items) for g, items in critical.items()},
        "critical_total": sum(len(items) for items in critical.values()),
        "unverified_quotes": sum(1 for d in defects if d["location"].startswith("⚠"))
        + sum(1 for r in run.requirements if r.lines is None),
    }


def run_pipeline(
    llm: LLM, doc_path: Path, criteria_dir: Path, project_root: Path, workers: int = 4,
) -> RunResult:
    started = datetime.now().astimezone()
    standards = load_criteria(criteria_dir)
    text = doc_path.read_text(encoding="utf-8")
    index = DocIndex(text)
    doc_numbered = prompts.number_lines(text)

    run = RunResult(
        doc_path=doc_path, doc_title=doc_title(text, doc_path.stem), started_at=started,
        finished_at=None, model=llm.model_name, agent_version=agent_version(project_root),
        criteria_files=list(standards), requirements=[], individual={}, set_checks=[],
    )
    run.requirements = segment(llm, doc_numbered, index)
    if not run.requirements:
        raise RuntimeError("Модель не выделила ни одного требования из документа")
    req_index = [
        {"report_id": r.item.report_id, "doc_id": r.item.doc_id, "section": r.item.section,
         "summary": r.item.summary, "lines": format_lines(r.lines)}
        for r in run.requirements
    ]

    log(f"Шаг 2/4: проверка каждого требования ({len(run.requirements)} шт.)…")

    def job(rec: RequirementRecord) -> list[CheckRecord]:
        checks = evaluate_requirement(llm, standards, doc_numbered, req_index, rec, index)
        log(f"  {rec.item.report_id} проверено")
        return checks

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = pool.map(job, run.requirements)
        run.individual = {rec.item.report_id: checks for rec, checks in zip(run.requirements, results)}

    run.set_checks = evaluate_set(llm, standards, doc_numbered, req_index, run.individual, index)

    log("Шаг 4/4: итоговый вывод…")
    defects = collect_defects(run)
    run.stats = compute_stats(run, defects)
    run.verdict = llm.generate(prompts.verdict_prompt(run.doc_title, run.stats, defects), FinalVerdict)
    run.model = llm.resolved_model or llm.model_name
    run.model_note = getattr(llm, "model_note", "")
    run.finished_at = datetime.now().astimezone()
    return run
