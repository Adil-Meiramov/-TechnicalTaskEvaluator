from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class Criterion:
    code: str
    name: str
    sources: tuple[str, ...]
    # Clause numbers that must be present in the criteria files; used to verify the catalog
    # still matches the texts in the criteria folder.
    clauses: tuple[str, ...]


# Characteristics of an individual requirement (29148 §5.2.5 + applicable IEEE 830 §4.3 items).
INDIVIDUAL_CRITERIA: tuple[Criterion, ...] = (
    Criterion("I-NEC", "Необходимость (Necessary)", ("ISO/IEC/IEEE 29148 §5.2.5",), ("5.2.5",)),
    Criterion("I-APP", "Уместность уровня детализации (Appropriate)", ("ISO/IEC/IEEE 29148 §5.2.5",), ("5.2.5",)),
    Criterion("I-UNA", "Однозначность (Unambiguous)", ("ISO/IEC/IEEE 29148 §5.2.5", "IEEE 830 §4.3.2"), ("5.2.5", "4.3.2")),
    Criterion("I-CMP", "Полнота (Complete)", ("ISO/IEC/IEEE 29148 §5.2.5", "IEEE 830 §4.3.3, §4.3.3.1"), ("5.2.5", "4.3.3")),
    Criterion("I-SNG", "Единичность (Singular)", ("ISO/IEC/IEEE 29148 §5.2.5", "IEEE 830 §4.3.7 c)"), ("5.2.5", "4.3.7")),
    Criterion("I-FEA", "Реализуемость (Feasible)", ("ISO/IEC/IEEE 29148 §5.2.5",), ("5.2.5",)),
    Criterion("I-VER", "Проверяемость (Verifiable)", ("ISO/IEC/IEEE 29148 §5.2.5", "IEEE 830 §4.3.6"), ("5.2.5", "4.3.6")),
    Criterion("I-COR", "Корректность (Correct)", ("ISO/IEC/IEEE 29148 §5.2.5", "IEEE 830 §4.3.1"), ("5.2.5", "4.3.1")),
    Criterion("I-CNF", "Соответствие шаблону (Conforming)", ("ISO/IEC/IEEE 29148 §5.2.5",), ("5.2.5",)),
    Criterion("I-RNK", "Ранжирование по важности/стабильности (Ranked)", ("IEEE 830 §4.3.5",), ("4.3.5",)),
    Criterion("I-TRC", "Трассируемость (Traceable)", ("IEEE 830 §4.3.8",), ("4.3.8",)),
)

# Characteristics of the requirement set (29148 §5.2.6 + set-level IEEE 830 §4.3 items).
SET_CRITERIA: tuple[Criterion, ...] = (
    Criterion("S-CMP", "Полнота набора (Complete)", ("ISO/IEC/IEEE 29148 §5.2.6", "IEEE 830 §4.3.3"), ("5.2.6", "4.3.3")),
    Criterion("S-CON", "Согласованность (Consistent)", ("ISO/IEC/IEEE 29148 §5.2.6", "IEEE 830 §4.3.4"), ("5.2.6", "4.3.4")),
    Criterion("S-FEA", "Реализуемость набора (Feasible)", ("ISO/IEC/IEEE 29148 §5.2.6",), ("5.2.6",)),
    Criterion("S-CMH", "Понятность (Comprehensible)", ("ISO/IEC/IEEE 29148 §5.2.6",), ("5.2.6",)),
    Criterion("S-VAL", "Валидируемость (Able to be validated)", ("ISO/IEC/IEEE 29148 §5.2.6",), ("5.2.6",)),
    Criterion("S-RNK", "Ранжирование набора (Ranked)", ("IEEE 830 §4.3.5",), ("4.3.5",)),
    Criterion("S-MOD", "Модифицируемость (Modifiable)", ("IEEE 830 §4.3.7",), ("4.3.7",)),
    Criterion("S-TRC", "Трассируемость набора (Traceable)", ("IEEE 830 §4.3.8",), ("4.3.8",)),
)

CRITERIA_BY_CODE = {c.code: c for c in INDIVIDUAL_CRITERIA + SET_CRITERIA}

# Criteria whose violations are reported as critical defects, grouped as the report requires.
CRITICAL_GROUPS: dict[str, tuple[str, ...]] = {
    "Непроверяемые формулировки": ("I-VER", "S-VAL"),
    "Противоречивые формулировки": ("S-CON",),
    "Неполные формулировки": ("I-CMP", "S-CMP"),
}

Verdict = Literal["соответствует", "частично", "нарушение", "неприменимо"]
Severity = Literal["критично", "существенно", "незначительно"]
Readiness = Literal["да", "с оговорками", "нет"]


# ---------- LLM response schemas ----------

class ExtractedRequirement(BaseModel):
    report_id: str = Field(description="Идентификатор в отчёте: R-01, R-02, ...")
    doc_id: str = Field(description="Идентификатор в документе (например «Ф-1») или пустая строка, если номера нет")
    section: str = Field(description="Раздел документа, например «Часть A / Функциональные требования»")
    kind: str = Field(description="Тип: функциональное, нефункциональное, данные, интеграция, UI, API, критерий приёмки и т.п.")
    summary: str = Field(description="Краткая формулировка требования своими словами, одно предложение")
    quote: str = Field(description="Дословная цитата требования из документа без изменений")


class Segmentation(BaseModel):
    requirements: list[ExtractedRequirement]


class CriterionCheck(BaseModel):
    criterion: str = Field(description="Код критерия, например I-VER")
    verdict: Verdict
    severity: Severity | None = Field(default=None, description="Только для «нарушение» и «частично»")
    quote: str = Field(description="Дословный фрагмент документа, к которому относится оценка")
    explanation: str = Field(description="Обоснование со ссылкой на текст документа")
    fix: str = Field(default="", description="Как исправить; пусто, если нарушений нет")


class RequirementEvaluation(BaseModel):
    checks: list[CriterionCheck]


class SetFinding(BaseModel):
    severity: Severity
    quote: str = Field(description="Дословный фрагмент документа, где проявляется проблема")
    related_requirements: list[str] = Field(description="Идентификаторы R-xx, к которым относится находка")
    explanation: str
    fix: str


class SetCriterionCheck(BaseModel):
    criterion: str
    verdict: Verdict
    summary: str = Field(description="Вывод по критерию со ссылкой на конкретные места документа")
    findings: list[SetFinding]


class SetEvaluation(BaseModel):
    checks: list[SetCriterionCheck]


class PriorityFix(BaseModel):
    what: str
    where: str = Field(description="Идентификаторы R-xx и/или раздел и строки документа")
    why: str


class FinalVerdict(BaseModel):
    ready_for_development: Readiness
    ready_for_testing: Readiness
    rationale: str
    priority_fixes: list[PriorityFix]
