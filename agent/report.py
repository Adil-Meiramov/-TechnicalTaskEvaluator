from __future__ import annotations

from pathlib import Path

from .pipeline import RunResult, collect_defects, critical_defects, format_lines, is_defect
from .schemas import CRITERIA_BY_CODE, INDIVIDUAL_CRITERIA, SET_CRITERIA

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VERDICT_ICON = {"соответствует": "✅", "частично": "⚠️", "нарушение": "❌", "неприменимо": "➖"}
READINESS_ICON = {"да": "✅ да", "с оговорками": "⚠️ с оговорками", "нет": "❌ нет"}


def cell(text: str | None) -> str:
    return (text or "").strip().replace("|", "\\|").replace("\r", "").replace("\n", "<br>") or "—"


def inline_quote(text: str) -> str:
    text = " ".join((text or "").split())
    return f"«{text}»" if text else "—"


def criterion_label(code: str) -> str:
    c = CRITERIA_BY_CODE.get(code)
    return f"{code} {c.name}" if c else code


def verdict_label(verdict: str, severity: str | None = None) -> str:
    label = f"{VERDICT_ICON.get(verdict, '')} {verdict}".strip()
    return f"{label} ({severity})" if severity and is_defect(verdict) else label


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def render(run: RunResult) -> str:
    defects = collect_defects(run)
    stats = run.stats
    out: list[str] = []
    w = out.append

    w(f"# Отчёт о проверке требований: {run.doc_title}\n")

    w("## 1. Паспорт прогона\n")
    w("| Параметр | Значение |")
    w("| :--- | :--- |")
    w(f"| Документ | {cell(run.doc_title)} (`{display_path(run.doc_path)}`) |")
    w(f"| Дата проверки | {run.started_at:%Y-%m-%d %H:%M:%S %z} |")
    w(f"| Модель | `{run.model}`{' — ' + run.model_note if run.model_note else ''} |")
    w(f"| Версия агента | `{run.agent_version}` |")
    w(f"| Критерии | {cell(', '.join(run.criteria_files))} |")
    if run.finished_at:
        w(f"| Длительность | {int((run.finished_at - run.started_at).total_seconds())} с |")
    w("")
    w("Номера строк («стр. N») указаны по исходному файлу документа. Отметка «⚠ цитата не найдена» "
      "означает, что цитату модели не удалось найти в тексте дословно; такую находку нужно перепроверить вручную.\n")

    w("## 2. Критерии проверки\n")
    w("| Код | Критерий | Источник | Уровень |")
    w("| :--- | :--- | :--- | :--- |")
    for c in INDIVIDUAL_CRITERIA:
        w(f"| {c.code} | {c.name} | {', '.join(c.sources)} | отдельное требование |")
    for c in SET_CRITERIA:
        w(f"| {c.code} | {c.name} | {', '.join(c.sources)} | набор требований |")
    w("")

    w("## 3. Как агент нарезал требования\n")
    w("Если у требования нет номера в документе, агент присвоил собственный идентификатор и сохранил цитату.\n")
    w("| ID в отчёте | ID в документе | Раздел | Место | Краткая формулировка | Цитата |")
    w("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in run.requirements:
        doc_id = r.item.doc_id.strip() or "нет (присвоен агентом)"
        w(f"| {r.item.report_id} | {cell(doc_id)} | {cell(r.item.section)} | {format_lines(r.lines)} "
          f"| {cell(r.item.summary)} | {cell(inline_quote(r.item.quote))} |")
    w("")

    w("## 4. Проверка каждого требования\n")
    for r in run.requirements:
        rid = r.item.report_id
        checks = run.individual.get(rid, [])
        bad = sum(1 for c in checks if is_defect(c.check.verdict))
        doc_ref = f" ({r.item.doc_id})" if r.item.doc_id.strip() else ""
        w(f"### {rid}{doc_ref}. {r.item.summary}\n")
        w(f"*Раздел:* {r.item.section}; *место:* {format_lines(r.lines)}; *тип:* {r.item.kind}; "
          f"*нарушений и замечаний:* {bad}\n")
        w("> " + "\n> ".join(r.item.quote.strip().splitlines()) + "\n")
        w("| Критерий | Оценка | Место и цитата | Обоснование | Как исправить |")
        w("| :--- | :--- | :--- | :--- | :--- |")
        for rec in checks:
            c = rec.check
            place = f"{format_lines(rec.lines)}: {inline_quote(c.quote)}" if c.quote else "—"
            w(f"| {criterion_label(c.criterion)} | {verdict_label(c.verdict, c.severity)} | {cell(place)} "
              f"| {cell(c.explanation)} | {cell(c.fix) if is_defect(c.verdict) else '—'} |")
        w("")

    w("## 5. Проверка всего набора требований\n")
    w("| Критерий | Оценка | Находок |")
    w("| :--- | :--- | :--- |")
    for rec in run.set_checks:
        w(f"| {criterion_label(rec.check.criterion)} | {verdict_label(rec.check.verdict)} | {len(rec.findings)} |")
    w("")
    for rec in run.set_checks:
        c = rec.check
        w(f"### {criterion_label(c.criterion)} — {verdict_label(c.verdict)}\n")
        w(f"{c.summary.strip()}\n")
        if rec.findings:
            w("| № | Серьёзность | Место и цитата | Требования | Суть нарушения | Как исправить |")
            w("| :--- | :--- | :--- | :--- | :--- | :--- |")
            for i, f in enumerate(rec.findings, start=1):
                fd = f.finding
                place = f"{format_lines(f.lines)}: {inline_quote(fd.quote)}"
                w(f"| {c.criterion}.{i} | {fd.severity} | {cell(place)} | {cell(', '.join(fd.related_requirements))} "
                  f"| {cell(fd.explanation)} | {cell(fd.fix)} |")
            w("")

    w("## 6. Сводка\n")
    w("| Показатель | Значение |")
    w("| :--- | :--- |")
    w(f"| Требований выделено | {stats['requirements_total']} |")
    w(f"| из них без номера в документе | {stats['requirements_without_doc_id']} |")
    w(f"| Требований с нарушениями или замечаниями | {stats['requirements_with_violations']} |")
    w(f"| Нарушений по отдельным требованиям | {stats['individual_violations']} |")
    w(f"| Частичных несоответствий по отдельным требованиям | {stats['individual_partial']} |")
    w(f"| Критериев набора с нарушениями | {stats['set_criteria_violated']} из {len(SET_CRITERIA)} |")
    w(f"| Находок по набору требований | {stats['set_findings']} |")
    w(f"| Всего дефектов | {stats['defects_total']} |")
    w(f"| Критичных дефектов | {stats['critical_total']} |")
    w(f"| Цитат, не найденных дословно | {stats['unverified_quotes']} |")
    w("")
    w("### Критичные дефекты\n")
    grouped = critical_defects(defects)
    if not any(grouped.values()):
        w("Критичных дефектов не найдено.\n")
    for group, items in grouped.items():
        if not items:
            continue
        w(f"#### {group} ({len(items)})\n")
        w("| Требования | Критерий | Серьёзность | Место и цитата | Суть |")
        w("| :--- | :--- | :--- | :--- | :--- |")
        for d in items:
            reqs = ", ".join(d["requirements"]) or "весь документ"
            if d["doc_id"]:
                reqs += f" ({d['doc_id']})"
            place = f"{d['location']}: {inline_quote(d['quote'])}"
            w(f"| {cell(reqs)} | {criterion_label(d['criterion'])} | {d['severity']} | {cell(place)} "
              f"| {cell(d['explanation'])} |")
        w("")

    w("## 7. Итог\n")
    v = run.verdict
    if v is None:
        w("Итоговый вывод не сформирован.\n")
        return "\n".join(out)
    w("| Вопрос | Ответ |")
    w("| :--- | :--- |")
    w(f"| Можно ли начинать разработку | {READINESS_ICON.get(v.ready_for_development, v.ready_for_development)} |")
    w(f"| Можно ли начинать тестирование | {READINESS_ICON.get(v.ready_for_testing, v.ready_for_testing)} |")
    w("")
    w(f"{v.rationale.strip()}\n")
    w("### Что исправить в первую очередь\n")
    for i, fix in enumerate(v.priority_fixes, start=1):
        w(f"{i}. **{fix.what.strip()}** — {fix.where.strip()}. {fix.why.strip()}")
    w("")
    return "\n".join(out)
