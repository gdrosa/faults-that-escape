#!/usr/bin/env python3
"""Report recorded or exactly derived human-audit counts for all languages.

Only aggregate human results and sample routing metadata are used. No agent
decisions, confidence intervals, feasible allocations, or imputed labels enter
the report. Percentages are displays of exact fractions, rounded to two places.
"""
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import hashlib
import io
import json

import analyze


LANGUAGES = (("cpp", "C/C++"), ("java", "Java"), ("python", "Python"))
TEXT = "independent_text_classification"
MAPPING = "pyresbugs_odc_crosswalk"


def measure(matches, n, basis):
    if matches is None:
        return {"matches": None, "n": n, "fraction": None,
                "percent": None, "status": basis}
    assert n > 0 and 0 <= matches <= n
    percent = (Decimal(100) * Decimal(matches) / Decimal(n)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP)
    return {"matches": matches, "n": n,
            "fraction": str(Fraction(matches, n)), "percent": str(percent),
            "status": basis}


def calculate():
    human = json.loads(analyze.SUMMARY.read_text(encoding="utf-8"))
    rows = analyze.metadata()  # Identifiers and routing only, never decisions.
    counts = Counter((row["language"], row["mechanism_route"]) for row in rows)
    assert len(rows) == len({row["record_id"] for row in rows}) == 400
    assert set(counts) == {("cpp", TEXT), ("java", TEXT),
                           ("python", TEXT), ("python", MAPPING)}
    assert all(row["language"] == "python" and row["residuality"] == "residual"
               for row in rows if row["mechanism_route"] == MAPPING)
    assert all(row["mechanism_route"] == MAPPING for row in rows
               if row["language"] == "python" and row["residuality"] == "residual")
    assert sum(h["n"] for h in human["by_language"].values()) == 400
    assert sum(h["matches"] for h in human["by_language"].values()) == 342
    assert sum(h["matches"] for h in human["by_route"].values()) == 342
    for route, h in human["by_route"].items():
        assert sum(n for (language, r), n in counts.items() if r == route) == h["n"]

    table = []
    lifecycle = []
    for language, display in LANGUAGES:
        recorded = human["by_language"][language]
        n_text, n_mapping = counts[language, TEXT], counts[language, MAPPING]
        assert n_text + n_mapping == recorded["n"]
        mapping_matches = human["by_route"][MAPPING]["matches"] if n_mapping else 0
        text_matches = recorded["matches"] - mapping_matches
        table.append({
            "language": display,
            "all": measure(recorded["matches"], recorded["n"], "reported_human_aggregate"),
            "text": measure(text_matches, n_text, "exact_route_partition"),
            "mapping": measure(mapping_matches if n_mapping else None, n_mapping,
                               "reported_human_aggregate" if n_mapping else "not_applicable"),
        })
        for side in ("residual", "non_residual"):
            n = sum(row["language"] == language and row["residuality"] == side for row in rows)
            matches = None
            status = "human_match_count_unavailable"
            if language == "python":
                matches = mapping_matches if side == "residual" else text_matches
                status = "exact_route_partition"
            lifecycle.append({"language": display, "assigned_lifecycle": side,
                              **measure(matches, n, status)})

    assert sum(row["text"]["matches"] for row in table) == 268
    assert sum(row["text"]["n"] for row in table) == 326
    return {
        "reference": human["provenance"],
        "metadata_identity_assumption": human["identity_assumption"],
        "metric": "Exact agreement on sampled commits with the reported adjudicated human reference; mapping agreement checks the source crosswalk, not an independent semantic reinterpretation.",
        "percentage_display": "100 * matches / n, rounded to two decimal places; the integer counts and fraction are exact.",
        "by_language_and_route": table,
        "totals": {
            "all": measure(342, 400, "reported_human_aggregate"),
            "text": measure(268, 326, "reported_human_aggregate"),
            "mapping": measure(74, 74, "reported_human_aggregate"),
        },
        "by_assigned_lifecycle": lifecycle,
        "unavailable_for_every_language": [
            "Original human fault-type confusion matrix",
            "Fault-category precision, recall and macro-F1",
        ],
        "input_sha256": {str(p.relative_to(analyze.WORKSPACE)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (analyze.SAMPLE, analyze.SUMMARY)},
        "historical_results_changed": False,
        "agent_decisions_used": False,
        "human_labels_imputed": False,
    }


def display(row):
    if row["status"] == "not_applicable":
        return "N/A (0 casi)"
    if row["matches"] is None:
        return f"N/D; {row['n']} casi"
    return f"{row['matches']}/{row['n']} ({row['percent'].replace('.', ',')}%)"


def markdown(result):
    lines = ["# Audit umano originale: conteggi esatti per tutte le lingue", "",
             "La metrica è la concordanza tra la classificazione della campagna e il riferimento umano adjudicato riportato nella tesi. Il percorso deterministico verifica la corrispondenza con l'annotazione sorgente: non è una seconda interpretazione semantica indipendente.", "",
             "| Lingua | Tutti i casi | Percorso testuale | Percorso deterministico |",
             "|---|---:|---:|---:|"]
    for row in result["by_language_and_route"]:
        lines.append("| " + " | ".join([row["language"], *(display(row[k]) for k in ("all", "text", "mapping"))]) + " |")
    lines.append("| Totale | " + " | ".join(display(result["totals"][k]) for k in ("all", "text", "mapping")) + " |")
    lines += ["", "I conteggi sono interi esatti. Le percentuali sono rapporti arrotondati a due decimali. Per Python, il dettaglio testuale è (123 − 74)/(135 − 74) = 49/61. Per C/C++ e Java tutti i casi seguono il percorso testuale; il percorso deterministico non si applica e non ha una concordanza pari a zero.", "",
              "## Dettaglio per classe assegnata: disponibilità dei dati", "",
              "| Lingua | Classe assegnata | Concordanza |", "|---|---|---:|"]
    for row in result["by_assigned_lifecycle"]:
        side = "Residua" if row["assigned_lifecycle"] == "residual" else "Non residua"
        lines.append(f"| {row['language']} | {side} | {display(row)} |")
    lines += ["", "N/D indica che manca il numeratore umano: la dimensione della cella è nota, ma non la sua concordanza. Nessuna allocazione ipotetica degli errori è riportata come risultato. Le matrici di confusione umane per tipo di fault e le relative precision, recall e macro-F1 non sono ricostruibili per nessuna delle tre lingue dai soli aggregati disponibili.", "",
              "## Provenienza", "",
              "I conteggi di concordanza provengono dal resoconto umano nella tesi, confermato dall'autore. La composizione delle celle usa soltanto i metadati del campione archiviato con seed 2026080804; l'identità con il campione umano riportato è l'assunzione esplicita già documentata in human_summary.json. I totali per lingua e percorso coincidono esattamente. Non sono utilizzate decisioni degli agenti né quelle del nuovo audit IA. Nessun risultato umano viene sostituito o imputato.", ""]
    return "\n".join(lines)


def write(result):
    report = analyze.ROOT / "exact_results.json"
    with report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(["language", "route", "matches", "n", "exact_fraction", "percent_2dp", "status"])
    for row in result["by_language_and_route"]:
        for route in ("all", "text", "mapping"):
            metric = row[route]
            writer.writerow([row["language"], route, metric["matches"], metric["n"],
                             metric["fraction"], metric["percent"], metric["status"]])
    with (analyze.ROOT / "exact_language_routes.csv").open("x", encoding="utf-8", newline="") as stream:
        stream.write(csv_buffer.getvalue())
    with (analyze.ROOT / "REPORT.md").open("x", encoding="utf-8") as stream:
        stream.write(markdown(result))


if __name__ == "__main__":
    result = calculate()
    write(result)
    print(markdown(result))
