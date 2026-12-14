"""Audit the published Track 1 baseline confusion matrix against rounded tables."""
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from data import LABELS, file_hash
from experiment import read_json
from round2.evaluation import RELEASE

# Source order: Recall, Precision, F1 as printed, with three decimal places.
# Class order follows DSL-TL; Table 5 groups the same classes differently.
TABLE = {
    "NB": (
        "267 190 222", "754 705 729", "750 848 796",
        "327 336 331", "481 427 452", "636 679 657",
        "136 118 126", "662 762 708", "533 442 483",
    ),
    "ANB": (
        "233 146 179", "772 721 746", "731 851 786",
        "340 351 345", "579 458 512", "612 716 660",
        "153 100 121", "609 795 689", "555 442 492",
    ),
    "mBERT": (
        "278 333 303", "760 807 783", "867 795 829",
        "442 468 455", "551 489 518", "651 670 660",
        "214 051 082", "718 799 756", "459 496 477",
    ),
    "XLM-R": (
        "231 200 214", "750 842 793", "829 776 801",
        "454 442 448", "551 489 518", "689 752 719",
        "000 000 000", "753 786 769", "492 657 562",
    ),
    "XLM-R-LD": (
        "233 233 233", "771 798 784", "797 782 790",
        "444 429 436", "511 519 515", "684 694 689",
        "000 000 000", "739 796 767", "488 613 544",
    ),
}
PUBLISHED_LREC_MACROS = {
    "NB": (505, 501, 501), "ANB": (509, 509, 503), "mBERT": (549, 545, 540),
    "XLM-R": (528, 549, 536), "XLM-R-LD": (519, 541, 529),
}
PUBLISHED_VARDIAL_MACROS = {
    "mBERT": (549, 545, 540), "XLM-R": (528, 549, 536),
}
VARDIAL_BASELINE_NB = (509, 509, 503)
GAMAN_BASELINE_ROWS = (
    ("mBERT", "EN", 303), ("mBERT", "EN-US", 829), ("mBERT", "ES", 455),
    ("mBERT", "ES-AR", 518), ("XLM-R", "EN-GB", 793), ("XLM-R", "ES-ES", 719),
    ("XLM-R", "PT-BR", 562), ("XLM-R", "PT-PT", 769), ("NB", "PT", 126),
)
GAMAN_RUN3_F1 = (3200, 8034, 8454, 4573, 4884, None, 1165, 3575, 7618)
GAMAN_RUN3_VARDIAL_R_P_F1 = (5291, 5542, 5318)
FIGURE_BLOCKS = (
    ((6, 10, 14), (7, 96, 11), (13, 22, 121)),
    ((69, 39, 48), (46, 65, 22), (37, 14, 155)),
    ((0, 30, 29), (0, 235, 64), (0, 47, 90)),
)


def rounded(value):
    return round(1000 * value)


def ratio(num, den):
    return Fraction(num, den) if den else Fraction(0)


def scores(correct, predicted, support):
    return ratio(correct, predicted), ratio(correct, support), ratio(2 * correct, support + predicted)


def feasible_margins(margins, supports):
    if sum(predicted for _, predicted in margins) != sum(supports):
        return False
    errors = sum(supports) - sum(correct for correct, _ in margins)
    # Off-diagonal errors of a class cannot match each other. Every set of
    # two or more classes can reach all destination classes.
    return all(
        support + predicted - 2 * correct <= errors
        for (correct, predicted), support in zip(margins, supports, strict=True)
    )


def infer(records, supports, swapped):
    total = sum(supports)
    possibilities = []
    for record, support in zip(records, supports, strict=True):
        first, second, f1 = map(int, record.split())
        precision, recall = (first, second) if swapped else (second, first)
        possible = [
            (correct, predicted)
            for correct in range(support + 1)
            if rounded(ratio(correct, support)) == recall
            for predicted in range(correct, total + 1)
            if rounded(ratio(correct, predicted)) == precision
            and rounded(ratio(2 * correct, support + predicted)) == f1
        ]
        possibilities.append(possible)
    feasible = [
        pair for pair in product(*possibilities) if feasible_margins(pair, supports)
    ]
    return feasible, [label for label, p in zip(LABELS, possibilities, strict=True) if not p]


def macro(margins, supports):
    rows = [scores(tp, pred, n) for (tp, pred), n in zip(margins, supports, strict=True)]
    return [sum(col) / len(col) for col in zip(*rows, strict=True)]


def ceil_ratio(num, den):
    return -(-num // den)


def inverse_denominator_bounds(numerator, shown, half_width, maximum):
    # Multiply the reporting interval by 2000 to keep every bound rational.
    low, high = max(0, 2 * shown - half_width), 2 * shown + half_width
    scaled = numerator * 2000
    return ceil_ratio(scaled, high), scaled // low if low else maximum


def supports_row(support, total, row, first_width):
    first, second, f1 = map(int, row.split())
    values = ((first, first_width), (second, 1))
    for (recall, recall_width), (precision, precision_width) in (values, values[::-1]):
        lo = max(0, ceil_ratio((2 * recall - recall_width) * support, 2000))
        hi = min(support, (2 * recall + recall_width) * support // 2000)
        for correct in range(lo, hi + 1):
            plo, phi = inverse_denominator_bounds(correct, precision, precision_width, total)
            flo, fhi = inverse_denominator_bounds(2 * correct, f1, 1, total + support)
            if max(correct, int(precision > 0), plo, flo - support) <= min(total, phi, fhi - support):
                return True
    return False


def support_lower_bounds(total, models):
    # Permit the column order to vary by class and model. This relaxation
    # yields conservative lower bounds using only the table and total rows.
    return [
        next(n for n in range(1, total + 1) if all(
            supports_row(n, total, TABLE[model][i], 10 if (model, label) == ("ANB", "ES") else 1)
            for model in models
        ))
        for i, label in enumerate(LABELS)
    ]


def f1_count_candidates(support, total, shown, width=1):
    low, high = 2 * shown - width, 2 * shown + width
    for correct in range(1, support + 1):
        first = max(correct, ceil_ratio(40000 * correct, high) - support)
        last = min(total, 40000 * correct // low - support)
        for predicted in range(first, last + 1):
            yield correct, predicted


def gaman_participant_margins(supports, swap_portuguese_names):
    # Table 2 omits ES-ES for run 3. Treat the displayed EN value as rounded
    # to two decimals, and permit ties at all reporting interval endpoints.
    reported = list(GAMAN_RUN3_F1)
    if swap_portuguese_names:
        reported[-2:] = reported[-2:][::-1]
    total = sum(supports)
    opts = [
        list(f1_count_candidates(n, total, shown, width=100 if i == 0 else 1))
        if shown is not None else []
        for i, (n, shown) in enumerate(zip(supports, reported, strict=True))
    ]
    unknown = LABELS.index("ES-ES")
    fixed = [i for i in range(1, len(LABELS)) if i != unknown]
    if any(not opts[i] for i in fixed):
        return []
    grid = np.asarray(list(product(*(opts[i] for i in fixed))))
    tp, pred = grid[:, :, 0], grid[:, :, 1]
    n = np.asarray(supports)[fixed]
    partial = np.column_stack(((tp / pred).sum(1), (tp / n).sum(1), (2 * tp / (pred + n)).sum(1)))
    combinations = []
    for precision_first in (False, True):
        r, p, f1 = GAMAN_RUN3_VARDIAL_R_P_F1
        target = np.asarray((r, p, f1) if precision_first else (p, r, f1)) / 10000
        for tp_en, pred_en in opts[0]:
            en = np.asarray(scores(tp_en, pred_en, supports[0]), dtype=float)
            q = total - pred.sum(1) - pred_en
            t = np.rint((len(LABELS) * target[1] - partial[:, 1] - en[1]) * supports[unknown]).astype(int)
            valid = np.flatnonzero((q > 0) & (t >= 0) & (t <= q) & (t <= supports[unknown]))
            extra = np.column_stack((t[valid] / q[valid], t[valid] / supports[unknown],
                                     2 * t[valid] / (q[valid] + supports[unknown])))
            close = valid[(np.abs((partial[valid] + extra + en) / len(LABELS) - target) <= 0.0000500001).all(1)]
            for index in close:
                counts = {i: tuple(map(int, pair)) for i, pair in zip(fixed, grid[index], strict=True)}
                counts[0] = tp_en, pred_en
                counts[unknown] = int(t[index]), int(q[index])
                margins = [counts[i] for i in range(len(LABELS))]
                if not feasible_margins(margins, supports):
                    continue
                exact = macro(margins, supports)
                printed = exact if precision_first else [exact[1], exact[0], exact[2]]
                if all(abs(10000 * v - reference) <= Fraction(1, 2)
                       for v, reference in zip(printed, GAMAN_RUN3_VARDIAL_R_P_F1, strict=True)):
                    combinations.append({
                        "printed_R_P_follow_recall_precision": not precision_first,
                        "true_positives_predicted": margins,
                        "exact_macro_precision_recall_f1": [float(x) for x in exact],
                    })
    return combinations


def accuracy_pairing_sensitivity(own, comparison, supports):
    # The joint correctness is unobserved, but attainable per-class overlap
    # is bounded exactly by the two true-positive counts and the support.
    minimum_overlap = sum(max(0, a + b - n) for a, b, n in zip(own, comparison, supports, strict=True))
    maximum_overlap = sum(min(a, b) for a, b in zip(own, comparison, strict=True))
    result = []
    for overlap in range(minimum_overlap, maximum_overlap + 1):
        won, lost = sum(own) - overlap, sum(comparison) - overlap
        p = binomtest(won, won + lost).pvalue if won + lost else 1.0
        result.append((p, overlap, won, lost))
    return {"minimum_p_overlap_own_only_comparator_only": min(result),
            "maximum_p_overlap_own_only_comparator_only": max(result)}


def audit():
    metrics_file = RELEASE / "metrics.json"
    provenance = read_json(RELEASE / "benchmark_provenance.json")
    metrics = read_json(metrics_file)
    supports = [provenance["published_checks"]["class_counts"][label] for label in LABELS]
    assert supports == metrics["reference"]["supports"]
    total = provenance["ordered_blind_test"]["rows"]
    minimums = support_lower_bounds(total, TABLE)
    uniquely_identified_support = minimums if sum(minimums) == total else None
    leave_one_out = {
        excluded: support_lower_bounds(total, [name for name in TABLE if name != excluded])
        for excluded in TABLE
    }
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for block, contents in enumerate(FIGURE_BLOCKS):
        for row, counts in enumerate(contents, 3 * block):
            matrix[row][3 * block:3 * block + 3] = counts
    assert [sum(row) for row in matrix] == supports
    figure_margins = tuple((matrix[i][i], sum(col)) for i, col in enumerate(zip(*matrix, strict=True)))
    figure_macro = macro(figure_margins, supports)

    matches = [
        name for name, entries in TABLE.items()
        if all(
            tuple(map(rounded, scores(tp, pred, n))) == tuple(map(int, row.split()))
            for (tp, pred), n, row in zip(figure_margins, supports, entries, strict=True)
        )
    ]
    assert matches == ["XLM-R"]
    reconstructed = {}
    for model, records in TABLE.items():
        literal, bad_literal = infer(records, supports, swapped=False)
        reversed_columns, bad_reversed = infer(records, supports, swapped=True)
        row = {
            "literal_header_feasible": len(literal),
            "literal_header_impossible_classes": bad_literal,
            "swapped_header_feasible": len(reversed_columns),
            "swapped_header_impossible_classes": bad_reversed,
            "published_lrec_macro_first_second_f1_x1000": PUBLISHED_LREC_MACROS[model],
        }
        if len(literal) + len(reversed_columns) == 1:
            is_swapped = len(reversed_columns) == 1
            margins = (reversed_columns if is_swapped else literal)[0]
            m = macro(margins, supports)
            printed = tuple(map(rounded, m if is_swapped else (m[1], m[0], m[2])))
            row["identified_printed_column_order"] = "precision recall F1" if is_swapped else "recall precision F1"
            row["true_positives_predicted"] = margins
            row["exact_macro_precision_recall_f1"] = [float(v) for v in m]
            row["rounds_to_lrec_macro_in_identified_order"] = printed == PUBLISHED_LREC_MACROS[model]
            if model in PUBLISHED_VARDIAL_MACROS:
                row["vardial2023_printed_R_P_F1_x1000"] = PUBLISHED_VARDIAL_MACROS[model]
                row["vardial2023_matches_identified_lrec_order"] = printed == PUBLISHED_VARDIAL_MACROS[model]
        reconstructed[model] = row
    cross_paper = []
    for model, label, published in GAMAN_BASELINE_ROWS:
        rows = [int(values.split()[-1]) for values in TABLE[model]]
        cross_paper.append({
            "model": model, "label": label, "gaman_f1_x1000": published,
            "lrec_f1_x1000": rows[LABELS.index(label)],
            "matching_lrec_labels": [candidate for candidate, value in zip(LABELS, rows, strict=True)
                                     if value == published],
        })
    own = [row[i] for i, row in enumerate(metrics["model"]["confusion"])]
    figure_tp = [row[0] for row in figure_margins]
    return {
        "lrec_source": "https://aclanthology.org/2024.lrec-main.882/",
        "vardial_source": "https://aclanthology.org/2023.vardial-1.25/",
        "gaman_source": "https://aclanthology.org/2023.vardial-1.23/",
        "frozen_metrics_sha256": file_hash(metrics_file),
        "labels": LABELS,
        "gold_support": supports,
        "support_minima_from_only_rounded_table_and_test_size": minimums,
        "support_uniquely_identified_from_rounded_table": uniquely_identified_support,
        "table_only_identified_support_matches_archive": uniquely_identified_support == supports,
        "support_minima_after_leaving_each_baseline_out": leave_one_out,
        "figure_caption_name": "mBERT",
        "figure_exact_match_reading_table_columns_as_precision_recall_f1": matches,
        "figure_integer_confusion": matrix,
        "figure_macro_precision_recall_f1": [float(x) for x in figure_macro],
        "figure_macro_f1": float(figure_macro[-1]),
        "baseline_integer_margins": reconstructed,
        "gaman_table_2_baseline_crosscheck": cross_paper,
        "gaman_run_3_and_vardial_table_5_joint_checks": {
            "published_R_P_F1_x10000": GAMAN_RUN3_VARDIAL_R_P_F1,
            "class_f1_x10000_with_printed_portuguese_names": GAMAN_RUN3_F1,
            "compatible_margins_using_printed_portuguese_names": gaman_participant_margins(supports, False),
            "compatible_margins_after_swapping_portuguese_names": gaman_participant_margins(supports, True),
        },
        "baseline_NB_naming_crosscheck": {
            "vardial2023_table_5_named_NB_printed_R_P_F1_x1000": VARDIAL_BASELINE_NB,
            "matching_lrec_table_5_macro_triplet_models": [
                name for name, triplet in PUBLISHED_LREC_MACROS.items()
                if triplet == VARDIAL_BASELINE_NB
            ],
            "gaman_table_2_named_NB_PT_f1_x1000": 126,
            "matching_lrec_table_5_PT_f1_models": [
                name for name, rows in TABLE.items()
                if int(rows[LABELS.index("PT")].split()[-1]) == 126
            ],
        },
        "frozen_finalist_macro_f1": metrics["model"]["macro_f1"],
        "accuracy_correct_finalist": sum(own),
        "accuracy_correct_figure": sum(figure_tp),
        "conditional_mcnemar_over_unknown_pairings": accuracy_pairing_sensitivity(own, figure_tp, supports),
        "scope": "Published marginals only. The paired accuracy bounds are conditional on common rows and gold. "
                 "The Track 1 winner is absent from both the figure and the baseline count check. "
                 "No extra test inference or archives modified.",
        "source_sha256": file_hash(Path(__file__)),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
