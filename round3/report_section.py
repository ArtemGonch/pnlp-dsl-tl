"""Generate the final comparison from the independently reviewed predictions."""

from data import LABELS, file_hash
from experiment import RESULTS, read_json

RELEASE = RESULTS / "round3"


def accepted_report():
    from report import delta, number, table

    metrics_path = RELEASE / "archive-metrics.json"
    metrics = read_json(metrics_path)
    audit = read_json(RELEASE / "final_review.json")
    chosen = metrics["results"]["candidate"]
    previous = metrics["results"]["v2.4.5"]
    actual = chosen["macro_f1"]
    if (audit["verdict"] != "SHIP" or audit["metrics_sha256"] != file_hash(metrics_path)
            or metrics["recipe"] != "language-mix-shrink" or metrics["goal_reached"] != (actual >= 0.60)):
        raise ValueError("This report requires the reviewed language-mix-shrink result")

    evidence = read_json(RELEASE / "final-comparison.json")
    local = evidence["final_vs_local_experts"]
    change = evidence["final_vs_previous_mixture"]
    errors = evidence["final_errors"]
    if (evidence["gold_sha256"] != metrics["provenance"]["source_sha256"]
            or change["paired_ci95"] != metrics["paired_ci95"]
            or change["delta_macro_f1"] != metrics["improvement"]):
        raise ValueError("The paired comparison does not match the saved evaluation")
    summary = (
        rf"На 1\,290 текстах DSL-TL смесь языковых и лексических моделей получила "
        f"{number(actual, 6)} macro-F1. Это примерно на {number(actual - 0.5854, 4)} выше результата "
        "победителя открытого трека VarDial 2023 (0,5854). Сравнение ретроспективное. "
        f"В {errors['common_vs_regional']} из {sum(errors.values())} ошибок модель путала "
        "общую и национальную метки одного языка."
    )
    comparisons = [
        ("Дополнительная функция потерь", read_json(RELEASE / "held-out-comparison.json")),
        ("Расширение данных для лексики", read_json(RELEASE / "expanded-lexical-comparison.json")["train_oof"]),
        ("Смесь EN/ES до усреднения сдвигов", read_json(RELEASE / "language-mix-confirmation.json")),
    ]
    rows = [(label, value["rows"], number(value["scores"]["control"]["macro_f1"]),
             number(value["scores"]["regional"]["macro_f1"]), delta(value["improvement"]))
            for label, value in comparisons]
    per_class = []
    for label in LABELS:
        item = chosen["classes"][label]
        baseline = previous["classes"][label]["f1-score"]
        per_class.append((label, int(item["support"]), number(baseline),
                          number(item["f1-score"]), delta(item["f1-score"] - baseline)))
    calibration = read_json(RELEASE / "language-mix-shrink.json")
    unaveraged = read_json(RELEASE / "language-mix-development.json")["fit_to_select"]
    selection = calibration["fit_to_select"]
    if unaveraged["rows"] != selection["rows"]:
        raise ValueError("The two calibration runs use different sample sizes")
    offsets = calibration["final_offsets"]
    if offsets != read_json(RELEASE / "archive-selection.json")["offsets"]:
        raise ValueError("Calibration and frozen prediction offsets disagree")
    dev_rows = calibration["fit_oof"]["rows"] + calibration["fit_to_select"]["rows"]
    train_rows = comparisons[0][1]["rows"]

    def shift_vector(row):
        values = [f"{x:g}".replace(".", "{,}") for x in row]
        return r"\((" + r";\, ".join(values) + r")\)"

    lo, hi = metrics["paired_ci95"]
    content = [
        r"\subsection{Как меняется качество при замене компонентов}",
        "Проверили три способа улучшить смесь. В первом опыте эксперты дополнительно оценивали "
        "принадлежность текста каждой из двух стран. Для общей метки обе цели равны 0,5. "
        "При классификации использовали только три основных выхода. Во втором опыте расширили "
        "обучающую выборку лексической модели частью dev без близких повторов. "
        "В третьем добавили два новых энкодера.",
        r"\paragraph{Новые энкодеры.} "
        "RoBERTa Base обучали только на английских текстах, XLM-R Large — на всех трёх языках. "
        "У XLM-R Large девять выходов. Для каждого обучающего примера кросс-энтропию считали "
        "по трём логитам его истинного языка. При выводе эту тройку выбирал маршрутизатор "
        "по тексту. В итоговой смеси XLM-R Large использовали только для испанского.",
        r"\par На каждом разбиении обучили по одной модели каждого типа с AdamW, seed 17 "
        r"и пределом 128 токенов. Для RoBERTa Base взяли 8 эпох, батч 8, шаг и затухание "
        r"весов \(10^{-6}\). Для XLM-R Large взяли 3 эпохи, батч 32 и затухание 0,01. "
        r"После разогрева на первых 8\% шагов темпы обучения энкодера и головы "
        r"линейно снижали с \(10^{-5}\) и \(10^{-4}\) до нуля.",
        r"\par В английской ветке BERT и RoBERTa Base получили по 0,35, в испанской "
        "прежний эксперт и XLM-R Large получили 0,49 и 0,21. Вес лексики в обеих ветках 0,30. "
        "Каждую пару моделей сравниваем на одних и тех же отложенных текстах train.",
        table(["Изменение", "Строк", "Контроль", "Опыт", "Разница"], rows, "lrrrr"),
        "В первых двух опытах исключили соответственно три и два близких повтора "
        "из-за разного состава обучающих и настроечных данных. В третьем использовали "
        "четыре фолда без пилотного. Только в нём нижняя граница интервала выше нуля "
        f"({delta(comparisons[2][1]['paired_ci95'][0])}). В первом интервал включает ноль, "
        "во втором прибавка ниже заданного порога 0,003.",
        r"\paragraph{Калибровка.} "
        "Для EN и ES усреднили два набора сдвигов логитов с равными весами. "
        f"Для финальной модели первый набор подобрали на {dev_rows} строках dev без близкого повтора. "
        f"Второй получили по прогнозам контрольной смеси для {train_rows} текстов train "
        "(вес языкового эксперта 0,70, лексической модели 0,30). Для каждого из пяти фолдов "
        "оба компонента обучали на остальных четырёх. Для PT сохранили сдвиги и ответы контроля.",
        r"\par В порядке меток из следующей таблицы "
        f"сдвиги равны {shift_vector(offsets[0])} для EN, {shift_vector(offsets[1])} для ES "
        f"и {shift_vector(offsets[2])} для PT. "
        f"При выборе метода на {selection['rows']} текстах второй части dev разница с прежней "
        f"смесью до усреднения составила {delta(unaveraged['improvement'])}, "
        f"после него {delta(selection['improvement'])}. В этой проверке сдвиги по dev оценивали "
        "только на первой части. Обе части участвовали в выборе метода.",
        r"\subsection{Итоговая модель на архивном тесте}",
        f"Итоговая смесь получила {number(actual, 6)} macro-F1. "
        "По сравнению с нашими языковыми экспертами со сдвигом "
        f"выигрыш составил {delta(local['delta_macro_f1'])} macro-F1. Парный 95\\%-й интервал "
        f"от {delta(local['paired_ci95'][0])} до {delta(local['paired_ci95'][1])}. "
        f"Из {local['disagreements']} расхождений в {local['corrected']} случаях смесь исправила "
        f"ошибку экспертов, а в {local['new_errors']} ошиблась там, где они ответили верно. "
        "Этот интервал относится только к нашим моделям.",
        r"\par "
        f"Разница с предыдущей смесью гораздо меньше ({delta(metrics['improvement'])}). "
        f"Парный 95\\%-й интервал от {delta(lo)} до {delta(hi)} включает ноль. "
        f"Среди {change['disagreements']} расхождений было {change['corrected']} исправлений, "
        f"{change['new_errors']} новых ошибок и {change['both_wrong_changed']} замен одной неверной метки другой.",
        r"\paragraph{Почему вырос macro-F1 при меньшем числе верных ответов?} "
        f"Верных ответов стало {round(chosen['accuracy'] * evidence['exact_matches'])} вместо "
        f"{round(previous['accuracy'] * evidence['exact_matches'])}. "
        f"Средний F1 шести национальных классов вырос с {number(previous['regional_macro_f1'])} "
        f"до {number(chosen['regional_macro_f1'])}, а трёх общих снизился "
        f"с {number(previous['common_macro_f1'])} до {number(chosen['common_macro_f1'])}. "
        "При равном весе каждого из девяти классов выигрыш по национальным меткам перевесил это снижение.",
        table(["Класс", "Текстов", "F1 прежней смеси", "F1 итоговой смеси", "Разница"], per_class, "lrrrr"),
        r"\paragraph{Сравнение с опубликованным результатом.} "
        f"На архивном тесте macro-F1 итоговой смеси на {number(actual - 0.5854, 4)} выше "
        r"результата победителя VarDial \cite[табл.~7]{aepli}. "
        "К началу последнего раунда мы знали оценки прежних моделей на тех же текстах. "
        "Выигрыш на новых текстах ещё предстоит проверить. Для парного сравнения "
        "нужны ответы победителя на каждый текст.",
    ]
    return summary, "\n".join(content)
