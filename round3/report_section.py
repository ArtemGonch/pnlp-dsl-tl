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

    summary = (
        "В итоговой смеси добавили RoBERTa Base для английского и XLM-R Large для испанского. "
        rf"На 1\,290 текстах из архива авторов DSL-TL получили {number(actual, 6)} macro-F1. "
        f"Это на {number(actual - 0.5854, 6)} выше результата победителя открытого трека "
        "VarDial 2023 (0,5854). Точное совпадение архивной разметки с ключом соревнования "
        "подтвердить не удалось."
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
    lo, hi = metrics["paired_ci95"]
    content = [
        r"\subsection{Проверка новых способов обучения}",
        "В первом опыте два дополнительных выхода отражали признаки каждой из двух стран. "
        "Общей метке соответствовали цели 0,5 в обоих выходах. При предсказании использовались "
        "только три основных выхода. Во втором опыте в обучение лексической модели добавили "
        "часть dev после удаления близких повторов. Данные для калибровки не расширяли. "
        "В обоих сравнениях каждую модель заново обучали без оцениваемых строк.",
        r"\paragraph{Новые энкодеры.} "
        r"На каждом разбиении обучили по одной модели каждого типа с AdamW, seed 17 и ограничением в 128 токенов. "
        r"Для RoBERTa Base взяли 8 эпох, батч 8, шаг и коэффициент затухания весов \(10^{-6}\). "
        r"Для XLM-R Large использовали 3 эпохи, батч 32 и затухание 0,01. "
        r"Шаги \(10^{-5}\) для энкодера и \(10^{-4}\) для головы после разогрева "
        r"на первых 8\% шагов линейно уменьшали до нуля.",
        "Для английского веса BERT и RoBERTa Base равны 0,35. Для испанского веса прежнего "
        "эксперта и XLM-R Large равны 0,49 и 0,21. Вес лексики в обоих языках 0,30. "
        "Португальские предсказания сохранили. Языки выбрали по уже рассмотренным фолдам. "
        "В таблице приведены результаты на отложенных частях train.",
        table(["Изменение", "Строк", "Контроль", "Опыт", "Разница"], rows, "lrrrr"),
        r"\paragraph{Калибровка.} "
        "После просмотра dev для EN и ES усреднили поровну сдвиги по dev и оценки "
        "по внефолдовым предсказаниям на train. Прирост к предыдущей смеси составил "
        rf"{delta(calibration['fit_oof']['improvement'])} на фолдах D\_fit и "
        rf"{delta(calibration['fit_to_select']['improvement'])} при настройке на D\_fit и оценке на D\_select. "
        "Обе части dev участвовали в выборе итогового метода.",
        "Архив оценили после фиксации метода и независимой проверки предсказаний. "
        f"Разница с предыдущей смесью составила {delta(metrics['improvement'])}. "
        f"Парный 95-процентный интервал от {delta(lo)} до {delta(hi)} включает ноль. "
        "При его расчёте предсказания фиксированы. Интервал не учитывает выбор модели и повторное обучение. "
        "Сравнение ретроспективное, поскольку результат предыдущей смеси на архиве уже был известен.",
        r"\newpage\paragraph{Какие классы повлияли на результат.} "
        "В таблице сравниваем F1 двух смесей на архиве. Наибольший прирост у аргентинского "
        "испанского, наибольшее снижение у общего испанского. Изменения в этих двух классах "
        "частично компенсируют друг друга.",
        table(["Класс", "Текстов", "Прежняя смесь", "Итоговая смесь", "Разница"], per_class, "lrrrr"),
    ]
    return summary, "\n".join(content)
