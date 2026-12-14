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
        r"\subsection{Проверка новых способов обучения}",
        "В первом опыте эксперты дополнительно оценивали признаки каждой из двух стран. "
        "Для общего класса обе цели равны 0,5. При выводе оставили три основных выхода. "
        "Во втором опыте к обучающим текстам лексической модели добавили часть dev без близких повторов. "
        "В таблице сравниваем модели на отложенных частях train.",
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
        "Состав веток выбрали по результатам на фолдах.",
        table(["Изменение", "Строк", "Контроль", "Опыт", "Разница"], rows, "lrrrr"),
        r"\paragraph{Калибровка.} "
        "Для EN и ES взяли среднее двух наборов сдвигов логитов с равными весами. "
        f"Для финальной модели первый набор подобрали на {dev_rows} строках dev без близкого повтора. "
        f"Второй получили по {train_rows} прогнозам контрольной смеси на train "
        "(вес языкового эксперта 0,70, лексической модели 0,30). Для каждого из пяти фолдов "
        "оба компонента обучали на остальных четырёх. Для PT сохранили сдвиги и ответы контроля.",
        r"\par В порядке меток из следующей таблицы "
        f"сдвиги равны {shift_vector(offsets[0])} для EN, {shift_vector(offsets[1])} для ES "
        f"и {shift_vector(offsets[2])} для PT. "
        rf"При проверке на фолдах D\_fit прирост составил {delta(calibration['fit_oof']['improvement'])}, "
        rf"при настройке на D\_fit и проверке на D\_select — {delta(calibration['fit_to_select']['improvement'])}. "
        "В каждом сравнении сдвиги по dev подбирали только на настроечной части. "
        "Обе части dev участвовали в выборе метода.",
        r"\par "
        "Сравнение ретроспективное. При разработке были известны результаты на том же архивном тесте. "
        f"Разница с предыдущей смесью на архиве составила {delta(metrics['improvement'])}. "
        f"Парный 95-процентный интервал от {delta(lo)} до {delta(hi)} включает ноль. "
        "При фиксированных прогнозах интервал не учитывает выбор и переобучение моделей.",
        r"\paragraph{Какие классы повлияли на результат.} "
        "В таблице сравниваем F1 двух смесей на архиве. Наибольший прирост у аргентинского "
        "испанского, наибольшее снижение у общего испанского. Изменения в этих двух классах "
        "частично компенсируют друг друга.",
        table(["Класс", "Текстов", "Прежняя смесь", "Итоговая смесь", "Разница"], per_class, "lrrrr"),
    ]
    return summary, "\n".join(content)
