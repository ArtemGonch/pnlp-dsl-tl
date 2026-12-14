"""Generate the follow-up comparison from independently verified results."""
from statistics import median

from data import COMMON, LABELS, REGIONAL, file_hash
from experiment import read_json
from round2.ablation import DEVELOPMENT, OUTPUT
from round2.evaluation import BLIND, LOCKED, RELEASE, SCORE
from round2.seed_stability import SEEDS


def describe(locked, metrics, development, ablation, control_classes, seed_runs):
    from report import delta, number, table

    recipe = locked["recipe"]
    chosen = metrics["model"]["macro_f1"]
    historical = metrics["historical_reference"]
    original = metrics["first_control"]
    lo, hi = metrics["ci95_delta_to_v1"]
    pooled, holdout = (ablation[key] for key in ("pooled", "holdout"))
    differences = list(ablation["fold_seed_sensitivity"].values())
    crossed = ablation["crossed_calibration"]["oof_f1"]
    final_classes = metrics["model"]["classes"]
    class_f1 = [development["results"][name]["per_class_oof_f1"] for name in ablation["candidates"]]
    group_averages = [[sum(scores[i] for i in labels) / len(labels) for labels in (COMMON, REGIONAL)]
                      for scores in class_f1]
    summary = (
        f"Смесь трёх языковых экспертов (вес {number(1 - recipe['weight'], 2)}) "
        f"и лексической модели (вес {number(recipe['weight'], 2)}) получила "
        f"{number(chosen)} macro-F1 на 1\\,290 архивных строках. "
        f"Контрольные языковые эксперты первого раунда получили {number(original)}. "
        f"В открытом треке VarDial 2023 лучший опубликованный результат составил {number(historical)}."
    )
    contents = [
        r"\subsection{Языковые эксперты и лексическая модель}",
        "К началу второго раунда мы знали результаты первого на архивном тесте. "
        "На dev проверили, помогает ли добавление лексической модели к прогнозам экспертов. "
        "Оба компонента обучали на train.",
        r"\paragraph{Обучение.}",
        "Трёх языковых экспертов дообучали с шестой эпохи до десятой. "
        "Эпохи выбирали по macro-F1 со сдвигом на части dev для настройки. "
        "В финале английский эксперт использует эпоху 8. Испанский и португальский "
        "сохранили веса первого раунда после эпох 4 и 3. "
        r"\par У Wang и Manning \cite{wang-manning} заимствована идея взвешивания "
        "n-грамм логарифмом отношения частот. Используем 3--5-граммы символов "
        "и 1--2-граммы слов с минимальной частотой по документам 3 и 2 соответственно. "
        "Суммируем TF--IDF по каждой стране, добавляем 0,1 к каждой сумме и нормируем внутри страны. "
        "По взвешенным признакам логистическая регрессия определяет страну. "
        "Классификатор общего класса получает также оценку этой регрессии, её модуль "
        r"и \(0{,}25\log(1+n)\), где \(n\) --- число слов. Словарь и IDF рассчитаны на train. "
        "При обучении оценку страны для каждой строки даёт регрессия, обученная на четырёх других фолдах. "
        r"\par Для сравнения модель "
        r"\href{https://huggingface.co/microsoft/mdeberta-v3-base}{mDeBERTa} "
        "использовала четыре дообучаемых слоя, взвешенную девятиклассовую функцию потерь "
        "и среднее представление токенов вместе с первым токеном.",
        r"\paragraph{Как выбрали модель.}",
        f"По готовым прогнозам сравнили {len(development['recipes'])} конфигураций на пяти фолдах dev "
        "(seed 34). Проверили усреднение с общим весом и весами по языкам, "
        "обучаемые комбинации прогнозов и отдельный классификатор общей метки. "
        "Для отбора требовали выигрыш у экспертов со сдвигом более 0,005 по объединённым фолдам "
        "и отставание до 0,02 на второй половине dev. При разнице до 0,001 с лучшим "
        "macro-F1 выбирали меньше компонентов, затем параметров. "
        "Для языка, выбранного XLM-R, объединяли условные вероятности эксперта и "
        "лексической модели с весами "
        f"{number(1 - recipe['weight'], 2)} и {number(recipe['weight'], 2)}. "
        "Общий сдвиг логитов выбирали от $-0{,}5$ до $2{,}5$ с шагом $0{,}5$. "
        "За два прохода уточняли сдвиги общей и первой национальной меток "
        "в пределах $\\pm 0{,}5$ от начала с шагом $0{,}25$. "
        f"Цель -- macro-F1 со штрафом {number(recipe['regularization'], 3)} за сумму квадратов отклонений от начальных сдвигов. "
        r"Сдвиги подбирали по остальным фолдам, для архива -- по всем 2\,579 строкам dev.",
        table(["Язык", "Общий класс", "Первая страна", "Вторая страна"],
              [(lang, *(number(x, 2) for x in offsets))
               for lang, offsets in zip(("EN (GB, US)", "ES (AR, ES)", "PT (BR, PT)"), recipe["offsets"], strict=True)], "lrrr"),
        "Без близкого повтора в dev выбор модели и сдвиги сохранились. "
        "Macro-F1 по пяти фолдам изменился с 0,61955 до 0,61936.",
        r"\paragraph{Проверка вклада лексики.}",
        "Сравниваем одних и тех же экспертов с лексикой и без неё. Для каждого варианта "
        "подбираем сдвиги отдельно. Эпохи экспертов выбирали по части dev для настройки. "
        "Результат на другой половине учитывали при сравнении конфигураций.",
        table(["Схема проверки", "Эксперты", "С лексикой", "Разница"], [
            ("По всем пяти фолдам", number(pooled["experts_f1"]), number(pooled["mixture_f1"]), delta(pooled["difference"])),
            ("На части dev для выбора", number(holdout["experts_f1"]), number(holdout["mixture_f1"]), delta(holdout["difference"])),
        ], "lrrr"),
        f"Парный бутстрэп для сохранённых ответов даёт 95\\%-е интервалы "
        f"[{number(pooled['ci95'][0])}; {number(pooled['ci95'][1])}] и "
        f"[{number(holdout['ci95'][0])}; {number(holdout['ci95'][1])}] соответственно. "
        "Оба интервала включают ноль и не учитывают перебор конфигураций или обучение весов. "
        "Для каждого из десяти разбиений объединили предсказания пяти фолдов. "
        f"Медиана десяти разностей macro-F1 составила {delta(median(differences))}, "
        f"диапазон от {delta(min(differences))} до {delta(max(differences))}. "
        "Инициализацию экспертов не меняли.",
        table(["Где подобраны сдвиги", "Эксперты", "С лексикой"], [
            ("На экспертных вероятностях", *(number(x) for x in crossed[0])),
            ("На вероятностях смеси", *(number(x) for x in crossed[1])),
        ], "lrr"),
        "Если сохранить сдвиги экспертов, вклад лексики на пяти фолдах составит "
        f"{delta(crossed[0][1] - crossed[0][0])}. При переоценке сдвигов прибавка больше, "
        "а на второй половине dev улучшения нет. Это ограничивает вывод о самостоятельном вкладе лексики.",
        f"В оценке по пяти фолдам средний F1 общих классов меняется с {number(group_averages[0][0])} "
        f"до {number(group_averages[1][0])}, а национальных с {number(group_averages[0][1])} "
        f"до {number(group_averages[1][1])}.",
    ]
    if seed_runs:
        contents.extend([
            r"\paragraph{Устойчивость к инициализации.}",
            "Дважды переобучили экспертов при тех же эпохах и весе лексики. "
            "Менялись начальные параметры классификатора, порядок текстов и маски dropout. "
            "Сдвиги заново подбирали на dev. Повторы не участвовали в выборе модели для теста.",
            table(["Seed обучения", "Эксперты", "С лексикой", r"$\Delta$ на фолдах", r"$\Delta$ при выборе"], [
                (str(run["seed"]), number(run["pooled"]["experts_f1"]), number(run["pooled"]["mixture_f1"]),
                 delta(run["pooled"]["difference"]), delta(run["holdout"]["difference"]))
                for run in seed_runs
            ], "rrrrr"),
            "В таблице F1 экспертов и смеси посчитан по всем пяти фолдам. "
            "В обоих повторах разница меняет знак между фолдами и второй половиной dev. "
            "Все четыре 95-процентных интервала включают ноль. "
            "Выигрыш от добавления лексики зависит от разбиения и начальных условий.",
        ])
    contents += [
        r"\paragraph{Оценка на архиве.}",
        "Сравнение с исходными экспертами отражает суммарный эффект дообучения, "
        "калибровки и добавления лексики.",
        table(["Архив теста / опубликованный ориентир","Macro-F1"],[
            ("Финалист второго раунда",number(chosen)),
            ("Первый локальный контроль",number(original)),
            ("Победитель VarDial 2023, открытый трек",number(historical)),
        ],"lr"),
        f"Разница с исходным контролем {delta(metrics['delta_to_first_control'])}. "
        f"Парный 95\\%-й интервал от {delta(lo)} до {delta(hi)}. "
        f"Разница с опубликованным результатом победителя {delta(metrics['delta_to_historical'])}. "
        "Для проверки значимости этой разницы нужны его ответы на каждый текст. "
        r"Vaidya и Kane \cite{vaidya} указывают 8\,745 обучающих и 2\,865 валидационных строк. "
        "Точный состав этих выборок неизвестен. Мы использовали 9\\,024 обучающих "
        "и 2\\,579 валидационных строк после проверки пересечений. "
        r"Для всех 1\,290 тестовых текстов метки архива совпали с "
        r"\href{https://github.com/LanguageTechnologyLab/DSL-TL/commit/cc247eeb8883354902b91ee848d4f128ed17897d}"
        r"{аннотациями DSL-TL от 8 марта 2023 года}. "
        "Сверить метки с закрытым ключом конкурса по контрольной сумме не удалось.",
        table(["Класс", "Число строк", "F1 контроля", "F1 финалиста"], [
            (label, str(metrics["reference"]["supports"][i]), number(control_classes[label]["f1-score"]),
             number(final_classes[label]["f1-score"]))
            for i, label in enumerate(LABELS)
        ], "lrrr"),
        f"На архиве F1 по ES-AR вырос с {number(control_classes['ES-AR']['f1-score'])} до "
        f"{number(final_classes['ES-AR']['f1-score'])}. У PT-PT результат снизился с "
        f"{number(control_classes['PT-PT']['f1-score'])} до {number(final_classes['PT-PT']['f1-score'])}. "
        "Направление эффекта зависит от национального варианта.",
    ]
    section = "\n\n".join(contents)
    return summary, section


def accepted_report():
    lock = read_json(LOCKED)
    metrics = read_json(SCORE)
    approval = read_json(RELEASE/"final_review.json")
    ablation = read_json(OUTPUT)
    if (approval["verdict"] != "APPROVED" or approval["metrics_sha256"] != file_hash(SCORE)
            or approval["selection_sha256"] != file_hash(LOCKED)
            or approval["predictions_sha256"] != file_hash(BLIND)
            or ablation["development_sha256"] != file_hash(DEVELOPMENT)
            or ablation["selection_sha256"] != file_hash(LOCKED)
            or metrics["exceeds_reference_4dp"] != (round(metrics["model"]["macro_f1"], 4)
                                                    > metrics["historical_reference"])):
        raise ValueError("Inconsistent round 2 records or approval hashes")
    first_round = read_json(RELEASE.parent / "metrics.json")
    control = first_round["by_model"][first_round["selection"]["control"]]
    seed_paths = [RELEASE / f"seed-{seed}-mps.json" for seed in SEEDS]
    seed_runs = [read_json(path) for path in seed_paths if path.exists()]
    if seed_runs and len(seed_runs) != len(SEEDS):
        raise ValueError("Report both seed runs together")
    return describe(lock, metrics, read_json(DEVELOPMENT), ablation, control["classes"], seed_runs)
