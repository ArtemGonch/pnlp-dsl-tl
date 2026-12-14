"""Generate TeX tables and interpretations from scored, sealed results."""
import argparse
import re

from data import COMMON, LABELS, ROOT, file_hash
from experiment import RESULTS, read_json

MODEL_NAMES = {
    "NB": "Байес по словам",
    "B0": "Плоская TF–IDF",
    "H1": "Линейная иерархия",
    "H2": "Региональная иерархия",
    "B1": "Плоский mBERT",
    "H1m": "Иерархический mBERT",
    "B2-6": "Языковые эксперты",
    "B2-20": "Эксперты (20 эпох)",
    "H4-lite": "Смесь линейных моделей",
    "H4-experts": "mBERT + эксперты",
    "H4-mbert": "Смесь двух mBERT",
}


def model_name(recipe_id):
    base, shift, _ = recipe_id.partition("+shift")
    return MODEL_NAMES[base] + (" + сдвиг" if shift else "")


def esc(value):
    replacements = {"&":r"\&","%":r"\%","_":r"\_","#":r"\#","{":r"\{","}":r"\}"}
    return "".join(replacements.get(c,c) for c in str(value))


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".",",")


def delta(value):
    return f"{value:+.4f}".replace(".",",")


def table(headers, rows, align):
    return (r"\begin{center}\begin{tabular}{"+align+"}\n" + r"\toprule"+"\n"
            +" & ".join(headers)+r" \\"+"\n"+r"\midrule"+"\n"
            +"\n".join(" & ".join(map(str,row))+r" \\" for row in rows)
            +"\n"+r"\bottomrule"+"\n"+r"\end{tabular}\end{center}"+"\n")


def tex_inputs(args):
    base = dict(
        ProjectAuthor=esc(args.author),
        CodeLink=(" доступен по ссылке \\url{"+args.repo_url+"}." if args.repo_url
                  else " входит в локальный комплект. Ссылка для сдачи добавляется после публикации."),
        AbstractResult="",
        CorpusResult="",
        GoldResult="",
        TrainingRuns="",
        ExtraBaselines="",
        ResultsSection="Результаты появятся после фиксации предсказаний и тестовой оценки.",
        RoundTwoSection="",
        RoundThreeSection="",
        ExternalPortuguese="",
        ConclusionResult="",
    )
    if args.draft:
        return base
    final = read_json(RESULTS/"metrics.json")
    freeze = read_json(RESULTS/"freeze.json")
    selection = read_json(RESULTS/"selection.json")
    models = final["by_model"]
    contrasts = final["contrasts"]
    primary = final["primary"]
    own = final["selection"]["own"]
    control = final["selection"]["control"]
    own_f1 = models[own]["macro_f1"]
    ctrl_f1 = models[control]["macro_f1"]
    ci_lo,ci_hi = primary["ci95"]
    data = freeze["corpus"]
    reference = final["reference"]
    base["AbstractResult"] = (
        f"На {reference['rows']} архивных тестовых примерах собственный финалист "
        f"«{model_name(own)}» получил macro-F1 {number(own_f1)}, "
        f"контрольный «{model_name(control)}» -- {number(ctrl_f1)}. "
        f"Разница {delta(primary['delta'])}, 95\\% ДИ "
        f"[{number(ci_lo)}; {number(ci_hi)}]."
    )
    base["CorpusResult"] = (
        f"После удаления {data['train_removed']} совпадений размер train составил {data['train']}. "
        f"Из dev для настройки выделено {data['fit']} строк, для выбора -- {data['select']}. "
        f"Все {data['test']} тестовых строк сохранены. "
        "Сверка после NFKC, casefold и нормализации пробелов "
        "не выявила точных совпадений между частями."
    )
    base["GoldResult"] = (
        f"Все {reference['rows']} текстов и их порядок совпали с исходным тестом без меток. "
        rf"С аннотациями \texttt{{New.Gold.Label}} согласуются "
        f"{reference['independent_annotation_exact_matches']} строк. "
        "Архив добавлен организатором. Контрольную сумму первоначального "
        "конкурсного оценщика в публичных источниках найти не удалось."
    )
    base["TrainingRuns"] = ("В первом раунде каждую конфигурацию обучали один раз. "
                            "Начальное число генератора 17 для обучения и групповых фолдов, "
                            "2026 для разбиения dev и бутстрэпа.")
    training_path = RESULTS/"training.json"
    training = {}
    expected_hash = freeze["hashes"].get("results/training.json")
    if expected_hash:
        if file_hash(training_path) != expected_hash:
            raise ValueError("Training metadata changed after freeze")
        training = read_json(training_path)
    if "B1" in models:
        base["ExtraBaselines"] += (
            r"\textbf{ Плоский и иерархический mBERT.} Обе головы на mBERT-cased"
            " дообучали по 5 эпох. AdamW, шаг обучения $2\\cdot10^{-5}$,"
            " weight decay 0,01, длина до 128 токенов, эффективный батч 16."
        )
        mbert_runs = training.get("training",{}).get("runs",{})
        if mbert_runs:
            epochs = [(name,max(runs,key=lambda r:r["fit_macro_f1"])["epoch"])
                      for name,runs in mbert_runs.items()]
            base["TrainingRuns"] += " Выбранные эпохи mBERT: " + ", ".join(
                f"{model_name(name)} — {n}" for name,n in epochs
            ) + "."
    if "B2-6" in models:
        stages = "6 и 20" if "B2-20" in models else "6"
        base["ExtraBaselines"] += (
            r"\textbf{ Языковые эксперты.} Замороженный XLM-R определяет язык. Эксперты: "
            "BERT для EN, BERTIN RoBERTa для ES, BERTimbau для PT. "
            f"Продолжительность обучения каждого эксперта: {stages} эпох. "
            "Постоянный шаг обучения $10^{-6}$, AdamW, weight decay $10^{-6}$, батч 8, "
            "длина до 128 токенов. Это локальная реализация архитектуры с нашим сплитом "
            "и фиксированными экспертами. У Vaidya и Kane также отбирались комбинации экспертов."
        )
        expert_runs = training.get("training-6", {}).get("runs", {})
        if expert_runs:
            best_epochs = [
                f"{lang} — {max(runs, key=lambda run: run['fit_macro_f1'])['epoch']}"
                for lang, runs in expert_runs.items()
            ]
            base["ExtraBaselines"] += (
                " В контроле первого раунда выбраны эпохи "
                + ", ".join(best_epochs) + "."
            )
        if "B2-20" not in models:
            base["ExtraBaselines"] += (" Дополнительный прогон до 20 эпох остановлен из-за сокращения "
                                       "свободного места на диске после сохранения всех трёх моделей на шести эпохах.")
    top_confusions = sorted(((value,LABELS[i],LABELS[j])
                             for i,row in enumerate(models[own]["confusion"])
                             for j,value in enumerate(row) if i!=j and value),reverse=True)[:3]
    confusion_line = ", ".join(f"{true} $\\to$ {pred} ({n})" for n,true,pred in top_confusions)
    result_rows = [(model_name(name),number(freeze["fit_scores"][name]),number(selection["scores"][name]),
                    number(v["macro_f1"]),number(v["common_macro_f1"]),number(v["regional_macro_f1"]),
                    number(freeze["latency_ms"][name],1))
                   for name,v in models.items() if not name.startswith("H2-no-")]
    main_table = table(["Система","Настройка","Выбор","Тест","Общие","Нац.","мс"],result_rows,"lrrrrrr")
    main_table = (r"\begingroup\small\setlength{\tabcolsep}{5pt}"+main_table+r"\endgroup{}" + "\n")
    label_table = table(["Метка","Строки","F1 контроля","F1 финалиста","Точность","Полнота"],[
        (name,reference["supports"][i],number(models[control]["classes"][name]["f1-score"],3),
         number(models[own]["classes"][name]["f1-score"],3),
         number(models[own]["classes"][name]["precision"],3),
         number(models[own]["classes"][name]["recall"],3)) for i,name in enumerate(LABELS)
    ],"lrrrrr")
    history = table(["Опубликованная система","Macro-F1"],[
        ("VaidyaKane, открытый трек", "0,5854"),("mBERT, базовая модель", "0,5400"),
        ("XLM-R, базовая модель", "0,5360"),("UnibucNLP, закрытый трек", "0,5318"),
        ("XLM-R-LD, корпусная статья", "0,5290"),
    ],"lr")
    finding = (
        "Интервал включает ноль, поэтому знак разницы на новых примерах не установлен."
        if ci_lo <= 0 <= ci_hi else
        "Интервал лежит выше нуля." if ci_lo > 0 else "Интервал лежит ниже нуля."
    )
    contrast_rows = []
    for name, description in (
        ("H1", "Плоская TF–IDF → линейная иерархия"),
        ("H1m", "Плоский mBERT → иерархический mBERT"),
        ("H2", "Добавили региональные признаки"),
        ("H2_char", "Вернули символьные признаки"),
        ("H2_word", "Вернули словесные признаки"),
    ):
        if name in contrasts:
            row = contrasts[name]
            contrast_rows.append((description, delta(row["delta"]), row["gained"], row["lost"]))
    contrast_table = (
        r"\begingroup\small\setlength{\tabcolsep}{4pt}"
        + table(["Изменение", "$\\Delta$ F1", "Исправлено", "Новые ошибки"], contrast_rows, "lrrr")
        + r"\endgroup{}" + "\n"
    )
    slices = contrasts["H2"]["slices"]
    slice_rows = [
        (label, slices[key]["n"], slices[key]["left_correct"], slices[key]["right_correct"])
        for key,label in (("no regional cues","Без положительных региональных признаков"),
                          ("short texts",f"Короткие тексты (до {contrasts['H2']['short_cutoff_words']} слов включительно)"),
                          ("longer texts","Более длинные тексты"))
        if slices[key]["n"]
    ]
    slice_table = table(["Тексты", "Строки", "Верно до", "Верно после"], slice_rows, "lrrr")
    selected_h3 = []
    for name, rec in freeze["recipes"].items():
        if name.endswith("+shift"):
            left,right = (models[rec["base"]],models[name])
            selected_h3.append((model_name(rec["base"]),number(rec["shift"],2),
                                 delta(right["macro_f1"]-left["macro_f1"]),
                                 delta(right["common_macro_f1"]-left["common_macro_f1"]),
                                 delta(right["regional_macro_f1"]-left["regional_macro_f1"])))
    h3_table = table(["Система","$b$","$\\Delta$ F1","$\\Delta$ общие","$\\Delta$ нац."],selected_h3,"lrrrr")
    h3_pr = []
    for name in ("B0","H2"):
        a,b = models[name]["classes"],models[name+"+shift"]["classes"]
        for i in COMMON:
            label = LABELS[i]
            h3_pr.append((model_name(name),label,number(a[label]["precision"],3),number(b[label]["precision"],3),
                          number(a[label]["recall"],3),number(b[label]["recall"],3)))
    h3_table += (
        r"\begingroup\setlength{\tabcolsep}{4pt}"
        + table(["Система","Класс","Точн. до","Точн. после","Полн. до","Полн. после"],h3_pr,"llrrrr")
        + r"\endgroup{}" + "\n"
    )
    h4_rows = []
    for name, rec in freeze["recipes"].items():
        if "with" in rec:
            a = contrasts[name+"_vs_own"]
            b = contrasts[name+"_vs_control"]
            components = model_name(rec["base"]) + " / " + model_name(rec["with"]["base"])
            h4_rows.append((components, number(rec["weight"],2),
                            f"{delta(a['delta'])} ({a['disagreed']})",
                            f"{delta(b['delta'])} ({b['disagreed']})"))
    h4_table = table(["Компоненты","Вес первого","$\\Delta$ к первому","$\\Delta$ ко второму"],h4_rows,"p{4.6cm}rrr")
    ex = table(["Строка","Эталон","Контроль","Финалист","Исход"],[
        (e["row"],e["label"],e["control"],e["own"],e["outcome"]) for e in final["examples"]
    ],"rllll")
    base["ResultsSection"] = (
        f"До оценки первого раунда выбрали «{model_name(own)}» и контроль «{model_name(control)}». "
        f"Расхождений в ответах — {primary['disagreements']}. "
        f"Исправлено ошибок контроля — {primary['gained']}, новых ошибок — {primary['lost']}. "
        f"95\\%-й интервал разницы [{number(ci_lo)}; {number(ci_hi)}]. {finding} "
        f"Число ошибок выбора языка у финалиста и контроля — "
        f"{models[own]['language_errors']} и {models[control]['language_errors']}.\n"
        + main_table
        + "Столбцы «Настройка» и «Выбор» относятся к двум частям dev. Остальные столбцы "
          "с F1 относятся к тесту. Время дано в миллисекундах на один текст, медиана "
          "замера на CPU после прогрева "
          "с 12 фрагментами, по четыре на язык. В таблице приведён замер смеси линейных "
          "моделей с вычислением обоих компонентов. При весе 1 достаточно запустить "
          "региональную иерархию со сдвигом.\n"
        + "Точность и полнота указаны для финалиста.\n"
        + label_table + (f"Наиболее частые ошибки модели: {confusion_line}.\n"
                         if confusion_line else "")
        + r"\subsection{Гипотезы и разбор ошибок}"+"\n"
        + contrast_table
        + "В двух последних строках полная модель сравнивается с той же моделью "
          "после отключения одной группы признаков при выводе. "
          "Региональные признаки обеих стран хотя бы одного языка встречались во всех текстах. "
          "Поэтому по этому условию тест не разделился. "
          "В следующей таблице сравниваем иерархию до и после добавления региональных признаков.\n"
        + slice_table
        + r"\paragraph{Поправка для общего класса.}"+" Вероятности языков сохраняем.\n"+h3_table
        + r"\begin{samepage}\paragraph{Смеси моделей.}"+" В таблице оба компонента со сдвигом. "
          "В скобках указано число расхождений смеси с отдельным компонентом.\n"+h4_table
        + r"\end{samepage}"+"\n"
        + r"\paragraph{Примеры.}"+" Номер строки относится к исходному порядку DSL-TL. "
          "Дословные фрагменты можно найти в исходном корпусе.\n"+ex
        + r"\subsection{Опубликованные ориентиры}"+"\n"
        + history
        + f"На архиве финалист первого раунда получил {number(own_f1)}. "
          f"Разница с результатом победителя открытого трека составила {delta(own_f1-0.5854)}. "
        + "Построчные ответы победителя и подтверждение исходного ключа оценивания "
          "не опубликованы."
    )
    h2 = contrasts["H2"]["delta"]
    target = ("Численный ориентир 0,6000 достигнут на архивном эталоне."
              if own_f1>=0.60 else "Ориентир 0,6000 на архивном эталоне не достигнут.")
    base["ConclusionResult"] = (
        f"Добавление региональных признаков к линейной иерархии изменило "
        f"macro-F1 на {delta(h2)}. Финалист «{model_name(own)}» получил {number(own_f1)} "
        f"при {number(ctrl_f1)} у контрольного решения. {target} "
        "Выводы ограничены новостным доменом, тремя языками и одним seed. "
        "Слова и символы могут отражать тему и стиль источника наряду с вариантом языка. "
        "Мы не измеряли качество переноса на новые источники."
    )
    if (RESULTS/"round2"/"final_review.json").is_file():
        from round2.report_section import accepted_report

        summary, section = accepted_report()
        base["AbstractResult"] = summary
        base["RoundTwoSection"] = section
        base["ConclusionResult"] = (
            f"Региональные признаки изменили macro-F1 линейной иерархии "
            f"с {number(models['H1']['macro_f1'])} до {number(models['H2']['macro_f1'])}. "
            "Вклад лексической модели менялся при других разбиениях dev и повторном обучении "
            "экспертов. На архиве финалист второго раунда относительно контроля первого раунда "
            "улучшил F1 для ES-AR и снизил его для PT-PT. "
            "Перенос по всем девяти меткам не проверяли."
        )
        frmt = RESULTS / "round2/dsltl_frmt_portuguese.json"
        if frmt.is_file():
            audit = read_json(frmt)
            random = audit["buckets"]["random"]["results"]
            expert, mixture = (random[name]["all"] for name in ("expert", "mixture"))
            base["ExternalPortuguese"] = (
                r"\paragraph{Проверка на переводах.} "
                rf"На {expert['pairs']} парах FRMT \cite{{frmt}} лексика повысила точность "
                f"ранжирования с {number(expert['paired_accuracy'])} до {number(mixture['paired_accuracy'])} "
                "(0,5 за ничью). Бинарный macro-F1 с прежними сдвигами снизился с "
                f"{number(expert['forced_binary_macro_f1'])} до {number(mixture['forced_binary_macro_f1'])}. "
                "Язык задан, общей метки нет."
            )
    if (RESULTS / "round3/final_review.json").is_file():
        from round3.report_section import accepted_report as followup_report

        base["AbstractResult"], base["RoundThreeSection"] = followup_report()
        followup = read_json(RESULTS / "round3/archive-metrics.json")
        score = followup["results"]["candidate"]["macro_f1"]
        chosen = followup["results"]["candidate"]
        base["ConclusionResult"] += (
            f" Итоговая смесь получила {number(score, 6)} macro-F1 на архивном эталоне. "
            f"Число ошибок выбора языка на 1\\,290 текстах — {chosen['language_errors']}. "
            f"Средний F1 национальных классов составил {number(chosen['regional_macro_f1'])}, "
            f"общих классов — {number(chosen['common_macro_f1'])}. "
            "Главная трудность возникает внутри языка, когда в тексте мало признаков страны."
        )
    return base


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--draft",action="store_true")
    cli.add_argument("--author", default="Артём Гончаров, М05-513в")
    cli.add_argument("--repo-url", default="https://github.com/ArtemGonch/pnlp-dsl-tl")
    args = cli.parse_args()
    if args.repo_url and not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+(?:/tree/[\w.-]+)?",args.repo_url):
        cli.error("Expected a GitHub repository or tagged tree URL")
    values = tex_inputs(args)
    (ROOT/"report/values.tex").write_text("\n".join(r"\newcommand{\%s}{%s}" % (name,value)
                                                   for name,value in values.items())+"\n")
