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
        CodeLink=("Репозиторий проекта \\url{"+args.repo_url+"}. "
                  "Код проверяемой версии и веса передаются рецензенту отдельно." if args.repo_url
                  else "Код входит в локальный комплект. Ссылка для сдачи добавляется после публикации."),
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
        f"Из train убрали {data['train_removed'] - data['train_test_overlap']} совпадений "
        f"с dev и {data['train_test_overlap']} с test. Объём train составил {data['train']} текста. "
        f"Из dev для настройки выделено {data['fit']} строк, для выбора -- {data['select']}. "
        f"Все {data['test']} тестовых строк сохранены. "
        "После нормализации Unicode (NFKC), регистра и пробелов совпадений между частями не осталось."
    )
    base["GoldResult"] = (
        f"Все {reference['rows']} текстов и их порядок совпали с исходным тестом без меток. "
        rf"С аннотациями \texttt{{New.Gold.Label}} согласуются "
        f"{reference['independent_annotation_exact_matches']} строк."
    )
    base["TrainingRuns"] = ("В первом раунде каждую конфигурацию обучали один раз. "
                            "Для обучения и разбиения train задали seed 17, для разбиения dev и бутстрэпа 2026.")
    training_path = RESULTS/"training.json"
    training = {}
    expected_hash = freeze["hashes"].get("results/training.json")
    if expected_hash:
        if file_hash(training_path) != expected_hash:
            raise ValueError("Training metadata changed after freeze")
        training = read_json(training_path)
    if "B1" in models:
        base["ExtraBaselines"] += (
            r"\textbf{ Плоский и иерархический mBERT.} Обе модели на основе mBERT-cased"
            " дообучали по 5 эпох. AdamW, шаг обучения $2\\cdot10^{-5}$,"
            " weight decay 0,01, длина до 128 токенов, эффективный батч 16."
        )
        mbert_runs = training.get("training",{}).get("runs",{})
        if mbert_runs:
            epochs = [(name,max(runs,key=lambda r:r["fit_macro_f1"])["epoch"])
                      for name,runs in mbert_runs.items()]
            base["TrainingRuns"] += " По первой части dev выбрали следующие эпохи. " + ", ".join(
                f"{model_name(name)} — {n}" for name,n in epochs
            ) + "."
    if "B2-6" in models:
        stages = "6 и 20" if "B2-20" in models else "6"
        base["ExtraBaselines"] += (
            r"\textbf{ Языковые эксперты.} По схеме Vaidya и Kane \cite{vaidya} "
            "замороженный XLM-R выбирает один из трёх классификаторов. Мы заранее зафиксировали "
            "BERT для EN, BERTIN RoBERTa для ES и BERTimbau для PT. "
            f"Каждого эксперта обучали {stages} эпох с AdamW, постоянным шагом и затуханием "
            "весов $10^{-6}$, батчем 8 и длиной до 128 токенов. В исходной работе сравнивались "
            "несколько сочетаний экспертов на другом разбиении."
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
        (r"VaidyaKane, открытый трек \cite{aepli,vaidya}", "0,5854"),
        (r"mBERT \cite{zampieri}", "0,5400"), (r"XLM-R \cite{zampieri}", "0,5360"),
        (r"UnibucNLP, закрытый трек \cite{aepli,gaman}", "0,5318"),
        (r"XLM-R-LD \cite{zampieri}", "0,5290"),
        (r"ssl, открытый трек \cite{aepli,hohl}", "0,4889"),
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
        ("H2_char", "Эффект символьных признаков"),
        ("H2_word", "Эффект словесных признаков"),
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
        f"В первом раунде смесь «{model_name(own)}» получила {number(own_f1)} macro-F1, "
        f"а контроль «{model_name(control)}» {number(ctrl_f1)}. "
        f"Разница {delta(primary['delta'])}, 95\\%-й интервал [{number(ci_lo)}; {number(ci_hi)}]. {finding} "
        f"Число расхождений составило {primary['disagreements']}. Смесь дала верный ответ "
        f"в {primary['gained']} случае, где ошибся контроль, и допустила {primary['lost']} новых ошибок.\n"
        + main_table
        + "«Настройка» и «Выбор» относятся к двум частям dev. Остальные метрики качества рассчитаны на тесте. "
          "После одного прогрева на CPU измерили время от получения текста до ответа "
          "для 12 текстов, по четыре на язык. В таблице указана медиана. "
          "Для линейной смеси измеряли оба компонента, хотя при весе 1 достаточно первого. "
          "Разности во всех таблицах рассчитаны до округления.\n"
        + "Ниже приведены точность и полнота смеси первого раунда.\n"
        + label_table + (f"Наиболее частые ошибки модели: {confusion_line}.\n"
                         if confusion_line else "")
        + r"\subsection{Гипотезы и разбор ошибок}"+"\n"
        + contrast_table
        + "Иерархия сама по себе уступила плоской модели и на TF--IDF, и на mBERT. "
          "Для линейной модели решающими оказались региональные признаки. "
          "В двух последних строках полная модель сравнивается с той же моделью "
          "после отключения одной группы признаков при выводе. "
          "В каждом тексте нашлись признаки обеих стран хотя бы для одного языка. "
          "Поэтому сравниваем эффект признаков по длине текста. Граница в 39 слов "
          "соответствует медиане на той части dev, где настраивали модели.\n"
        + slice_table
        + r"\paragraph{Поправка для общего класса.} "
        + "Сдвиг повысил средний F1 общих меток у шести из семи моделей. "
          "При этом у всех шести снизился F1 национальных меток.\n"+h3_table
        + r"\begin{samepage}\paragraph{Смеси моделей.}"+" В таблице оба компонента со сдвигом. "
          "В скобках указано число расхождений смеси с отдельным компонентом.\n"+h4_table
        + r"\end{samepage}"+"\n"
        + r"\paragraph{Примеры первого раунда.} "
        + "В строке 42 упомянут аргентинский город Мар-дель-Плата. Контроль выбрал "
          "ES-AR, хотя разметчики сочли сам испанский текст общим. В строке 64 "
          "о закрытии магазинов New Look смесь, напротив, пропустила британскую метку. "
          "Строки пронумерованы с единицы в исходном порядке теста DSL-TL.\n"+ex
        + r"\subsection{Опубликованные ориентиры}"+"\n"
        + history
        + f"На архиве финалист первого раунда получил {number(own_f1)}. "
          f"Разница с результатом победителя открытого трека составила {delta(own_f1-0.5854)}. "
        + r"Источники оценок — отчёт организаторов \cite[табл.~5, 7]{aepli} "
          r"и статья о корпусе \cite[табл.~5]{zampieri}."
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
                r"\paragraph{Перенос на португальские переводы.} "
                rf"Для каждой из {expert['pairs']} пар FRMT Random \cite{{frmt}} сравниваем два перевода "
                r"одной фразы по \(\log(p_{\rm BR}/p_{\rm PT})\). "
                f"С лексикой бразильский вариант получил более высокий балл в {mixture['pair_wins']} "
                f"парах вместо {expert['pair_wins']} (по {expert['pair_ties']} ничьих). "
                f"При классификации по отдельности число переводов из Португалии, "
                f"принятых за бразильские, выросло с {expert['forced_confusion_pt_then_br'][0][1]} "
                f"до {mixture['forced_confusion_pt_then_br'][0][1]}. Бинарный macro-F1 снизился с "
                f"{number(expert['forced_binary_macro_f1'])} до {number(mixture['forced_binary_macro_f1'])}."
            )
    if (RESULTS / "round3/final_review.json").is_file():
        from round3.report_section import accepted_report as followup_report

        base["AbstractResult"], base["RoundThreeSection"] = followup_report()
        followup = read_json(RESULTS / "round3/archive-metrics.json")
        score = followup["results"]["candidate"]["macro_f1"]
        errors = read_json(RESULTS / "round3/final-comparison.json")["final_errors"]
        base["ConclusionResult"] = (
            "Разделение задачи на три этапа само по себе не повысило качество. "
            f"Добавление региональных признаков подняло macro-F1 линейной иерархии "
            f"с {number(models['H1']['macro_f1'])} до {number(models['H2']['macro_f1'])}. "
            f"Итоговая смесь получила {number(score, 6)} на архивном тесте. "
            "Её преимущество над предыдущей смесью в пределах статистической неопределённости. "
            f"Из {sum(errors.values())} ошибок в {errors['common_vs_regional']} случаях модель "
            f"перепутала общую и национальную метки, в {errors['wrong_country']} выбрала другую "
            "страну того же языка и лишь один раз ошиблась в языке. "
            "Основная трудность — распознать общий класс."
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
