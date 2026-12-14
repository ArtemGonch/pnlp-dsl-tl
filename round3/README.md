# Дальнейшие эксперименты DSL-TL

На архивном тесте смесь экспертов с лексической моделью (v2.4.5) получила
0,598331 macro-F1, итоговая версия (v2.5.0) **0,599444**. Разница составила
+0,001113. Парный 95%-й интервал
[−0,014881, +0,017824] включает ноль. Условия опытов описаны в
[протоколе](PROTOCOL.md), архивная оценка сохранена в [метриках](../results/round3/archive-metrics.json).

| Опыт | Результат | Решение |
|---|---:|---|
| Дополнительные региональные выходы | 0,6034 против 0,5994 на 9 021 строке | 95% парный интервал для Δ [−0,0020, +0,0102] включает ноль |
| Больше текстов для лексики | +0,0010 на train-OOF, +0,0091 на D_select OOF | На train прирост ниже 0,003 |
| Дополнительные CE-эксперты с усреднением | −0,0021 к однопроходному контролю на пилотном фолде 0 | Нет наблюдаемого выигрыша |
| Поправка на частоты при обучении | −0,0078 к CE на пилотном фолде 1 | Нет наблюдаемого выигрыша |
| Потери по допустимым разновидностям | +0,0136 на пилотном фолде 1, −0,0372 на остальных 7 217 строках | Не подтвердилось |
| Смесь двух наборов экспертов и лексики | 0,6035 на внутренних фолдах, −0,0098 к v2.4.5 на D_select | На D_select качество упало |
| Контраст с удалённым маркером | −0,0054 к обычному обучению и −0,0003 к исправленному плацебо на фолде 2 | Нет наблюдаемого выигрыша |
| Согласованность при dropout | −0,0024 к двухпроходному CE на фолде 3 | Нет наблюдаемого выигрыша |
| RoBERTa Base для английского | +0,0060 на четырёх фолдах, −0,0033 к v2.4.5 на D_select | Прибавка на фолдах не подтвердилась на D_select |
| XLM-R Large с весом 0,30 в нейросетевой части для трёх языков | +0,0029 на четырёх фолдах, две победы | Выигрыш только на двух из четырёх фолдов |
| Смесь новых энкодеров для EN и ES | +0,0089 на четырёх фолдах, −0,0001 к v2.4.5 на D_select | На D_select нет выигрыша |
| Та же смесь с усреднением сдвигов | +0,0133 на D_fit и +0,0066 на D_select к v2.4.5 | Одна архивная проверка дала 0,599444 |

В каждой строке таблицы обе модели оценивали на одних и тех же текстах.
D_fit и D_select обозначают части dev для настройки и выбора.
[Порядок оценки на архивном тесте и ограничения сравнения](../README.md#как-проводили-оценку)
приведены в основном README.
Внефолдовые прогнозы (OOF) получены для строк, исключённых из обучения
соответствующей модели. Число 0,6035 относится к внутренним фолдам.
Опыт со смесью EN/ES был разведочным. На четырёх фолдах без пилотного
XLM-R Large улучшал F1 испанских классов и ухудшал F1 португальских.
По этим результатам выбрали языки, для которых добавили новые энкодеры. На тех же 7 217
строках оценили прирост +0,0089. Его 95%-й интервал от +0,0013 до +0,0168
не учитывает выбор языков. До усреднения сдвигов на D_select разница
с контролем составила −0,0001. Усреднение проверили после анализа dev.
На D_select разница выросла до +0,0066. [Парный 95%-й интервал](../results/round3/language-mix-shrink.json)
от −0,0102 до +0,0233 включает ноль и не учитывает выбор калибровки.

Для английского и испанского итоговые сдвиги усреднили по 2 578 примерам
dev и 9 021 внефолдовому прогнозу контрольной смеси на train.

## Обучение

Чтобы проверить метрики без обучения, перейдите к [пересчёту](#воспроизведение-релиза).
Ниже приведён порядок отдельных экспериментов с одним видимым CUDA-устройством.
Для них нужны данные, базовые энкодеры и зависимости из [второго раунда](../round2/README.md).
До запуска фолдов [проверьте модель второго раунда](../round2/README.md#проверка-нового-запуска).
При переносе на GPU скопируйте `results/` и рабочие файлы второго раунда
с теми же относительными путями. Кроме весов, для калибровки нужны
`work/round2/dev-expert-resume.{npz,json}`, `work/round2/dev-lexical-certainty.npz`
и `work/round2/lexical-certainty.json`. Выполните `python -m round2.rerun check`
в целевой копии проекта.

Протокол также описывает отвергнутые варианты. Внешний португальский классификатор,
дополнительные функции потерь и температурная калибровка в итоговую модель не вошли.

### Снимки новых энкодеров

Из корня проекта в Bash с установленными `hf` и `sha256sum` загрузите две
ревизии, указанные в [конфигурации](encoder_swap.py). В каждом новом каталоге
сохраняются идентификатор ревизии и локальные контрольные суммы файлов.

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0
run=work/cuda-runs/regional-evidence-v1
snap=work/encoder-sources
mkdir -p "$run" "$snap"
download_encoder() {
    name="$1"
    rev="$2"
    shift 2
    mkdir "$snap/$name"
    hf download "FacebookAI/$name" --revision "$rev" --local-dir "$snap/$name" \
        config.json tokenizer.json tokenizer_config.json model.safetensors "$@"
    (
        cd "$snap/$name"
        printf '%s\n' "$rev" > revision
        sha256sum config.json tokenizer.json tokenizer_config.json model.safetensors "$@" > SHA256SUMS
    )
}
download_encoder roberta-base e2da8e2f811d1448a5b465c236feacd80ffbac7b vocab.json merges.txt
download_encoder xlm-roberta-large c23d21b0620b635a76227c604d44e43a9f0ee389 sentencepiece.bpe.model
```

### Отложенные фолды и полные модели

Используйте пустой `run`. Команды выполняются в той же оболочке.
Фолд 0 служит пилотом сравнения энкодеров. Для оценки сдвигов нужны все
пять контрольных фолдов. Нейросети обучались по одному разу на каждом
своём разбиении с seed 17. Этапы `full` останавливаются, если сравнение
на фолдах не прошло условия [протокола](PROTOCOL.md).

```bash
for i in 0 1 2 3 4
do
    for v in control regional
    do
        python -m round3.region_evidence "$v" --fold "$i" --out "$run/fold$i-$v"
    done
    for v in roberta-en xlmr-large
    do
        python -m round3.encoder_swap train "$run" --fold "$i" --variant "$v" --snapshots "$snap"
        python -m round3.encoder_swap compare "$run" --fold "$i" --variant "$v"
    done
done
python -m round3.compare "$run" --output "$run/held-out-comparison.json"
python -m round3.confirm_roberta confirm "$run"
python -m round3.confirm_xlmr confirm "$run"
python -m round3.language_mix folds "$run"
python -m round3.confirm_roberta full "$run" --snapshots "$snap"
python -m round3.language_mix full "$run" --snapshots "$snap"
```

Команды `confirm` создают `roberta-confirmation.json` и `xlmr-confirmation.json`.
У XLM-R Large прирост оказался ниже 0,003, поэтому для модели на трёх языках
не запускали отдельный этап `confirm_xlmr full`. Для испанской ветки XLM-R
обучает команда `language_mix full`.

### Калибровка и выбор модели

```bash
python -m round2.rerun round3.more_lexical_data "$run" --output "$run/expanded-lexical-comparison.json"
python -m round2.rerun round3.confirm_roberta dev "$run"
python -m round2.rerun round3.offset_shrink "$run"
python -m round2.rerun round3.language_mix dev "$run"
python -m round2.rerun round3.language_mix_shrink "$run"
```

`more_lexical_data` проверяет дополнительную лексику, `confirm_roberta dev` сохраняет
`roberta-release-comparison.json`. Сохраните также файлы `.npz` с прогнозами
фолдов и `offset-shrink-prior.npz` для расчёта поправок. Сравнение калибровок
записано в `language-mix-development.json` и `language-mix-shrink.json`.
Перед оценкой новой модели [archive.py](archive.py) проверяет результаты всех
обязательных сравнений. Если результаты отбора повторили описанный выше
сценарий, зафиксируйте модель и запишите прогнозы.

```bash
python -m round2.rerun round3.archive freeze "$run" --snapshots "$snap"
python -m round2.rerun round3.archive blind "$run" --device cuda:0
```

После независимой проверки сохраните в `$run/archive-review.json` решение
рецензента, его имя, основания и суммы новых `archive-selection.json` и
`archive-predictions.json`. После переноса каталога образец находится в
`release-results/round3/archive-review.json` (в исходной копии — [здесь](../results/round3/archive-review.json)).
Первая команда ниже рассчитывает метрики, вторая размечает новые тексты из `texts.txt`.

```bash
python -m round2.rerun round3.archive score "$run"
python -m round2.rerun round3.predict "$run" --device cuda:0 < texts.txt
```

Если другие кандидаты прошли пороги отбора или не прошёл ни один, результаты
могут отличаться. Правила выбора зафиксированы в [протоколе](PROTOCOL.md).

## Воспроизведение релиза

Для пересчёта сохранённых метрик достаточно зависимостей из `requirements.txt`.
Нейросетевые веса для этой команды не нужны.

```bash
make data
python -m round3.replay
```

### Исходные веса и проверка обеих моделей

Для повторения вывода запросите у автора два архива из приложения к проекту.
Первый содержит маршрутизатор, три языковых эксперта и лексическую модель.
Второй добавляет RoBERTa, XLM-R, токенизаторы и файлы проверки. Эталонные
метки в архивы не входят. Для весов и распакованных файлов потребуется
около 12 ГиБ сверх окружения Python. Работайте в чистой копии проекта.

Проверенная среда — Linux x86-64, Python 3.12.3, PyTorch 2.8.0 с CUDA 12.8,
NVIDIA H100, GNU tar и zstd. Выполните в корне проекта в Bash.

```bash
set -eu
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt torch==2.8.0 transformers==5.27.0 \
  kernels==0.19.1 huggingface-hub==2.5.0 tokenizers==0.23.3 safetensors==0.8.0 \
  sentencepiece==0.2.2 protobuf==7.36.2
make data
make restore-weights WEIGHTS=/path/to/archives
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false
python -m round3.replay --from-weights cuda:0
```

Укажите в `WEIGHTS` каталог с двумя файлами `.tar.zst`. Перед распаковкой
команда сверит содержимое обоих архивов по SHA-256. При повторном запуске
на уже распакованных весах достаточно последней команды.

Ожидаются две строки с `1290/1290 labels match` и macro-F1
`0.5994440953800074`. Проверка читает исходные тексты, получает вероятности
девяти классов, сверяет каждую метку и пересчитывает метрику по заново
полученным ответам. При первом несовпадении наборов ответов она завершается
с ошибкой. В другой программной среде возможны численные различия.

### Новые тексты

Файл `texts.txt` должен содержать один текст на строку в кодировке UTF-8.
Команда выводит метку и её вероятность.

```bash
python -m round3.predict work/cuda-runs/regional-evidence-v1 --device cuda:0 < texts.txt
```

Для запуска на CPU укажите `--device cpu`. При инференсе программа сверяет
хэши рабочих файлов с манифестом и независимым допуском.
