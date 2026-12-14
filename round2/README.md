# Повторное сравнение DSL-TL

На dev сравнили экспертов с лексической моделью и без неё. В [протоколе](PROTOCOL.md) описано правило выбора конфигурации. В основном README приведён [порядок оценки на архивном тесте](../README.md#как-проводили-оценку). В качестве контроля взяты [языковые эксперты первого раунда](../results/metrics.json).

## Пересчёт результатов релиза

Из корня распакованного релиза в окружении Python 3.13 выполните `make data`,
`python -m round2.evaluation reproduce` и `python -m round2.ablation reproduce`.
Метрики пересчитываются по сохранённым ответам.
Устойчивость к смене начальных состояний проверяется по [протоколу](SEED_CHECK.md)
командой `python -m round2.seed_stability --reproduce`. Для вывода исходной моделью
нужны рабочие файлы из [перечня](../results/round2/inference_replay.json).
Они входят в [отдельное приложение с весами](../round3/README.md#исходные-веса-и-проверка-обеих-моделей).
Собственные веса можно получить повторным обучением.

## Обучение и повтор поиска

В новой распаковке перенесите поставляемый `results/` в `release-results/`.
Выполните команды ниже из корня этой копии. Для приведённого варианта нужен
Apple MPS, Git, Make, доступ к Hugging Face и достаточно места для весов и
состояний оптимизаторов. Для CPU укажите `DEVICE=cpu` в Make и `--device cpu`
в обоих вызовах `round2.resume_experts` и в `round2.mdeberta`. Предсказания на другом устройстве
могут различаться.

```bash
python -m pip install -r round2/requirements.txt
make data
python -m unittest checks round2.test_protocol
make experiments snapshots neural experts DEVICE=mps EXPERT_EPOCHS=20 PYTHON=python
mkdir -p work/extra-epochs
mv work/experts-20.npz work/experts-20.json work/extra-epochs/
make freeze PYTHON=python
python -m round2.resume_experts --ceiling 10
python -m round2.resume_experts --reconcile
python -m round2.lexical
hf download microsoft/mdeberta-v3-base config.json tokenizer_config.json spm.model pytorch_model.bin \
  --revision a0484667b22365f84929a935b5e50a51f71f159d
python -m round2.mdeberta --epochs 5 --micro 8
python -m round2.dev
```

В исходном опыте остановили дополнительное обучение из-за нехватки места на диске. Режим `EXPERT_EPOCHS=20` нужен потому, что только в нём `experts.py` сохраняет промежуточные состояния шестой эпохи
`work/{EN,ES,PT}-epoch6.pt`. От них `round2.resume_experts` продолжает обучение до десятой эпохи.
Перенос `experts-20.npz` и `experts-20.json` исключает дополнительную модель
из первой фиксации параметров и прогнозов. Файлы `experts-6.*` и `work/experts-bundle/training-6.json`
понадобятся дальше. Чтобы отличить повтор поиска от проверки исходной версии,
сравнивайте новые метрики и предсказания с `release-results/`.

В итоговой модели английский эксперт использует веса восьмой эпохи,
испанский четвёртой, португальский третьей. Вес лексической модели
равен 0,30. mBERT и mDeBERTa использовались для сравнения кандидатов.

## Оценка

Чтобы заново получить предсказания первого контроля для архивного сравнения,
попросите независимого рецензента проверить новый `results/freeze.json`.
Его `results/preselection_review.json` должен содержать `freeze_sha256`
с контрольной суммой этого файла. После допуска выполните `make select PYTHON=python`.
Для поиска на dev эта операция не нужна.

```bash
python -m round2.evaluation select
python -m round2.evaluation audit-dev --device mps
python -m round2.evaluation blind --device mps
python -m round2.ablation collect
```

Для CPU укажите `--device cpu` у `audit-dev` и `blind`.

`round2.ablation collect` сравнивает два фиксированных рецепта на dev. Для
повтора из релиза достаточно сохранённых предсказаний. Повторный подбор и
разметка теста для этого не нужны.

## Проверка нового запуска

В исходном эксперименте отдельный ИИ-агент проверял модель, параметры и прогнозы.
После `blind` рецензент проверяет три файла из `results/round2/` и записывает
решение по образцу `release-results/round2/pretest_review.json`. Поля
`selection_sha256`, `dev_replay_sha256` и `predictions_sha256` относятся к
файлам нового запуска в том же порядке, что и в команде ниже.

```bash
shasum -a 256 results/round2/{selection,dev_replay,predictions}.json
```

Укажите, кто и что проверил (`reviewer`, `evidence`). Для продолжения нужно
решение `APPROVED` в поле `verdict`.
Сохраните заключение как `results/round2/pretest_review.json`. Старое
заключение к новым весам не подходит. Время запуска и задержки меняются
даже при одинаковых прогнозах.

Для оценки второго раунда на архиве после допуска выполните
`python -m round2.evaluation score`. Команда использует результаты `make select`
первого раунда и записывает `results/round2/metrics.json`. Для запуска следующего
раунда открывать архивную разметку не требуется.

```bash
python -m round2.rerun check
printf '%s\n' 'London shares closed higher today.' | python -m round2.rerun round2.predict --device cpu
```

Команда `rerun` привязывает одну операцию к проверенному набору файлов.
Она сверяет решение рецензента, результаты проверки на dev, предсказания
и выбранную конфигурацию, включая допустимые сдвиги. Перед выводом проверяются
файлы моделей. Команда `check` дополнительно сверяет контрольные суммы прогнозов
на dev и их описаний для калибровки третьего раунда.
Третий этап рассчитан на экспертов с лексической моделью веса 0,30 и
регуляризацией 0,005. Если отбор привёл к другой конфигурации, остановитесь
на её собственном результате. Оригинальные результаты остаются в `release-results/`.
