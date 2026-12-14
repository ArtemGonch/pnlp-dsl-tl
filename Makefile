PYTHON ?= python3
DEVICE ?= cpu
EXPERT_EPOCHS ?= 6
THREADS ?= 2
export OMP_NUM_THREADS := $(THREADS)
export OPENBLAS_NUM_THREADS := $(THREADS)
export VECLIB_MAXIMUM_THREADS := $(THREADS)
export TOKENIZERS_PARALLELISM := false

.PHONY: data check experiments snapshots neural experts freeze select score-final reproduce-metrics reproduce-model report verify
data:
	mkdir -p work
	test -d work/upstream/.git || git clone https://github.com/LanguageTechnologyLab/DSL-TL.git work/upstream
	git -C work/upstream cat-file -e 44a083029be0c2fa7f304323908e808215c8eee1^{commit}
	git -C work/upstream cat-file -e 8c5831cfd45277979533d98b445cf9f831f38cd1^{commit}

check:
	$(PYTHON) -m unittest checks round2.test_protocol

experiments:
	$(PYTHON) experiment.py fit

snapshots:
	$(PYTHON) snapshots.py mbert router EN ES PT

neural:
	$(PYTHON) neural.py --device $(DEVICE) --epochs 5

experts:
	$(PYTHON) experts.py --device $(DEVICE) --epochs $(EXPERT_EPOCHS)

freeze:
	$(PYTHON) experiment.py freeze

select:
	$(PYTHON) experiment.py select

score-final:
	$(PYTHON) evaluate.py score

reproduce-metrics:
	$(PYTHON) evaluate.py reproduce

reproduce-model:
	$(PYTHON) evaluate.py reproduce-model

report:
	$(PYTHON) report.py $(REPORT_FLAGS)
	tectonic -C --outdir report report/project.tex

verify: data check reproduce-metrics
	$(PYTHON) -m round2.evaluation reproduce
	$(PYTHON) -m round2.ablation reproduce
	$(PYTHON) -m round2.seed_stability --reproduce
	$(PYTHON) -m round3.replay
	$(PYTHON) -m audits.final_comparison
	pdfinfo report/project.pdf
