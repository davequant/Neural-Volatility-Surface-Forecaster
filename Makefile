# One-command entry points. `make all` sets everything up and reproduces the study.
PY ?= python3
VENV := .venv
BIN := $(VENV)/bin
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu

.PHONY: all setup data snapshot history backtest report quick app dashboard notebook web test lint clean

all: setup data snapshot backtest   ## setup + download + today's snapshot + full backtest

$(BIN)/nvsf:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	# CPU-only PyTorch keeps the install small; GPU is not needed for these model sizes.
	$(BIN)/pip install torch --index-url $(TORCH_INDEX)
	$(BIN)/pip install -e ".[dev,app,ml]"

setup: $(BIN)/nvsf                  ## create .venv and install the package

data: setup                         ## download / refresh CBOE, FRED and Yahoo series
	$(BIN)/nvsf download

snapshot: setup                     ## store today's SPX option chain and rebuild surfaces (best effort)
	-$(BIN)/nvsf snapshot

history: setup                      ## one-time: SPX surfaces 2010-2023 from OptionsDX files (OPTIONSDX=folder)
	$(BIN)/pip install -e ".[history]"
	$(BIN)/nvsf history $(if $(OPTIONSDX),--path "$(OPTIONSDX)",)

backtest: setup                     ## full walk-forward study -> reports/RESULTS.md
	$(BIN)/nvsf backtest

report: setup                       ## rebuild reports/RESULTS.md from saved forecasts, no retraining
	$(BIN)/nvsf report

quick: setup                        ## fast smoke run of the whole pipeline (~1 min)
	$(BIN)/nvsf download
	$(BIN)/nvsf backtest --quick

app: setup                          ## Streamlit app (results page + dashboard) at http://localhost:8501
	$(BIN)/nvsf dashboard

dashboard: app

notebook: setup                     ## re-run the research walkthrough notebook in place
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace notebooks/research_walkthrough.ipynb

web: setup                          ## static results page -> web/build/index.html, served at http://localhost:8000
	$(BIN)/python scripts/build_results_page.py web/build/index.html
	cd web/build && ../../$(BIN)/python -m http.server 8000

test: setup                         ## offline unit tests
	$(BIN)/pytest

lint: setup
	$(BIN)/ruff check src tests scripts views streamlit_app.py

clean:
	rm -rf $(VENV) build *.egg-info
