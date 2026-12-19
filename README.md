# FinTech Credit Risk Analytics

[![Project checks](https://github.com/aashishraju06-cmd/FinTech-Credit-Risk-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/aashishraju06-cmd/FinTech-Credit-Risk-Analytics/actions/workflows/ci.yml)

An educational classification workflow with deterministic synthetic borrower records, a small logistic-regression baseline, and a Streamlit dashboard for basic model metrics.

## Run it

Requires Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python generate_data.py
python model.py
streamlit run app.py
```

The model uses a reproducible random 80/20 split and reports accuracy, precision, and recall. Metrics are computed from generated data and should not be presented as production performance.

## Verify

```bash
python -m unittest discover -s . -p "test_*.py"
```

GitHub Actions installs the dashboard dependency, runs the model, checks Python syntax, and runs the test suite.

## Responsible use

All rows are synthetic. This project is not a lending tool and has not been validated for fairness, calibration, regulatory compliance, or use on real applicants. A production credit model requires suitable representative data, domain review, governance, and monitoring.
