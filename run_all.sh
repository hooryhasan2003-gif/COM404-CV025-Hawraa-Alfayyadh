#!/usr/bin/env bash
# Runs the whole project from a fresh clone: data -> features -> training -> evaluation -> report.
set -e
pip install -r requirements.txt
python data/download_data.py
python src/prepare_data.py
python src/features.py
python src/train.py
python src/evaluate.py
python src/make_report.py "$@"
