# Care Event Feature Builder

This repository provides a feature engineering pipeline
for care event prediction models.

## What this does
- Builds 30-minute interval time-series features
- Uses past 72 hours of event logs
- Outputs features for GRU-based prediction models

## Input
CSV with columns:
- ts
- resident_id
- event (urine, stool, meal, snack, drink)
- value

## Usage
```bash
python src/build_features.py \
  --events_csv data/events.csv \
  --out_csv out/features_72h.csv \
  --hours 72