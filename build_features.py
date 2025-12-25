# src/build_features.py
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


EVENTS = ["urine", "stool", "meal", "snack", "drink"]

FEATURE_COLS = [
    "time_since_last_urine",
    "time_since_last_stool",
    "time_since_last_meal",
    "last_meal_value",
    "time_since_last_snack",
    "last_snack_value",
    "time_since_last_drink",
    "last_drink_value",
    "meal_sum_6h",
    "meal_cnt_6h",
    "snack_sum_6h",
    "snack_cnt_6h",
    "drink_sum_6h",
    "drink_cnt_6h",
    "meal_sum_12h",
    "meal_cnt_12h",
    "snack_sum_12h",
    "snack_cnt_12h",
    "drink_sum_12h",
    "drink_cnt_12h",
    "hour_sin",
    "hour_cos",
]

def floor_to_step(ts: pd.Timestamp, step_minutes: int) -> pd.Timestamp:
    # 30分刻みに丸める（切り捨て）
    freq = f"{step_minutes}min"
    return ts.floor(freq)

def make_time_grid(end_ts: pd.Timestamp, hours: int, step_minutes: int) -> pd.DatetimeIndex:
    # end_ts を含む72hのグリッド（例: 72h=144ステップ）
    end_ts = floor_to_step(end_ts, step_minutes)
    steps = int(hours * 60 / step_minutes)
    start = end_ts - pd.Timedelta(minutes=step_minutes * (steps - 1))
    return pd.date_range(start=start, end=end_ts, freq=f"{step_minutes}min")

def _last_event_before(events_df: pd.DataFrame, t: pd.Timestamp, event: str):
    sub = events_df[(events_df["event"] == event) & (events_df["ts"] <= t)]
    if sub.empty:
        return None, 0.0
    row = sub.iloc[-1]
    return row["ts"], float(row.get("value", 0.0) or 0.0)

def _sum_cnt_window(events_df: pd.DataFrame, t: pd.Timestamp, event: str, hours: int):
    start = t - pd.Timedelta(hours=hours)
    sub = events_df[(events_df["event"] == event) & (events_df["ts"] > start) & (events_df["ts"] <= t)]
    if sub.empty:
        return 0.0, 0
    vals = sub["value"].fillna(0.0).astype(float)
    return float(vals.sum()), int(len(vals))

def build_features_for_resident(events_df: pd.DataFrame, resident_id: int, grid: pd.DatetimeIndex, clip_hours: int):
    e = events_df[events_df["resident_id"] == resident_id].sort_values("ts").copy()
    rows = []

    for t in grid:
        # time since last
        last_urine_ts, _ = _last_event_before(e, t, "urine")
        last_stool_ts, _ = _last_event_before(e, t, "stool")
        last_meal_ts, last_meal_val = _last_event_before(e, t, "meal")
        last_snack_ts, last_snack_val = _last_event_before(e, t, "snack")
        last_drink_ts, last_drink_val = _last_event_before(e, t, "drink")

        def since(ts0):
            if ts0 is None:
                return float(clip_hours)  # 未観測はクリップ上限
            h = (t - ts0) / np.timedelta64(1, "h")
            return float(min(max(h, 0.0), clip_hours))

        meal_sum_6h, meal_cnt_6h = _sum_cnt_window(e, t, "meal", 6)
        snack_sum_6h, snack_cnt_6h = _sum_cnt_window(e, t, "snack", 6)
        drink_sum_6h, drink_cnt_6h = _sum_cnt_window(e, t, "drink", 6)

        meal_sum_12h, meal_cnt_12h = _sum_cnt_window(e, t, "meal", 12)
        snack_sum_12h, snack_cnt_12h = _sum_cnt_window(e, t, "snack", 12)
        drink_sum_12h, drink_cnt_12h = _sum_cnt_window(e, t, "drink", 12)

        hour = t.hour + t.minute / 60.0
        ang = 2.0 * math.pi * (hour / 24.0)

        row = {
            "resident_id": resident_id,
            "t": t,
            "time_since_last_urine": since(last_urine_ts),
            "time_since_last_stool": since(last_stool_ts),
            "time_since_last_meal": since(last_meal_ts),
            "last_meal_value": float(last_meal_val),
            "time_since_last_snack": since(last_snack_ts),
            "last_snack_value": float(last_snack_val),
            "time_since_last_drink": since(last_drink_ts),
            "last_drink_value": float(last_drink_val),
            "meal_sum_6h": meal_sum_6h,
            "meal_cnt_6h": meal_cnt_6h,
            "snack_sum_6h": snack_sum_6h,
            "snack_cnt_6h": snack_cnt_6h,
            "drink_sum_6h": drink_sum_6h,
            "drink_cnt_6h": drink_cnt_6h,
            "meal_sum_12h": meal_sum_12h,
            "meal_cnt_12h": meal_cnt_12h,
            "snack_sum_12h": snack_sum_12h,
            "snack_cnt_12h": snack_cnt_12h,
            "drink_sum_12h": drink_sum_12h,
            "drink_cnt_12h": drink_cnt_12h,
            "hour_sin": math.sin(ang),
            "hour_cos": math.cos(ang),
        }
        rows.append(row)

    out = pd.DataFrame(rows)
    # 列順を揃える
    return out[["resident_id", "t"] + FEATURE_COLS]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events_csv", required=True, help="ts,resident_id,event,value のCSV")
    ap.add_argument("--out_csv", required=True, help="出力CSVパス")
    ap.add_argument("--hours", type=int, default=72, help="何時間分作るか（デフォ72）")
    ap.add_argument("--step_minutes", type=int, default=30, help="刻み（デフォ30）")
    ap.add_argument("--clip_hours", type=int, default=72, help="time_sinceをクリップする上限（デフォ72）")
    ap.add_argument("--end_ts", default="", help="終端時刻（空ならCSVの最大ts）")
    args = ap.parse_args()

    df = pd.read_csv(args.events_csv)
    df["ts"] = pd.to_datetime(df["ts"])
    df["event"] = df["event"].astype(str).str.strip().str.lower()
    if "value" not in df.columns:
        df["value"] = 0.0

    end_ts = pd.to_datetime(args.end_ts) if args.end_ts else df["ts"].max()
    grid = make_time_grid(end_ts, hours=args.hours, step_minutes=args.step_minutes)

    residents = sorted(df["resident_id"].unique().tolist())
    feats = []
    for rid in residents:
        feats.append(build_features_for_resident(df, rid, grid, clip_hours=args.clip_hours))
    out = pd.concat(feats, ignore_index=True)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print("saved:", args.out_csv, "rows:", len(out), "residents:", len(residents))

if __name__ == "__main__":
    main()