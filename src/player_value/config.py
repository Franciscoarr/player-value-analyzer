import pandas as pd

TARGET_LEAGUE = "ES1" #Primera División Española
TRAIN_LEAGUES = ["ES1", "GB1", "IT1", "L1", "FR1"]
SEASON_START = "2025-08-15"
SEASON_END = "2026-05-24"
CUTOFF_DATE = pd.Timestamp("2026-06-12")