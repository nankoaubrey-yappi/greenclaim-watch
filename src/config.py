"""Pre-registered experiment settings. Edit BEFORE running, then do not change."""
SEED = 42
DATASET = "climatebert/environmental_claims"   # columns: text, label (1 = environmental claim)
MODEL_NAME = "distilroberta-base"              # alternative: "climatebert/distilroberta-base-climate-f"
MAX_LEN = 128

# Metrics and success thresholds, written in advance
PRIMARY_METRIC = "F1 on positive class (label = 1)"
SECONDARY_METRICS = ["macro F1", "precision", "recall", "confusion matrix"]
MIN_GAIN_OVER_BASELINE = 0.05   # transformer must beat baseline F1 by >= 5 points
MIN_ABSOLUTE_F1 = 0.80          # adjust after seeing baseline on VALIDATION only, then freeze
