"""Classify one text using a validation threshold."""

import argparse
import json

from evaluate import NAMES, THRESHOLDS, predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model", choices=NAMES, default="horizon")
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("Provide non-empty text")
    if not THRESHOLDS.exists():
        parser.error("Train both models and run python evaluate.py first")
    threshold = json.loads(THRESHOLDS.read_text())[args.model]
    probability = float(predictor(args.model)([args.text])[0])
    label = "INJECTION" if probability >= threshold else "SAFE"
    print(f"{label} injection_probability={probability:.6f}")


if __name__ == "__main__":
    main()
