"""
Command-Line Inference Utility for DiagnoWise.

Usage:
    python infer.py itching skin_rash nodal_skin_eruptions
    python infer.py --model multinomial_nb high_fever headache chills
"""

from __future__ import annotations

import argparse
import json
import sys

from ml.predictor import AVAILABLE_MODELS, DiseasePredictor


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run DiagnoWise symptom-based disease risk assessment from the CLI."
    )
    parser.add_argument(
        "symptoms",
        nargs="*",
        default=["itching", "skin_rash", "nodal_skin_eruptions"],
        help="Symptom keys to evaluate (defaults to sample skin symptoms if omitted).",
    )
    parser.add_argument(
        "--model",
        default="soft_voting_ensemble",
        choices=list(AVAILABLE_MODELS.keys()),
        help="Trained classifier artifact to use for inference.",
    )
    args = parser.parse_args()

    try:
        predictor = DiseasePredictor(model_name=args.model)
        result = predictor.predict(args.symptoms)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
