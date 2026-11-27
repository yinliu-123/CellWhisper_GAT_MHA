"""Run the local pretrained demo or score a specific pair list."""
import argparse
from pathlib import Path

from inference import Predictor
from inputs import drug_file, expression_file, pair_file, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--one", action="store_true")
    demo.add_argument("--output", type=Path)
    predict = commands.add_parser("predict")
    predict.add_argument("--pairs", type=Path, required=True)
    predict.add_argument("--drugs", type=Path)
    predict.add_argument("--expression", type=Path)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--coverage-output", type=Path)
    args = parser.parse_args()
    try:
        predictor = Predictor(device=args.device)
        if args.command == "demo":
            result = predictor.demo(not args.one)
        else:
            drugs = drug_file(args.drugs) if args.drugs else {}
            counts = expression_file(args.expression) if args.expression else None
            result, coverage = score(predictor, pair_file(args.pairs), drugs, counts)
            if coverage is not None and args.coverage_output:
                coverage.to_csv(args.coverage_output, index=False)
        if args.output:
            result.to_csv(args.output, index=False)
        else:
            print(result.to_csv(index=False), end="")
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
