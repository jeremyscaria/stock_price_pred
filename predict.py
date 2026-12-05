"""Compare next-close models for one included ticker."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from stock_prediction import TICKERS, evaluation_figure, evaluate_ticker, print_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker", choices=TICKERS, help="Ticker to evaluate")
    parser.add_argument(
        "--no-chart",
        action="store_true",
        help="Print the evaluation without opening a chart window",
    )
    args = parser.parse_args()

    result = evaluate_ticker(args.ticker)
    print_evaluation(result)
    if not args.no_chart:
        figure = evaluation_figure(result)
        plt.show()
        plt.close(figure)


if __name__ == "__main__":
    main()
