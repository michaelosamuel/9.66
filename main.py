"""main.py - run everything:  python main.py"""
#import jax.numpy as np

print('1')
import matplotlib.pyplot as plt

from world import RUN_CV
from bayes_tom import unpack
from data import load_data
from fitting import MODELS, fit_bayes, fit_baseline, describe
from evaluate import (predict_fit, comparison_table, cross_validate, evaluate_environment,
                      plot_behavior, plot_beliefs)

def main():
    data = load_data()

    fits = {}
    for name, spec in MODELS.items():
        print(f"fitting {name} ...")
        fits[name] = fit_bayes(spec, data, steps = 500)
        print("  ", describe(fits[name]["theta"]))
    for kind in ("TFT", "WSLS"):
        fits[kind] = fit_baseline(kind, data)

    print("\nModel comparison (lower NLL/AIC/BIC is better):")
    print(comparison_table(fits, data))

    full = fits["M3 hidden-state + vol. trust"]
    lam = float(unpack(full["theta"])["lam"])
    print(f"\nhypothesis check: lam = {lam:.3f}  (lam > 0 means that more volatility -> more reliance on the prior lean)")

    print("\nDoes M3 infer Chris correctly?")
    evaluate_environment(full, data)

    if RUN_CV:
        print("\n5-fold held-out NLL:")
        for name, spec in MODELS.items():
            print(f"   {name}: {cross_validate(spec, data):.1f}")

    preds = {n: predict_fit(f, data) for n, f in fits.items()}
    plot_behavior(data, preds).savefig("behavior.png", dpi=150, bbox_inches="tight")
    plot_beliefs(full, data).savefig("beliefs.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
