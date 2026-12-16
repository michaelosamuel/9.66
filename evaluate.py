"""evaluate.py - model comparison, held-out check, belief check, and figures."""
import jax
import jax.numpy as np          # same convention as ms99MP.py
import matplotlib.pyplot as plt
import numpy as onp             # plain numpy, for data wrangling only
import pandas as pd

from world import *
from bayes_tom import *
from fitting import *

# =============================================================================================
# 8. EVALUATION
# =============================================================================================
def predict_fit(fit, data):
    """P(participant cooperates), teacher-forced on each participant's own history. (N, T)"""
    chris, me = np.asarray(data.chris), np.asarray(data.me)
    if fit["kind"] == "bayes":
        k = fit["spec"]["kscale"]
        return jax.vmap(lambda ch: model_probs(fit["theta"], ch, k)[0])(chris)
    return baseline_p(fit["kind"], fit["theta"], chris, me)

def comparison_table(fits, data):
    n = data.me.size
    rows = []
    for name, f in fits.items():
        p = onp.asarray(predict_fit(f, data))
        acc = ((p > 0.5) == (data.me == Action.COOPERATE)).mean()
        rows.append(dict(model=name, k=f["k"], NLL=f["nll"], AIC=2 * f["k"] + 2 * f["nll"],
                         BIC=f["k"] * onp.log(n) + 2 * f["nll"], accuracy=acc))
    return pd.DataFrame(rows).set_index("model").round(2)

def cross_validate(spec, data, folds=5, steps=300, seed=0):
    """Held-out NLL: fit on (folds-1)/folds of participants, score the rest."""
    idx = onp.random.default_rng(seed).permutation(len(data.ids))
    total = 0.
    loss, full = make_bayes_loss(spec)
    for f in range(folds):
        test = idx[f::folds]; train = onp.setdiff1d(idx, test)
        tr, te = data.take(train), data.take(test)
        theta, _ = adam(loss, INIT_THETA, (np.asarray(tr.chris), np.asarray(tr.me)), steps, log_every=0)
        total += float(loss(theta, np.asarray(te.chris), np.asarray(te.me)))
    return total

def evaluate_environment(fit, data):
    """Does the model's predicted P(Chris cooperates) track the true p2_prob?"""
    k = fit["spec"]["kscale"]
    def one(ch):
        _, bs = model_probs(fit["theta"], ch, k)
        return jax.vmap(lambda b: p_chris_coop(b, k))(bs)
    pred = onp.asarray(jax.vmap(one)(np.asarray(data.chris)))
    err = onp.abs(pred - data.p2)
    for lvl, name in enumerate(["low", "medium", "high"]):
        print(f"   {name:6s} volatility: mean |predicted - true P(Chris coop)| = {err[data.vol == lvl].mean():.3f}")
    return pred

# =============================================================================================
# 9. PLOTS + MAIN   (replaces plot_scenarios)
# =============================================================================================
def smooth(x, w=5):
    return pd.Series(onp.asarray(x)).rolling(w, min_periods=1, center=True).mean()

def plot_behavior(data, preds):
    coop = (data.me == Action.COOPERATE).astype(float)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
    for r, start in enumerate([1, 0]):
        for c, lvl in enumerate(["low", "medium", "high"]):
            sel = (data.start == start) & (data.vol == c)
            ax = axes[r, c]
            if sel.sum() == 0:
                continue
            ax.plot(smooth(coop[sel].mean(0)), "k", lw=2.5, label="humans")
            for name, p in preds.items():
                ax.plot(smooth(onp.asarray(p)[sel].mean(0)), label=name)
            ax.plot(data.p2[sel].mean(0), ":", color="gray", label="Chris P(coop)")
            ax.set_title(f"{lvl} volatility, Chris starts {'cooperative' if start else 'defecting'}")
            ax.set_ylim(0, 1); ax.set_xlabel("round"); ax.grid(alpha=.25)
    axes[0, 0].set_ylabel("P(cooperate)"); axes[1, 0].set_ylabel("P(cooperate)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Human cooperation vs. fitted models (teacher-forced)", y=1.0)
    plt.tight_layout()
    return fig

def plot_beliefs(fit, data):
    k = fit["spec"]["kscale"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex=True)
    for c, lvl in enumerate(["low", "medium", "high"]):
        i = int(onp.where(data.vol == c)[0][0])
        _, bs = model_probs(fit["theta"], np.asarray(data.chris[i]), k)
        pred = jax.vmap(lambda b: p_chris_coop(b, k))(bs)
        axes[0, c].plot(data.p2[i], ":", color="gray", label="true P(Chris coop)")
        axes[0, c].plot(onp.asarray(pred), label="believed P(Chris coop)")
        axes[0, c].set_title(f"{lvl} volatility (participant {data.ids[i]})"); axes[0, c].set_ylim(0, 1)
        for h, name in enumerate(["low", "medium", "high"]):
            axes[1, c].plot(onp.asarray(bs.sum(axis=1)[:, h]), label=f"P(h = {name})")
        axes[1, c].set_xlabel("round"); axes[1, c].set_ylim(0, 1)
    axes[0, 0].legend(fontsize=7); axes[1, 0].legend(fontsize=7)
    axes[0, 0].set_ylabel("belief about Chris"); axes[1, 0].set_ylabel("belief about volatility")
    plt.tight_layout()
    return fig
