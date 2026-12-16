"""fitting.py - gradient-descent fitting, plus the tit-for-tat / win-stay-lose-shift baselines."""
import jax
import jax.numpy as np

from world import *
from bayes_tom import *

# =============================================================================================
# 6. FITTING BY GRADIENT DESCENT  (jax.value_and_grad, as in the Memonomicon, with Adam steps)
# =============================================================================================
def adam(loss, theta, args, steps=300, lr=0.05, log_every=50):
    vg = jax.jit(jax.value_and_grad(loss))
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    for t in range(1, steps + 1):
        value, g = vg(theta, *args)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        theta = theta - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if log_every and t % log_every == 0:
            print(f"   step {t:4d}  NLL {float(value):9.2f}")
    return theta, float(vg(theta, *args)[0])

# q0 is never fitted (fixed at 0.5).
# kscale = 0: partner assumed fixed.  lam frozen at 0: volatility does not change reliance on priors.
MODELS = {
    "M1 static Bayes":           dict(kscale=0., free=["beta", "rho", "c", "w0"]),
    "M2 hidden-state Bayes":     dict(kscale=1., free=["beta", "rho", "c", "w0"]),
    "M3 hidden-state + vol. trust": dict(kscale=1., free=["beta", "rho", "c", "w0", "lam"]),
}

def make_bayes_loss(spec):
    mask = np.array([p in spec["free"] for p in PARAMS])
    full = lambda theta: np.where(mask, theta, INIT_THETA)
    def loss(theta, chris, me):
        def one(ch, m):
            return nll_from_p(model_probs(full(theta), ch, spec["kscale"])[0], m)
        return jax.vmap(one)(chris, me).sum()
    return loss, full

def fit_bayes(spec, data, steps=300):
    loss, full = make_bayes_loss(spec)
    theta, nll = adam(loss, INIT_THETA, (np.asarray(data.chris), np.asarray(data.me)), steps)
    return dict(kind="bayes", spec=spec, theta=full(theta), nll=nll, k=len(spec["free"]), full=full)

def describe(theta):
    p = unpack(theta)
    return {k: round(float(v), 3) for k, v in p.items()}

# =============================================================================================
# 7. BASELINES: tit-for-tat and win-stay-lose-shift (each with an error rate and a first-round prob)
# =============================================================================================
def baseline_p(kind, theta, chris, me):
    eps, first = jax.nn.sigmoid(theta[0]), jax.nn.sigmoid(theta[1])
    prev_c, prev_m = chris[:, :-1], me[:, :-1]
    if kind == "TFT":      # copy Chris's last move
        ideal = prev_c == Action.COOPERATE
    else:                  # WSLS: cooperate after CC or DD, otherwise defect
        ideal = prev_c == prev_m
    rest = np.where(ideal, 1. - eps, eps)
    return np.concatenate([np.full((chris.shape[0], 1), first), rest], axis=1)

def fit_baseline(kind, data, steps=300):
    chris, me = np.asarray(data.chris), np.asarray(data.me)
    def loss(theta, chris, me):
        return nll_from_p(baseline_p(kind, theta, chris, me), me)
    theta, nll = adam(loss, np.zeros(2), (chris, me), steps, log_every=0)
    return dict(kind=kind, theta=theta, nll=nll, k=2)
