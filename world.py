"""world.py - settings, the game (actions, payoffs) and Chris's hidden-state structure."""
from enum import IntEnum

import jax
import jax.numpy as np

# =============================================================================================
# 0. CONFIG  (edit these to match PD_data_choice.csv)
# =============================================================================================
DATA_PATH = "PD_data_choice.csv"   # same folder as the code; run from that folder
COLS = dict(
    subject="ppt_number",   # participant id
    trial="round_number",          # round number (row order is used if this column doesn't exist)
    me="p1_choice",         # participant's choice
    chris="p2_choice",      # Chris's actual choice
    p2_prob="p2_prob",      # Chris's P(cooperate) each round (.35 or .65)
)
COOPERATE_CODE = 1          # value meaning "cooperate" in the CSV's choice columns
N_ROUNDS = 80
RUN_CV = True              # 5-fold cross-validation (slow: refits every model 5 times)

# =============================================================================================
# 1. THE WORLD  (replaces BETA_HIGH / BETA_LOW and believed_opponent_probability)
# =============================================================================================
class Action(IntEnum):
    COOPERATE = 0
    DEFECT = 1

Actions = [Action.COOPERATE, Action.DEFECT]

class Mode(IntEnum):
    """Which route the participant's choice takes this round."""
    LEAN = 0     # lean on their prior preference to cooperate / defect
    LEARN = 1    # act on what they have learned about Chris

Modes = [Mode.LEAN, Mode.LEARN]

# Chris's hidden mode z and volatility h (finite domains: memo does tabular inference)
Z = [0, 1]                                   # 0 = mostly defects, 1 = mostly cooperates
H = [0, 1, 2]                                # low / medium / high volatility
P_COOP = np.array([0.25, 0.75])              # P(Chris cooperates | mode)
SWITCHES_PER_GAME = np.array([1., 4., 8.])   # the experiment: 1, 3 or 7 switches in 80 rounds
HAZARD = SWITCHES_PER_GAME / N_ROUNDS        # per-round switch probability for each h

# Payoffs from ms99MP.py (rows = participant's action, columns = Chris's action).
# TODO: replace with the experiment's payoffs if they differ.
PAY_SELF = np.array([[-1., -3.],
                     [ 0., -2.]])
PAY_OTHER = np.array([[-1.,  0.],
                      [-3., -2.]])

# Plain-JAX helpers. memo can call @jax.jit functions with scalar arguments.
@jax.jit
def pay_self(a, x):
    return PAY_SELF[a, x]

@jax.jit
def pay_other(a, x):
    return PAY_OTHER[a, x]

@jax.jit
def is_coop(x):
    return np.where(x == Action.COOPERATE, 1., 0.)

@jax.jit
def belief_at(z, h, b):                      # b is a 2x3 array: b[z, h]
    return b[z, h]

@jax.jit
def p_chris(x, z):                           # P(Chris plays x | mode z)
    return np.where(x == Action.COOPERATE, P_COOP[z], 1. - P_COOP[z])

@jax.jit
def p_switch(z2, z, h, kscale):              # transition: mode z -> z2 with hazard of volatility h
    hz = kscale * HAZARD[h]                  # kscale = 0 gives a "partner never changes" learner
    return np.where(z2 != z, hz, 1. - hz)

@jax.jit
def switches(h):
    return SWITCHES_PER_GAME[h]

@jax.jit
def trust(m, vol, w0, lam):                  # P(use learned beliefs) = sigmoid(w0 - lam * volatility)
    s = jax.nn.sigmoid(w0 - lam * vol)
    return np.where(m == Mode.LEARN, s, 1. - s)

@jax.jit
def weight(m, a, eu_self, eu_other, p_c, beta, rho, c):
    # LEARN: softmax over own payoff + rho * P(Chris is cooperative) * Chris's payoff (reciprocity)
    learned = np.exp(beta * (eu_self + rho * p_c * eu_other))
    # LEAN: P(cooperate) = sigmoid(c), whatever Chris has done
    lean = np.exp(c * is_coop(a))
    return np.where(m == Mode.LEARN, learned, lean)
