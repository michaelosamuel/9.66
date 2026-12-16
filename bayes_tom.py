"""bayes_tom.py - the model: memo belief update + decision, and the 80-round loop."""
import jax
import jax.numpy as np

from memo import memo

from world import *

# =============================================================================================
# 2. memo: THE BAYESIAN THEORY OF MIND   (this is the Bayes step; memo does the arithmetic)
# =============================================================================================
# b[z, h] = participant's current belief P(Chris's mode = z, volatility = h).
# Arrays go into a memo as parameters annotated with "..." (Handbook: "Advanced usage").
#
# One call performs predict + observe + normalise:
#    prior b -> "Chris's mode may have switched" -> "Chris played a_obs" -> posterior
# Maths:  b_new(z', h)  proportional to  P(a_obs | z') * sum_z b(z, h) * T_h(z -> z')
@memo
def update[a_obs: Actions, z_new: Z, h_new: H](b: ..., kscale):
    observer: thinks[
        chris: chooses(z in Z, h in H, wpp=belief_at(z, h, b)),
        chris: chooses(z2 in Z, wpp=p_switch(z2, z, h, kscale)),
        chris: chooses(x in Actions, wpp=p_chris(x, z2))
    ]
    observer: observes [chris.x] is a_obs
    observer: chooses(zg in Z, hg in H, wpp=E[chris.z2 == zg and chris.h == hg])
    return E[observer.zg == z_new and observer.hg == h_new]

# =============================================================================================
# 3. memo: THE PARTICIPANT'S DECISION   (replaces prisoner_dilemma)
# =============================================================================================
# Same mental model of Chris, but no observation: the participant predicts Chris's next move,
# then picks a route (LEAN / LEARN) and an action. Parameters (all scalars, so differentiable):
#   beta  choice sharpness      rho  weight on Chris's payoff when Chris seems cooperative
#   c     prior lean (+ coop)   w0, lam  trust = sigmoid(w0 - lam * expected switches)
# Output: probability of each action [COOPERATE, DEFECT].
@memo
def decide[act: Actions](b: ..., beta, rho, c, w0, lam, kscale):
    participant: thinks[
        chris: chooses(z in Z, h in H, wpp=belief_at(z, h, b)),
        chris: chooses(z2 in Z, wpp=p_switch(z2, z, h, kscale)),
        chris: chooses(x in Actions, wpp=p_chris(x, z2))
    ]
    participant: chooses(m in Modes, wpp=trust(m, E[switches(chris.h)], w0, lam))
    participant: chooses(a in Actions, wpp=weight(
        m, a,
        E[pay_self(a, chris.x)], E[pay_other(a, chris.x)], E[is_coop(chris.x)],
        beta, rho, c))
    return E[participant.a == act]

# ---- helpers: read a belief as "P(Chris cooperates next)" ----
def predict_modes(b, kscale):
    """P(z', h) after allowing for a possible switch."""
    hz = kscale * HAZARD
    return b * (1. - hz) + b[::-1] * hz

def p_chris_coop(b, kscale):
    """Participant's predicted probability that Chris cooperates next round."""
    return (predict_modes(b, kscale).sum(axis=1) * P_COOP).sum()

def belief_update(b, a, kscale):
    return update(b, kscale)[a]

def p_cooperate(b, p, kscale):
    return decide(b, p["beta"], p["rho"], p["c"], p["w0"], p["lam"], kscale)[Action.COOPERATE]

# =============================================================================================
# 4. RUNNING THE MODEL OVER 80 ROUNDS   (replaces run_game)
# =============================================================================================
PARAMS = ["beta", "rho", "c", "w0", "lam", "q0"]
# Unconstrained values. beta, rho -> softplus; q0 -> sigmoid. Also used for frozen parameters.
INIT_THETA = np.array([2.95, 0.54, 0., 1., 0., 1.5])

def unpack(theta):
    return dict(beta=jax.nn.softplus(theta[0]), rho=jax.nn.softplus(theta[1]), c=theta[2],
                w0=theta[3], lam=theta[4], q0=jax.nn.sigmoid(theta[5]))

def initial_belief(q0):
    """The participant's starting belief about Chris, before round 1: P(cooperative mode) = q0,
    volatility uniform. q0 is not fitted (it stays at 0.5, i.e. a uniform 1/6 per cell)."""
    return np.outer(np.stack([1. - q0, q0]), np.ones(3) / 3.)

def model_probs(theta, chris, kscale):
    """chris: (T,) Chris's actual moves. Returns P(participant cooperates) per round and the
    belief used for each decision. Round t only uses rounds before t."""
    p = unpack(theta)
    def step(b, a_t):
        p_coop = p_cooperate(b, p, kscale)
        return belief_update(b, a_t, kscale), (p_coop, b)
    _, (p_coop, beliefs) = jax.lax.scan(step, initial_belief(p["q0"]), chris)
    return p_coop, beliefs

def nll_from_p(p_coop, me):
    p_me = np.where(me == Action.COOPERATE, p_coop, 1. - p_coop)
    return -np.sum(np.log(np.clip(p_me, 1e-6, 1.)))
