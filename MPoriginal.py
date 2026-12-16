import jax
import jax.numpy as np
import matplotlib.pyplot as plt

from memo import memo
from enum import IntEnum

class Action(IntEnum):
    COOPERATE = 0
    DEFECT = 1

Actions = [Action.COOPERATE, Action.DEFECT]

#rows = Player A, columns = B
cost_func_pA = np.array([
    [-1., -3.], 
    [ 0., -2.]
])

cost_func_pB = np.array([
    [-1.,  0.],
    [-3., -2.]
])

BETA_HIGH = 10.0
BETA_LOW = 0.1
#Low beta = more random

def believed_opponent_probability(belief_beta):
    expected_utilities = np.array([-2.0, -1.0])
    return jax.nn.softmax(belief_beta * expected_utilities)

@jax.jit
def cost_func_A(a, b):
    return cost_func_pA[a, b]

@jax.jit
def cost_func_B(a, b):
    return cost_func_pB[a, b]

@memo
def prisoner_dilemma[a_action: Actions, b_action: Actions](
    beta_a,
    beta_b,
    q_a_cooperate,
    q_b_cooperate
):
    #cast: [a, b]

    # A chooses
    a: chooses(x in Actions, wpp=exp(beta_a * (
            q_b_cooperate * cost_func_A(x, 0) + (1 - q_b_cooperate) * cost_func_A(x, 1)
        )))

    # B chooses
    b: chooses(y in Actions, wpp=exp(beta_b * (
            q_a_cooperate * cost_func_B(0, y) + (1 - q_a_cooperate) * cost_func_B(1, y)
        )))

    return Pr[a.x == a_action, b.y == b_action]

def run_game(beta_a, beta_b, belief_beta_a, belief_beta_b):

    # A's belief about B
    q_b = believed_opponent_probability(belief_beta_a)

    # B's belief about A
    q_a = believed_opponent_probability(belief_beta_b)

    joint = prisoner_dilemma(
        beta_a,
        beta_b,
        q_a[0],
        q_b[0]
    )

    prob_a = np.sum(joint, axis=1)
    prob_b = np.sum(joint, axis=0)

    return prob_a, prob_b

# ________________________________________________________________________________________

scens = {
    "A & B both rational": (BETA_HIGH, BETA_HIGH),

    "A rational / B irrational": (BETA_HIGH, BETA_LOW),

    "A irrational / B rational": (BETA_LOW, BETA_HIGH),

    "A & B both irrational": (BETA_LOW, BETA_LOW)
}


def plot_scenarios(belief_beta_a, belief_beta_b, title):

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    for axis, (scenario, betas) in zip(axes, scens.items()):

        beta_a, beta_b = betas

        prob_a, prob_b = run_game(
            beta_a,
            beta_b,
            belief_beta_a,
            belief_beta_b
        )

        # Cooperation and defection probabilities
        a_values = np.asarray(prob_a)
        b_values = np.asarray(prob_b)

        x = np.arange(2)
        width = 0.35

        axis.bar(
            x - width / 2,
            a_values,
            width,
            label="Player A",
            color="red"
        )

        axis.bar(
            x + width / 2,
            b_values,
            width,
            label="Player B",
            color="green"
        )

        axis.set_xticks(x)
        axis.set_xticklabels(["Cooperate", "Defect"])

        axis.set_ylim(0, 1)
        axis.set_ylabel("Probability")
        axis.set_title(scenario)

        axis.legend()
        axis.grid(axis="y", alpha=0.25)

        # quantitative labels
        for container in axis.containers:
            axis.bar_label(
                container,
                fmt="%.2f",
                padding=3,
                fontsize=9
            )

    fig.suptitle(title, fontsize=15, y=1.02)
    plt.tight_layout()

    return fig



fig1 = plot_scenarios(
    belief_beta_a=BETA_HIGH,
    belief_beta_b=BETA_HIGH,
    title="Both Believe Their Opponent is Rational"
)

plt.show()

fig2 = plot_scenarios(
    belief_beta_a=BETA_LOW,
    belief_beta_b=BETA_LOW,
    title="Both Believe Their Opponent is Irrational"
)

plt.show()