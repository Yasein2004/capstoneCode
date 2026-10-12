import numpy as np
import matplotlib.pyplot as plt


def plot_termination_rate(terminated, truncated, window=50, target=0.80, save_path=None):
    """
    terminated, truncated: one bool per finished episode (the values from the
    last env.step() of each episode), in the order the episodes finished.

    Plots the rolling fraction of episodes that ended by true termination vs.
    being cut off by the step cap, with a target line (default 80%).
    """
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    assert len(terminated) == len(truncated), "lists must be the same length"

    # If both flags are True on the same step, count it as terminated.
    truncated = truncated & ~terminated

    n = len(terminated)
    window = min(window, n)
    kernel = np.ones(window) / window

    term_rate = np.convolve(terminated.astype(float), kernel, mode="valid")
    trunc_rate = np.convolve(truncated.astype(float), kernel, mode="valid")
    x = np.arange(window, n + 1)  # episode index at the end of each window

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, term_rate, label="terminated", color="tab:green")
    ax.plot(x, trunc_rate, label="truncated (hit step cap)", color="tab:red")
    ax.axhline(target, color="k", linestyle="--", linewidth=1,
               label=f"target ({target:.0%} terminated)")
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Fraction of last {window} episodes")
    ax.set_ylim(0, 1.02)
    ax.set_title("Terminated vs truncated episodes")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    print(f"Overall: {terminated.mean():.1%} terminated, "
          f"{truncated.mean():.1%} truncated over {n} episodes")
    print(f"Last {window} episodes: {term_rate[-1]:.1%} terminated")

    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()
    return term_rate, trunc_rate


# Usage:
#   terminated_log, truncated_log = [], []
#   ... at the end of each episode:
#       terminated_log.append(terminated)
#       truncated_log.append(truncated)
#   plot_termination_rate(terminated_log, truncated_log, window=50, target=0.8)
