import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from so100sysid.model import ARM_JOINTS


def tracking_plot(t: np.ndarray, curves: dict[str, np.ndarray], title: str, path: str) -> None:
    """One subplot per arm joint; curves maps label -> (T, 5) joint positions."""
    fig, axes = plt.subplots(len(ARM_JOINTS), 1, figsize=(9, 10), sharex=True)
    for j, ax in enumerate(axes):
        for label, q in curves.items():
            style = {"color": "black", "ls": "--", "lw": 1.2, "zorder": 3} if label == "measured" else {"lw": 1.4}
            ax.plot(t, q[:, j], label=label, **style)
        ax.set_ylabel(f"{ARM_JOINTS[j]}\n[rad]", fontsize=8)
    axes[0].legend(fontsize=8, ncol=len(curves))
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
