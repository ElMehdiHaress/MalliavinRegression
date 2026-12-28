"""How noise affects kernel regression. Run from the repository root."""
import numpy as np
import matplotlib.pyplot as plt


def main():
    np.random.seed(42)
    colors = ("#00766e", "#c55324", "#344e93")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.set_prop_cycle(color=colors)
    grid = np.linspace(0, 1, 201)
    truth = np.sin(2*np.pi*grid)
    steps = np.array([1, 10, 50, 100, 300, 600, 1200, 2400])
    for sd in (.05, .2, .5):
        np.random.seed(42)
        trials = []
        for _ in range(40):
            x = np.random.rand(50)
            y = np.sin(2*np.pi*x) + sd*np.random.randn(50)
            kernel = np.minimum.outer(x, x)
            cross = np.minimum.outer(grid, x)
            values, vectors = np.linalg.eigh(kernel)
            # Sum the linear H1 descent recurrence over each iteration budget.
            factors = -np.expm1(np.log1p(-.4*values[:, None]/50)*steps) / values[:, None]
            coef = vectors @ (factors * (vectors.T @ (y-x))[:, None])
            pred = grid[:, None] + cross @ coef
            trials.append(np.sqrt(np.mean((pred-truth[:, None])**2, axis=0)))
        lo, mid, hi = np.quantile(trials, [.1, .5, .9], axis=0)
        print(sd, np.round(mid, 3))
        a.semilogx(steps, mid, "o-", label=f"σ = {sd}")
        b.semilogx(steps[3:], mid[3:], "o-", label=f"σ = {sd}")
        b.fill_between(steps[3:], lo[3:], hi[3:], alpha=.1)
    a.set(title="Learning the sine curve", xlabel="Gradient updates", ylabel="Median RMSE")
    b.set(title="Later updates across 40 trials", xlabel="Gradient updates", ylabel="RMSE")
    for ax in (a, b):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=9)
    fig.savefig("experiment.png", dpi=170)


if __name__ == "__main__":
    main()
