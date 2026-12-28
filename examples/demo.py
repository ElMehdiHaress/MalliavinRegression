"""Fit a sine curve to 50 noisy samples using the H1 kernel."""
import matplotlib.pyplot as plt
import numpy as np
import malliavin_regression as mr


def main():
    np.random.seed(42)
    x, y, test = mr.generate_data(50, 300, noise_var=.2)
    test.sort()
    truth = mr.payoff1D(test, "sinus")
    fit = mr.gradient_descent(x, y, mr.f0, 1, n_iter=600, step=.2)
    pred = mr.f(test, fit, mr.f0, x, y, 1, step=.2, verbose=False)
    print(f"Test RMSE against noiseless sine: {np.mean((pred-truth)**2)**.5:.4f}")
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    ax.scatter(x, y, s=18, color="#70859a", alpha=.7, label="Observations")
    ax.plot(test, truth, "--", color="#983f20", label="Sine")
    ax.plot(test, pred, color="#006b70", lw=2.3, label="H¹ fit")
    ax.set(xlabel="Input", ylabel="Response", xlim=(0, 1))
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18))
    fig.savefig("fit.png", dpi=160)


if __name__ == "__main__":
    main()
