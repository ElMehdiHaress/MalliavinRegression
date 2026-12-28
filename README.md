# Nonparametric regression in Hilbert spaces

How closely can a function learned from 50 noisy observations follow a known curve? This example uses gradient descent with the kernel K(s,t) = min(s,t).

![The fitted curve, noiseless sine and noisy observations](fit.png)

## Run the experiment

From the repository root, in a fresh Python environment, run

```bash
python -m pip install -e . pytest
python examples/demo.py
python -m pytest -q
```

With seed 42 and Gaussian noise of standard deviation 0.2, the fitted curve has a root mean square error of **0.0567** against the noiseless sine at 300 held-out inputs. The script writes `fit.png`. This is one synthetic example.

## Further experiments

- [Full comparison](examples/full_comparison.py) runs two Sobolev descents, a gradient-free method, nearest neighbours, kernel ridge and Gaussian process regression. It reports Euclidean error norms with a smaller test set and illustrative iteration budgets.
- [Derivation](Learning%20in%20Hilbert%20spaces.pdf) and [original notebook](MalliavinDescent.ipynb) give the mathematical background.
- For gradient-free prediction, pass the same sequence of Brownian functions as `motions=` to both training and prediction. The [replay test](tests/test_replay.py) checks agreement at training points.

## When should gradient descent stop?

A learner can fit the noise as well as the signal. To see the effect, we repeat the sine experiment at three noise levels. Each of the 40 trials uses 50 training inputs drawn uniformly on the unit interval. The same inputs and standardised errors are reused across noise levels, so changing the noise amplitude is the only intervention.

![Median error falls initially, then rises for the noisier training sets. Shaded bands indicate variation across trials.](experiment.png)

The left panel shows the whole learning curve. The right magnifies the later updates. Each line is a median across trials and each band spans the 10th to 90th percentiles. The error is measured against the noiseless sine on a fixed grid of 201 points.

| Noise standard deviation | 300 updates | 600 updates | 1,200 updates | 2,400 updates |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.097 | 0.048 | 0.032 | 0.029 |
| 0.20 | 0.104 | 0.077 | 0.079 | 0.090 |
| 0.50 | 0.152 | 0.161 | 0.186 | 0.223 |

The lowest-noise fit keeps improving over the tested range. At the highest noise level, 300 updates give a lower median error than any later budget in the table. On real data the noiseless curve is unknown, so a held-out validation set would be needed to choose a stopping point.

### How the computation works

Starting from $f_0(t)=t$, the H¹ update with step size $\eta=0.2$ is

$$
f_{j+1}(t)=f_j(t)-\frac{2\eta}{n}\sum_{i=1}^{n}(f_j(x_i)-y_i)\min(t,x_i).
$$

For fixed training inputs the kernel matrix stays constant. The figure script diagonalises it once per trial and sums the resulting geometric series, evaluating all eight budgets without storing thousands of iterates. The [small demo](examples/demo.py) shows the direct iterative version. Its single random test set and sample size differ from the fixed evaluation grid used here.

### Reproduce this experiment

Run the [figure script](examples/experiment.py) from the repository root in a fresh Python environment.

```bash
python -m pip install numpy matplotlib
python examples/experiment.py
```

The script uses seed 42, prints the numerical summaries and writes `experiment.png`. The figures and rounded values here come from a Python 3.13 run.
