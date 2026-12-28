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
