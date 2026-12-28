import numpy as np
import malliavin_regression as mr


def test_replay_at_training_points():
    x = np.array([.1, .3, .7])
    y = np.sin(x)
    motions = [lambda t: np.stack([t, -t], axis=-1),
               lambda t: np.stack([t**2, -t**2], axis=-1)]
    fit = mr.gradient_free_descent(x, y, mr.f0, 1, n_iter=3, motions=motions)
    pred = mr.gradient_free_f(x, fit, mr.f0, x, y, 1, motions=motions)
    np.testing.assert_allclose(pred, fit[-1])
