import unittest
from pathlib import Path

import numpy as np

import train


class RegressionTests(unittest.TestCase):
    def test_dataset_and_split(self):
        root = Path(train.__file__).resolve().parent
        raw = train.load_auto_mpg_dataset(root / "data" / "auto-mpg.data")
        cleaned = train.clean_auto_mpg_dataset(raw)
        self.assertEqual(raw.shape, (398, 9))
        self.assertEqual(cleaned.shape, (392, 9))
        X, Y = train.prepare_numpy_matrices(cleaned)
        X_train, Y_train, X_test, Y_test = train.train_test_split(X, Y)
        self.assertEqual(X_train.shape, (6, 313))
        self.assertEqual(Y_train.shape, (1, 313))
        self.assertEqual(X_test.shape, (6, 79))
        self.assertEqual(Y_test.shape, (1, 79))
        self.assertTrue(np.isfinite(X).all())

    def test_min_max_scaling_and_inverse(self):
        X = np.array([[2., 4., 6.], [3., 3., 3.]])
        X_min, X_max = train.min_max_fit(X)
        scaled = train.min_max_transform(X, X_min, X_max)
        np.testing.assert_allclose(scaled, [[0, 0.5, 1], [0, 0, 0]])
        np.testing.assert_allclose(
            train.min_max_inverse_transform(scaled, X_min, X_max), X
        )

    def test_backward_gradients(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(2, 4))
        Y = rng.normal(size=(1, 4))
        params = list(train.initialize_parameters(2, hidden_size=3, seed=7))
        _, _, cache = train.forward(X, Y, *params)
        analytical = train.backward(X, Y, params[2], cache)
        eps = 1e-5
        for parameter, gradient in zip(params, analytical):
            numerical = np.zeros_like(parameter)
            for index in np.ndindex(parameter.shape):
                initial = parameter[index]
                parameter[index] = initial + eps
                _, loss_plus, _ = train.forward(X, Y, *params)
                parameter[index] = initial - eps
                _, loss_minus, _ = train.forward(X, Y, *params)
                parameter[index] = initial
                numerical[index] = (loss_plus - loss_minus) / (2 * eps)
            np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-7)

    def test_metrics(self):
        actual = np.array([1., 2., 3.])
        predicted = np.array([1., 3., 3.])
        metrics = train.evaluate_regression(actual, predicted)
        self.assertAlmostEqual(metrics["MSE"], 1 / 3)
        self.assertAlmostEqual(metrics["MAE"], 1 / 3)
        self.assertAlmostEqual(metrics["RMSE"], np.sqrt(1 / 3))
        self.assertAlmostEqual(metrics["R2"], 0.5)


if __name__ == "__main__":
    unittest.main()
