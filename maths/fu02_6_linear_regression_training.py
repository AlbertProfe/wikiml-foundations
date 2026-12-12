"""Lab#FU02-6: Linear Regression (Training)

Make the model learn: repeat the forward pass, the MSE gradient of each weight and a gradient descent step until the weights fit the data.

Companion walkthrough:
https://ml.albertprofe.dev/foundations/mlab02-6.html
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_derivative(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64], N: int, X: NDArray[np.float64], desired_weight: int) -> float:
        # note that N is just len(X)
        return -2 * np.dot(ground_truth - model_prediction, X[:, desired_weight]) / N

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.squeeze(np.matmul(X, weights))

    learning_rate = 0.01

    def train_model(
        self,
        X: NDArray[np.float64],
        Y: NDArray[np.float64],
        num_iterations: int,
        initial_weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        for _ in range(num_iterations):
            prediction = self.get_model_prediction(X, initial_weights)   # once per iteration
            for j in range(len(initial_weights)):
                gradient = self.get_derivative(prediction, Y, len(X), X, j)
                initial_weights[j] -= gradient * self.learning_rate

        return np.round(initial_weights, 5)


def mse(X, w, Y):
    return round(float(np.mean(np.square(X @ w - Y))), 5)


s = Solution()

# Example 1 from the problem.
# train_model changes the weights array in place, so pass a .copy() every time.
X1 = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
Y1 = np.array([6.0, 3.0])
w0 = np.array([0.2, 0.1, 0.6])
print("Example 1, 10 iterations:  ", s.train_model(X1, Y1, 10, w0.copy()), "(expected [0.50678 0.59057 1.27435])")

# The by-hand table from the page: 1 iteration
Xw = np.array([[1.0, 2.0], [3.0, 4.0]])
Yw = np.array([5.0, 11.0])
print("Walkthrough, 1 iteration:  ", s.train_model(Xw, Yw, 1, np.array([0.0, 0.0])), "(expected [0.38 0.54])")

# More iterations on the walkthrough data: toward the true weights [1, 2], y = x1 + 2 x2
print("\nWalkthrough data, convergence toward [1, 2]:")
for n in [10, 100, 1000, 5000, 20000]:
    w = s.train_model(Xw, Yw, n, np.array([0.0, 0.0]))
    print(f"  {n:6d} iterations: {w}   MSE = {mse(Xw, w, Yw)}")

# More iterations on Example 1
print("\nExample 1, more iterations:")
for n in [10, 100, 1000, 10000]:
    w = s.train_model(X1, Y1, n, w0.copy())
    print(f"  {n:6d} iterations: {w}   MSE = {mse(X1, w, Y1)}")


# Pitfall: the gradient sign flipped
class FlippedSign(Solution):
    def get_derivative(self, model_prediction, ground_truth, N, X, desired_weight):
        return 2 * np.dot(ground_truth - model_prediction, X[:, desired_weight]) / N   # missing minus


bad = FlippedSign()
w = np.array([0.0, 0.0])
print("\nFlipped gradient sign, walkthrough data:")
for n in range(1, 6):
    w = bad.train_model(Xw, Yw, 1, w)      # one more iteration from the last weights
    print(f"  after {n} iterations: {np.round(w, 5)}   MSE = {mse(Xw, w, Yw)}")


# Try it

import numpy as np
import matplotlib.pyplot as plt

learning_rate = 0.01              # edit me: try 0.001 (too small), 0.01 (just right), 0.08 (too large)
num_iterations = 200              # edit me: how many gradient descent steps

X = np.array([[1.0, 2.0], [3.0, 4.0]])
Y = np.array([5.0, 11.0])
true_weights = np.array([1.0, 2.0])     # y = x1 + 2 x2 fits both rows exactly

w = np.array([0.0, 0.0])
weights_history = [w.copy()]
loss_history = [np.mean(np.square(X @ w - Y))]

for _ in range(num_iterations):
    prediction = X @ w                                  # forward pass, once per iteration
    for j in range(len(w)):
        gradient = -2 * np.dot(Y - prediction, X[:, j]) / len(X)
        w[j] -= learning_rate * gradient                # gradient descent update
    weights_history.append(w.copy())
    loss_history.append(np.mean(np.square(X @ w - Y)))

weights_history = np.array(weights_history)
loss_history = np.array(loss_history)
steps = np.arange(num_iterations + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5))

ax1.plot(steps, loss_history, color="tab:red", linewidth=2)
ax1.set_xlabel("iteration")
ax1.set_ylabel("MSE loss")
ax1.set_title("MSE loss vs iteration")
if np.all(np.isfinite(loss_history)) and loss_history.max() / max(loss_history.min(), 1e-12) > 1000:
    ax1.set_yscale("symlog")
    ax1.set_title("MSE loss vs iteration (symlog scale)")
ax1.grid(True, color="#dddddd")

ax2.plot(steps, weights_history[:, 0], color="tab:blue", linewidth=2, label="w0")
ax2.plot(steps, weights_history[:, 1], color="tab:orange", linewidth=2, label="w1")
ax2.axhline(true_weights[0], color="tab:blue", linestyle="--", linewidth=1, label="true w0 = 1")
ax2.axhline(true_weights[1], color="tab:orange", linestyle="--", linewidth=1, label="true w1 = 2")
ax2.set_xlabel("iteration")
ax2.set_ylabel("weight value")
ax2.set_title("Weights during training")
if np.all(np.isfinite(weights_history)) and np.abs(weights_history).max() > 20:
    ax2.set_yscale("symlog")
    ax2.set_title("Weights during training (symlog scale)")
ax2.legend(fontsize=8)
ax2.grid(True, color="#dddddd")

fig.suptitle(f"learning rate = {learning_rate}, {num_iterations} iterations")
fig.tight_layout()
plt.show()

with np.errstate(over="ignore", invalid="ignore"):
    print(f"learning rate = {learning_rate}, iterations = {num_iterations}")
    print("start:  weights", weights_history[0], "  MSE =", round(float(loss_history[0]), 5))
    print("end:    weights", np.round(weights_history[-1], 5), "  MSE =", "%.5g" % loss_history[-1])
    print("true:   weights", true_weights)
    if not np.all(np.isfinite(loss_history)) or loss_history[-1] > loss_history[0]:
        print("The loss grew: the learning rate is too large and training diverges.")
    elif loss_history[-1] > 0.01 * loss_history[0]:
        print("The loss is still falling slowly: try more iterations or a larger learning rate.")
    else:
        print("The loss fell and the weights are moving toward the true weights.")
