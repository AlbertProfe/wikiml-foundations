"""Lab#FU02-5: Linear Regression (Forward)

Predict with the forward pass y_hat = X w, one neuron without an activation function, and score the predictions with the mean squared error.

Companion walkthrough:
https://ml.albertprofe.dev/foundations/mlab02-5.html
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        prediction = np.matmul(X, weights)      # one weighted sum per row
        return np.round(prediction, 5)

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        error = np.mean(np.square(model_prediction - ground_truth))
        return round(error, 5)


s = Solution()

# The walkthrough from the page
X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
w = np.array([0.5, -0.5])
y = np.array([0.0, 1.0, 0.0])
pred = s.get_model_prediction(X, w)
print("Walkthrough, predictions:", pred, "(expected [-0.5 -0.5 -0.5])")
print("Walkthrough, MSE:        ", s.get_error(pred, y), "(expected 0.91667)")

# The problem example for get_error
print("Example, MSE:            ", s.get_error(np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.5, 2.0])), "(expected 0.5)")

# Plain errors cancel out: average error 0, but MSE is not 0
p_cancel = np.array([1.0, 2.0, 3.0])
y_cancel = np.array([0.0, 2.0, 4.0])
print("Average plain error:     ", round(float(np.mean(p_cancel - y_cancel)), 5), "<- looks perfect")
print("MSE of the same:         ", s.get_error(p_cancel, y_cancel), "<- not perfect")

# Adding a bias: a column of ones in X, and one more weight b
x_km = np.array([[2.0], [5.0], [10.0]])          # taxi rides in km
X_bias = np.column_stack([x_km, np.ones(len(x_km))])
w_bias = np.array([1.5, 2.0])                    # 1.50 per km, pickup fee 2.00
print("With bias column:        ", s.get_model_prediction(X_bias, w_bias), "(expected [ 5.  9.5 17. ])")

# Pitfall: element-wise multiply is not the matrix-vector product
elem = X * w
print("X * w, shape", elem.shape, ":      ", elem, "<- not the predictions")
print("np.matmul(X, w), shape", pred.shape, ":", pred)


# Try it

import numpy as np
import matplotlib.pyplot as plt

w_slope = 0.8                     # edit me: weight of x
w_bias = 1.5                      # edit me: bias, the value at x = 0

x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
y = np.array([2.3, 4.1, 4.4, 6.3, 6.9, 9.2, 8.6])   # ground truth

X = np.column_stack([x, np.ones_like(x)])           # add a column of ones for the bias
w = np.array([w_slope, w_bias])
y_hat = np.matmul(X, w)                            # forward pass

residuals = y_hat - y
mse = np.mean(np.square(residuals))
mae = np.mean(np.abs(residuals))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5))

for xi, yi, pi in zip(x, y, y_hat):
    ax1.plot([xi, xi], [yi, pi], color="gray", linewidth=1.5, zorder=1)
ax1.plot([], [], color="gray", linewidth=1.5, label="residuals")
ax1.scatter(x, y, s=60, color="tab:blue", zorder=3, label="ground truth y")
ax1.plot(x, y_hat, color="tab:orange", linewidth=2, marker="o", zorder=2, label="predictions")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_title(f"MSE = {mse:.4f}   MAE = {mae:.4f}")
ax1.legend(fontsize=8)
ax1.grid(True, color="#dddddd")

idx = np.arange(1, len(x) + 1)
ax2.bar(idx - 0.2, np.abs(residuals), width=0.4, label="absolute error |e|")
ax2.bar(idx + 0.2, np.square(residuals), width=0.4, label="squared error e^2")
ax2.axhline(1.0, color="gray", linewidth=0.8, linestyle=":")
ax2.set_xticks(idx)
ax2.set_xlabel("sample")
ax2.set_ylabel("error")
ax2.set_title("Absolute vs squared error per sample")
ax2.legend(fontsize=8)
ax2.grid(True, axis="y", color="#dddddd")

fig.tight_layout()
plt.show()

print(f"weights: slope = {w_slope}, bias = {w_bias}")
print("predictions:", np.round(y_hat, 4))
print("residuals:  ", np.round(residuals, 4))
print(f"MSE = {mse:.5f}   MAE = {mae:.5f}")
worst = int(np.argmax(np.square(residuals)))
share = np.square(residuals)[worst] / np.sum(np.square(residuals))
print(f"biggest residual: sample {worst + 1}, e = {residuals[worst]:.4f}, e^2 = {residuals[worst] ** 2:.4f}"
      f"  -> {share:.1%} of the total squared error")
