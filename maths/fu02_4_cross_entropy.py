"""Lab#FU02-4: Cross-Entropy Loss

Score how wrong a classifier's probabilities are with binary and categorical cross-entropy, which punishes confident mistakes, and clip predictions so ln(0) never breaks the computation.

Companion walkthrough:
https://ml.albertprofe.dev/foundations/mlab02-4.html
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)   # keep predictions away from 0 and 1
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return round(loss, 4)

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=1))   # sum over classes, then average over samples
        return round(loss, 4)


s = Solution()

# Example 1: binary, confident and correct
y_true_b = np.array([1.0, 0.0, 1.0])
y_pred_b = np.array([0.9, 0.1, 0.8])
print("Example 1, binary:     ", s.binary_cross_entropy(y_true_b, y_pred_b), "(expected 0.1446)")

# Example 2: categorical, one-hot labels
y_true_c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
y_pred_c = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
print("Example 2, categorical:", s.categorical_cross_entropy(y_true_c, y_pred_c), "(expected 0.1643)")

# The categorical walkthrough from the page
y_pred_w = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
print("Walkthrough, categorical:", s.categorical_cross_entropy(y_true_c, y_pred_w), "(expected 0.2899)")

# The asymmetric penalty: confident and right vs confident and wrong, true label 1
print("p = 0.99, true label 1:", s.binary_cross_entropy(np.array([1.0]), np.array([0.99])), "(small)")
print("p = 0.01, true label 1:", s.binary_cross_entropy(np.array([1.0]), np.array([0.01])), "(huge)")

# Wrong vs right from the picture: true label Cat
print("Cat 90%:", s.binary_cross_entropy(np.array([1.0]), np.array([0.9])), " Cat 10%:", s.binary_cross_entropy(np.array([1.0]), np.array([0.1])))

# Edge case: a prediction of exactly 0 is safe thanks to the epsilon clipping
print("p = 0.0, true label 1: ", s.binary_cross_entropy(np.array([1.0]), np.array([0.0])), "(finite, about -ln(1e-7))")
with np.errstate(divide="ignore"):
    print("Without clipping:      ", -np.log(0.0), "<- undefined")

# A perfect prediction gives a loss of 0
print("Perfect, binary:       ", s.binary_cross_entropy(y_true_b, y_true_b), "(expected 0.0)")


# Try it

import numpy as np
import matplotlib.pyplot as plt

p_guess = 0.1                     # edit me: the model's predicted probability that the label is 1

eps = 1e-7
p = np.linspace(0.001, 0.999, 500)
loss_y1 = -np.log(p)              # true label 1: the correct class has probability p
loss_y0 = -np.log(1 - p)          # true label 0: the correct class has probability 1 - p

g = np.clip(p_guess, eps, 1 - eps)
g_y1 = -np.log(g)
g_y0 = -np.log(1 - g)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(p, loss_y1, linewidth=2, label="true label 1:  -ln(p)")
ax.plot(p, loss_y0, linewidth=2, label="true label 0:  -ln(1 - p)")
ax.plot(p, 1 - p, linewidth=1.5, linestyle="--", color="gray", label="plain error |1 - p| (true label 1)")
ax.scatter([p_guess], [g_y1], s=70, zorder=5, color="tab:blue")
ax.scatter([p_guess], [g_y0], s=70, zorder=5, color="tab:orange")
ax.annotate(f"p = {p_guess}: loss = {g_y1:.4f}", (p_guess, g_y1), xytext=(8, 8), textcoords="offset points")
ax.annotate(f"p = {p_guess}: loss = {g_y0:.4f}", (p_guess, g_y0), xytext=(8, 8), textcoords="offset points")
ax.axvline(p_guess, color="gray", linewidth=0.8, linestyle=":")
ax.set_ylim(0, 7)
ax.set_xlabel("predicted probability p")
ax.set_ylabel("loss")
ax.set_title("Cross-entropy loss of one sample")
ax.legend(fontsize=8)
ax.grid(True, color="#dddddd")
fig.tight_layout()
plt.show()

print(f"your guess p = {p_guess}")
print(f"  true label 1: loss = {g_y1:.4f}   plain error = {abs(1 - p_guess):.4f}")
print(f"  true label 0: loss = {g_y0:.4f}   plain error = {abs(0 - p_guess):.4f}")
for v in [0.99, 0.9, 0.5, 0.1, 0.01]:
    print(f"p = {v:4}:  -ln(p) = {-np.log(v):.4f}   plain error |1 - p| = {1 - v:.4f}")
