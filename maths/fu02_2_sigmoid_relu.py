"""Lab#FU02-2: Sigmoid & ReLU

Write the two activation functions that bend a straight line, the sigmoid (a confidence meter between 0 and 1) and ReLU (a switch that keeps positives and zeroes the rest), on whole NumPy arrays.

Companion walkthrough:
https://ml.albertprofe.dev/foundations/mlab02-2.html
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.round(1 / (1 + np.exp(-z)), 5)   # squash every element into (0, 1)

    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(0, z)                    # keep positives, zero the negatives


s = Solution()

# Example 1: sigmoid of 0 is exactly one half
print("Example 1, sigmoid([0]):    ", s.sigmoid(np.array([0.0])), "(expected [0.5])")

# Example 2: ReLU zeroes the negative value and keeps the positive one
print("Example 2, relu([-1, 0, 1]):", s.relu(np.array([-1.0, 0.0, 1.0])), "(expected [0. 0. 1.])")

# The by-hand table from the page
table = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
print("Table, sigmoid:", s.sigmoid(table))
print("Table, relu:   ", s.relu(table))

# Extreme values: the sigmoid saturates near 0 and near 1, ReLU does not
extreme = np.array([-10.0, 0.0, 10.0])
print("Extreme, sigmoid:", s.sigmoid(extreme), "(expected [0.00005 0.5 0.99995])")
print("Extreme, relu:   ", s.relu(extreme), "(expected [ 0.  0. 10.])")


# Try it

import numpy as np
import matplotlib.pyplot as plt

z = np.linspace(-8, 8, 400)        # edit me: the range of inputs

sigmoid = 1 / (1 + np.exp(-z))
relu = np.maximum(0, z)
d_sigmoid = sigmoid * (1 - sigmoid)   # sigma'(z) = sigma(z) (1 - sigma(z))
d_relu = (z > 0).astype(float)        # 0 on the left, 1 on the right

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

ax1.plot(z, sigmoid, label="sigmoid", linewidth=2)
ax1.plot(z, relu, label="ReLU", linewidth=2)
ax1.axhline(0, color="gray", linewidth=0.8)
ax1.axvline(0, color="gray", linewidth=0.8)
ax1.set_title("The functions")
ax1.set_xlabel("z")
ax1.legend()
ax1.grid(True, color="#dddddd")

ax2.plot(z, d_sigmoid, label="sigmoid'", linewidth=2)
ax2.plot(z, d_relu, label="ReLU'", linewidth=2)
ax2.axhline(0.25, color="gray", linewidth=0.8, linestyle="--")
ax2.axvline(0, color="gray", linewidth=0.8)
ax2.set_title("The slopes (dashed line: 0.25)")
ax2.set_xlabel("z")
ax2.legend()
ax2.grid(True, color="#dddddd")

fig.tight_layout()
plt.show()

for v in [-8, -4, 0, 4, 8]:
    sg = 1 / (1 + np.exp(-v))
    print(f"z = {v:3d}   sigmoid = {sg:.5f}   sigmoid' = {sg * (1 - sg):.5f}   ReLU = {max(0, v):2d}   ReLU' = {int(v > 0)}")
