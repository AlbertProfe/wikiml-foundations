"""Lab#FU02-3: Softmax

Turn a list of raw scores (logits) into positive probabilities that add up to 1, and keep the exponentials safe with the subtract-the-max trick.

Companion walkthrough:
https://ml.albertprofe.dev/foundations/mlab02-3.html
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        shifted = z - np.max(z)             # largest logit becomes 0: no overflow
        exps = np.exp(shifted)              # every value positive, differences amplified
        return np.round(exps / np.sum(exps), 4)   # shares that add up to 1


s = Solution()

# Example 1: the largest logit gets the largest share
z1 = np.array([1.0, 2.0, 3.0])
print("Example 1, softmax([1, 2, 3]):", s.softmax(z1), "(expected [0.09   0.2447 0.6652])")

# Example 2: equal logits give a uniform distribution
z2 = np.array([1.0, 1.0, 1.0])
print("Example 2, softmax([1, 1, 1]):", s.softmax(z2), "(expected [0.3333 0.3333 0.3333])")

# The logits from the picture at the top: Cat 2.0, Dog 1.0, Bird 0.1
z3 = np.array([2.0, 1.0, 0.1])
print("Picture, [2.0, 1.0, 0.1]:     ", s.softmax(z3), "(expected [0.659  0.2424 0.0986])")

# Negative logits: the output is still positive and adds up to 1
z4 = np.array([2.0, 1.0, -3.0])
print("Negative logits [2, 1, -3]:   ", s.softmax(z4), "sum =", round(float(s.softmax(z4).sum()), 4))

# Large logits: the shift keeps every exponential at most 1
z5 = np.array([1000.0, 1000.0, 1000.0])
print("Large logits [1000, 1000, 1000]:", s.softmax(z5), "(expected [0.3333 0.3333 0.3333])")

# The naive version, without the shift, overflows
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(z5) / np.sum(np.exp(z5))
print("Naive, no shift:               ", naive, "<- overflow")

# Every output adds up to 1 (up to rounding)
for z in [z1, z2, z3, z4, z5]:
    print("sum of softmax =", round(float(s.softmax(z).sum()), 4))


# Try it

import numpy as np
import matplotlib.pyplot as plt

z = np.array([2.0, 1.0, 0.1])     # edit me: three logits, as in the picture at the top
labels = ["Cat", "Dog", "Bird"]


def softmax(v):
    shifted = v - np.max(v)       # the same safe recipe as Lab#FU02-3
    exps = np.exp(shifted)
    return exps / np.sum(exps)


sigmoid = 1 / (1 + np.exp(-z))
probs = softmax(z)
temperatures = [0.5, 1.0, 2.0]
by_temp = {T: softmax(z / T) for T in temperatures}

print("logits:  ", z)
print("sigmoid: ", np.round(sigmoid, 4), "sum =", round(float(sigmoid.sum()), 4), "<- not a distribution")
print("softmax: ", np.round(probs, 4), "sum =", round(float(probs.sum()), 4))
for T in temperatures:
    print(f"softmax with T = {T}: ", np.round(by_temp[T], 4))

x = np.arange(len(z))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

ax1.bar(x - 0.2, sigmoid, width=0.4, label="sigmoid (each on its own)")
ax1.bar(x + 0.2, probs, width=0.4, label="softmax (all together)")
ax1.set_xticks(x, labels)
ax1.set_ylim(0, 1)
ax1.set_title("Sigmoid vs softmax")
ax1.legend(fontsize=8)
ax1.grid(True, axis="y", color="#dddddd")

width = 0.25
for k, T in enumerate(temperatures):
    ax2.bar(x + (k - 1) * width, by_temp[T], width=width, label=f"T = {T}")
ax2.set_xticks(x, labels)
ax2.set_ylim(0, 1)
ax2.set_title("Softmax at three temperatures")
ax2.legend(fontsize=8)
ax2.grid(True, axis="y", color="#dddddd")

fig.tight_layout()
plt.show()
