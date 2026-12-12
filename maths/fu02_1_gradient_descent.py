"""Lab#FU02-1: Gradient descent from scratch

Walk downhill on f(x) = x^2 one small step at a time, using the slope f'(x) = 2x to pick the direction and the learning rate to pick the step size.

Companion walkthrough:
https://ml.albertprofe.dev/foundations/mlab02-1.html
"""

def get_minimizer(iterations, learning_rate, init):
    minimizer = init

    for _ in range(iterations):
        derivative = 2 * minimizer                       # slope of x**2 at the current x
        minimizer = minimizer - learning_rate * derivative  # step the other way

    return round(minimizer, 5)


class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        return get_minimizer(iterations, learning_rate, init)


# Example 1: zero iterations returns init unchanged
print("Example 1:", get_minimizer(0, 0.01, 5), "(expected 5)")

# Example 2: ten small steps from 5
print("Example 2:", get_minimizer(10, 0.01, 5), "(expected 4.08536)")

# The by-hand table from the page: init=10, alpha=0.1, 3 steps
print("By hand:  ", get_minimizer(3, 0.1, 10), "(expected 5.12)")

# A negative start is the mirror image of a positive one
print("Mirror:   ", get_minimizer(10, 0.01, -5), "(expected -4.08536)")

# The class wrapper gives the same answer
print("Class:    ", Solution().get_minimizer(10, 0.01, 5))

# Many steps: we arrive at the bottom
print("200 steps:", get_minimizer(200, 0.1, 10), "(close to 0)")


# Try it

import matplotlib.pyplot as plt


def trace(learning_rate, init=5.0, steps=10):
    xs = [init]
    for _ in range(steps):
        x = xs[-1]
        xs.append(x - learning_rate * 2 * x)   # the same update rule
    return xs


rates = [0.01, 0.1, 0.9, 1.1]   # edit me
names = {0.01: "too small", 0.1: "good", 0.9: "overshoots", 1.1: "diverges"}

print("step " + "".join(f"{'a=' + str(a):>12}" for a in rates))
traces = {a: trace(a) for a in rates}
for step in range(11):
    print(f"{step:4d} " + "".join(f"{traces[a][step]:12.4f}" for a in rates))

fig, ax = plt.subplots(figsize=(7, 4))
for a in rates:
    ax.plot(traces[a], marker="o", markersize=3, label=f"alpha = {a} ({names.get(a, '')})".replace(" ()", ""))
ax.axhline(0, color="gray", linewidth=1, linestyle="--")
ax.set_xlabel("step")
ax.set_ylabel("x")
ax.set_ylim(-12, 12)
ax.set_title("Same start, four learning rates")
ax.legend(fontsize=8)
ax.grid(True, color="#dddddd")
fig.tight_layout()
plt.show()
