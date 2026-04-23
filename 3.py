import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import time


def calculate_objective(x, mode):
    f_x = np.log(1 + x) if mode == 1 else np.log(2 + x)
    return 0.5 * (x - f_x)**2


# Градієнт
def compute_gradient(x, mode):
    if mode == 1:
        f_x, df_x = np.log(1 + x), 1 / (1 + x)
    else:
        f_x, df_x = np.log(2 + x), 1 / (2 + x)
    return (x - f_x) * (1 - df_x)


def run_task(mode, L, label):
    x = 1.5
    history = []
    gamma = 1 / L
    start_time = time.time()

    print(f"\n {label} (gamma = 1/L)")
    for i in range(101):
        obj = calculate_objective(x, mode)
        history.append(obj)
        if i % 10 == 0:
            print(f"Іт {i}: x = {x:.4f}, g(x) = {obj:.6f}")
        x = x - gamma * compute_gradient(x, mode)

    return history, time.time() - start_time


L1, L2 = 1.0, 0.5

h1, t1 = run_task(1, L1, "g1: ln(1+x)")
h2, t2 = run_task(2, L2, "g2: ln(2+x)")

plt.figure(figsize=(10, 6))
plt.plot(h1, label='g1 (ln(1+x))')
plt.plot(h2, label='g2 (ln(2+x))')
plt.xlabel('Ітерація')
plt.ylabel('g(x)')
plt.legend()
plt.title('Fixed Point Convergence Rate')
plt.show()