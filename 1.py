import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import time


# Функція Розенброка
def calculate_objective(x):
    val = 100 * (x[1]  - x[0]**2)**2 + (1 - x[0])**2
    return val if np.isfinite(val) else 1e20


# Градієнт
def compute_gradient(x):
    df_dx1 = -400 * x[0] * (x[1] - x[0]**2) - 2 *(1  - x[0])
    df_dx2 = 200 * (x[1] - x[0]**2)
    return np.array([df_dx1, df_dx2])


def gradient_descent(x_init, learning_rate, max_iters,tol):
    x = x_init.astype(np.float64).copy()
    history = []
    start_time = time.time()

    for i in range(max_iters):
        f_val = calculate_objective(x)
        history.append(f_val)

        #Перевірка на розбіжність
        if f_val >1e15 or np.isnan(f_val):
            print(f"Розбіжність на ітерації {i}")
            break

        grad = compute_gradient(x)
        if np.linalg.norm(grad) < tol:
            break

        x = x - learning_rate * grad

    return history,i + 1, time.time() - start_time


x0 = np.array([-2.0, 2.0])
steps = [0.1, 0.01, 0.001]

plt.figure(figsize=(10, 6))

for gamma in steps:
    vals, iters, duration = gradient_descent(x0, gamma, 10000, 1e-4)
    print(f"Крок: {gamma}  Ітерацій: {iters}  Час: {duration:.4f}с")
    plt.plot(vals, label=f'gamma={gamma}')

plt.yscale('log')
plt.xlabel('Ітерація')
plt.ylabel('f(x)')
plt.legend()
plt.title('Збіжність градієнтного спуску')
plt.show()