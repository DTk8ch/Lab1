import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import time


# Функція обчислення похибки
def calculate_objective(A, b, x):
    m = len(b)
    return (1 / (2 * m)) * np.linalg.norm(A @ x - b)**2


# Градієнта
def compute_gradient(A, b, x):
    m = len(b)
    return (1 / m) * A.T @ (A @ x - b)


# Градієнтний спуск
def gradient_descent(A, b, x_init, gamma, max_iters=50):
    x = x_init.copy()
    history = []
    start_time = time.time()

    for i in range(max_iters):
        history.append(calculate_objective(A, b, x))
        grad = compute_gradient(A, b, x)
        x = x - gamma * grad

    duration = time.time() - start_time
    return history, duration


m, n = 100, 10
A = np.random.randn(m, n)
b = np.random.randn(m)
x0 = np.zeros(n)

# Розрахунок констант
beta = (1 / m) * (np.linalg.norm(A, 2)**2)
L = (1 / m) * (np.linalg.norm(A.T @ A, 2) * 20 + np.linalg.norm(A.T @ b, 2))

steps = {'0.1': 0.1, '1/beta': 1 / beta, '1/L': 1 / L}
plt.figure(figsize=(10, 6))

for label, gamma in steps.items():
    hist, duration = gradient_descent(A, b, x0, gamma)
    print(f"Крок {label}: Час {duration:.4f}с")
    plt.plot(hist, label=f'gamma={label}')

plt.xlabel('Ітерація')
plt.ylabel('Значення f(x)')
plt.legend()
plt.title('Convergence for Least Squares')
plt.show()