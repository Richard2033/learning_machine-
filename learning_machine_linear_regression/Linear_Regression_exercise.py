import numpy as np
import matplotlib.pyplot as plt
import copy
import math


def load_data():
    data = np.loadtxt('/learning_machine_linear_regression\data\ex1data1.txt', delimiter=',')
    X = data[:, 0]
    y = data[:, 1]
    return X, y


def load_data_multi():
    data = np.loadtxt('/learning_machine_linear_regression\data\ex1data2.txt', delimiter=',')
    X = data[:, :2]
    y = data[:, 2]
    return X, y


x_train, y_train = load_data()

plt.scatter(x_train, y_train, marker='x', c='b')
plt.title('Profits vs. Population per city')
plt.xlabel('Population per city')
plt.ylabel('Profits')


def compute_cost(X, y, w, b):
    X = X.reshape(-1, 1)
    m = X.shape[0]
    cost_sum = 0
    f_wb = X @ w + b
    # calculate cost
    total_cost = (1 / (2 * m)) * np.sum((f_wb - y) ** 2)
    return total_cost


def compute_gradient(X, y, w, b):
    X = X.reshape(-1, 1)
    m = X.shape[0]
    err = X @ w + b - y
    dj_dw = (1 / m) * (X.T @ err)
    dj_db = (1 / m) * np.sum(err)
    return dj_dw, dj_db


def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters):

    m = len(X)
    J_history = []
    w_history = []
    w = copy.deepcopy(w_in)
    b = b_in
    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        if i < 100000:  # prevent resource exhaustion
            cost = cost_function(X, y, w, b)
            J_history.append(cost)

        if i % math.ceil(num_iters / 10) == 0:
            w_history.append(w)
            print(f"Iteration {i} | Cost: {float(J_history[-1]):8.2f}")
    return w, b, J_history, w_history


# initialize fitting parameters. Recall that the shape of w is (n,)
initial_w = np.array([0.])
initial_b = 0.

# some gradient descent settings
iterations = 1500
alpha = 0.01
w, b, _, _ = gradient_descent(x_train, y_train, initial_w, initial_b,
                              compute_cost, compute_gradient, alpha, iterations)




predicted=3.5*w+b

predicted2=7.0*w+b
print(f"Predicted: {predicted}, Predicted2: {predicted2}")