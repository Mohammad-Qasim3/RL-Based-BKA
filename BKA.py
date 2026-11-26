import numpy as np

import random
import math
from solution import solution
import time

def initialization(N, dim, lb, ub):
    X = np.zeros((N, dim))
    for i in range(dim):
        X[:, i] = np.random.uniform(lb[i], ub[i], N)
    return X



def BKA(objf, lb, ub, Dim, pop_size, Max_iter, appA, HCS):
    # Ensure lb/ub are lists for each dimension
    if not isinstance(lb, list):
        lb = [lb] * Dim
    if not isinstance(ub, list):
        ub = [ub] * Dim

    s = solution()
    print('BKA is optimizing "' + objf.__name__ + '"')
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    # Initialize positions and fitness
    Positions = initialization(pop_size, Dim, lb, ub)
    Fitness = np.array([objf(appA, HCS, Positions[i, :]) for i in range(pop_size)])

    # Find initial best
    Best_Fitness = np.min(Fitness)
    Best_Pos = Positions[np.argmin(Fitness), :].copy()

    # Store convergence
    Convergence_curve = np.zeros(Max_iter)

    # Main optimization loop
    for t in range(Max_iter):
        # Sort by fitness (lowest is best)
        sorted_indices = np.argsort(Fitness)
        Leader_Pos = Positions[sorted_indices[0], :].copy()
        Leader_Fit = Fitness[sorted_indices[0]]

        # Attack and migrate behaviors for each agent
        for i in range(pop_size):
            r = random.random()
            p = 0.5
            n = 0.05 * math.exp(-2 * (t / Max_iter) ** 2)
            X = Positions[i, :].copy()

            # Attacking behavior
            if p < r:
                X_new = X + n * (1 + math.sin(r)) * X
            else:
                X_new = X * (n * (2 * np.random.rand(Dim) - 1) + 1)
            # Boundary check
            X_new = np.minimum(np.maximum(X_new, lb), ub)
            Fitness_new = objf(appA, HCS, X_new)
            if Fitness_new < Fitness[i]:
                Positions[i, :] = X_new
                Fitness[i] = Fitness_new

            # Migration behavior
            m = 2 * math.sin(r + math.pi / 2)
            s_idx = random.randint(0, pop_size-1)
            r_fitness = Fitness[s_idx]
            ori_value = np.random.rand(Dim)
            cauchy_value = np.tan((ori_value - 0.5) * math.pi)

            if Fitness[i] < r_fitness:
                X_new = Positions[i, :] + cauchy_value * (Positions[i, :] - Leader_Pos)
            else:
                X_new = Positions[i, :] + cauchy_value * (Leader_Pos - m * Positions[i, :])
            # Boundary check
            X_new = np.minimum(np.maximum(X_new, lb), ub)
            Fitness_new = objf(appA, HCS, X_new)
            if Fitness_new < Fitness[i]:
                Positions[i, :] = X_new
                Fitness[i] = Fitness_new

        # Update best solution so far
        best_index = np.argmin(Fitness)
        if Fitness[best_index] < Best_Fitness:
            Best_Fitness = Fitness[best_index]
            Best_Pos = Positions[best_index, :].copy()

        Convergence_curve[t] = Best_Fitness

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart

    s.best = Best_Fitness
    s.bestIndividual = Best_Pos
    s.convergence = Convergence_curve
    s.optimizer = "BKA"
    s.objfname = objf.__name__

    return s
