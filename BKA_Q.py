"""
BKA_Q.py

BKA + Q-Learning refinement wrapper that accepts the original BKA-style objective:
    objf(appA, HCS, x)

Signature:
    BKA_Q(objf, lb, ub, Dim, pop_size, Max_iter, appA, HCS)
"""

import numpy as np
import random
import math
import time
from solution import solution
from Q_Learning import Q_learning  # your existing module

def initialization(N, dim, lb, ub):
    X = np.zeros((N, dim))
    for j in range(dim):
        X[:, j] = np.random.uniform(lb[j], ub[j], N)
    return X

def BKA_Q(objf, lb, ub, Dim, pop_size, Max_iter, appA, HCS):
    # Ensure lb/ub per-dimension lists
    if not isinstance(lb, (list, np.ndarray)):
        lb = [lb] * Dim
    if not isinstance(ub, (list, np.ndarray)):
        ub = [ub] * Dim

    # wrapper to adapt GA-style RL routines to original objf
    def ga_style_objf(x, n=None, m=None, ETC=None, VM=None, SP=None, ETime=None, DTime=None):
        return objf(appA, HCS, x)

    # dummy ProbParam for Q_learning (kept for compatibility)
    ProbParam_dummy = [None] * 7

    s = solution()
    print('BKA_Q is optimizing "' + objf.__name__ + '" (using Q-Learning refinement)')
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    Positions = initialization(pop_size, Dim, lb, ub)
    Fitness = np.array([ga_style_objf(Positions[i, :]) for i in range(pop_size)])

    Best_Fitness = np.min(Fitness)
    Best_Pos = Positions[np.argmin(Fitness), :].copy()

    n_states = 2
    n_actions = 8
    QT = [[0] * n_actions for _ in range(n_states)]

    convergence = np.zeros(Max_iter)

    for t in range(Max_iter):
        # Basic BKA style moves (simplified)
        sorted_idx = np.argsort(Fitness)
        Leader_Pos = Positions[sorted_idx[0], :].copy()

        for i in range(pop_size):
            r = random.random()
            p = 0.5
            n_factor = 0.05 * math.exp(-2 * (t / Max_iter) ** 2)
            X = Positions[i, :].copy()

            if p < r:
                X_new = X + n_factor * (1 + math.sin(r)) * X
            else:
                X_new = X * (n_factor * (2 * np.random.rand(Dim) - 1) + 1)

            X_new = np.minimum(np.maximum(X_new, lb), ub)
            fnew = ga_style_objf(X_new)
            if fnew < Fitness[i]:
                Positions[i, :] = X_new
                Fitness[i] = fnew

            # migration behaviour
            m_val = 2 * math.sin(r + math.pi / 2)
            s_idx = random.randint(0, pop_size - 1)
            r_fitness = Fitness[s_idx]
            ori_value = np.random.rand(Dim)
            cauchy_value = np.tan((ori_value - 0.5) * math.pi)

            if Fitness[i] < r_fitness:
                X_new = Positions[i, :] + cauchy_value * (Positions[i, :] - Leader_Pos)
            else:
                X_new = Positions[i, :] + cauchy_value * (Leader_Pos - m_val * Positions[i, :])

            X_new = np.minimum(np.maximum(X_new, lb), ub)
            fnew = ga_style_objf(X_new)
            if fnew < Fitness[i]:
                Positions[i, :] = X_new
                Fitness[i] = fnew

        # update best
        best_idx = np.argmin(Fitness)
        if Fitness[best_idx] < Best_Fitness:
            Best_Fitness = Fitness[best_idx]
            Best_Pos = Positions[best_idx, :].copy()

        # Q-learning refinement: pass ga_style_objf and dummy ProbParam
        try:
            QS, QB, QT = Q_learning(ga_style_objf, lb, ub, Dim, ProbParam_dummy, Best_Pos.copy(), Best_Fitness, QT, n_actions, n_states)
            if QB < Best_Fitness:
                worst_idx = np.argmax(Fitness)
                Positions[worst_idx, :] = np.minimum(np.maximum(np.array(QS), lb), ub)
                Fitness[worst_idx] = QB
                Best_Fitness = QB
                Best_Pos = Positions[worst_idx, :].copy()
        except Exception as e:
            # safe fallback — continue optimization
            print("Q-learning refinement error:", e)

        convergence[t] = Best_Fitness

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart

    # fields aligned with your previous solution object usage
    try:
        s.best = Best_Fitness
        s.bestIndividual = Best_Pos
    except:
        s.bestIndividual = Best_Pos
    s.convergence = convergence
    s.optimizer = "BKA_Q"
    s.objfname = objf.__name__

    return s
