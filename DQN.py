"""
DQN.py

DQN module with a signature compatible with your Q_learning / SARSA functions:

DQN(objf, lb, ub, dim, ProbParam, sol, bestScore, QT, n_actions, n_states)

- objf: GA-style objective: objf(x, n, m, ETC, VM, SP, ETime, DTime)
- ProbParam: list or tuple passed as the problem params to objf
- sol: current solution (numpy array)
- bestScore: scalar (current best fitness)
- QT: prior DQN state (dictionary) or None
- returns (QS, QB, QT)
"""

import numpy as np
import random

def _init_QT(dim, n_actions):
    # small neural net params in QT
    hidden = min(64, max(16, dim * 2))
    QT = {
        "W1": np.random.randn(hidden, dim) * 0.01,
        "b1": np.zeros((hidden,)),
        "W2": np.random.randn(n_actions, hidden) * 0.01,
        "b2": np.zeros((n_actions,)),
        "replay": [],           # replay buffer: (s, a, r, s_next, done)
        "max_replay": 1000,
        "epsilon": 0.25,        # exploration
        "lr": 0.005,
        "gamma": 0.95,
    }
    return QT

def _forward(QT, s):
    # s: 1D array (dim,)
    z1 = np.dot(QT["W1"], s) + QT["b1"]
    a1 = np.tanh(z1)
    z2 = np.dot(QT["W2"], a1) + QT["b2"]
    return z2, a1  # Q-values, hidden activations

def _qvals(QT, s):
    q, _ = _forward(QT, s)
    return q

def _store(QT, s, a, r, s_next, done):
    buf = QT["replay"]
    if len(buf) >= QT["max_replay"]:
        buf.pop(0)
    buf.append((np.array(s, copy=True), int(a), float(r),
                None if s_next is None else np.array(s_next, copy=True), bool(done)))

def _sample(QT, batch_size):
    buf = QT["replay"]
    if len(buf) == 0:
        return []
    if batch_size >= len(buf):
        return list(buf)
    return random.sample(buf, batch_size)

def _train(QT, batch):
    if not batch:
        return
    lr = QT["lr"]
    gamma = QT["gamma"]
    # simple gradient descent updates for a small network, per-sample
    for s, a, r, s_next, done in batch:
        q_vals, a1 = _forward(QT, s)
        q_sa = q_vals[a]
        if done or s_next is None:
            target = r
        else:
            q_next = _qvals(QT, s_next)
            target = r + gamma * np.max(q_next)
        td = (target - q_sa)

        # backpropagate through linear layers with tanh activation
        # gradients
        grad_z2 = np.zeros_like(q_vals)
        grad_z2[a] = td
        # W2 gradient: grad_z2 * a1^T
        dW2 = np.outer(grad_z2, a1)
        db2 = grad_z2
        # backprop to hidden
        dz1 = (1 - a1**2) * (np.dot(QT["W2"].T, grad_z2))
        dW1 = np.outer(dz1, s)
        db1 = dz1

        # Apply small updates
        QT["W2"] += lr * dW2
        QT["b2"] += lr * db2
        QT["W1"] += lr * dW1
        QT["b1"] += lr * db1

def DQN(objf, lb, ub, dim, ProbParam, sol, bestScore, QT, n_actions, n_states):
    """
    Core DQN call with same-style parameters as Q_learning / SARSA.
    - objf: function(x, n,m,ETC,VM,SP,ETime,DTime)
    - ProbParam: list-like with at least 7 entries (passed to objf)
    - sol: numpy array (current solution)
    - bestScore: scalar
    - QT: dict model state or None
    - returns: (QS, QB, QT)
    """

    # ensure QT is model-state dict
    if QT is None:
        QT = _init_QT(dim, n_actions)
    else:
        # if QT looks like a Q-table 2D list (older Q_learning style), convert minimal state
        if isinstance(QT, list) or isinstance(QT, np.ndarray):
            QT = _init_QT(dim, n_actions)

    # normalized state representation: map sol to [0,1] using lb/ub if numeric lists passed
    lb_arr = np.array(lb, dtype=float)
    ub_arr = np.array(ub, dtype=float)
    rng = ub_arr - lb_arr
    rng[rng == 0] = 1.0
    s0 = (np.array(sol, dtype=float) - lb_arr) / rng

    # hyperparams for this call
    steps = 60                # number of internal steps to run (small)
    eps = QT.get("epsilon", 0.25)
    batch_size = 16

    current_best_score = bestScore
    current_best_sol = np.array(sol, dtype=float).copy()

    n = ProbParam[0] if ProbParam is not None and len(ProbParam) > 0 else None
    m = ProbParam[1] if ProbParam is not None and len(ProbParam) > 1 else None
    ETC = ProbParam[2] if ProbParam is not None and len(ProbParam) > 2 else None
    VM = ProbParam[3] if ProbParam is not None and len(ProbParam) > 3 else None
    SP = ProbParam[4] if ProbParam is not None and len(ProbParam) > 4 else None
    ETime = ProbParam[5] if ProbParam is not None and len(ProbParam) > 5 else None
    DTime = ProbParam[6] if ProbParam is not None and len(ProbParam) > 6 else None

    # online local search using the DQN agent
    for step_i in range(steps):
        s = s0.copy()
        sol_cur = np.array(sol, dtype=float).copy()
        score_cur = float(objf(sol_cur, n, m, ETC, VM, SP, ETime, DTime))

        # one short episode
        for t in range(6):
            # epsilon greedy
            if (random.random() < eps) or (len(QT["replay"]) < batch_size):
                a = random.randint(0, n_actions - 1)
            else:
                qvals = _qvals(QT, s)
                a = int(np.argmax(qvals))

            # action -> small perturbation of sol_cur
            # simple action mapping (keep consistent with other RL wrappers)
            if a == 0:
                candidate = sol_cur + 0.02 * (ub_arr - lb_arr) * np.random.rand(dim)
            elif a == 1:
                candidate = sol_cur - 0.02 * (ub_arr - lb_arr) * np.random.rand(dim)
            elif a == 2:
                idx = np.arange(dim)
                chosen = np.random.choice(idx, size=max(1, dim // 2), replace=False)
                candidate = sol_cur.copy()
                candidate[chosen] += 0.02 * (ub_arr[chosen] - lb_arr[chosen]) * np.random.rand(len(chosen))
            elif a == 3:
                idx = np.arange(dim)
                chosen = np.random.choice(idx, size=max(1, dim // 2), replace=False)
                candidate = sol_cur.copy()
                candidate[chosen] -= 0.02 * (ub_arr[chosen] - lb_arr[chosen]) * np.random.rand(len(chosen))
            elif a == 4:
                candidate = sol_cur * (1.0 + 0.01 * np.random.rand(dim))
            elif a == 5:
                candidate = sol_cur * (1.0 - 0.01 * np.random.rand(dim))
            elif a == 6:
                candidate = sol_cur + np.random.normal(scale=0.01, size=dim) * (ub_arr - lb_arr)
            else:
                # random reinitialization
                candidate = lb_arr + np.random.rand(dim) * (ub_arr - lb_arr)

            # clamp
            candidate = np.minimum(np.maximum(candidate, lb_arr), ub_arr)
            s_next = (candidate - lb_arr) / rng
            # compute reward (we minimize objf), reward = improvement
            new_score = float(objf(candidate, n, m, ETC, VM, SP, ETime, DTime))
            reward = float(score_cur - new_score)
            done = (new_score < current_best_score)

            # store transition
            _store(QT, s, a, reward, s_next, done)

            # train on a small sampled batch
            batch = _sample(QT, batch_size)
            _train(QT, batch)

            # update cur
            sol_cur = candidate
            s = s_next
            score_cur = new_score

            # update local best
            if score_cur < current_best_score:
                current_best_score = score_cur
                current_best_sol = sol_cur.copy()

            if done:
                break

        # decay epsilon slightly
        eps = max(0.02, eps * 0.995)
        QT["epsilon"] = eps

    QS = np.minimum(np.maximum(current_best_sol, lb_arr), ub_arr)
    QB = current_best_score
    return QS, QB, QT
