import numpy as np
import random
import copy

# Define Solution Operators
def OP1(Sol, lb, ub):
    r = random.randint(0, len(Sol)-1)
    UpSol = Sol.copy()
    UpSol[r] = lb + (ub-lb)*random.random()
    return copy.deepcopy(UpSol)

def OP2(Sol, lb, ub):
    r1 = random.randint(0, len(Sol)-1)
    r2 = random.randint(0, len(Sol)-1)
    UpSol = Sol.copy()
    UpSol[r1] = lb + (ub-lb)*random.random()
    UpSol[r2] = lb + (ub-lb)*random.random()
    return copy.deepcopy(UpSol)

def OP3(Sol, lb, ub):
    r = random.randint(0, 20)
    UpSol = Sol.copy()
    for i in range(r):
        temp = random.randint(0, len(Sol)-1)
        UpSol[temp] = lb + (ub-lb)*random.random()
    return copy.deepcopy(UpSol)

def OP4(Sol, lb, ub):
    LB = r1 = random.randint(0, len(Sol)-1)
    UB = r2 = random.randint(0, len(Sol)-1)
    if r1 > r2:
        LB = r2
        UB = r1
    UpSol = Sol.copy()
    for i in range(LB, UB):
        UpSol[i] = lb + (ub-lb)*random.random()
    return copy.deepcopy(UpSol)

# Perform action based on selected operator
def PerformAction(sol, action, lb, ub):
    Sol = copy.deepcopy(sol)

    if action == 0:       # OP1
        UpSol = OP1(Sol, lb, ub)
        return UpSol
        
    elif action == 1:     # OP2
        UpSol = OP2(Sol, lb, ub)
        return UpSol
        
    elif action == 2:     # OP3
        UpSol = OP3(Sol, lb, ub)
        return UpSol
        
    elif action == 3:     # OP4
        UpSol = OP4(Sol, lb, ub)
        return UpSol
        
    elif action == 4:     # OP5
        UpSol = OP1(Sol, lb, ub)
        UpSol = OP3(UpSol, lb, ub)
        return UpSol
        
    elif action == 5:     # OP6
        UpSol = OP1(Sol, lb, ub)
        UpSol = OP4(UpSol, lb, ub)
        return UpSol
        
    elif action == 6:     # OP7
        UpSol = OP2(Sol, lb, ub)
        UpSol = OP3(UpSol, lb, ub)
        return UpSol
        
    elif action == 7:     # OP8
        UpSol = OP2(Sol, lb, ub)
        UpSol = OP4(UpSol, lb, ub)
        return UpSol
    #else:
        #pass
        #print("else else");input("enter")
    

# SARSA algorithm for learning action policy
def SARSA(objf, lb, ub, dim, ProbParam, sol, bestScore, QT, n_actions, n_states):
    # Define parameters
    learning_rate = 0.8
    discount_factor = 0.95
    exploration_prob = 0.2
    epochs = 100

    # Initialize random state and action
    current_state = random.randint(0, n_states - 1)
    curSol = copy.deepcopy(sol)

    # Select initial action using epsilon-greedy policy
    if random.random() < exploration_prob:
        current_action = random.randint(0, n_actions - 1)  # Explore
    else:
        current_action = int(np.argmax(QT[current_state]))  # Exploit

    # Problem parameters for objective function
    n = ProbParam[0]; m = ProbParam[1]; ETC = ProbParam[2]
    VM = ProbParam[3]; SP = ProbParam[4]
    ETime = ProbParam[5]; DTime = ProbParam[6]

    # SARSA training loop
    for epoch in range(epochs):
        # Perform action and get next solution
        next_Sol = PerformAction(curSol, current_action, lb[0], ub[0])
        next_Score = objf(next_Sol, n, m, ETC, VM, SP, ETime, DTime)

        # Define reward
        if next_Score == bestScore:
            reward = 0
            next_state = current_state
        elif next_Score < bestScore:
            reward = 1
            next_state = 1
        else:
            reward = -1
            next_state = 0

        # Choose next action using epsilon-greedy strategy
        if random.random() < exploration_prob:
            next_action = random.randint(0, n_actions - 1)  # Explore
        else:
            next_action = int(np.argmax(QT[next_state]))  # Exploit

        # Update Q-value using SARSA update rule
        X2 = reward + discount_factor * QT[next_state][next_action] - QT[current_state][current_action]
        QT[current_state][current_action] += learning_rate * X2

        # Update current solution, state, action, and best score
        curSol = next_Sol
        bestScore = next_Score
        current_state = next_state
        current_action = next_action

    return curSol, bestScore, QT
