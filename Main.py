#import sys
#import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import random
import statistics
#from time import *
#import tracemalloc

#from CONFIG.config import *
#from UTIL.logger import Logger
from COMPONENT.application import Application
from service.applicationservice import ApplicationService
from system.computingsystem import ComputingSystem
from UTIL.genericutils import readfile

#from UTIL.genericutils import print_list
#from SCHEDULER.task.heftscheduler import HeftScheduler
#from SCHEDULER.task.geneticscheduler import GeneticScheduler
#from SCHEDULER.task.Evolutionscheduler import EvolutionScheduler
#from SCHEDULER.task.wolfscheduler import wolfScheduler
#from datetime import datetime
from Makespan import Objectives
from BKA_Q import BKA_Q
from BKA import BKA
from BKA_DQN import BKA_DQN
from BKA_SARSA import BKA_SARSA
from MBKA import MBKA


INF = float("inf")  #Floating-point numbers are infinity
F = False
T = True
#Generating Applications
appA = Application("A")

#Computing system initialization
#processor_number = 3
processor_number = 3
HCS = ComputingSystem()
HCS.init(processor_number, appA)

#Read File
filename=["Ligo_30_0.xml","Ligo_100_0.xml","Ligo_1000_0.xml",
          "Montage_25_0.xml","Montage_100_0.xml",
          "Montage_1000_0.xml","Epigenomics_24_0.xml","Epigenomics_100_0.xml",
          "Epigenomics_997_0.xml"]
file_ms = {"Ligo_30_0.xml":777.237, "Ligo_100_0.xml":2357.118,
           "Ligo_1000_0.xml":71771.596, "Montage_25_0.xml":39.781,
           "Montage_100_0.xml":150.665,
           "Montage_1000_0.xml":4972.339}

computation_time_matrix,communication_time_matrix = readfile(filename[6])

#Total Task
task_number = len(computation_time_matrix)

#Dummy Cost Matrix (Useless)
computation_cost_matrix = [[0.00]*processor_number]*task_number

'''

computation_time_matrix = [
    [11.00, 13.00, 9.00], [10.00, 15.00, 11.00], [9.00, 12.00, 14.00],
    [11.00, 16.00, 10.00], [15.00, 11.00, 19.00], [12.00, 9.00, 5.00],
    [10.00, 14.00, 13.00], [11.00, 15.00, 10.00]
]
computation_cost_matrix = [
    [0.00, 0.00, 0.00], [0.00, 0.00, 0.00], [0.00, 0.00, 0.00],
    [0.00, 0.00, 0.00], [0.00, 0.00, 0.00], [0.00, 0.00, 0.00],
    [0.00, 0.00, 0.00], [0.00, 0.00, 0.00],
]
communication_time_matrix = [
    [INF, 11.00, 17.00, 14.00, 11.00, INF, INF, INF],
    [INF, INF, INF, INF, INF, 13.00, INF, INF],
    [INF, INF, INF, INF, INF, 10.00, INF, INF],
    [INF, INF, INF, INF, INF, 19.00, 13.00, INF],
    [INF, INF, INF, INF, INF, INF, 27.00, INF],
    [INF, INF, INF, INF, INF, INF, INF, 21.00],
    [INF, INF, INF, INF, INF, INF, INF, 13.00],
    [INF, INF, INF, INF, INF, INF, INF, INF]
]

task_number = 8
#genetic = GeneticScheduler("Genetic")  #R2GA'''

# Initializing Applications
ApplicationService.init_application(appA, task_number, computation_time_matrix, computation_cost_matrix, communication_time_matrix, HCS)

#Genetic Algorithm 

#bestchromosome =[0.32,0.67,0.51,0.98,0.24,0.76,0.43,0.35,0.55,0.2,0.11,0.86,0.19,0.46,0.91,0.63]
#bestchromosome = []
#for i in range(task_number*2):
#    gene = random.random()
#    bestchromosome.append(gene)



#MH Parameters 
lb = -100
ub = 100
dim = 2*task_number
pop_size = 100
Max_iter = 100
objf = Objectives

# -----------------------------
# Add a dummy ProbParam (used by BKA_DQN implementation that expects ProbParam)
# If you later update BKA_DQN to accept appA,HCS, remove this and revert call.
# -----------------------------
ProbParam_dummy = [None] * 7

##Setting Average Parameters
AvgIndex = 5

#Calling loop for fixed number of times.
BP1 = BP2 = BP3 = BP4 = BP5 = 0 #Best Position
BF1 = BF2 = BF3 = BF4 = BF5 = float('inf') #Best fitness
BFL1 = []; BFL2 = []; BFL3 = []; BFL4 = []; BFL5 = [] #Best Fitness values list 
Loss1 = []; Loss2 = []; Loss3 = []; Loss4 = []; Loss5 = [] #For average convergence curve
BLoss1 = []; BLoss2 = []; BLoss3 = []; BLoss4 = []; BLoss5 = [] #For the best convergence curve
AT1 = AT2 = AT3 = AT4 = AT5 = [] #List Average Time 

for i in range(AvgIndex):
    BKA_QSol = BKA_Q(objf, lb, ub, dim, pop_size , Max_iter, appA, HCS)
    best_fit1 = BKA_QSol.best
    best_pos1 = BKA_QSol.bestIndividual
    AT1.append(BKA_QSol.executionTime)    
    Loss1.append(list(BKA_QSol.convergence))
    BFL1.append(best_fit1)
    if best_fit1 < BF1:
        BF1 = best_fit1
        BP1 = best_pos1
        BLoss1 = BKA_QSol.convergence

    # BKA_DQN in your project expects ProbParam (7th arg) — pass placeholder
    BKA_DQNSol = BKA_DQN(objf, lb, ub, dim, pop_size, Max_iter, appA, HCS)
    best_fit2 = BKA_DQNSol.best
    best_pos2 = BKA_DQNSol.bestIndividual
    AT2.append(BKA_DQNSol.executionTime)    
    Loss2.append(list(BKA_DQNSol.convergence))
    BFL2.append(best_fit2)
    if best_fit2 < BF2:
        BF2 = best_fit2
        BP2 = best_pos2
        BLoss2 = BKA_DQNSol.convergence

    BKA_SARSASol = BKA_SARSA(objf, lb, ub, dim, pop_size , Max_iter, appA, HCS)
    best_fit3 = BKA_SARSASol.best
    best_pos3 = BKA_SARSASol.bestIndividual
    AT3.append(BKA_SARSASol.executionTime)    
    Loss3.append(list(BKA_SARSASol.convergence))
    BFL3.append(best_fit3)
    if best_fit3 < BF3:
        BF3 = best_fit3
        BP3 = best_pos3
        BLoss3 = BKA_SARSASol.convergence
        '''

    MBKASol = MBKA(objf, lb, ub, dim, pop_size, Max_iter, appA, HCS)
    best_fit4 = MBKASol.best
    best_pos4 = MBKASol.bestIndividual
    AT4.append(MBKASol.executionTime)    
    Loss4.append(list(MBKASol.convergence))
    BFL4.append(best_fit4)
    if best_fit4 < BF4:
        BF4 = best_fit4
        BP4 = best_pos4
        BLoss4 = MBKASol.convergence
        '''

    BKASol = BKA(objf, lb, ub, dim, pop_size , Max_iter, appA, HCS)
    best_fit5 = BKASol.best
    best_pos5 = BKASol.bestIndividual
    AT5.append(BKASol.executionTime)    
    Loss5.append(list(BKASol.convergence))
    BFL5.append(best_fit5)
    if best_fit5 < BF5:
        BF5 = best_fit5
        BP5 = best_pos5
        BLoss5 = BKASol.convergence


#-------Code to Column wise sum of nested list
def column_sum(lst,AveIndex ):
    return [sum(i)/AveIndex for i in zip(*lst)]


Loss1 = column_sum(Loss1, AvgIndex)
MBF1 = statistics.mean(BFL1)
SDBF1 = statistics.stdev(BFL1)
AET1 = statistics.mean(AT1)

Loss2 = column_sum(Loss2, AvgIndex)
MBF2 = statistics.mean(BFL2)
SDBF2 = statistics.stdev(BFL2)
AET2 = statistics.mean(AT2)

Loss3 = column_sum(Loss3, AvgIndex)
MBF3 = statistics.mean(BFL3)
SDBF3 = statistics.stdev(BFL3)
AET3 = statistics.mean(AT3)
'''
Loss4 = column_sum(Loss4, AvgIndex)
MBF4 = statistics.mean(BFL4)
SDBF4 = statistics.stdev(BFL4)
AET4 = statistics.mean(AT4)
'''

Loss5 = column_sum(Loss5, AvgIndex)
MBF5 = statistics.mean(BFL5)
SDBF5 = statistics.stdev(BFL5)
AET5 = statistics.mean(AT5)


print("BKA_Q", "Mean=", MBF1, "SD=", SDBF1, "Average Time", AET1)
print("BKA_DQN", "Mean=", MBF2, "SD=", SDBF2, "Average Time", AET2)
print("BKA_SARSA", "Mean=", MBF3, "SD=", SDBF3, "Average Time", AET3)
#print("MBKA", "Mean=", MBF4, "SD=", SDBF4, "Average Time", AET4)
print("BKA", "Mean=", MBF5, "SD=", SDBF5, "Average Time", AET5)


#convergence curve

#y = list(range(1, Max_iter+1-10))
y = list(range(1, Max_iter+1))
plt.ylabel('Makespan', fontsize=12, fontweight = 'bold')
plt.xlabel('Iterations', fontsize=12, fontweight = 'bold')
plt.xticks(fontsize=10, fontweight='bold')
plt.yticks(fontsize=10, fontweight='bold')
font_properties = fm.FontProperties(weight='bold')
plt.plot(y, Loss1)
plt.plot(y, Loss2)
plt.plot(y, Loss3)
#plt.plot(y, Loss4)
plt.plot(y, Loss5)
plt.title( 'Covergence Curve (Epigenomics 24)', fontsize=14, fontweight = 'bold')
plt.legend(prop=font_properties)
plt.legend(['BKA-Q', 'BKA-DQN', 'BKA-SARSA', 'BKA'], prop=font_properties)
plt.show()

#Best convergence curve
y = list(range(1, Max_iter+1))
plt.ylabel('Makespan', fontsize=12, fontweight = 'bold')
