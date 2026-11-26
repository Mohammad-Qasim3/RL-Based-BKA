#!/usr/bin/env python3
# *-* coding:utf8 *-*

"""
类别: 调度器
名称: 遗传算法调度器 -- 针对任务的调度
作者: strong
邮件: jqjiang@hnist.edu.cn
日期: 2020年11月22日
说明:2022年5月21日修改(孙质方)
"""

import sys
import os
#from SCHEDULER.scheduler import Scheduler
#from system.computingsystem import ComputingSystem
#from UTIL.schedulerutils import SchedulerUtils
from COMPONENT.runningspan import RunningSpan
from COMPONENT.assignment import Assignment
#from COMPONENT.sequence import Sequence
#from COMPONENT.schedulinglist import SchedulingList
#from UTIL.genericutils import *
#from UTIL.logger import Logger
#from CONFIG.config import *
from itertools import permutations, product
from datetime import datetime
from copy import *
import random
#from time import *
#import matplotlib.pyplot as plt
import numpy as np

def Objectives(app, HCS, chromosome):
    #task_sequence(TS), prossor_sequence(PS)
    TS, PS = create_Task_Processor_sequence(app, HCS, chromosome)
    #print("Task Sequence")
    '''for i in range(len(TS)):
        print("i=", i, "Task", TS[i].id -1)

    print("Processor Sequence")
    for i in range(len(PS)):
        print("i=", i, "Processor", PS[i].id)

    #Makespan(MK)'''
    MK = calculate_response_time_and_cost(app, HCS, TS, PS)
    #print("Makespan", MK)
    #return TS, PS, MK
    return MK

def create_Task_Processor_sequence(app, HCS, chromosome):
    HCS.reset(app)
    processor_set = HCS.processors
    processor_number = len(processor_set)
    #print("HCS", HCS.processors)
    #HCS.init(processor_number)
    candidate_tasks = []

    #print("processor_set", processor_set)

    reset_tasks(app.tasks)
    candidate_tasks.clear()
    candidate_tasks+=app.entry_task

    tsk_sequence = []
    prossor_sequence = []
    for j in range(0, app.tasknum):
        gene = chromosome[j]
        candidate_tasks.sort(key=lambda tsk: tsk.id)
        size = len(candidate_tasks)#Number of tasks with zero entry
        # scale = 1.0 / size
        # tsk_index = self.get_index(gene, scale, size)
        tsk_index=abs(int(gene*size))%size
        #print(tsk_index)
        task = candidate_tasks[tsk_index]
        task.is_decoded = True
        tsk_sequence.append(task)
        candidate_tasks.remove(task)
        for successor in task.successors:
            if is_ready(successor):
                candidate_tasks.append(successor)

        prossor_gene = chromosome[app.tasknum+j]
        processor_set.sort(key=lambda prossor: prossor.id)
        # prossor_size = app.processor_number
        # prossor_scale = 1.0 / prossor_size
        # prossor_index = self.get_index(prossor_gene, prossor_scale, prossor_size)
        prossor_index=int(prossor_gene*processor_number)%processor_number
        processor = processor_set[prossor_index]
        prossor_sequence.append(processor)

    return tsk_sequence, prossor_sequence

def reset_tasks(tasks):
    for task in tasks:
        task.is_decoded = False

def is_ready(task):
    for predecessor in task.predecessors:
        if not predecessor.is_decoded:
            return False
    return True



def calculate_response_time_and_cost(app, HCS, task_sequence, processor_sequence):
    HCS.reset(app)  #Reset the computing system. !!!VERY IMPORTANT!!!
    MK = 0
    
    for i in range(0, app.tasknum):
        task = task_sequence[i]  # fetch task task
        processor = processor_sequence[i]  # Fetch the processor corresponding to the task task processor

        start_time = calculate_earliest_start_time(task, processor)  # the earliest available start time on the currently traversed processor
        finish_time = start_time + task.processor__computation_time[processor]  # the earliest available finish time on the currently traversed processor
        
        running_span = RunningSpan(start_time, finish_time)  # At the end of the above for loop, the most suitable processor has been found, and the running span of the task can be recorded at this point
        assignment = Assignment(processor, running_span)  # Also record the runtime environment of the task
        #print("Hello Sir", assignment.running_span.start_time, start_time)
        #print("Hello Madam", assignment.running_span.finish_time, finish_time)
        #x = input()
        task.assignment = assignment  # Set the runtime environment of the task

        task.is_assigned = True  # mark the task as assigned

        processor.resident_tasks.append(task)  # add the task to the processor's resident task set
        processor.resident_tasks.sort(key=lambda tsk: tsk.assignment.running_span.start_time)  # Sort the processor's resident tasks, in ascending order by task start time

        if finish_time > MK:
            MK = finish_time
        #scheduling_list.list[task] = assignment  #Place the task in the original scheduling list with the corresponding runtime environment.

        #makespan = calculate_makespan(scheduling_list)
        # cost = calculate_cost(self.scheduling_lists[counter])
        #scheduling_list.makespan = makespan  # Calculate the completion time of the original scheduling list
 
    return MK


'''def Allocation_processor(self, app, tasks):
    ComputingSystem.reset(app)  # 重置计算系统. !!!VERY IMPORTANT!!!

    processors = ComputingSystem.processors  # processor set

    processor = None  # global processor
    temp_task_id = []
    temp_processor_id = []

    for task in tasks:  # Iterate through the set of sorting tasks
        earliest_start_time = 0.0  # Initialize the global earliest start time to 0
        earliest_finish_time = float("inf")  # Initialize the global earliest end time to infinity

        for p in processors:  # traverse the set of processors

            earliest_start_time_of_this_processor = SchedulerUtils.calculate_earliest_start_time(task,
                                                                                                     p)  # Earliest available start time of the currently traversed processor
            earliest_finish_time_of_this_processor = earliest_start_time_of_this_processor + \
                                                         task.processor__computation_time[p]  # earliest available finish time of the current traversal processor

            if earliest_finish_time > earliest_finish_time_of_this_processor:  # If the global earliest start time is greater than the earliest available start time on the currently traversed processor, then
                earliest_start_time = earliest_start_time_of_this_processor  # Set the global earliest start time to the earliest available start time on the current traversal processor.
                earliest_finish_time = earliest_finish_time_of_this_processor  # Set the global earliest finish time to the earliest available finish time on the current traversal processor
                processor = p  # Set the global processor to the currently traversed processor

        running_span = RunningSpan(earliest_start_time,
                                       earliest_finish_time)  # At the end of the above for loop, the most suitable processor has been found, and the running span of the task can be recorded at this point.
        assignment = Assignment(processor, running_span)  # Also record the runtime environment of the task
        task.assignment = assignment  # Set the runtime environment of the task

        task.is_assigned = True  # mark the task as assigned

         processor.resident_tasks.append(task)  # add the task to the processor's resident task set
         temp_task_id.append(task.id)
         # print(processor.id)
         temp_processor_id.append(processor.id)
         processor.resident_tasks.sort(
                key=lambda tsk: tsk.assignment.running_span.start_time)  # Sort the processor's resident tasks, in ascending order of task start time
    return temp_processor_id
'''


def calculate_earliest_start_time(task, processor):
    predecessor_available_time = 0.0  # 变量, 用于记录前驱任务的最早可用时间
    processor_available_time = 0.0  # 变量, 用于记录处理器的最早可用时间

    resident_tasks = processor.resident_tasks  # 处理器的驻留任务集
    #print(task.id-1, processor.id)
    #print("resident_tasks", resident_tasks)

    #print("processor_available_time", processor_available_time)
    if resident_tasks:  # 如果驻留任务集不为空, 则:
        for t in resident_tasks:  # 遍历驻留任务集
            if t.application == task.application:  # 如果当前遍历驻留任务与实参任务属同一应用, 则:
                temp_finish_time = t.assignment.running_span.finish_time
                if processor_available_time < temp_finish_time:
                    processor_available_time = temp_finish_time  # 设置处理器的最早可用时间为最后一个驻留任务的结束时间

    #print("processor_available_time", processor_available_time);input()
    
    if task.is_entry:  # 如果实参任务为入口任务, 则:
        earliest_start_time = processor_available_time  # 设置最早启动时间为处理器的最早可用时间
    else:  # 如果实参任务不为入口任务, 则:
        for predecessor in task.predecessors:  # 遍历实参任务的直接前驱任务集
            assigned_processor_of_predecessor = predecessor.assignment.assigned_processor  # 取前驱任务所分配运行处理器
            if processor == assigned_processor_of_predecessor:  # 如果实参处理器与前驱任务所分配运行处理器为同一处理器, 则:
                communication_time = 0.0  # 置通信时间为 0
            else:  # 如果实参处理器与前驱任务所分配运行处理器不为同一处理器, 则:
                communication_time = task.predecessor__communication_time[predecessor]  # 置通信时间为二者之间的通信时间

            finish_time_of_predecessor = predecessor.assignment.running_span.finish_time  # 取前驱任务的运行结束时间

            if (finish_time_of_predecessor + communication_time) > predecessor_available_time:  # 如果前驱任务运行结束时间加上通信时间大于此时前驱任务的最早可用时间, 则:
                predecessor_available_time = finish_time_of_predecessor + communication_time  # 置前驱任务的最早可用时间为前驱任务运行结束时间与通信时间之和

        earliest_start_time = processor_available_time if processor_available_time > predecessor_available_time else predecessor_available_time  # 取前驱任务最早可用时间和处理器最早可用时间二者中最大值为实参任务最早启动时间

    return earliest_start_time  # 返回最早启动时间

