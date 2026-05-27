import random
import numpy
import time
import math
from numpy import asarray
from sklearn.preprocessing import normalize
from solution import solution

def normr(Mat):
    Mat = Mat.reshape(1, -1)
    if Mat.dtype != "float":
        Mat = asarray(Mat, dtype=float)
    B = normalize(Mat, norm="l2", axis=1)
    B = numpy.reshape(B, -1)
    return B

def randk(t):
    return 0.25 if (t % 2) == 0 else 0.75

def RouletteWheelSelection(weights):
    accumulation = numpy.cumsum(weights)
    p = random.random() * accumulation[-1]
    chosen_index = -1
    for index, acc in enumerate(accumulation):
        if acc > p:
            chosen_index = index
            break
    return chosen_index

def MVO(objf, lb, ub, dim, N, Max_time):
    WEP_Max = 1
    WEP_Min = 0.2
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    Universes = numpy.zeros((N, dim))
    for i in range(dim):
        Universes[:, i] = numpy.random.uniform(0, 1, N) * (ub[i] - lb[i]) + lb[i]

    Sorted_universes = numpy.copy(Universes)
    convergence = numpy.zeros(Max_time)

    Best_universe = numpy.zeros(dim)
    Best_universe_Inflation_rate = float("inf")

    s = solution()
    Time = 1

    while Time < Max_time + 1:
        WEP = WEP_Min + Time * ((WEP_Max - WEP_Min) / Max_time)
        TDR = 1 - (math.pow(Time, 1 / 6) / math.pow(Max_time, 1 / 6))
        Inflation_rates = numpy.zeros(N)

        for i in range(N):
            for j in range(dim):
                Universes[i, j] = numpy.clip(Universes[i, j], lb[j], ub[j])
            Inflation_rates[i] = objf(Universes[i, :])
            if Inflation_rates[i] < Best_universe_Inflation_rate:
                Best_universe_Inflation_rate = Inflation_rates[i]
                Best_universe = Universes[i, :].copy()

        sorted_Inflation_rates = numpy.sort(Inflation_rates)
        sorted_indexes = numpy.argsort(Inflation_rates)
        for newindex in range(N):
            Sorted_universes[newindex, :] = Universes[sorted_indexes[newindex], :]

        normalized_sorted_Inflation_rates = normr(sorted_Inflation_rates)
        Universes[0, :] = Sorted_universes[0, :].copy()

        for i in range(1, N):
            Back_hole_index = i
            for j in range(dim):
                r1 = random.random()
                if r1 < normalized_sorted_Inflation_rates[i]:
                    White_hole_index = RouletteWheelSelection(-sorted_Inflation_rates)
                    if White_hole_index == -1:
                        White_hole_index = 0
                    Universes[Back_hole_index, j] = Sorted_universes[White_hole_index, j]
                r2 = random.random()
                if r2 < WEP:
                    r3 = random.random()
                    if r3 < 0.5:
                        Universes[i, j] = Best_universe[j] + TDR * ((ub[j] - lb[j]) * random.random() + lb[j])
                    else:
                        Universes[i, j] = Best_universe[j] - TDR * ((ub[j] - lb[j]) * random.random() + lb[j])

        convergence[Time - 1] = Best_universe_Inflation_rate
        Time += 1

    s.best = Best_universe_Inflation_rate
    s.bestIndividual = Best_universe
    s.convergence = convergence
    return s