import random
import numpy
import math
from solution import solution
import time

def WOA(objf, lb, ub, dim, SearchAgents_no, Max_iter):
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    Leader_pos = numpy.zeros(dim)
    Leader_score = float("inf")

    Positions = numpy.zeros((SearchAgents_no, dim))
    for i in range(dim):
        Positions[:, i] = (
            numpy.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i]
        )

    convergence_curve = numpy.zeros(Max_iter)
    s = solution()
    t = 0

    while t < Max_iter:
        for i in range(SearchAgents_no):
            for j in range(dim):
                Positions[i, j] = numpy.clip(Positions[i, j], lb[j], ub[j])
            fitness = objf(Positions[i, :])
            if fitness < Leader_score:
                Leader_score = fitness
                Leader_pos = Positions[i, :].copy()

        a = 2 - t * (2 / Max_iter)
        a2 = -1 + t * (-1 / Max_iter)

        for i in range(SearchAgents_no):
            r1 = random.random()
            r2 = random.random()
            A = 2 * a * r1 - a
            C = 2 * r2
            b = 1
            l = (a2 - 1) * random.random() + 1
            p = random.random()

            for j in range(dim):
                if p < 0.5:
                    if abs(A) >= 1:
                        rand_leader_index = math.floor(SearchAgents_no * random.random())
                        X_rand = Positions[rand_leader_index, :]
                        D_X_rand = abs(C * X_rand[j] - Positions[i, j])
                        Positions[i, j] = X_rand[j] - A * D_X_rand
                    elif abs(A) < 1:
                        D_Leader = abs(C * Leader_pos[j] - Positions[i, j])
                        Positions[i, j] = Leader_pos[j] - A * D_Leader
                else:
                    distance2Leader = abs(Leader_pos[j] - Positions[i, j])
                    Positions[i, j] = (
                        distance2Leader * math.exp(b * l) * math.cos(l * 2 * math.pi)
                        + Leader_pos[j]
                    )

        convergence_curve[t] = Leader_score
        t += 1

    s.best = Leader_score
    s.bestIndividual = Leader_pos
    s.convergence = convergence_curve
    return s