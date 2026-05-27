import numpy
import math
import time
from solution import solution

def alpha_new(alpha, NGen):
    delta = 1 - (10**(-4) / 0.9)**(1/NGen)
    alpha = (1 - delta) * alpha
    return alpha

def FFA(objf, lb, ub, dim, n, MaxGeneration):
    alpha = 0.5
    betamin = 0.20
    gamma = 1

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    zn = numpy.ones(n)
    zn.fill(float("inf"))
    ns = numpy.zeros((n, dim))
    for i in range(dim):
        ns[:, i] = numpy.random.uniform(0, 1, n) * (ub[i] - lb[i]) + lb[i]

    Lightn = numpy.ones(n)
    Lightn.fill(float("inf"))
    convergence = []
    s = solution()

    for k in range(MaxGeneration):
        alpha = alpha_new(alpha, MaxGeneration)

        for i in range(n):
            zn[i] = objf(ns[i, :])
            Lightn[i] = zn[i]

        Index = numpy.argsort(zn)
        ns = ns[Index, :]
        Lightn = zn[Index]
        nbest = ns[0, :].copy()
        Lightbest = Lightn[0]

        scale = numpy.array([abs(ub[d] - lb[d]) for d in range(dim)])
        for i in range(n):
            for j in range(n):
                if Lightn[i] > Lightn[j]:   # j brighter
                    r = numpy.sqrt(numpy.sum((ns[i, :] - ns[j, :])**2))
                    beta0 = 1
                    beta = (beta0 - betamin) * math.exp(-gamma * r**2) + betamin
                    tmpf = alpha * (numpy.random.rand(dim) - 0.5) * scale
                    ns[i, :] = ns[i, :] * (1 - beta) + ns[j, :] * beta + tmpf

        convergence.append(Lightbest)

    s.best = Lightbest
    s.bestIndividual = nbest
    s.convergence = numpy.array(convergence)
    return s