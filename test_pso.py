from evolopy.PSO import PSO
import numpy as np

def sphere(x):
    return sum(x**2)

res = PSO(sphere, -5, 5, 10, 20, 100)  # dim=10, pop=20, iter=100
print("Лучшее значение (best):", res.best)
print("Кривая сходимости первые 5 точек:", res.convergence[:5])