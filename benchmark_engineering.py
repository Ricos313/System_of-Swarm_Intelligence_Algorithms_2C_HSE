import os
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool

import evolopy.BAT
import evolopy.CS
import evolopy.DE
import evolopy.FFA
import evolopy.GA
import evolopy.GWO
import evolopy.HHO
import evolopy.JAYA
import evolopy.MFO
import evolopy.MVO
import evolopy.PSO
import evolopy.SCA
import evolopy.SSA
import evolopy.WOA

import warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(over='ignore', invalid='ignore')

from engineering_problems import (
    full_rolling_bearing_dynamic,
    haverly_pooling,
    heat_exchanger_case1,
    heat_exchanger_case2,
    multi_product_batch,
    alkylation
)

# Список задач с именами
problems = [
    ("Bearing", full_rolling_bearing_dynamic),
    ("Haverly", haverly_pooling),
    ("HeatEx1", heat_exchanger_case1),
    ("HeatEx2", heat_exchanger_case2),
    ("BatchPlant", multi_product_batch),
    ("Alkylation", alkylation)
]

# Все алгоритмы (имя, функция)
algorithms = [
    ("BAT", evolopy.BAT.BAT),
    ("CS", evolopy.CS.CS),
    ("DE", evolopy.DE.DE),
    ("FFA", evolopy.FFA.FFA),
    ("GWO", evolopy.GWO.GWO),
    ("HHO", evolopy.HHO.HHO),
    ("JAYA", evolopy.JAYA.JAYA),
    ("MFO", evolopy.MFO.MFO),
    ("MVO", evolopy.MVO.MVO),
    ("PSO", evolopy.PSO.PSO),
    ("SCA", evolopy.SCA.SCA),
    ("SSA", evolopy.SSA.SSA),
    ("WOA", evolopy.WOA.WOA)
]

N_RUNS = 5        # число повторных запусков
POP_SIZE = 20     # размер популяции
ITERS = 500       # число итераций

RESULTS_DIR = "results_engineering"
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_job(args):
    pname, pfunc, aname, afunc, lb, ub, dim, seed = args
    np.random.seed(seed)
    result = afunc(pfunc, lb, ub, dim, POP_SIZE, ITERS)
    return (pname, aname, seed, result.convergence)

if __name__ == "__main__":
    tasks = []
    for pname, pfunc in problems:
        lb_list = pfunc.lb.tolist()
        ub_list = pfunc.ub.tolist()
        d = pfunc.dim
        for aname, afunc in algorithms:
            for seed in range(N_RUNS):
                tasks.append((pname, pfunc, aname, afunc, lb_list, ub_list, d, seed))

    print(f"Всего задач: {len(tasks)}")
    with Pool(min(32, len(tasks))) as pool:
        results = pool.map(run_job, tasks)

    data = {}
    for (pname, aname, seed, conv) in results:
        key = (pname, aname)
        if key not in data:
            data[key] = []
        data[key].append(conv)

    for pname, _ in problems:
        plt.figure(figsize=(12, 7))
        for aname, _ in algorithms:
            key = (pname, aname)
            if key in data:
                all_conv = np.array(data[key])
                median_conv = np.median(all_conv, axis=0)
                plt.plot(median_conv, label=aname)
        plt.title(pname)
        plt.xlabel("Итерация")
        plt.ylabel("Fitness (со штрафом)")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(RESULTS_DIR, f"{pname}.png"))
        plt.close()

    print("Готово! Графики сохранены в", RESULTS_DIR)