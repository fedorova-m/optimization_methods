"""
Гибридный метод оптимизации: ABC + покоординатная декомпозиция, вариант № 12.
Автор: Федорова Мария Витальевна, группа: К3339.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))

Правила:
  * все компоненты гибрида — собственная реализация; scipy.optimize и другие готовые оптимизаторы запрещены;
  * не импортируйте functions.py и не используйте известный минимум: метод знает только f и bounds;
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    pop_size=30,
    limit=50,
    local_share=0.8,      # доля бюджета на локальное уточнение
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f"""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.trajectory = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан"""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.trajectory.append(x.copy())
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
            "switches": self.switches, "snapshots": self.snapshots,
            "trajectory": self.trajectory}

# ------------------------------------------------------------- компоненты гибрида
class ABC:
    def __init__(self, B, rng, pop_size, limit):
        self._B = B
        self._rng = rng
        self._pop_size = pop_size
        self._limit = limit

    def _explore(self, i, pop, values, trials, axes):
        B = self._B
        rng = self._rng

        k = rng.integers(len(pop) - 1)
        if k >= i:
            k += 1

        d = rng.choice(axes)
        phi = rng.uniform(-1, 1)

        candidate = pop[i].copy()
        candidate[d] += phi * (pop[i, d] - pop[k, d])
        candidate = B.clip(candidate)

        value = B.eval(candidate)

        if value < values[i]:
            pop[i] = candidate
            values[i] = value
            trials[i] = 0
        else:
            trials[i] += 1

    def run(self, budget, axes, base=None, name="ABC"):
        B = self._B
        rng = self._rng

        stop = min(B.nfe + budget, B.max_nfe)
        size = min(self._pop_size, stop - B.nfe)

        if size <= 0:
            return

        axes = np.asarray(axes, dtype=int)

        if base is None:
            pop = rng.uniform(B.lo, B.hi, size=(size, 2))
        else:
            pop = np.tile(base, (size, 1))
            pop[:, axes] = rng.uniform(
                B.lo[axes],
                B.hi[axes],
                size=(size, len(axes)),
            )
            pop[0] = base

        values = np.array([B.eval(x) for x in pop])
        trials = np.zeros(size, dtype=int)

        B.snap(f"{name}: start", pop)

        if size == 1:
            B.snap(f"{name}: end", pop)
            return

        while B.nfe < stop:
            for i in range(size):
                if B.nfe >= stop:
                    break

                self._explore(i, pop, values, trials, axes)

            fitness = np.where(
                values >= 0,
                1 / (1 + np.maximum(values, 0)),
                1 + np.abs(values),
            )

            probabilities = fitness / fitness.sum()

            for _ in range(size):
                if B.nfe >= stop:
                    break

                i = rng.choice(size, p=probabilities)
                self._explore(i, pop, values, trials, axes)

            i = np.argmax(trials)

            if trials[i] >= self._limit and B.nfe < stop:
                candidate = pop[i].copy()
                candidate[axes] = rng.uniform(
                    B.lo[axes], B.hi[axes]
                )

                pop[i] = candidate
                values[i] = B.eval(candidate)
                trials[i] = 0

        B.snap(f"{name}: end", pop)


def global_stage(B: Budget, rng, budget, pop_size, limit, **_):
    """Глобальный поиск методом искусственной пчелиной колонии"""
    if budget <= 0:
        return

    B.stage("ABC")
    abc = ABC(B, rng, pop_size, limit)
    abc.run(budget, axes=[0, 1])


def local_stage(B: Budget, rng, budget, pop_size, limit, **_):
    """Покоординатная декомпозиция с решением одномерных подзадач методом ABC"""
    if budget <= 0:
        return

    abc = ABC(B, rng, pop_size, limit)
    stop = min(B.nfe + budget, B.max_nfe)

    if B.best_x is None:
        base = rng.uniform(B.lo, B.hi)
        B.eval(base)
    else:
        base = B.best_x.copy()

    remaining = stop - B.nfe
    first_budget = remaining // 2
    second_budget = remaining - first_budget

    B.stage("Поиск по x1")
    abc.run(first_budget, axes=[0], base=base, name="Поиск по x1")

    if B.best_x is not None:
        base = B.best_x.copy()

    B.stage("Поиск по x2")
    abc.run(second_budget, axes=[1], base=base, name="Поиск по x2")


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    n_local = int(max_nfe * p["local_share"])
    global_stage(B, rng, max_nfe - n_local, **p)
    local_stage(B, rng, B.left, **p)
    return B.result()