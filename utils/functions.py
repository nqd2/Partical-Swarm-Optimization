import numpy as np

class ObjectiveFunction:
    def __init__(self, dim=2):
        self.name = "Unknown"
        self.known_best_pos = np.zeros(dim)
        self.known_best_val = 0.0
        self.default_bounds = [-10, 10]
        self.center = np.zeros(dim)

    def set_center(self, x, y):
        """Shift the center of the function (only has clear effect with Sphere)."""
        self.center = np.array([x, y])
        self.known_best_pos = self.center


class SphereFunction(ObjectiveFunction):
    def __init__(self, dim=2):
        super().__init__(dim)
        self.name = "Sphere"
        self.default_bounds = [-10, 10]

    def __call__(self, x: np.ndarray) -> float:
        """Sphere function with shiftable center: (x - center)^2."""
        return np.sum((x - self.center)**2)


class RosenbrockFunction(ObjectiveFunction):
    def __init__(self, dim=2):
        super().__init__(dim)
        self.name = "Rosenbrock"
        self.known_best_pos = np.ones(dim)
        self.default_bounds = [-2, 3]

    def __call__(self, x: np.ndarray) -> float:
        val = 0
        for i in range(len(x) - 1):
            val += 100 * (x[i+1] - x[i]**2)**2 + (1 - x[i])**2
        return val

class RastriginFunction(ObjectiveFunction):
    def __init__(self, dim=2):
        super().__init__(dim)
        self.name = "Rastrigin"
        self.default_bounds = [-5.12, 5.12]

    def __call__(self, x: np.ndarray) -> float:
        A = 10
        return A * len(x) + np.sum(x**2 - A * np.cos(2 * np.pi * x))