import flash_cubical as fc
import numpy as np

t = 1541
path = "../../particle-systems/rk4/mfl_solution.npy"
image = np.load(path)[t]     # 2D scalar field
image = -image
ph = fc.compute(image)

print(ph.values)                             # float64 array, shape (n, 3)
                                      # columns: birth, death, dimension
ph.plot()                             # persistence diagram
