import pickle

import numpy as np
import pandas as pd

from pyshockflow import Driver


def test_step_files_are_assembled_by_iteration_index(tmp_path):
    """
    The file names hold at least six digits (step_000250.pik), so that sorting them as text puts
    step_1000000 before step_100250. The history must follow the iteration index, with the final
    state last, also for runs of more than 999999 iterations.
    """
    iterations = [250, 100000, 100250, 999750, 1000000, 1000250, 1331060]
    variables = ("Density", "Velocity", "Pressure", "staticInternalEnergy")

    for iterIdx in iterations:
        state = {variable: np.full(3, float(iterIdx)) for variable in variables}
        with open(tmp_path / f"step_{iterIdx:06d}.pik", "wb") as file:
            pickle.dump({"iterIdx": iterIdx, "time": 1e-6 * iterIdx, "fluidState": state}, file)
    with open(tmp_path / "model.pik", "wb") as file:
        pickle.dump({"config": None, "deviceGeometryData": None}, file)
    with open(tmp_path / "mesh.pik", "wb") as file:
        pickle.dump({}, file)
    pd.DataFrame({"iterIdx": iterations}).to_csv(tmp_path / "residuals.csv", index=False)

    history = Driver.assembleResultHistory(tmp_path, verbose=False)
    assert history["iterIdxHistory"].tolist() == iterations
    assert np.all(np.diff(history["timeHistory"]) > 0)
    for variable in variables:
        assert history["fluidStateHistory"][variable][0].tolist() == iterations

    # the range of iterations keeps the same order
    history = Driver.assembleResultHistory(tmp_path, verbose=False, iterIdxRange=(100250, 1000000))
    assert history["iterIdxHistory"].tolist() == [100250, 999750, 1000000]
