import numpy as np

from whr import config
from whr.tuning import leave_one_out_choice


def test_a_person_cannot_influence_their_own_setting():
    errors = {s: np.array([1.0, 2.0]) for s in config.SUBJECTS}
    before = leave_one_out_choice(errors)[3]
    errors[3] = np.array([1e6, 0.0])
    choice = leave_one_out_choice(errors)
    assert choice[3] == before == 0
    assert choice[4] == 1
