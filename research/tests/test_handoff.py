import numpy as np
from lunar.handoff import KNOWN_SHARE, switch_flags


def test_switch_uses_only_time_or_private_knowledge_and_latches():
    obs = np.zeros((3,2,96), dtype=np.float32)
    obs[1,0,KNOWN_SHARE] = .85
    initial = np.zeros((3,2),bool)
    switched = switch_flags("map80",0,128,obs,initial)
    assert switched.sum()==1 and switched[1,0]
    assert np.array_equal(switched,switch_flags("map80",3,128,obs*0,switched))
    assert not switch_flags("clock25",31,128,obs,initial).any()
    assert switch_flags("clock25",32,128,obs,initial).all()
