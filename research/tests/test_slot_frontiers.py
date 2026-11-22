import numpy as np
import pytest

from lunar.env import BatchEnv
from lunar.slot_env import SlotEnv
from lunar.slot_frontiers import proposals, CLOSEST


def room(n=1):
    grids = np.zeros((n,24,24),np.uint8)
    grids[:,12,12] = 3
    return grids


def test_private_map_invariance_when_other_rover_knows_changed_hazards_and_science():
    grids = room(2)
    grids[1,15,12:14] = 1
    grids[1,16,11] = 2
    # The south-facing rover sees these cells at launch. The north-facing
    # rover cannot see them. Changing global target/POI denominators must
    # also leave the latter rover's proposals alone.
    with SlotEnv(2) as e:
        e.reset(grids)
        local,_ = e.local()
        np.testing.assert_array_equal(local[0,0],local[1,0])
        assert not np.array_equal(local[0,1],local[1,1])
        assert e.audit()["target"][0] != e.audit()["target"][1]
        rng = np.random.default_rng(971)
        for w in [*np.eye(7), *rng.normal(size=(40,7))]:
            for margin in (-1,2,999):
                actions = proposals(e,w,margin)
                assert actions[0,0] == actions[1,0]


def test_distinct_private_goal_weights_in_batch_and_unmodified_original_engine():
    g = room(2)
    weights = np.array([CLOSEST,[1,0,3,0,1,0,0]],np.float32)
    with SlotEnv(2) as e, BatchEnv(2,horizon=512) as baseline:
        e.reset(g)
        baseline.reset(g)
        first = proposals(e,weights,-1)
        # The closest frontier is at the observer's feet, requiring a turn.
        # Heading and outward-sector weights can instead advance into surveyed space.
        assert np.all(first[0] != 2) and np.all(first[1] == 2)
        np.testing.assert_array_equal(proposals(baseline,weights,-1),first)
        for i in (0,1):
            with e.clone([i]) as copy:
                np.testing.assert_array_equal(proposals(copy,weights[i],-1)[0],first[i])
        state = e.state()
        for w in (weights[::-1], np.zeros(7), weights):
            proposals(e,w,2)
        for k,v in e.state().items():
            np.testing.assert_array_equal(v,state[k])


def test_known_geometry_and_board_edges_under_survey_motion():
    g = room()
    g[0,10,11:14] = 1
    g[0,6:16,17] = 1
    g[0,5:9,5:9] = 1
    with SlotEnv(1,horizon=100) as e:
        e.reset(g)
        for _ in range(100):
            before = e.state()
            action = proposals(e,[1,1,.8,.4,.25,-.1,.5],-1)
            assert np.isin(action,(0,1,2)).all()
            for i in np.flatnonzero(action[0] == 2):
                y,x = divmod(int(before["pos"][0,i]),24)
                dx,dy = ((0,-1),(1,0),(0,1),(-1,0))[before["heading"][0,i]]
                assert 0<=x+dx<24 and 0<=y+dy<24
                assert g[0,y+dy,x+dx] in (0,2)
            e.step(action)


def test_last_mile_uses_private_path_then_waits_for_physical_slot_and_ack():
    with SlotEnv(1,horizon=80,period=25,radio_range=1) as e:
        e.reset(room())
        for _ in range(6):
            e.step(np.array([[2,1,1]]))
        initial = e.state()["pos"][0,0]
        assert not e.slot()["direct"][0,0] and e.slot()["pending"][0,0]>0
        held = []
        for _ in range(6,25):
            a = proposals(e,CLOSEST,200)
            if e.slot()["direct"][0,0]:
                assert a[0,0] in (0,1)
                held.append(int(e.state()["pos"][0,0]))
            e.step(np.array([[a[0,0],1,1]]),1)
        assert held and held[0]!=initial and len(set(held))==1
        assert e.audit()["last_sender"][0]==0
        assert e.slot()["pending"][0,0]==0
        assert e.metrics()["sends"][0]==1


def test_bad_shapes_invalid_coefficients_and_uninitialized_lanes():
    with SlotEnv(2) as e:
        with pytest.raises(RuntimeError):
            proposals(e,CLOSEST)
        e.reset(room(2))
        for w,m in (([1,2],0),(np.zeros((3,7)),0),(CLOSEST,[1,2,3]),([np.nan]*7,0),(CLOSEST,np.inf)):
            with pytest.raises(ValueError):
                proposals(e,w,m)
