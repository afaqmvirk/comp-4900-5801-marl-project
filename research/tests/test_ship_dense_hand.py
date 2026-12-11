import numpy as np

from lunar import ship_dense_hand as dense
from lunar import team_planner as planner
from lunar.slot_env import SlotEnv


def room(n):
    g=np.zeros((n,32,32),np.uint8)
    g[:,16,16]=3
    return g


def act(m,e):
    return m.motor(e,None,None,None)


def test_original_hand_and_never_selected_regime_match_every_motor_tick():
    g=room(2)
    g[1,8:15,20]=1
    g[1,20,2:25]=1
    special=dense.rule(planner.params(method=2,spacing=5),tick=8,cut=1.,pattern=2,safe=2)
    with SlotEnv(2,horizon=128) as e:
        e.reset(g)
        candidate=dense.Motor([dense.rule(),special])
        reference=planner.load_motor("structured")
        for t in range(128):
            first=act(candidate,e)
            np.testing.assert_array_equal(first,act(reference,e))
            np.testing.assert_array_equal(first,act(candidate,e))
            e.step(first,t%2)


def test_changed_unseen_obstacles_and_teammate_observations_cannot_change_local_switch():
    g=room(2)
    g[1,19:24,12:20]=1
    g[1,2:9,20:31]=1
    with SlotEnv(2,horizon=80,period=80) as e:
        e.reset(g)
        x,_=e.local()
        np.testing.assert_array_equal(x[0,0],x[1,0])
        assert not np.array_equal(x[0,1],x[1,1])
        variant=planner.params(method=2,spacing=6,sweep_fraction=.95,lifetime=32)
        motors=[dense.Motor(dense.rule(variant,tick=4,cut=c,pattern=2,safe=2)) for c in (.05,.1,.15,.22)]
        for _ in range(8):
            for model in motors:
                actions=act(model,e)
                assert actions[0,0]==actions[1,0]
            e.step(np.array([[2,0,0],[2,0,0]]))


def test_dense_specialist_same_clock_reset_and_lane_independence():
    g=room(2)
    g[1,11:15,16]=1
    g[1,18:27,15]=1
    setting=dense.rule(planner.params(method=2,spacing=6),tick=8,cut=0.,pattern=2,safe=1)
    with SlotEnv(2,horizon=96) as e,SlotEnv(1,horizon=96) as single:
        multi=dense.Motor([dense.rule(),setting]);standalone=dense.Motor(setting)
        e.reset(room(2));act(multi,e)
        e.reset(g);single.reset(g[1:])
        for t in range(96):
            x=act(multi,e);y=act(standalone,single)
            np.testing.assert_array_equal(x[1:],y)
            assert np.isin(x,[0,1,2]).all()
            e.step(x,t%2);single.step(y,t%2)
