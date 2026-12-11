import numpy as np
import pytest

from lunar.slot_env import SlotEnv
from lunar.team_planner import Motor, controls, fixed_sweep, load_motor, params


def room(n=1):
    grid=np.zeros((n,32,32),np.uint8)
    grid[:,16,16]=3
    return grid


def commands(model,env):
    return model.motor(env,None,None,None)


def test_terrain_unavailable_to_rover_cannot_affect_persistent_goals_or_routes():
    grids=room(2)
    grids[1,19,16:19]=1
    grids[1,20,15]=2
    grids[1,:4,:5]=1
    with SlotEnv(2,horizon=128,period=128) as env:
        env.reset(grids)
        own,_=env.local()
        np.testing.assert_array_equal(own[0,0],own[1,0])
        assert not np.array_equal(own[0,1],own[1,1])
        models=[load_motor(p) for p in [*controls().values(),fixed_sweep()]]
        for _ in range(7):
            for model in models:
                proposal=commands(model,env)
                assert proposal[0,0]==proposal[1,0]
            env.step(np.array([[2,0,1],[2,0,1]]))


def test_original_control_matches_every_executed_proposal():
    with SlotEnv(2,horizon=96) as env:
        g=room(2);g[1,8:16,22]=1
        env.reset(g)
        motor=load_motor("closest")
        for t in range(96):
            reference=env.heuristic(2048)
            action=commands(motor,env)
            np.testing.assert_array_equal(action,np.where(reference==3,t%2,reference))
            env.step(action,t%2)


def test_obstacle_routing_batch_independence_and_repeatable_proposals():
    g=room(2)
    g[:,5:27,20]=1
    g[:,8,20]=0
    g[:,19,2:15]=1
    options=[fixed_sweep(),params(partition=3,scan=5)]
    with SlotEnv(2,horizon=192) as env, SlotEnv(1,horizon=192) as ref:
        env.reset(g);ref.reset(g[1:])
        multi=Motor(options);single=Motor(options[1])
        for t in range(192):
            before=env.state()
            a=commands(multi,env)
            np.testing.assert_array_equal(a,commands(multi,env))
            np.testing.assert_array_equal(a[1:],commands(single,ref))
            for lane,rover in np.argwhere(a==2):
                y,x=divmod(int(before["pos"][lane,rover]),32)
                dx,dy=((0,-1),(1,0),(0,1),(-1,0))[before["heading"][lane,rover]]
                assert 0<=x+dx<32 and 0<=y+dy<32 and g[lane,y+dy,x+dx] in (0,2)
            env.step(a,t%2);ref.step(a[1:],t%2)
        assert env.metrics()["seen"].min()>.70


def test_same_clock_reset_forgets_old_routes_and_contacts():
    a=room();b=room()
    b[0,12:15,16]=1
    b[0,17,20:24]=1
    settings=fixed_sweep()
    with SlotEnv(1,horizon=32) as env, SlotEnv(1,horizon=32) as ref:
        motor=Motor(settings);fresh=Motor(settings)
        env.reset(a)
        commands(motor,env)
        env.reset(b);ref.reset(b)
        for tick in range(32):
            p=commands(motor,env);q=commands(fresh,ref)
            np.testing.assert_array_equal(p,q)
            env.step(p,tick%2);ref.step(q,tick%2)


def test_invalid_settings_and_uninitialized_inputs():
    for config in [dict(radius=1.5),dict(radius=15),dict(spacing=0),dict(travel=np.nan),dict(sweep_fraction=1.1)]:
        with pytest.raises(ValueError):
            params(**config)
    with SlotEnv(2) as env:
        with pytest.raises(RuntimeError):
            commands(Motor(params()),env)
        env.reset(room(2))
        with pytest.raises(ValueError):
            commands(Motor([params()]*3),env)
