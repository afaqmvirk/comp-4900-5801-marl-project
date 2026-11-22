import numpy as np

from lunar.slot_banking import BankMotor, HandRule, NEVER, hand_bank
from lunar.slot_env import SlotEnv


def room(n=1):
    grids=np.zeros((n,32,32),np.uint8)
    grids[:,16,16]=3
    return grids


def command(model,env):
    local,mask=env.local()
    return model.motor(env,local,mask,np.full((env.batch_size,3),.375))


def test_disabled_on_every_tick_matches_the_original_pure_q2048_motor():
    g=room(2)
    g[1,8:17,22]=1
    g[1,12,8:14]=1
    with SlotEnv(2,horizon=128) as e:
        e.reset(g)
        policy=BankMotor(HandRule(NEVER))
        for t in range(128):
            original=e.heuristic(2048)
            exact=np.where(original==3,t%2,original)
            np.testing.assert_array_equal(command(policy,e),exact)
            e.step(exact,t%2)
        assert not policy.counts().any()


def test_private_changed_science_and_obstacles_are_invisible_to_other_rover():
    g=room(2)
    g[1,19,16:18]=1
    g[1,20,15]=2
    with SlotEnv(2,horizon=512) as e:
        e.reset(g)
        assert e.audit()["target"][0]!=e.audit()["target"][1]
        model=BankMotor(HandRule(hand_bank()[-1]))
        x=model.observe(e)
        assert not np.array_equal(x[0,1],x[1,1])
        np.testing.assert_array_equal(x[0,0],x[1,0])
        assert command(model,e)[0,0]==command(model,e)[1,0]


def test_shortest_route_to_confirmed_distant_contact_and_commit_until_own_ack():
    # A single pulse at tick 8; the gate turns permanently off afterwards.
    def pulse(x,u):
        request=np.zeros(x.shape[:-1],bool)
        request[:,0]=x[:,0,0]==72
        return request

    with SlotEnv(1,horizon=80,period=8,radio_range=4) as e:
        e.reset(room())
        model=BankMotor(pulse)
        for t in range(8):
            model.observe(e)
            # Holder wins slot 8, so north-facing rover gets its eighth move.
            e.step(np.array([[2,1,1]]),0)
        x=model.observe(e)
        assert x[0,0,5]==0 and x[0,0,3]>0
        # Rover is nine cells north of the lander; its last personally confirmed
        # radio tile was four cells north. Returning five moves costs two turns too.
        assert (x[0,0,1],x[0,0,2],x[0,0,7])==(5,7,5)
        waiting=[]
        for t in range(8,24):
            before=e.state()["pos"][0,0]
            f=model.observe(e)
            if t>8:
                assert f[0,0,12]==1
            a=command(model,e)
            if f[0,0,5]:
                waiting.append(int(before))
                assert a[0,0] in (0,1)
            # Tick 16 belongs to rover 1/2, so even confirmed contact must
            # not release rover 0. Tick 24 grants rover 0 its own upload.
            e.step(np.array([[a[0,0],1,1]]),0)
        assert len(waiting)>2 and len(set(waiting))==1
        assert e.audit()["last_sender"][0]==0
        assert model.observe(e)[0,0,12]==0
        starts,active,uploads=model.counts()[0,0]
        assert starts==uploads==1 and active==16
        assert e.slot()["pending"][0,0]==0


def test_gate_margins_and_batched_lanes_match_one_policy_at_a_time():
    specs=[NEVER,hand_bank()[14],hand_bank()[-1]]
    rng=np.random.default_rng(443)
    x=rng.uniform(0,1,(9,3,13))
    x[...,0]*=150
    x[...,2]*=30
    x[...,3]*=500
    x[...,4]*=60
    x[...,11]*=16
    complete=HandRule(specs,repeats=3)(x)
    expected=np.concatenate([HandRule(s)(x[3*j:3*j+3]) for j,s in enumerate(specs)])
    np.testing.assert_array_equal(complete,expected)
