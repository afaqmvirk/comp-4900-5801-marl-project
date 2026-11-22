import numpy as np

from lunar.ship_radio import PacketMemory, ReceiptRadio, _views, hand_rules
from lunar.slot_env import SlotEnv


def grid(side):
    g=np.zeros((1,side,side),np.uint8)
    g[0,side//2,side//2]=3
    return g


def test_overheard_clear_upload_marks_only_the_exact_prior_packet():
    g=grid(15)
    g[0,3,7]=2
    with SlotEnv(1,period=1) as env:
        env.reset(g)
        p=ReceiptRadio(next(iter(hand_rules().values())))
        p.observe(env,env.local()[0],0)
        old,_,_,links,cert,_=_views(env)
        assert links[0,2,0] and cert[0,2,0]
        env.step(np.zeros((1,3),int),grant=1)
        p.observe(env,env.local()[0],1)
        np.testing.assert_array_equal(p.memory.certified[0,2],old[0,0])
        np.testing.assert_array_equal(p.memory.heard[0,2,0],old[0,0])
        assert not p.memory.certified[0,0].any()
        assert not p.memory.heard[0,2,1].any()
        native=env.slot()
        assert native["pending"][0,2]>p.extra[0,2,0]
        assert native["pending_poi"][0,2]==1 and p.extra[0,2,1]==0


def test_receiver_cannot_infer_unheard_uplink_even_if_it_reaches_lander():
    with SlotEnv(1,period=1,radio_range=1) as env:
        env.reset(grid(15))
        p=PacketMemory()
        p.at_slot(env,0)
        env.step(np.zeros((1,3),int),grant=1)
        extra=p.at_slot(env,1)
        assert env.audit()["delivered"][0]>0
        assert not p.certified.any() and not p.heard.any()
        np.testing.assert_array_equal(extra[:,:,0],env.slot()["pending"])


def test_true_clear_land_link_cannot_be_certified_across_unknown_terrain():
    with SlotEnv(1,horizon=41,period=20) as env:
        env.reset(grid(31))
        for k in range(19):
            env.step(np.array([[1 if k==9 else 2,0,0]]))
        raw,_,_,links,cert,_=_views(env)
        assert env.slot()["direct"][0,0] and links[0,1,0] and not cert[0,1,0]
        ledger=PacketMemory()
        ledger.at_slot(env,19)
        env.step(np.zeros((1,3),int),grant=1)
        assert env.audit()["last_sender"][0]==0 and env.audit()["delivered"][0]>0
        for _ in range(19):
            env.step(np.zeros((1,3),int))
        ledger.at_slot(env,39)
        np.testing.assert_array_equal(ledger.heard[0,1,0],raw[0,0])
        assert not ledger.certified[0,1].any()


def test_selected_sweep_and_radio_are_blind_to_far_unobserved_terrain():
    from lunar.ship_radio_sweep import load_radio
    from lunar.team_planner import load_motor

    worlds=np.repeat(grid(64),2,axis=0)
    worlds[1,:5,:5]=1
    worlds[1,-5:,-5:]=2
    policy=load_radio("selected")
    motor=load_motor("selected")
    with SlotEnv(2,horizon=512) as env:
        env.reset(worlds)
        counts=env.audit()["target"]
        assert counts[0]!=counts[1]
        for t in range(24):
            x,mask=env.local()
            np.testing.assert_array_equal(x[0],x[1])
            np.testing.assert_array_equal(mask[0],mask[1])
            policy.observe(env,x,t)
            motor_actions=motor.motor(env,x,mask,np.zeros((2,3)))
            np.testing.assert_array_equal(motor_actions[0],motor_actions[1])
            if (t+1)%8==0:
                np.testing.assert_array_equal(policy.extra[0],policy.extra[1])
            env.step(motor_actions,int(t%2))
