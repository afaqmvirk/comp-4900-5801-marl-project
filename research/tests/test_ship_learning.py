import numpy as np

from lunar.ship_learning import Motor, VIEW, as_vector, hand_bank
from lunar.slot_env import SlotEnv


def room(n):
    grids=np.zeros((n,64,64),np.uint8)
    grids[:,32,32]=3
    return grids


def command(env,model):
    local,mask=env.local()
    return model.motor(env,local,mask,None)


def test_hidden_geometry_cannot_change_a_rovers_viewpoint_choice():
    grids=room(2)
    # One launch rover sees these edits; the north rover cannot. The hidden
    # map and global target count are different while its private view agrees.
    grids[1,35,32:34]=1
    grids[1,36,31]=2
    with SlotEnv(2,horizon=512) as env:
        env.reset(grids)
        obs,_=env.local()
        np.testing.assert_array_equal(obs[0,0],obs[1,0])
        assert not np.array_equal(obs[0,1],obs[1,1])
        assert env.audit()["target"][0]!=env.audit()["target"][1]
        for vector in hand_bank().values():
            actions=command(env,Motor(vector))
            assert actions[0,0]==actions[1,0]


def test_stateful_lane_routes_match_independent_episodes_through_slot_overrides():
    grids=room(2)
    grids[:,25:28,38:42]=1
    a=as_vector(VIEW)
    b=hand_bank()["balanced_5_96_homeward"]
    with SlotEnv(2,horizon=512) as both, SlotEnv(1,horizon=512) as one, SlotEnv(1,horizon=512) as two:
        both.reset(grids);one.reset(grids[:1]);two.reset(grids[1:])
        together=Motor(np.stack([a,b]));separate=[Motor(a),Motor(b)]
        for t in range(240):
            pair=command(both,together)
            expected=np.concatenate([command(e,m) for e,m in zip((one,two),separate)])
            np.testing.assert_array_equal(pair,expected)
            assert np.isin(pair,[0,1,2]).all()
            # Alternating grants cause different rover motors to be overwritten.
            both.step(pair,(t//8)%2)
            one.step(pair[:1],(t//8)%2);two.step(pair[1:],(t//8)%2)
        np.testing.assert_array_equal(both.audit()["pos"],np.concatenate([one.audit()["pos"],two.audit()["pos"]]))


def test_view_router_never_changes_physics_state_before_step():
    with SlotEnv(1,horizon=512) as env:
        env.reset(room(1))
        before=env.audit()
        for m in (Motor(VIEW),Motor(hand_bank()["strips_8_96"])):
            command(env,m)
        after=env.audit()
        for key in before:
            np.testing.assert_array_equal(before[key],after[key])
