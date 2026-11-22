import numpy as np

from lunar import ship_adaptive as adaptive, ship_roles, ship_dense_hand
from lunar.slot_env import SlotEnv


def test_original_and_forced_hand_reproduce_frozen_physical_commands():
    maps=adaptive.pool("dense25")[[0,3,7,15]]
    models=((adaptive.load_motor("original"),ship_roles.load_motor("learned")),
            (adaptive.AdaptiveMotor(adaptive.fixed_bank()["h148"],[0,0,1,0],mode=2),
             ship_dense_hand.load_motor("dense")))
    for replica,reference in models:
        with SlotEnv(len(maps)) as env:
            env.reset(maps)
            for tick in range(512):
                ref=reference.motor(env,None,None,None)
                np.testing.assert_array_equal(replica.motor(env,None,None,None),ref)
                env.step(ref,(tick//8)%2)


def test_switch_reads_personal_sensor_not_another_robots_terrain():
    grids=np.zeros((2,32,32),np.uint8)
    grids[:,16,16]=3
    grids[1,19,16:19]=1
    grids[1,20,15]=2
    grids[1,:4,:5]=1
    controller=adaptive.AdaptiveMotor(adaptive.fixed_bank()["h148"],(1,1,1,0))
    with SlotEnv(2) as env:
        env.reset(grids)
        proposals=controller.motor(env,None,None,None)
        np.testing.assert_array_equal(controller.last[0,0],controller.last[1,0])
        assert proposals[0,0]==proposals[1,0]
        assert (controller.last[0,:,1]==0).all() and controller.last[1,:,1].max()>0
        assert controller.last[1,0,2]==-1 and controller.last[1,:,2].max()==0
        # A repeated decision cannot contribute a second piece of evidence.
        np.testing.assert_array_equal(controller.motor(env,None,None,None),proposals)
        env.reset(grids[:1].repeat(2,axis=0))
        controller.motor(env,None,None,None)
        assert (controller.last[:,:,2]==-1).all()


def test_streak_counts_distinct_scheduled_samples_and_latches():
    maps=adaptive.pool("dense25")[:2]
    m=adaptive.AdaptiveMotor(adaptive.fixed_bank()["h148"],(1,0,3,0))
    with SlotEnv(len(maps)) as env:
        env.reset(maps)
        for tick in range(40):
            a=m.motor(env,None,None,None)
            np.testing.assert_array_equal(m.motor(env,None,None,None),a)
            assert (m.last[:,:,2]==(-1 if tick<16 else 16)).all()
            env.step(a)


def test_batched_independent_settings_and_repeated_reset():
    bank=adaptive.fixed_bank()
    configs=[bank["h148"],bank["role_1.8_20_0.75_12"]]
    maps=adaptive.pool("dense25")[:2]
    m=adaptive.AdaptiveMotor(configs,(48,50,2,0))
    ref=adaptive.AdaptiveMotor(configs[1],(48,50,2,0))
    with SlotEnv(2) as env, SlotEnv(1) as single:
        env.reset(maps);single.reset(maps[1:])
        for tick in range(300):
            a=m.motor(env,None,None,None)
            np.testing.assert_array_equal(a[1:],ref.motor(single,None,None,None))
            np.testing.assert_array_equal(m.last[1:],ref.last)
            env.step(a,tick%2);single.step(a[1:],tick%2)
