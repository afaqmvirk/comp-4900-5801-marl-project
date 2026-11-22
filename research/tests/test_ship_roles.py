import numpy as np

from lunar import ship_roles as roles
from lunar.slot_env import SlotEnv


def terrains():
    maps=np.zeros((2,64,64),np.uint8)
    maps[0,12,15]=3;maps[1,51,35]=3
    maps[:,20:26,22:30]=1;maps[:,10,50]=2
    return maps


def motor(model,env):
    local,mask=env.local()
    return model.motor(env,local,mask,None)


def test_replicating_common_configuration_matches_every_original_command():
    maps=terrains();a=roles.load_motor("common");b=roles.team.load_motor()
    with SlotEnv(len(maps),horizon=512) as env:
        env.reset(maps)
        for t in range(512):
            original=motor(b,env)
            np.testing.assert_array_equal(motor(a,env),original)
            env.step(original,(t//8)%2)


def test_role_specific_changes_apply_only_to_long_strip_when_state_is_shared():
    common=roles.load_motor("common")
    dx=roles.ZERO.copy();dx[2]=[-2.,-2.,.3,.5,1.,-.3,1.,2.]
    variant=roles.RoleMotor(roles.decode(dx))
    changed=0
    with SlotEnv(2,horizon=512) as env:
        env.reset(terrains())
        for t in range(140):
            a=motor(common,env);b=motor(variant,env)
            np.testing.assert_array_equal(a[:,:2],b[:,:2])
            changed+=int(np.sum(a[:,2]!=b[:,2]))
            env.step(a,(t//8)%2)
    assert changed>0


def test_public_mapping_and_roles_are_stable_across_candidate_batching():
    bank=list(roles.hand_bank().values());maps=terrains()
    v=[roles.decode(bank[4]),roles.decode(bank[-1])]
    whole=roles.RoleMotor(np.stack(v))
    with SlotEnv(2,horizon=512) as e, SlotEnv(1,horizon=512) as first, SlotEnv(1,horizon=512) as last:
        e.reset(maps);first.reset(maps[:1]);last.reset(maps[1:])
        sep=[roles.RoleMotor(a) for a in v]
        for t in range(90):
            acts=motor(whole,e)
            np.testing.assert_array_equal(acts,np.concatenate([motor(sep[0],first),motor(sep[1],last)]))
            for sim,cmd in ((e,acts),(first,acts[:1]),(last,acts[1:])):
                sim.step(cmd,(t//8)%2)
