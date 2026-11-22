// Keep the original physics, feature history, actions, state layout and C ABI
// in one translation unit. The slot layer changes only the executed joint action.
#include "bridge.cpp"

namespace {
constexpr int TEAM = 3;
constexpr int ROUND[6][2] = {{0,1},{1,2},{2,0},{1,0},{2,1},{0,2}};

struct SlotCounters {
    int slots = 0, contested = 0, single = 0, empty = 0, last_sender = -1;
    std::array<int,TEAM> granted{}, last_actions{{-1,-1,-1}};
};

struct Slotted {
    Batch physical;
    std::vector<SlotCounters> counters;
    std::vector<int> commands;
    int period = 8;
};

const int* invite(const lunar::Sim& sim, int period) {
    if (sim.done || (sim.t + 1) % period) return nullptr;
    return ROUND[((sim.t + 1)/period - 1) % 6];
}

bool has_peer(const lunar::Sim& sim, int i) {
    return std::any_of(sim.links[i], sim.links[i] + TEAM, [](bool x) { return x; });
}
bool eligible(const lunar::Sim& sim, int i) {
    return sim.links[i][lunar::LANDER_LINK] || has_peer(sim,i);
}
}

LUNAR_API int slot_create(int batch, int horizon, int period, int range, Slotted** out) {
    return guarded([&] {
        if (batch<1 || horizon<1 || period<1 || range<0 || range>1024)
            throw std::invalid_argument("invalid slot batch, mission clock, period or radio range");
        auto env=std::make_unique<Slotted>();
        env->period=period;
        auto& p=env->physical;
        p.team=TEAM; p.horizon=horizon; p.radio=range; p.mode=lunar::BROADCAST; p.blackout=false;
        p.lanes.resize(batch);
        env->commands.resize(batch*TEAM);
        env->counters.resize(batch);
        *out=env.release();
    });
}
LUNAR_API void slot_destroy(Slotted* env) { delete env; }
LUNAR_API Batch* slot_physics(Slotted* env) { return &env->physical; }

LUNAR_API int slot_reset(Slotted* env, int n, const int* ids,const uint8_t* maps,int side) {
    int ok=lm_reset(&env->physical,n,ids,maps,side);
    if (ok) return ok;
    for (int i=0;i<n;++i) env->counters[ids[i]]={};
    return 0;
}

LUNAR_API int slot_clone(Slotted* from, int n, const int* ids, Slotted** out) {
    return guarded([&] {
        if (n<1) throw std::invalid_argument("empty clone batch");
        auto dest=std::make_unique<Slotted>();
        dest->period=from->period;
        const auto& p=from->physical;
        auto& copy=dest->physical;
        copy.team=p.team; copy.horizon=p.horizon; copy.radio=p.radio; copy.mode=p.mode;
        copy.blackout=p.blackout; copy.layout=p.layout;
        copy.lanes.reserve(n); dest->counters.reserve(n); dest->commands.resize(n*TEAM);
        for (int i=0;i<n;++i) {
            if (ids[i]<0 || ids[i]>=int(p.lanes.size())) throw std::invalid_argument("invalid clone index");
            copy.lanes.push_back(p.lanes[ids[i]]);
            dest->counters.push_back(from->counters[ids[i]]);
        }
        *out=dest.release();
    });
}

LUNAR_API int slot_signals(Slotted* env, int* pair, int* private_info) {
    return guarded([&] {
        for (const auto& lane: env->physical.lanes) {
            const auto& s=lane.sim;
            const int* invitees=invite(s,env->period);
            *pair++=invitees ? invitees[0] : -1;
            *pair++=invitees ? invitees[1] : -1;
            for (int i=0;i<TEAM;++i) {
                int pending=0, poi=0;
                for (size_t k=0;k<s.target.size();++k) {
                    // target & known is local knowledge: personally discovered or
                    // received free/POI terrain outside the common launch cells.
                    const uint64_t bits=s.known[i][k] & s.target[k] & ~s.acked[i][k];
                    pending+=__builtin_popcountll(bits);
                    poi+=__builtin_popcountll(bits & s.pois[k]);
                }
                *private_info++=pending;
                *private_info++=poi;
                *private_info++=s.links[i][lunar::LANDER_LINK];
                *private_info++=has_peer(s,i);
            }
        }
    });
}

LUNAR_API int slot_step(Slotted* env, const int* motors, const int* grants,
                        float* reward, uint8_t* done) {
    return guarded([&] {
        const auto n=env->physical.lanes.size();
        if (std::any_of(motors,motors+n*TEAM,[](int a){return a<lunar::LEFT || a>lunar::FORWARD;}) ||
            std::any_of(grants,grants+n,[](int g){return g<0 || g>1;}))
            throw std::invalid_argument("expected motor actions 0..2 and binary grants");
        std::copy_n(motors,n*TEAM,env->commands.begin());
        for (size_t lane=0;lane<n;++lane) {
            const auto& s=env->physical.lanes[lane].sim;
            if (s.done) continue;
            auto& h=env->counters[lane];
            auto* action=env->commands.data()+lane*TEAM;
            h.last_sender=-1;
            if (const int* pair=invite(s,env->period)) {
                ++h.slots;
                bool requester=eligible(s,pair[0]), holder=eligible(s,pair[1]);
                if (requester && holder) {
                    ++h.contested;
                    h.last_sender=grants[lane] ? pair[0] : pair[1];
                } else if (requester || holder) {
                    ++h.single;
                    h.last_sender=requester ? pair[0] : pair[1];
                } else ++h.empty;
                if (h.last_sender>=0) {
                    ++h.granted[h.last_sender];
                    action[h.last_sender]=lunar::SEND;
                }
            }
            std::copy_n(action,TEAM,h.last_actions.begin());
        }
        // The canonical transition performs the actual line-of-sight data sends,
        // snapshotting, acknowledgments, sensing, motions, rewards and encoding history.
        if (lm_step(&env->physical,env->commands.data(),reward,done)) throw std::runtime_error(error);
    });
}

LUNAR_API int slot_audit(Slotted* env, int* out) {
    return guarded([&] {
        for (size_t k=0;k<env->counters.size();++k) {
            const auto& s=env->physical.lanes[k].sim;
            const auto& h=env->counters[k];
            for (int v : {s.t,int(s.done),s.target_count,s.poi_count,s.delivered_count,
                          s.delivered_poi_count,h.slots,h.contested,h.single,h.empty,h.last_sender})
                *out++=v;
            out=std::copy_n(s.pos,TEAM,out);
            out=std::copy_n(s.heading,TEAM,out);
            out=std::copy(h.granted.begin(),h.granted.end(),out);
            out=std::copy(h.last_actions.begin(),h.last_actions.end(),out);
        }
    });
}
