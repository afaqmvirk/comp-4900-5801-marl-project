// Read-only policy access to the unchanged physical batch; all option memory
// is allocated separately. Neither the radio schedule nor physics is modified.
#include "bridge.cpp"
#include <array>

namespace {
constexpr int COLUMNS=13;
constexpr int D_X[]={0,1,0,-1}, D_Y[]={-1,0,1,0};
constexpr int ROLES[6][2]={{0,1},{1,2},{2,0},{1,0},{2,1},{0,2}};

struct Tracker {
    Bits contacts;
    int tick=-1, last_direct=0, ack_tick=0, acked=0;
    uint32_t history=0;
    bool previous_direct=false, committed=false, can_start=false;
    int route_action=LEFT, starts=0, active_ticks=0, uploads=0;
    std::array<float,COLUMNS> fields{};
};
struct Memory {
    int period;
    std::vector<std::array<Tracker,3>> lanes;
};
struct Route { int steps, ticks, action; };
int turn_cost(int a,int b) {
    const int diff=std::abs(a-b);
    return std::min(diff,4-diff);
}
int first_action(int from,int to,int parity) {
    const int diff=(to-from+4)%4;
    return diff==0 ? FORWARD : diff==2 ? parity : diff==1 ? RIGHT : LEFT;
}
int bit_count(const Bits& b) {
    int sum=0;
    for (auto v:b) sum+=__builtin_popcountll(v);
    return sum;
}
bool mapped(const Sim& s,int i,int c,bool blackout) {
    return blackout ? (has(s.initial,c)||has(s.seen[i],c)) : has(s.known[i],c);
}
Route route(const Sim& s,const FeatureState& hist,const Tracker& m,int i,bool blackout) {
    // Breadth first over the entire privately known passable component. The
    // first destination dequeued has minimum *moves*. Route ticks include
    // turns on that representative shortest path; alternative equal-length
    // paths tie by first expanding the current heading then the two sides.
    const int p=s.pos[i], h=s.heading[i], hold=s.t%2, side=s.side;
    if (s.links[i][LANDER_LINK]) return {0,0,hold};
    struct Entry { int cell, depth, ticks, first, heading; };
    thread_local std::vector<Entry> queue;
    thread_local std::vector<unsigned> visited;
    thread_local unsigned stamp=0;
    if (visited.size()<size_t(side*side)) visited.resize(side*side);
    if (++stamp==0) { std::fill(visited.begin(),visited.end(),0); ++stamp; }
    queue.clear();
    queue.push_back({p,0,0,h,h});
    visited[p]=stamp;
    for (size_t k=0;k<queue.size();++k) {
        const Entry e=queue[k];
        const int x=e.cell%side,y=e.cell/side;
        for (int relative:{0,1,3,2}) {
            const int d=(e.heading+relative)%4;
            const int nx=x+D_X[d],ny=y+D_Y[d];
            if (nx<0 || nx>=side || ny<0 || ny>=side) continue;
            const int c=ny*side+nx;
            if (visited[c]==stamp || c==s.lander) continue;
            if (k==0 && c==hist.blocked_cell[i] && s.t<hist.blocked_until[i]) continue;
            if (!mapped(s,i,c,blackout) || s.terrain[c]==HAZARD) continue;
            visited[c]=stamp;
            const int first=k==0 ? d : e.first;
            const int ticks=e.ticks+1+turn_cost(e.heading,d);
            // Cardinal lander neighbors have provable free data LOS once the
            // rover knows they are passable. Other goals require prior personal contact.
            const bool adjacent=std::abs(nx-s.lander%side)+std::abs(ny-s.lander/side)==1;
            if (has(m.contacts,c) || adjacent)
                return {e.depth+1,ticks,first_action(h,first,i%2)};
            queue.push_back({c,e.depth+1,ticks,first,d});
        }
    }
    return {-1,-1,hold};
}
int until_invite(int tick,int period,int i) {
    const int first=period-tick%period;
    for (int j=0;j<6;++j) {
        const int wait=first+j*period;
        const int* pair=ROLES[((tick+wait)/period-1)%6];
        if (i==pair[0] || i==pair[1]) return wait;
    }
    return first;
}
void sense(Tracker& m,const Sim& s,const FeatureState& hist,int i,bool blackout,int period) {
    if (m.tick>s.t || m.contacts.size()!=s.initial.size()) m=Tracker{};
    if (m.tick==s.t) return;
    if (m.tick<0) {
        m.contacts.assign(s.initial.size(),0);
        m.acked=bit_count(s.acked[i]);
    }
    const bool direct=s.links[i][LANDER_LINK];
    // Only a real personal direct broadcast grows the sender's acknowledged map.
    // A peer-only send, somebody else's upload or restored LOS cannot release a trip.
    if (s.t>0 && hist.last_send[i]==s.t && m.previous_direct) {
        const int acknowledged=bit_count(s.acked[i]);
        if (acknowledged>m.acked) {
            m.ack_tick=s.t;
            if (m.committed) ++m.uploads;
            m.committed=false;
        }
        m.acked=acknowledged;
    }
    if (direct) { mark(m.contacts,s.pos[i]); m.last_direct=s.t; }
    m.previous_direct=direct;
    m.history=(m.history<<1)|unsigned(direct);
    m.tick=s.t;
    m.can_start=false;
    auto& f=m.fields;
    f[0]=s.horizon-s.t;
    f[1]=f[2]=s.horizon+1;
    f[5]=direct;
    f[6]=std::any_of(s.links[i],s.links[i]+3,[](bool b){return b;});
    f[7]=s.t-m.last_direct;
    f[8]=s.t-m.ack_tick;
    f[9]=__builtin_popcount(m.history)/float(std::min(s.t+1,32));
    f[11]=until_invite(s.t,period,i);
    f[12]=m.committed;
    if (s.done || (s.t%4!=0 && !m.committed)) return;
    int pending=0,poi=0,known=0;
    for (size_t word=0;word<s.initial.size();++word) {
        const uint64_t view=blackout ? s.seen[i][word]|s.initial[word] : s.known[i][word];
        known+=__builtin_popcountll(view);
        // A target or POI tag affects the private feature only for a known
        // entry in this rover's own map with no personal acknowledgement.
        const uint64_t unacked=view & ~s.acked[i][word];
        pending+=__builtin_popcountll(unacked & s.target[word]);
        poi+=__builtin_popcountll(unacked & s.pois[word]);
    }
    f[3]=pending; f[4]=poi; f[10]=known/float(s.side*s.side);
    if (pending==0 && !m.committed) return;
    const Route r=route(s,hist,m,i,blackout);
    m.route_action=r.action;
    if (r.steps<0) return;
    f[1]=r.steps; f[2]=r.ticks;
    m.can_start=!m.committed && s.t%4==0 && pending>0;
}
} // namespace

LUNAR_API int banking_create(int n,int period,Memory** out) {
    return guarded([&] {
        if(n<1 || period<1) throw std::invalid_argument("invalid banking batch or period");
        auto m=std::make_unique<Memory>(); m->period=period; m->lanes.resize(n); *out=m.release();
    });
}
LUNAR_API void banking_destroy(Memory* m) { delete m; }
LUNAR_API int banking_observe(Batch* b,Memory* m,float* out) {
    return guarded([&] {
        if(b->team!=3 || m->lanes.size()!=b->lanes.size()) throw std::invalid_argument("banking batch mismatch");
        for(size_t k=0;k<b->lanes.size();++k) for(int i=0;i<3;++i) {
            const auto& lane=b->lanes[k];
            auto& rover=m->lanes[k][i];
            sense(rover,lane.sim,lane.history,i,b->blackout,m->period);
            out=std::copy(rover.fields.begin(),rover.fields.end(),out);
        }
    });
}
LUNAR_API int banking_motor(Batch* b,Memory* m,const uint8_t* request,int* out) {
    return guarded([&] {
        for(size_t k=0;k<b->lanes.size();++k) for(int i=0;i<3;++i,++request,++out) {
            auto& rover=m->lanes[k][i];
            const auto& lane=b->lanes[k];
            if(rover.can_start && *request) { rover.committed=true; rover.can_start=false; ++rover.starts; }
            if(rover.committed) { *out=rover.route_action; ++rover.active_ticks; }
            else {
                const int action=frontier_action(lane.sim,lane.history,i,2048,b->blackout);
                *out=(action==SEND) ? lane.sim.t%2 : action;
            }
        }
    });
}
LUNAR_API void banking_counts(const Memory* m,int* out) {
    for(const auto& lane:m->lanes) for(const auto& rover:lane) {
        *out++=rover.starts; *out++=rover.active_ticks; *out++=rover.uploads;
    }
}
