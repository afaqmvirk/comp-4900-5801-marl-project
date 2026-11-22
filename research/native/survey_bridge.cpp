// Separate read-only planner module, built with the exact physical Batch layout.
#include "bridge.cpp"
#include <array>
#include <cmath>
#include <limits>

namespace {
constexpr int MAX_SEARCH = 48;
constexpr int DX[] = {0,1,0,-1}, DY[] = {-1,0,1,0};

struct PrivateMap {
    const Sim& s;
    const FeatureState& hist;
    int i;
    bool blackout;

    uint64_t word(int w) const {
        return blackout ? s.initial[w] | s.seen[i][w] : s.known[i][w];
    }
    bool known(int c) const { return (word(c/64) >> (c%64)) & 1; }
    int peer(int j) const {
        return blackout ? s.last_seen_peer[i][j] : s.last_peer[i][j];
    }
    bool payload() const {
        for (size_t w=0; w<s.initial.size(); ++w) {
            uint64_t candidates = word(static_cast<int>(w)) & ~s.initial[w] & ~s.acked[i][w];
            while (candidates) {
                const int bit = __builtin_ctzll(candidates);
                // Query terrain only after verifying this cell is privately known.
                if (s.terrain[64*w+bit] != HAZARD) return true;
                candidates &= candidates-1;
            }
        }
        return false;
    }
    int nearest_peer(int x, int y) const {
        int best = 2*s.side;
        for (int j=0;j<s.n;++j) if (j!=i && peer(j)>=0) {
            const int p = peer(j);
            best = std::min(best, std::abs(p%s.side-x)+std::abs(p/s.side-y));
        }
        return best;
    }
    float view_gain(int x, int y, int h) const {
        // Unknown cells among the 3+5+7 locations in the prospective view.
        // Beyond-board locations yield zero. No hidden occluder is inspected.
        int unknown=0;
        for (int f=1;f<=3;++f) for (int l=-f;l<=f;++l) {
            const int a=x+f*DX[h]-l*DY[h], b=y+f*DY[h]+l*DX[h];
            if (a>=0 && b>=0 && a<s.side && b<s.side && !known(b*s.side+a)) ++unknown;
        }
        return unknown/15.f;
    }
    float macro_unknown(int x, int y) const {
        const int x0=(x/8)*8, y0=(y/8)*8;
        const int width=std::min(8,s.side-x0), height=std::min(8,s.side-y0);
        const uint64_t mask=(uint64_t(1)<<width)-1;
        int visible=0;
        for (int yy=y0; yy<y0+height; ++yy) {
            const int v=yy*s.side+x0, offset=v%64;
            uint64_t bits=word(v/64)>>offset;
            if (offset+width>64) bits |= word(v/64+1)<<(64-offset);
            visible+=__builtin_popcountll(bits&mask);
        }
        return 1.f-visible/static_cast<float>(width*height);
    }
    int nearest_unknown(int px, int py) const {
        // Entirely from the private bitset. Inspect at most one word per
        // 64 columns in each row and two closest unset bits in that word.
        int nearest=2*s.side, best=-1;
        for (int y=0; y<s.side; ++y) {
            const int dy=std::abs(py-y);
            if (dy>=nearest) continue;
            for (int x=0; x<s.side; ) {
                const int v=y*s.side+x, offset=v%64;
                const int width=std::min(64-offset,s.side-x);
                const uint64_t valid=(width==64 ? ~uint64_t(0) : (uint64_t(1)<<width)-1);
                const uint64_t unknown=(~word(v/64)>>offset)&valid;
                if (unknown) {
                    const int pivot=std::clamp(px-x,0,width-1);
                    const uint64_t above=unknown & (~uint64_t(0)<<pivot);
                    const uint64_t below=unknown & (~uint64_t(0)>>(63-pivot));
                    for (int bit : {above ? __builtin_ctzll(above) : -1,
                                    below ? 63-__builtin_clzll(below) : -1}) {
                        if (bit<0) continue;
                        const int distance=dy+std::abs(x+bit-px);
                        if (distance<nearest) { nearest=distance; best=v+bit; }
                    }
                }
                x+=width;
            }
        }
        return best;
    }
};

int turns(int a,int b) {
    const int d=std::abs(a-b);
    return std::min(d,4-d);
}
int motor(int heading,int toward,int reverse) {
    const int d=(toward-heading+4)%4;
    if (d==0) return FORWARD;
    return d==2 ? reverse : d==1 ? RIGHT : LEFT;
}
int manhattan(int a,int b,int side) {
    return std::abs(a%side-b%side)+std::abs(a/side-b/side);
}

int assigned_corner(const Sim& s,int i) {
    std::array<int,4> corners{{0,s.side-1,s.side*s.side-1,s.side*(s.side-1)}};
    std::sort(corners.begin(),corners.end(),[&](int a,int b) {
        const int da=manhattan(a,s.lander,s.side), db=manhattan(b,s.lander,s.side);
        return da!=db ? da>db : a<b;
    });
    return corners[i%4];
}

struct Node { int cell, depth, ticks, first, incoming; };
int propose(const PrivateMap& m,const float* w,float margin) {
    const auto& s=m.s;
    if (s.done) return LEFT;
    const int start=s.pos[m.i], h=s.heading[m.i], side=s.side;
    const int home_dist=manhattan(start,s.lander,side);
    const bool returning=margin>=0 && s.horizon-s.t < margin*home_dist+8 && m.payload();
    if (returning && s.links[m.i][LANDER_LINK]) return (s.t%2) ? LEFT : RIGHT;
    const int corner=w[2]!=0 ? assigned_corner(s,m.i) : start;
    const int corner_dist=manhattan(start,corner,side);
    const int peer_dist=w[3]!=0 ? m.nearest_peer(start%side,start/side) : 0;
    const int reverse=(m.i%2) ? LEFT : RIGHT;
    const int spin=reverse==RIGHT ? 1 : 3;
    std::array<Node,MAX_SEARCH> queue;
    queue[0]={start,0,0,h,h};
    int tail=1, first_front=MAX_SEARCH, action=-1;
    float best=-std::numeric_limits<float>::infinity();
    thread_local std::vector<uint32_t> visited;
    thread_local uint32_t stamp=0;
    if (visited.size()<size_t(side*side)) visited.resize(side*side);
    if (++stamp==0) { std::fill(visited.begin(),visited.end(),0); ++stamp; }
    visited[start]=stamp;
    // Return the most homeward reachable waypoint. The same bounded routing
    // window is used to approach a distant unsurveyed region below.
    auto waypoint=[&](int goal) {
        int nearest=manhattan(start,goal,side), kbest=-1, effort=MAX_SEARCH*4;
        for (int k=1;k<tail;++k) {
            const int d=manhattan(queue[k].cell,goal,side);
            if (d<nearest || (kbest>=0 && d==nearest && queue[k].ticks<effort)) {
                nearest=d; effort=queue[k].ticks; kbest=k;
            }
        }
        return kbest<0 ? reverse : motor(h,queue[kbest].first,reverse);
    };
    for (int k=0;k<tail;++k) {
        const Node node=queue[k];
        if (!returning && node.depth>first_front+3) break;
        const int x=node.cell%side, y=node.cell/side;
        for (int delta : {0,spin,4-spin,2}) {
            const int d=(node.incoming+delta)%4;
            const int nx=x+DX[d], ny=y+DY[d];
            if (nx<0 || nx>=side || ny<0 || ny>=side) continue;
            const int next=ny*side+nx;
            if (k==0 && next==m.hist.blocked_cell[m.i] && s.t<m.hist.blocked_until[m.i]) continue;
            const int first=k==0 ? d : node.first;
            if (!m.known(next)) {
                if (returning) continue;
                first_front=std::min(first_front,node.depth);
                const int tick_cost=node.ticks+turns(node.incoming,d);
                float score=-w[0]*tick_cost/8.f;
                if (w[1]!=0) score+=w[1]*m.view_gain(x,y,d);
                if (w[2]!=0) score+=w[2]*(corner_dist-manhattan(next,corner,side))/6.f;
                if (w[3]!=0) score+=w[3]*(m.nearest_peer(nx,ny)-peer_dist)/6.f;
                score-=w[4]*turns(h,first)/2.f;
                if (w[5]!=0) score+=w[5]*(home_dist-manhattan(next,s.lander,side))/6.f;
                if (w[6]!=0) score+=w[6]*m.macro_unknown(nx,ny);
                if (score>best) { best=score; action=motor(h,first,reverse); }
                continue;
            }
            // Only the rover's own mapped cells can be expanded or queried.
            if (tail==MAX_SEARCH || visited[next]==stamp || next==s.lander || s.terrain[next]==HAZARD) continue;
            visited[next]=stamp;
            queue[tail++]={next,node.depth+1,node.ticks+1+turns(node.incoming,d),first,d};
        }
    }
    if (returning) return waypoint(s.lander);
    if (action>=0) return action;
    const int target=m.nearest_unknown(start%side,start/side);
    if (target>=0) return waypoint(target);
    return m.payload() && !s.links[m.i][LANDER_LINK] ? waypoint(s.lander) : reverse;
}
} // namespace

LUNAR_API int survey_actions(Batch* batch,const float* weights,const float* margins,int* out) {
    return guarded([&] {
        if (batch->team!=3) throw std::invalid_argument("survey planning requires three rovers");
        for (size_t lane=0; lane<batch->lanes.size(); ++lane) {
            const auto& e=batch->lanes[lane];
            for (int i=0;i<3;++i) {
                PrivateMap m{e.sim,e.history,i,batch->blackout};
                *out++=propose(m,weights+7*lane,margins[lane]);
            }
        }
    });
}
