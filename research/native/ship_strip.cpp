// A geographically divided nearest-frontier baseline. Private occupancy is optimistic
// until a rover's own map (including packets it physically received) records a hazard.
#include "bridge.cpp"
#include <cmath>

namespace {
int turn_toward(int direction,int heading,int bias) {
    const int d=(direction-heading+4)%4;
    if (d==0) return FORWARD;
    if (d==2) return bias;
    return d==1 ? RIGHT : LEFT;
}

int navigate(const Lane& lane,int id,const int* settings) {
    const auto& s=lane.sim;
    const auto& hist=lane.history;
    const int n=s.side,p=s.pos[id],h=s.heading[id],lx=s.lander%n,ly=s.lander/n;
    if (s.done) return LEFT;
    const int dist_home=std::abs(p%n-lx)+std::abs(p/n-ly);
    if (s.horizon-s.t<settings[3]*dist_home+8) {
        const int action=frontier_action(s,hist,id,2048,false);
        return action==SEND ? s.t%2 : action;
    }
    int axis=settings[0];
    if (axis>=2) {
        const int nx=std::abs(2*lx-n+1),ny=std::abs(2*ly-n+1);
        const bool closer_x_edge=nx>ny;
        axis=static_cast<int>((axis==2)==closer_x_edge);
    }
    // North/south/east launch positions are public. Separate agents assigned the
    // low, middle and high parts with nearby start headings facing outward.
    constexpr int xrank[3]={0,1,2}, yrank[3]={0,2,1};
    const int rank=axis==0 ? xrank[id] : yrank[id];
    const int lo=n*rank/3,hi=n*(rank+1)/3-1;
    const int bias=(hist.launch[id]+s.t/19)%2;
    thread_local std::vector<int> queue,stamp;
    thread_local std::vector<unsigned char> initial,depth;
    thread_local int generation=0;
    const int cells=n*n;
    if (static_cast<int>(stamp.size())!=cells) {
        stamp.assign(cells,0);
        initial.resize(cells);
        depth.resize(cells);
        queue.resize(cells);
        generation=0;
    }
    if (++generation==2147483647) {
        std::fill(stamp.begin(),stamp.end(),0);
        generation=1;
    }
    int head=0,tail=1,best_dir=h,best=1000000;
    stamp[p]=generation;
    depth[p]=0;
    queue[0]=p;
    const int order[4]={h,(h+1+2*bias)%4,(h+3-2*bias)%4,(h+2)%4};
    while (head<tail) {
        const int c=queue[head++],d=depth[c],cx=c%n,cy=c/n;
        if (d*4>best) break;
        for (int direction:order) {
            const int x=cx+(direction==1)-(direction==3),y=cy+(direction==2)-(direction==0);
            if (x<0 || y<0 || x==n || y==n) continue;
            const int next=y*n+x;
            if (next==s.lander || stamp[next]==generation ||
                (c==p && hist.blocked_cell[id]==next && s.t<hist.blocked_until[id])) continue;
            stamp[next]=generation;
            const bool known=has(s.known[id],next);
            if (known && s.terrain[next]==HAZARD) continue;
            int first=c==p ? direction : initial[c];
            if (!known) {
                const int cross=axis==0 ? x:y;
                const int outside=std::max({lo-cross,0,cross-hi});
                int cost=4*d + outside*settings[1];
                // Reward moving along a long unmapped row in the assigned stripe.
                if (settings[2] && outside==0) {
                    const int along=axis==0 ? y:x;
                    const int lane_dist=std::abs((cross+3)%7-3);
                    cost+=settings[2]*lane_dist;
                    if ((along<4 || along>n-5) && lane_dist) ++cost;
                }
                if (cost<best) {
                    best=cost;
                    best_dir=first;
                }
            }
            if (d<250) {
                initial[next]=static_cast<unsigned char>(first);
                depth[next]=static_cast<unsigned char>(d+1);
                queue[tail++]=next;
            }
        }
    }
    if (best==1000000) {
        int action=frontier_action(s,hist,id,2048,false);
        return action==SEND ? s.t%2 : action;
    }
    return turn_toward(best_dir,h,bias);
}
}

LUNAR_API int ship_strip(Batch* batch,const int* settings,int* actions) {
    return guarded([&]{
        if (batch->team!=3 || batch->blackout) throw std::invalid_argument("three mapping rovers required");
        for (const auto& lane:batch->lanes) {
            for (int i=0;i<3;++i) *actions++=navigate(lane,i,settings);
        }
    });
}
