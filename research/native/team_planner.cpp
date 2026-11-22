// Deterministic private-map survey, cached waypoint routes, and physical upload.
#include "bridge.cpp"
#include <cmath>
#include <queue>

namespace {
constexpr int EDX[4]={0,1,0,-1}, EDY[4]={-1,0,1,0};
constexpr int PARAMS=12;
struct Config {
    int method,partition,radius;
    float sector,travel;
    int spacing;
    float sweep_fraction;
    int scan;
    float back;
    int reserve,lifetime,grid;
    explicit Config(const float* p) : method(p[0]),partition(p[1]),radius(p[2]),sector(p[3]),travel(p[4]),
        spacing(p[5]),sweep_fraction(p[6]),scan(p[7]),back(p[8]),reserve(p[9]),lifetime(p[10]),grid(p[11]) {}
};
struct Box {
    int l,t,r,b;
    int outside(int x,int y) const {
        return std::max({0,l-x,x-r})+std::max({0,t-y,y-b});
    }
};
struct Rover {
    const uint8_t* episode_storage=nullptr;
    int tick=-1,goal=-1,goal_since=-1,waypoint=0,last_pos=-1,last_ack=0,home=-1,last_action=LEFT;
    bool returning=false;
    Box box{};
    Bits contacts;
    std::vector<int> path,patrol,waypoint_cooldown;
    std::vector<uint8_t> observed_headings,visits;
};
struct Brain { std::vector<std::array<Rover,3>> lanes; };
int md(int a,int b,int side) {
    return std::abs(a%side-b%side)+std::abs(a/side-b/side);
}
int turn(int h,int d,int sidebias) {
    const int diff=(d-h+4)%4;
    return diff==0 ? FORWARD : diff==2 ? sidebias : diff==1 ? RIGHT : LEFT;
}
int direction(int a,int b,int side) {
    if (b==a+1) return 1;
    if (b==a-1) return 3;
    return b>a ? 2 : 0;
}
int step(int p,int d,int side) {
    const int x=p%side+EDX[d],y=p/side+EDY[d];
    return x<0||y<0||x>=side||y>=side ? -1 : y*side+x;
}
struct View {
    const Sim& s;
    int i;
    bool blackout;
    uint64_t word(int w) const { return blackout ? s.seen[i][w]|s.initial[w] : s.known[i][w]; }
    bool known(int c) const { return word(c/64)>>(c%64)&1; }
    bool blocked(int c) const { return c==s.lander || (known(c) && s.terrain[c]==HAZARD); }
    int unknown(int x,int y,int radius) const {
        const int side=s.side,x0=std::max(0,x-radius),x1=std::min(side-1,x+radius);
        const int width=x1-x0+1;
        const uint64_t mask=(uint64_t(1)<<width)-1;
        int count=0;
        for (int yy=std::max(0,y-radius);yy<=std::min(side-1,y+radius);++yy) {
            const int cell=yy*side+x0,off=cell%64;
            uint64_t bits=word(cell/64)>>off;
            if (off+width>64) bits|=word(cell/64+1)<<(64-off);
            count+=width-__builtin_popcountll(bits&mask);
        }
        return count;
    }
    bool clear_known(int a,int b) const {
        const int dx=b%s.side-a%s.side,dy=b/s.side-a/s.side;
        const int nx=std::abs(dx),ny=std::abs(dy);
        const int sx=dx>0 ? 1 : -1,sy=(dy>0 ? 1 : -1)*s.side;
        int cx=ny,cy=nx,c=a;
        while(c!=b) {
            if(cx==cy) {
                if(blocked(c+sx)||blocked(c+sy)) return false;
                c+=sx+sy;cx+=2*ny;cy+=2*nx;
            } else if(cx<cy) { c+=sx;cx+=2*ny; }
            else { c+=sy;cy+=2*nx; }
            if(c!=b && blocked(c)) return false;
        }
        return true;
    }
    int potential_scan(int pos,int h) const {
        int n=0;
        for(int f=1;f<=4;++f) for(int l=-f;l<=f;++l) {
            const int x=pos%s.side+f*EDX[h]-l*EDY[h],y=pos/s.side+f*EDY[h]+l*EDX[h];
            if(x<0||y<0||x>=s.side||y>=s.side) continue;
            const int c=y*s.side+x;
            if(!known(c)&&clear_known(pos,c)) ++n;
        }
        return n;
    }
};

Box partition(const Sim& s,int i,int type) {
    const int z=s.side,lx=s.lander%z,ly=s.lander/z;
    if (type<=0) return {0,0,z-1,z-1};
    const bool swap=type==2 || (type>=3 && std::abs(lx-z/2)>std::abs(ly-z/2));
    Box b;
    // Either three parallel strips or a one-third slab plus two squarer
    // territories. All launch information and region boundaries are public.
    if (type<4) {
        const int rank=swap ? i : (i==0 ? 0 : i==1 ? 2 : 1);
        b={rank*z/3,0,(rank+1)*z/3-1,z-1};
    } else {
        const bool reverse=(swap?ly:lx)>z/2;
        if(i==2) b={0,0,z/3-1,z-1};
        else if(i==0) b={z/3,0,z-1,z/2-1};
        else b={z/3,z/2,z-1,z-1};
        if(reverse) {const int l=z-1-b.r;b.r=z-1-b.l;b.l=l;}
    }
    if(swap) return {b.t,b.l,b.b,b.r};
    return b;
}
void initialize(Rover& m,const Sim& s,int i,const Config& cfg) {
    m=Rover{};m.episode_storage=s.terrain.data();m.box=partition(s,i,cfg.partition);
    const int size=s.side*s.side;
    m.visits.assign(size,0);m.observed_headings.assign(size,0);m.waypoint_cooldown.assign(size,0);
    m.contacts.assign(s.initial.size(),0);
    // A lawnmower track traverses the longer side of the rectangle; each
    // stripe is subdivided so a detour cannot skip the rest of the sweep.
    const Box b=m.box;
    const bool horizontal=b.r-b.l>=b.b-b.t;
    const int c0=horizontal?b.t:b.l,c1=horizontal?b.b:b.r;
    const int a0=horizontal?b.l:b.t,a1=horizontal?b.r:b.b;
    const int n=std::max(1,(c1-c0+1+cfg.spacing-1)/cfg.spacing);
    const int along=std::max(1,(a1-a0+1+7)/8);
    const int p=s.pos[i],p_along=horizontal?p%s.side:p/s.side,p_cross=horizontal?p/s.side:p%s.side;
    const bool rev_cross=p_cross>(c0+c1)/2,rev_along=p_along>(a0+a1)/2;
    for(int k=0;k<n;++k) {
        const int cross=c0+((2*(rev_cross?n-1-k:k)+1)*(c1-c0+1))/(2*n);
        for(int j=0;j<along;++j) {
            const int rank=(rev_along^(k%2!=0)) ? along-1-j:j;
            const int a=a0+((2*rank+1)*(a1-a0+1))/(2*along);
            m.patrol.push_back(horizontal?cross*s.side+a:a*s.side+cross);
        }
    }
}

int density_goal(const View& v,Rover& m,const Config& cfg) {
    const auto& s=v.s; const int pos=s.pos[v.i],r=cfg.radius,g=cfg.grid;
    float best=-1e30f;int goal=-1;
    const int full=(2*r+1)*(2*r+1);
    for(int y=g/2;y<s.side;y+=g) for(int x=g/2;x<s.side;x+=g) {
        const int c=y*s.side+x;
        if(v.blocked(c)||c==pos||m.waypoint_cooldown[c]>s.t) continue;
        const int gain=v.unknown(x,y,r);
        if(gain==0) continue;
        const float dist=md(pos,c,s.side),outside=m.box.outside(x,y);
        // Gain in the square around the vantage, with travel/sector costs in
        // units of board cells. The square is clipped against map boundaries.
        const float utility=64.f*gain/full - cfg.travel*dist - cfg.sector*outside
            - (m.visits[c]>0 ? 8.f : 0.f);
        if(utility>best) {best=utility;goal=c;}
    }
    return goal;
}
int patrol_goal(const View& v,Rover& m,const Config& cfg) {
    const auto& s=v.s;
    while(m.waypoint<int(m.patrol.size())) {
        const int marker=m.patrol[m.waypoint++];
        if(md(s.pos[v.i],marker,s.side)<=2 || v.unknown(marker%s.side,marker/s.side,4)<5) continue;
        // Substitute a reachable-looking neighbor for a known obstacle marker.
        int best=-1,best_cost=100000;
        for(int b=-3;b<=3;++b) for(int a=-3;a<=3;++a) {
            int x=marker%s.side+a,y=marker/s.side+b;
            if(x<0||y<0||x>=s.side||y>=s.side) continue;
            const int c=y*s.side+x;
            if(v.blocked(c)||m.waypoint_cooldown[c]>s.t) continue;
            const int cost=8*(std::abs(a)+std::abs(b))+md(s.pos[v.i],c,s.side);
            if(cost<best_cost){best_cost=cost;best=c;}
        }
        if(best>=0) return best;
    }
    return -1;
}
struct Open { int f,dist,cell,dir; bool operator<(const Open& b) const {
    if(f!=b.f)return f>b.f;
    if(dist!=b.dist)return dist<b.dist;
    return cell>b.cell;
}};
bool route(const View& v,const FeatureState& hist,Rover& m,int goal,bool home) {
    const auto& s=v.s;const int side=s.side,origin=s.pos[v.i];
    thread_local std::vector<int> dist,prev;
    thread_local std::vector<unsigned> seen;
    thread_local unsigned stamp=0;
    const int n=side*side;
    if(int(seen.size())<n){seen.resize(n);dist.resize(n);prev.resize(n);}
    if(++stamp==0){std::fill(seen.begin(),seen.end(),0);++stamp;}
    std::priority_queue<Open> queue;
    queue.push({home?0:10*md(origin,goal,side),0,origin,s.heading[v.i]});
    seen[origin]=stamp;dist[origin]=0;prev[origin]=-1;
    int dest=-1;
    while(!queue.empty()) {
        const Open e=queue.top();queue.pop();
        if(e.dist!=dist[e.cell])continue;
        if(home ? (has(m.contacts,e.cell)||md(e.cell,s.lander,side)==1):e.cell==goal){dest=e.cell;break;}
        for(int offset:{0,1,3,2}) {
            const int d=(e.dir+offset)%4,c=step(e.cell,d,side);
            if(c<0||v.blocked(c)||(home&&!v.known(c)))continue;
            if(e.cell==origin&&c==hist.blocked_cell[v.i]&&s.t<hist.blocked_until[v.i])continue;
            const int turns=std::min(offset,4-offset);
            const int nd=e.dist+10+3*turns;
            if(seen[c]!=stamp||nd<dist[c]) {
                seen[c]=stamp;dist[c]=nd;prev[c]=e.cell;
                queue.push({nd+(home?0:11*md(c,goal,side)),nd,c,d});
            }
        }
    }
    m.path.clear();
    if(dest<0)return false;
    for(int c=dest;c!=origin;c=prev[c])m.path.push_back(c);
    if(home)m.home=dest;
    return true;
}
void drop(Rover& m,int t,int ttl=12) {
    if(m.goal>=0)m.waypoint_cooldown[m.goal]=t+ttl;
    m.goal=-1;m.path.clear();
}
int choose(const Sim& s,const FeatureState& hist,Rover& m,int i,bool blackout,const Config& cfg) {
    if(s.done)return LEFT;
    // A same-clock reset can replace a lane before its first move. This
    // pointer is only an episode identity; it never supplies tile contents.
    if(m.tick>s.t||m.episode_storage!=s.terrain.data())initialize(m,s,i,cfg);
    if(m.tick==s.t)return m.last_action;
    m.tick=s.t;
    const int pos=s.pos[i],h=s.heading[i],side=s.side,left=s.horizon-s.t;
    if(m.last_pos!=pos) {m.visits[pos]=std::min(255,int(m.visits[pos])+1);m.last_pos=pos;}
    m.observed_headings[pos]|=uint8_t(1<<h);
    const bool direct=s.links[i][LANDER_LINK];if(direct)mark(m.contacts,pos);
    if(cfg.method==0) {
        const int a=frontier_action(s,hist,i,2048,blackout);
        return a==SEND ? s.t%2:a;
    }
    const View view{s,i,blackout};
    const int sidebias=cfg.partition<0 ? 0 : i%2;
    if(left<=cfg.back*md(pos,s.lander,side)+cfg.reserve || m.returning) {
        int ack=0,pending=0;
        for(size_t w=0;w<s.initial.size();++w) {
            ack+=__builtin_popcountll(s.acked[i][w]);
            pending+=__builtin_popcountll(view.word(w)&~s.acked[i][w]&s.target[w]);
        }
        if(m.returning&&ack>m.last_ack){m.returning=false;m.home=-1;drop(m,s.t,0);}
        if(!m.returning && pending>=8 && left<=cfg.back*md(pos,s.lander,side)+cfg.reserve) {
            m.returning=true;m.last_ack=ack;drop(m,s.t,0);
        }
        if(m.returning) {
            if(direct)return s.t%2;
            while(!m.path.empty()&&m.path.back()==pos)m.path.pop_back();
            if(m.path.empty()||view.blocked(m.path.back())||hist.last_forward_failure[i])
                route(view,hist,m,-1,true);
            if(!m.path.empty())return turn(h,direction(pos,m.path.back(),side),sidebias);
            return s.t%2;
        }
    }
    if(m.goal>=0 && (md(pos,m.goal,side)<=1 || s.t-m.goal_since>=cfg.lifetime
            || view.blocked(m.goal) || (s.t%4==0 && view.unknown(m.goal%side,m.goal/side,cfg.radius)<3)))
        drop(m,s.t,24);
    if(cfg.scan>0) {
        int bs=cfg.scan-1,best=-1;
        for(int a:{sidebias,1-sidebias}) {
            const int d=(h+(a==LEFT?3:1))%4;
            if(m.observed_headings[pos]&(1<<d))continue;
            const int gain=view.potential_scan(pos,d);
            if(gain>bs){bs=gain;best=a;}
        }
        if(best>=0)return best;
    }
    for(int attempt=0;attempt<3;++attempt) {
        if(m.goal<0) {
            int g=-1;
            if(cfg.method>=2 && s.t<cfg.sweep_fraction*s.horizon)g=patrol_goal(view,m,cfg);
            if(g<0 && cfg.method==3) break;
            if(g<0)g=density_goal(view,m,cfg);
            if(g<0)break;
            m.goal=g;m.goal_since=s.t;m.path.clear();
        }
        while(!m.path.empty()&&m.path.back()==pos)m.path.pop_back();
        if(m.path.empty()||view.blocked(m.path.back())||hist.last_forward_failure[i]) {
            if(!route(view,hist,m,m.goal,false)||m.path.empty()) {drop(m,s.t,64);continue;}
        }
        const int nxt=m.path.back();
        if(md(pos,nxt,side)!=1){m.path.clear();continue;}
        return turn(h,direction(pos,nxt,side),sidebias);
    }
    const int a=frontier_action(s,hist,i,2048,blackout);
    return a==SEND ? s.t%2:a;
}
} // namespace

LUNAR_API int planner_create(int n,Brain** out) {
    return guarded([&]{auto m=std::make_unique<Brain>();m->lanes.resize(n);*out=m.release();});
}
LUNAR_API void planner_destroy(Brain* b) {delete b;}
LUNAR_API int planner_motor(Batch* b,Brain* mem,const float* params,int* actions) {
    return guarded([&]{
        if(b->team!=3||b->lanes.size()!=mem->lanes.size())throw std::invalid_argument("invalid planner batch");
        for(size_t k=0;k<b->lanes.size();++k) {
            const Config cfg(params+PARAMS*k);
            const auto& lane=b->lanes[k];
            for(int i=0;i<3;++i) {
                auto& m=mem->lanes[k][i];
                // Each rover sees only its own pose, map, contacts, receipts and
                // collision feedback. Its territory is determined by public launch geometry.
                const int a=choose(lane.sim,lane.history,m,i,b->blackout,cfg);
                *actions++=a;m.last_action=a;
            }
        }
    });
}
