// Private next-best-view routing. The simulator remains the sole owner of physics.
#include "bridge.cpp"
#include <array>
#include <cmath>
#include <limits>

namespace {
constexpr int SIDE=64, CELLS=SIDE*SIDE, DIM=10, KEEP=6;
constexpr int DX[4]={0,1,0,-1}, DY[4]={-1,0,1,0};
int distance(int a,int b) {return std::abs(a%SIDE-b%SIDE)+std::abs(a/SIDE-b/SIDE);}
int turns(int a,int b) {int d=std::abs(a-b);return std::min(d,4-d);}
int turn_to(int h,int d,int reverse) {int k=(d-h+4)%4;return k==0?FORWARD:k==2?reverse:k==1?RIGHT:LEFT;}
int step(int c,int d) {
    const int x=c%SIDE+DX[d],y=c/SIDE+DY[d];
    return (x<0||y<0||x>=SIDE||y>=SIDE)?-1:y*SIDE+x;
}

struct Ray {short endpoint; std::array<short,12> walls; int n=0;};
struct View {
    std::array<Ray,24> rays{};
    std::array<uint64_t,9> rows{};
    int size=0, y0=0, ny=0;
};
struct Geometry {
    std::vector<View> views;
    Geometry():views(CELLS*4) {
        for(int c=0;c<CELLS;++c) for(int h=0;h<4;++h) {
            auto& v=views[4*c+h];v.y0=std::max(0,c/SIDE-4);
            v.ny=std::min(SIDE-1,c/SIDE+4)-v.y0+1;
            for(int f=1;f<=4;++f) for(int l=-f;l<=f;++l) {
                const int x=c%SIDE+DX[h]*f-DY[h]*l,y=c/SIDE+DY[h]*f+DX[h]*l;
                if(x<0||x>=SIDE||y<0||y>=SIDE) continue;
                auto& r=v.rays[v.size++];r.endpoint=static_cast<short>(y*SIDE+x);v.rows[y-v.y0]|=uint64_t(1)<<x;
                const int nx=std::abs(x-c%SIDE),ny=std::abs(y-c/SIDE);
                const int sx=(x>c%SIDE)-(x<c%SIDE),sy=SIDE*((y>c/SIDE)-(y<c/SIDE));
                int p=c,cx=ny,cy=nx;
                while(p!=r.endpoint) {
                    if(cx==cy) {r.walls[r.n++]=p+sx;r.walls[r.n++]=p+sy;p+=sx+sy;cx+=2*ny;cy+=2*nx;}
                    else if(cx<cy) {p+=sx;cx+=2*ny;}
                    else {p+=sy;cy+=2*nx;}
                    if(p!=r.endpoint)r.walls[r.n++]=static_cast<short>(p);
                }
            }
        }
    }
};
const Geometry& geometry(){static const Geometry value;return value;}

struct Command {short pos;char h, action;};
struct Memory {
    std::vector<Command> path;
    size_t cursor=0;
    int tick=-1,release=0;
};
struct Ship {std::vector<std::array<Memory,3>> lanes;};
struct Node {int pos,parent,depth,effort,heading;};
struct Prospect {int node=-1,h=0;float optimistic=-1e20f,base=0,gain_scale=0;};
struct Work {
    std::vector<int> marks=std::vector<int>(CELLS);
    std::vector<Node> tree;
    std::vector<int> route;
    int stamp=0;
};
int old_front(const Sim& s,const FeatureState& f,int i,bool dark) {
    const int a=frontier_action(s,f,i,2048,dark);
    return a==SEND?s.t%2:a;
}

float stripe_penalty(int cell,const Sim& s,int i) {
    const bool horizontal=std::abs(s.lander%SIDE-31)>std::abs(s.lander/SIDE-31);
    const int region=horizontal?std::array<int,3>{0,2,1}[i]:std::array<int,3>{0,1,2}[i];
    const int coord=horizontal?cell/SIDE:cell%SIDE,lo=SIDE*region/3,hi=SIDE*(region+1)/3-1;
    return static_cast<float>(std::max(0,std::max(lo-coord,coord-hi)));
}

int plan(const Sim& s,const FeatureState& f,int i,Memory& m,const float* w) {
    const int start=s.pos[i],heading=s.heading[i],flip=i%2,depth=std::clamp(int(std::round(w[0])),2,16);
    const auto& known=s.known[i];const auto& geom=geometry();
    if(s.t>=s.horizon-std::round(w[9])) return old_front(s,f,i,false);
    thread_local Work a;
    if(++a.stamp==std::numeric_limits<int>::max()) {std::fill(a.marks.begin(),a.marks.end(),0);a.stamp=1;}
    a.tree.clear();a.tree.push_back({start,-1,0,0,heading});a.marks[start]=a.stamp;
    std::array<Prospect,KEEP> top;int n=0;
    auto peer_range=[&](int cell) {
        int v=SIDE*2;
        for(int j=0;j<3;++j)if(j!=i&&s.last_peer[i][j]>=0)v=std::min(v,distance(cell,s.last_peer[i][j]));
        return v;
    };
    const float stripe0=stripe_penalty(start,s,i);const int peer0=peer_range(start),home0=distance(s.lander,start);
    for(size_t k=0;k<a.tree.size();++k) {
        const Node nd=a.tree[k];const int cell=nd.pos;
        const float spatial=w[4]*(stripe0-stripe_penalty(cell,s,i))/4.f+
              w[5]*(peer_range(cell)-peer0)/4.f+w[6]*(distance(cell,s.lander)-home0)/4.f;
        int macro=0;
        if(w[7]!=0) {
            const int xmin=(cell%SIDE/8)*8,ymin=(cell/SIDE/8)*8;
            const auto mask=uint64_t(255)<<xmin;
            for(int y=ymin;y<ymin+8;++y)macro+=__builtin_popcountll(mask&~known[y]);
        }
        for(int h=0;h<4;++h) {
            if(k==0&&h==heading)continue;
            const auto& v=geom.views[cell*4+h];int unknown=0;
            for(int y=0;y<v.ny;++y)unknown+=__builtin_popcountll(v.rows[y]&~known[v.y0+y]);
            if(!unknown)continue;
            const int effort=nd.effort+turns(nd.heading,h);
            const float scale=4.f/(w[2]+w[3]*effort);
            const float bias=spatial+w[7]*macro/64.f-w[8]*turns(heading,h)/2.f;
            const float score=unknown*scale+bias;
            if(n==KEEP&&score<=top[n-1].optimistic)continue;
            int j=std::min(n,KEEP-1);
            while(j>0&&score>top[j-1].optimistic){top[j]=top[j-1];--j;}
            top[j]={int(k),h,score,bias,scale};n=std::min(n+1,KEEP);
        }
        if(nd.depth>=depth)continue;
        for(int rel:{0,1,3,2}) {
            const int d=(nd.heading+rel)%4,next=step(cell,d);
            if(next<0||a.marks[next]==a.stamp||next==s.lander||!has(known,next))continue;
            if(s.terrain[next]==HAZARD || (k==0&&next==f.blocked_cell[i]&&s.t<f.blocked_until[i]))continue;
            a.marks[next]=a.stamp;a.tree.push_back({next,int(k),nd.depth+1,nd.effort+1+turns(nd.heading,d),d});
        }
    }
    int target=-1,goal_h=0;float best=-1e20f;
    for(int z=0;z<n;++z) {
        const auto& candidate=top[z];if(candidate.optimistic<=best)break;
        const auto& v=geom.views[4*a.tree[candidate.node].pos+candidate.h];
        int gain=0;
        for(int b=0;b<v.size;++b) {
            const auto& ray=v.rays[b];if(has(known,ray.endpoint))continue;
            bool blocked=false;
            for(int k=0;k<ray.n;++k) {
                const int c=ray.walls[k];
                // Only known wall values are queried in the sensor prediction.
                if(has(known,c)&&s.terrain[c]==HAZARD){blocked=true;break;}
            }
            gain+=!blocked;
        }
        if(!gain)continue;
        const float score=gain*candidate.gain_scale+candidate.base;
        if(score>best){best=score;target=candidate.node;goal_h=candidate.h;}
    }
    if(target<0)return old_front(s,f,i,false);
    a.route.clear();
    for(int j=target;j>0;j=a.tree[j].parent)a.route.push_back(a.tree[j].heading);
    m.path.clear();m.cursor=0;int p=start,h=heading;
    auto orient=[&](int toward) {
        while(h!=toward) {
            const int cmd=turn_to(h,toward,flip);
            m.path.push_back({static_cast<short>(p),static_cast<char>(h),static_cast<char>(cmd)});
            h=(h+(cmd==RIGHT?1:3))%4;
        }
    };
    for(auto it=a.route.rbegin();it!=a.route.rend();++it) {
        orient(*it);m.path.push_back({static_cast<short>(p),static_cast<char>(h),FORWARD});p=step(p,h);
    }
    orient(goal_h);
    m.release=s.t+std::clamp(int(std::round(w[1])),1,24);
    return m.path.empty()?old_front(s,f,i,false):int(m.path[0].action);
}
int choose(const Sim& s,const FeatureState& f,int i,Memory& m,const float* w) {
    if(s.done)return LEFT;
    if(s.t<=m.tick){m.path.clear();m.cursor=0;}
    m.tick=s.t;
    if(s.t<m.release&&m.cursor<m.path.size()&&!f.last_forward_failure[i]) {
        const int p=s.pos[i],h=s.heading[i];auto match=[&](const Command& a){return a.pos==p&&a.h==h;};
        if(m.cursor+1<m.path.size()&&match(m.path[m.cursor+1]))++m.cursor;
        if(match(m.path[m.cursor]))return m.path[m.cursor].action;
    }
    m.path.clear();m.cursor=0;return plan(s,f,i,m,w);
}
}

LUNAR_API int ship_router_create(int n,Ship** out) {
    return guarded([&]{auto m=std::make_unique<Ship>();m->lanes.resize(n);*out=m.release();});
}
LUNAR_API void ship_router_destroy(Ship* m){delete m;}
LUNAR_API int ship_router_motor(Batch* b,Ship* m,const float* weights,int* out) {
    return guarded([&]{
        if(b->team!=3||b->blackout||b->lanes.size()!=m->lanes.size())
            throw std::invalid_argument("Ship router requires three communicating rovers");
        for(size_t k=0;k<b->lanes.size();++k){
            const auto& lane=b->lanes[k];if(lane.sim.side!=SIDE)throw std::invalid_argument("Expected 64 by 64 map");
            for(int i=0;i<3;++i)*out++=choose(lane.sim,lane.history,i,m->lanes[k][i],weights+k*DIM);
        }
    });
}
