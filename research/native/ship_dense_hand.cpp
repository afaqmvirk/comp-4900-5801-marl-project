// The motor and physical simulator are reused literally. Additional choices
// use one rover's own received map, waypoint history and observed contact sites.
#include "team_planner.cpp"

namespace {
struct HandState {
    Rover rover;
    bool classified=false, dense=false;
    int safe_ticks=0;
};
struct AdaptiveTeam { std::vector<std::array<HandState,3>> lanes; };
// Two original 12-parameter configurations, then classifier tick and density
// cut, waypoint layout and estimated safe-path closeout, respectively.
constexpr int HAND_COLS=28;

float mapped_density(const Sim& s,const FeatureState& h,int i,bool blackout) {
    int count=0,obstacles=0;
    for(size_t w=0;w<s.initial.size();++w) {
        const uint64_t mapped=blackout ? (s.seen[i][w]|s.initial[w]) : s.known[i][w];
        count+=__builtin_popcountll(mapped);
        obstacles+=__builtin_popcountll(mapped&h.hazards[w]);
    }
    // Thirty-two pseudo-observations with the original 15% obstacle rate.
    return (obstacles+4.8f)/(count+32.f);
}

void redraw_patrol(Rover& m,const Sim& s,const FeatureState& history,int i,const Config& cfg,int pattern) {
    const int done=m.waypoint, old=std::max(1,int(m.patrol.size()));
    const Box b=m.box;
    const bool horizontal=b.r-b.l>=b.b-b.t;
    const int c0=horizontal?b.t:b.l,c1=horizontal?b.b:b.r;
    const int a0=horizontal?b.l:b.t,a1=horizontal?b.r:b.b;
    const int launch=history.launch[i];
    const int palong=horizontal?launch%s.side:launch/s.side,pcross=horizontal?launch/s.side:launch%s.side;
    const bool rev_cross=pcross>(c0+c1)/2,rev_along=palong>(a0+a1)/2;
    const int n=std::max(1,(c1-c0+1+cfg.spacing-1)/cfg.spacing);
    const int stride=pattern==2?6:8;
    const int along=std::max(1,(a1-a0+stride)/stride);
    m.patrol.clear();
    for(int k=0;k<n;++k) for(int j=0;j<along;++j) {
        const int stripe=rev_cross?n-1-k:k;
        const int order=(rev_along^(k%2!=0))?along-j-1:j;
        int u=c0+((2*stripe+1)*(c1-c0+1))/(2*n);
        int v=a0+((2*order+1)*(a1-a0+1))/(2*along);
        if(pattern) {
            // Explicit end-of-row marker just inside the map border; first
            // and last strips are also moved into the outer two survey cells.
            if(stripe==0)u=std::min(c1,c0+2);
            if(stripe==n-1)u=std::max(c0,c1-2);
            if(order==0)v=std::min(a1,a0+1);
            if(order==along-1)v=std::max(a0,a1-1);
        }
        m.patrol.push_back(horizontal?u*s.side+v:v*s.side+u);
    }
    m.waypoint=std::min(int(m.patrol.size()),int(std::round(double(done)*m.patrol.size()/old)));
}

int safe_home(const View& map,const FeatureState& h,Rover& m) {
    const auto& s=map.s;
    if(s.links[map.i][LANDER_LINK])return 0;
    std::vector<int> saved;
    saved.swap(m.path);
    const int original_home=m.home;
    const bool reached=route(map,h,m,-1,true);
    int cost=0,p=s.pos[map.i],heading=s.heading[map.i];
    if(reached) for(auto it=m.path.rbegin();it!=m.path.rend();++it) {
        const int d=direction(p,*it,s.side),delta=std::abs(d-heading);
        cost+=1+std::min(delta,4-delta);
        heading=d;p=*it;
    }
    m.home=original_home;
    m.path.swap(saved);
    return reached ? cost : 2*md(s.pos[map.i],s.lander,s.side);
}

int controlled(const Sim& s,const FeatureState& h,HandState& state,int i,bool blackout,const float* values) {
    Rover& m=state.rover;
    if(s.done)return LEFT;
    const bool reset=m.episode_storage!=s.terrain.data()||m.tick>s.t;
    const int tick=int(values[24]),pattern=int(values[26]),safe=int(values[27]);
    if(reset) {
        state=HandState{};
        state.dense=tick<0;
        state.classified=state.dense || tick>s.horizon;
        Config cfg(values+(state.dense?PARAMS:0));
        initialize(m,s,i,cfg);
        if(state.dense&&pattern)redraw_patrol(m,s,h,i,cfg,pattern);
    }
    if(m.tick==s.t)return m.last_action;
    if(!state.classified && s.t>=tick) {
        state.dense=mapped_density(s,h,i,blackout)>=values[25];
        state.classified=true;
        if(state.dense) {
            Config update(values+PARAMS);
            redraw_patrol(m,s,h,i,update,pattern);
        }
    }
    Config cfg(values+(state.dense?PARAMS:0));
    if(state.dense && safe) {
        const int manhattan=md(s.pos[i],s.lander,s.side);
        if(s.t%4==0 && s.horizon-s.t<=3*manhattan+90)
            state.safe_ticks=safe_home(View{s,i,blackout},h,m);
        // The unchanging floor guards against newly observed contact points
        // making a dense-terrain trip begin too late. The recorded return
        // route is private and its estimated time includes quarter turns.
        const float base=safe==1 ? .5f : 1.f;
        cfg.reserve+=int(std::ceil(cfg.back*std::max(base*manhattan,float(state.safe_ticks))));
        cfg.back=0;
    }
    const int action=choose(s,h,m,i,blackout,cfg);
    m.last_action=action;
    return action;
}
} // namespace

LUNAR_API int dense_hand_create(int n,AdaptiveTeam** out) {
    return guarded([&]{auto m=std::make_unique<AdaptiveTeam>();m->lanes.resize(n);*out=m.release();});
}
LUNAR_API void dense_hand_destroy(AdaptiveTeam* team) {delete team;}
LUNAR_API int dense_hand_motor(Batch* b,AdaptiveTeam* m,const float* values,int* out) {
    return guarded([&]{
        if(b->team!=3 || b->lanes.size()!=m->lanes.size())throw std::invalid_argument("wrong dense-hand batch");
        for(size_t k=0;k<b->lanes.size();++k)for(int i=0;i<3;++i) {
            const auto& lane=b->lanes[k];
            *out++=controlled(lane.sim,lane.history,m->lanes[k][i],i,b->blackout,values+HAND_COLS*k);
        }
    });
}
