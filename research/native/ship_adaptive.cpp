// The density switch sees only unique cells observed by the rover's own sensor.
#include "ship_dense_hand.cpp"

namespace {
struct AdaptiveRover {
    Rover route;
    std::vector<int> specialist_patrol;
    int observed=0, obstacles=0, consecutive=0, switched=-1, sampled=-1;
    int route_prediction=0, predicted_at=-999;
};
struct AdaptiveBrain { std::vector<std::array<AdaptiveRover,3>> lanes; };

void personal_sample(AdaptiveRover& r,const Sim& s,const FeatureState& h,int i) {
    r.observed=0;r.obstacles=0;
    for(size_t w=0;w<s.seen[i].size();++w){
        const uint64_t observed=s.seen[i][w]&~s.initial[w];
        r.observed+=__builtin_popcountll(observed);
        r.obstacles+=__builtin_popcountll(observed&h.hazards[w]);
    }
}

}

LUNAR_API int adaptive_create(int n,AdaptiveBrain** out){
    return guarded([&]{auto m=std::make_unique<AdaptiveBrain>();m->lanes.resize(n);*out=m.release();});
}
LUNAR_API void adaptive_destroy(AdaptiveBrain* b){delete b;}
LUNAR_API int adaptive_motor(Batch* b,AdaptiveBrain* brain,const float* original,const float* expert,
                             const int* gate,int* actions,int* audit){
    return guarded([&]{
        if(b->team!=3||brain->lanes.size()!=b->lanes.size())throw std::invalid_argument("Expected three-rover lanes");
        for(size_t k=0;k<b->lanes.size();++k){
            const auto& lane=b->lanes[k];const auto& s=lane.sim;
            const int x=2*(s.lander%s.side),y=2*(s.lander/s.side);
            const Box a=partition(s,0,4),z=partition(s,1,4);
            const int near=(std::abs(x-a.l-a.r)+std::abs(y-a.t-a.b)<=
                            std::abs(x-z.l-z.r)+std::abs(y-z.t-z.b))?0:1;
            for(int i=0;i<3;++i){
                const int role=i==2?2:(i==near?0:1);
                auto& r=brain->lanes[k][i];
                const float* settings=expert+(3*k+role)*(PARAMS+2);
                const Config base(original+role*PARAMS);
                Config special(settings);
                if(base.partition!=4||special.partition!=4)throw std::invalid_argument("Inconsistent role geography");
                if(r.route.episode_storage!=s.terrain.data()||r.route.tick>s.t){
                    r=AdaptiveRover{};
                    initialize(r.route,s,i,gate[0]==2?special:base);
                    if(gate[0]==2)r.switched=0;
                    if(gate[0]==1&&base.spacing!=special.spacing){
                        Rover other;initialize(other,s,i,special);r.specialist_patrol=std::move(other.patrol);
                    }
                }
                if(!s.done&&s.t%8==0&&r.sampled!=s.t){
                    r.sampled=s.t;personal_sample(r,s,lane.history,i);
                    if(gate[0]==1&&r.switched<0){
                        const int cutoff=700*gate[2]+gate[4]*std::max(0,1100-r.observed);
                        const bool passes=r.observed>=gate[1]&&r.observed>0&&700000LL*r.obstacles>=int64_t(cutoff)*r.observed;
                        r.consecutive=passes?r.consecutive+1:0;
                        if(r.consecutive>=gate[3]){
                            r.switched=s.t;
                            // Preserve goal, path, visits, contact/ACK history, and progress along
                            // the release trajectory when the expert uses a different track spacing.
                            if(!r.specialist_patrol.empty()&&r.specialist_patrol!=r.route.patrol){
                                r.route.waypoint=int(size_t(r.route.waypoint)*r.specialist_patrol.size()/r.route.patrol.size());
                                r.route.patrol=std::move(r.specialist_patrol);
                            }
                        }
                    }
                }
                if(r.switched>=0&&settings[PARAMS]>=0) {
                    const int manhattan=md(s.pos[i],s.lander,s.side);
                    if(s.t%4==0&&r.predicted_at!=s.t&&s.horizon-s.t<=3*manhattan+90){
                        r.route_prediction=safe_home(View{s,i,b->blackout},lane.history,r.route);
                        r.predicted_at=s.t;
                    }
                    special.reserve+=int(std::ceil(special.back*std::max(settings[PARAMS]*manhattan,float(r.route_prediction))));
                    special.back=0;
                }
                if(r.switched>=0&&settings[PARAMS+1]!=0&&s.horizon-s.t<=192) {
                    int cargo=0;
                    const View view{s,i,b->blackout};
                    for(size_t w=0;w<s.initial.size();++w)
                        cargo+=__builtin_popcountll(view.word(w)&~s.acked[i][w]&~lane.history.hazards[w]&~s.initial[w]);
                    special.reserve=std::max(0,special.reserve+int(std::round(settings[PARAMS+1]*
                                        (std::min(2.f,cargo/600.f)-.5f))));
                }
                const int action=choose(s,lane.history,r.route,i,b->blackout,r.switched<0?base:special);
                *actions++=action;r.route.last_action=action;
                *audit++=r.observed;*audit++=r.obstacles;*audit++=r.switched;
            }
        }
    });
}
