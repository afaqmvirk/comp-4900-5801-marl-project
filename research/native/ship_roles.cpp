// Compile the exact selected waypoint planner. Only the parameter lookup differs.
#include "team_planner.cpp"

LUNAR_API int ship_roles_motor(Batch* b,Brain* mem,const float* parameters,int* actions) {
    return guarded([&] {
        if(b->team!=3||b->lanes.size()!=mem->lanes.size())throw std::invalid_argument("invalid three-rover role batch");
        for(size_t k=0;k<b->lanes.size();++k){
            const auto& lane=b->lanes[k];const auto& s=lane.sim;
            const int x2=2*(s.lander%s.side),y2=2*(s.lander/s.side);
            const Box a=partition(s,0,4),z=partition(s,1,4);
            const int da=std::abs(x2-a.l-a.r)+std::abs(y2-a.t-a.b);
            const int dz=std::abs(x2-z.l-z.r)+std::abs(y2-z.t-z.b);
            const int near=da<=dz?0:1;
            for(int i=0;i<3;++i){
                const int role=i==2?2:(i==near?0:1);
                const Config cfg(parameters+PARAMS*(3*k+role));
                if(cfg.partition!=4)throw std::invalid_argument("role lookup requires the three-region layout");
                auto& state=mem->lanes[k][i];
                const int action=choose(s,lane.history,state,i,b->blackout,cfg);
                *actions++=action;state.last_action=action;
            }
        }
    });
}
