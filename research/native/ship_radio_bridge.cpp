// Read-only projection of local map-packet events. The central delivery ledger is unused.
#include "bridge.cpp"

namespace {
// The receiver knows its own terrain and all terrain in the decoded source packet.
// Its receipt of that packet also establishes the source location. Only previously
// mapped, clear cells can certify the source's path to the known lander.
bool certifies(const lunar::Sim& s, int rx, int tx) {
    int c=s.pos[tx], to=s.lander;
    const int dx=to%s.side-c%s.side, dy=to/s.side-c/s.side;
    if (s.radio_range && dx*dx+dy*dy>s.radio_range*s.radio_range) return false;
    const int nx=std::abs(dx), ny=std::abs(dy);
    const int sx=(dx>0)-(dx<0), sy=s.side*((dy>0)-(dy<0));
    auto clear=[&](int cell) {
        return (lunar::has(s.known[rx],cell) || lunar::has(s.known[tx],cell))
            && s.terrain[cell]!=lunar::HAZARD;
    };
    int cx=ny,cy=nx;
    while(c!=to) {
        if(cx==cy) {
            if(!clear(c+sx) || !clear(c+sy)) return false;
            c+=sx+sy; cx+=2*ny; cy+=2*nx;
        } else if(cx<cy) { c+=sx; cx+=2*ny; }
        else { c+=sy; cy+=2*nx; }
        if(c!=to && !clear(c)) return false;
    }
    return true;
}
}

LUNAR_API int ship_packet_views(Batch* batch, uint64_t* packet,uint64_t* pending,uint64_t* poi,
                                uint8_t* links,uint8_t* certification,int* last_send) {
    return guarded([&] {
        if(batch->team!=3) throw std::invalid_argument("private radio history requires three rovers");
        for (const auto& lane: batch->lanes) {
            const auto& s=lane.sim;
            for (int i=0;i<3;++i) {
                for(size_t w=0;w<s.target.size();++w) {
                    const auto p=s.known[i][w]&s.target[w];
                    *packet++=p;
                    *pending++=p&~s.acked[i][w];
                    *poi++=p&s.pois[w];
                }
                for (int j=0;j<3;++j) {
                    const bool audible=i!=j && s.links[i][j];
                    *links++=audible;
                    *certification++=audible && certifies(s,i,j);
                }
                *last_send++=lane.history.last_send[i];
            }
        }
    });
}
