#include <random>
#include "tpp/convex/cycle.h"
#include "tpp/convex/float_oracle.h"
#include "tpp/convex/detail/rational_disjoint.h"
#include "tpp/convex/detail/intersecting_maps.h"
#include "cycle_internal.h"
#include "cycle_execution.h"
#include "disjoint_arithmetic.h"
#include "cycle_refinement.h"
#include "cycle_float_bounds.h"
#include "float_proof.h"
#include "binary_certificate.h"
#include <bit>
#include <functional>
#include <cmath>
#include <limits>
#include <map>
#include <optional>

#include <algorithm>
#include <stdexcept>

namespace tpp {
namespace detail {
// Defined in hybrid.cpp: the binary64 construction of the TPP flow (trace,
// replay and contact repair), a proposal only.
std::vector<Vector2> double_candidate_chain(const Vector2 &start,const Vector2 &target,
    const std::vector<std::vector<Vector2>> &polygons);
// The same, with the trace's vertex steps (bends at exact points).
std::vector<Vector2> double_candidate_chain(const Vector2 &start,const Vector2 &target,
    const std::vector<std::vector<Vector2>> &polygons,std::vector<DirectionalTraceStep> *bends);
// Also in hybrid.cpp: Step 3 of the flow on intersecting polygons, the complete
// rational construction (Tan and Jiang's or ours, as chosen).
ConvexRationalPolygon rational_intersecting_contacts(const ConvexRationalPoint &start,const ConvexRationalPoint &target,
    const ConvexRationalPolygons &polygons,ConvexHybridConstruction construction);
inline ConvexRationalPolygon anchored_rational_contacts(const ConvexRationalPoint &start,const ConvexRationalPoint &target,
        const ConvexRationalPolygons &polygons) {
    return rational_intersecting_contacts(start,target,polygons,cycle_tpp_construction());
}
}
namespace {
// Experiments of paper 1 (Section 4.3): the two components of the boundary
// search can be switched off, and its pieces and piece ends are counted. The
// public solvers set the switches from their options and copy the counters
// into their results (one solve at a time per thread). Defaults change nothing.
struct SearchInstrument {
    bool cuts=true,closed_form=true;
    // Algorithm 3.1 with a tolerance: the width eps of Step 3.3 (binary64
    // boundary search only, ConvexCycleDoubleOptions::boundary_search_width).
    double width=0;
    int order=0; // boundary_order
    std::size_t pieces=0,pieces_cut=0,piece_ends=0,piece_ends_evaluated=0,pieces_searched=0;
};
thread_local SearchInstrument search_instrument;
// Public solvers call one another (the binary64 solver calls the disjoint
// one): only the outermost call resets the switches and the counters.
thread_local int instrument_depth=0;
struct InstrumentScope {
    // The construction of the anchored TPPs (note of 09/12) is set for the
    // outermost solve on this thread and restored after it.
    ConvexHybridConstruction previous=ConvexHybridConstruction::Lazy;bool owner=false;
    template<class Options> explicit InstrumentScope(const Options &options) {
        if(instrument_depth++>0)return;
        owner=true;previous=detail::cycle_tpp_construction();
        detail::cycle_tpp_construction()=options.tpp_construction;
        search_instrument=SearchInstrument{};
        search_instrument.cuts=options.subgradient_cuts;search_instrument.closed_form=options.closed_form_steps;
        search_instrument.order=options.boundary_order;
    }
    ~InstrumentScope(){--instrument_depth;if(owner)detail::cycle_tpp_construction()=previous;}
    InstrumentScope(const InstrumentScope &)=delete;
    template<class Result> Result finish(Result result) const {
        const auto &i=search_instrument;
        result.pieces=i.pieces;result.pieces_cut=i.pieces_cut;result.piece_ends=i.piece_ends;
        result.piece_ends_evaluated=i.piece_ends_evaluated;result.pieces_searched=i.pieces_searched;
        return result;
    }
};
using R = ConvexRational;
using Point = ConvexRationalPoint;
using Integer = tpp::ConvexInteger;

// A verified exact dual bound lower-bounds every feasible rounded contact set.
// Keep that proof when exporting to binary64; its contact-derived dual can be
// much weaker after a zero link becomes a tiny nonzero link during rounding.
void retain_exact_bound(ConvexCycleDoubleResult &result,
        const ConvexCycleCertificateResult &exact,double cutoff) {
    if(result.contacts.empty()||(exact.status!=ConvexCycleCertificateStatus::Optimal&&
       exact.status!=ConvexCycleCertificateStatus::Feasible))return;
    result.certificate.lower_bound=std::max(result.certificate.lower_bound,exact.lower_bound);
    if(result.status!=ConvexCycleStatus::Optimal)
        result.status=result.certificate.lower_bound>=cutoff?ConvexCycleStatus::CertifiedBound:ConvexCycleStatus::FloatingPointLimit;
}

// The edge searches make at most this many closed-form probes in a row before a
// round of bisection (a midpoint and a simplest rational). Each round halves the
// bracket, so a piece takes O(1+log Q) probes, Q the smallest denominator of a
// rational minimizer (paper 1, Theorem S3.1), whatever the number of descriptors
// the closed-form step meets. On the 1638 cycles of paper 1 no search made more
// than two in a row, so the cap changes none of those runs.
constexpr std::size_t kClosedFormRun=4;

// Simplest rational in the closed interval. Continued fractions reconstruct a
// rational root exactly; they do not round it to a prescribed grid or tolerance.
template<class S> S simplest_rational(S left, S right) {
    using I=std::conditional_t<std::is_same_v<S,double>,double,Integer>;
    const S original_mid=(left+right)/2;
    std::vector<I> prefix;
    S result;
    for (;;) {
        detail::cycle_checkpoint();
        const auto floor_value=[](const S &x)->I {
            if constexpr(std::is_same_v<S,double>)return std::floor(x);
            else return numerator(x)/denominator(x);
        };
        const I a=floor_value(left),b=floor_value(right);
        if (left == a) { result = left; break; }
        if (a < b) { result = S(a + 1); break; }
        prefix.push_back(a);
        const S next_left = S(1) / (right - a);
        right = S(1) / (left - a);
        if constexpr(std::is_same_v<S,double>)
            if(!std::isfinite(next_left)||!std::isfinite(right)||next_left>=right)return original_mid;
        left = next_left;
    }
    for (auto it = prefix.rbegin(); it != prefix.rend(); ++it) result = S(*it) + S(1) / result;
    return result;
}

template<class S> int direction_support_sign(const ConvexArithmeticPoint<S> &incoming,
        const ConvexArithmeticPoint<S> &outgoing,const ConvexArithmeticPoint<S> &direction) {
    if(incoming.zero()||outgoing.zero())throw std::runtime_error("Missing nonzero incident cycle direction");
    if constexpr(std::is_same_v<S,double>) {
        const double ni=std::hypot(incoming.x,incoming.y),no=std::hypot(outgoing.x,outgoing.y);
        const double value=(incoming.x/ni-outgoing.x/no)*direction.x+
                           (incoming.y/ni-outgoing.y/no)*direction.y;
        if(!std::isfinite(value))throw std::runtime_error("Nonfinite double support direction");
        return value>0?1:value<0?-1:0;
    } else return detail::cycle_normalized_difference_sign(incoming.dot(direction),incoming.dot(incoming),
                                                          outgoing.dot(direction),outgoing.dot(outgoing));
}
template<class S> int support_sign(const std::vector<ConvexArithmeticPoint<S>> &q,size_t i,
        const ConvexArithmeticPoint<S> &direction) {
    return direction_support_sign(q[i]-q[(i+q.size()-1)%q.size()],q[(i+1)%q.size()]-q[i],direction);
}
// The combinatorial type of a cycle through the polygons: vertex 2j, edge
// 2j+1, or -1 where the cycle goes straight through the contact (strictly
// between its neighbours on one line, even on the region's boundary).
template<class S> std::vector<int> contact_features(const std::vector<std::vector<ConvexArithmeticPoint<S>>> &p,
        const std::vector<ConvexArithmeticPoint<S>> &q) {
    std::vector<int> feature(p.size(),-1);
    const std::size_t k=p.size();
    for(std::size_t i=0;i<k;++i) {
        const auto in=q[i]-q[(i+k-1)%k],out=q[(i+1)%k]-q[i];
        if(!in.zero()&&!out.zero()&&in.cross(out)==0&&in.dot(out)>0)continue;
        const std::size_t m=p[i].size();
        for(std::size_t j=0;j<m&&feature[i]<0;++j)if(q[i]==p[i][j])feature[i]=int(2*j);
        if(feature[i]>=0||m<2)continue;
        for(std::size_t j=0;j<m;++j)if((p[i][(j+1)%m]-p[i][j]).cross(q[i]-p[i][j])==0){feature[i]=int(2*j+1);break;}
    }
    return feature;
}
// Identical floating-anchor reduction for both arithmetic backends. A Step,
// when given, solves an anchored cycle's own type in closed form on an anchor
// edge and proposes the next probe; see search_intersecting_boundaries.
template<class S,class Evaluate,class Solved,class Step=std::nullptr_t>
void search_cycle(const std::vector<std::vector<ConvexArithmeticPoint<S>>> &polygons,
                  std::size_t anchor_index,Evaluate evaluate,Solved solved, std::string *floating_failure=nullptr,
                  std::size_t *probes=nullptr,Step step=nullptr) {
    const auto &anchor=polygons[anchor_index];const auto m=anchor.size();
    std::vector<int> forward(m),backward(m);
    std::vector<bool> available(m,false);
    std::vector<std::vector<ConvexArithmeticPoint<S>>> at_vertex(m);
    auto try_step=[&](std::size_t j,const std::vector<ConvexArithmeticPoint<S>> &q,std::optional<S> &next) {
        if constexpr(std::is_same_v<Step,std::nullptr_t>)return false;
        else return search_instrument.closed_form&&!q.empty()&&step(j,q,next);
    };
    search_instrument.pieces+=m;search_instrument.piece_ends+=m;
    // Subgradient cuts (paper 1, Lemma 3.3): the anchored route at x has
    // nonzero segments at x, because the polygons are disjoint, and
    // g = u_in - u_out is a subgradient of F_i at x, so every minimizer y has
    // g.(y-x) <= 0. An edge whose two ends lie strictly beyond is discarded,
    // and a vertex is evaluated only while an edge at it remains. Each
    // evaluation takes the middle vertex of the longest run of vertices still
    // needed, so a cut removes at least half of that run.
    std::vector<char> edge_alive(m,1),tried(m,0);
    auto needed=[&](std::size_t j){return !tried[j]&&(edge_alive[j]||edge_alive[(j+m-1)%m]);};
    for(;;) {
        detail::cycle_checkpoint();
        std::size_t best_start=0,best_length=0;
        {
            std::size_t first=m;
            for(std::size_t j=0;j<m;++j)if(!needed(j)){first=j;break;}
            if(first==m){best_start=0;best_length=m;}
            else for(std::size_t step=1,run=0,start=0;step<=m;++step) {
                const std::size_t j=(first+step)%m;
                if(needed(j)){if(run==0)start=j;++run;if(run>best_length){best_length=run;best_start=start;}}
                else run=0;
            }
        }
        if(best_length==0)break;
        const std::size_t j=(best_start+best_length/2)%m;
        tried[j]=1;++search_instrument.piece_ends_evaluated;
        try {
            const auto q=evaluate(anchor[j]);if(solved())return;
            at_vertex[j]=q;
            forward[j]=support_sign(q,anchor_index,anchor[(j+1)%m]-anchor[j]);
            backward[j]=support_sign(q,anchor_index,anchor[j]-anchor[(j+m-1)%m]);
            available[j]=true;
            std::vector<int> side(m);
            if(search_instrument.cuts) {
                for(std::size_t v=0;v<m;++v)side[v]=v==j?0:support_sign(q,anchor_index,anchor[v]-anchor[j]);
                for(std::size_t e=0;e<m;++e)if(edge_alive[e]&&side[e]>0&&side[(e+1)%m]>0)edge_alive[e]=0;
            }
        } catch(const std::exception &error) {
            if(!floating_failure)throw;
            *floating_failure=error.what();
        }
    }
    for(std::size_t j=0;j<m;++j)if(!edge_alive[j])++search_instrument.pieces_cut;
    for(std::size_t j=0;j<m;++j) {
        if(!edge_alive[j]||!available[j]||!available[(j+1)%m]||forward[j]>=0||backward[(j+1)%m]<=0)continue;
        ++search_instrument.pieces_searched;
        const auto a=anchor[j],edge=anchor[(j+1)%m]-a;
        S left=0,right=1;std::optional<S> next;
        auto inside=[&]{return next&&*next>left&&*next<right;};
        auto probe=[&](const S &t) {
            if(probes)++*probes;
            const auto q=evaluate(a+edge*t);if(solved())return true;
            const int derivative=support_sign(q,anchor_index,edge);
            if(derivative<0)left=t;else if(derivative>0)right=t;
            return derivative==0||try_step(j,q,next);
        };
        try {
            // A step at an end returns true when it solved the cycle or when it
            // reached a fixed point of the closed form; the latter ends only
            // this piece, as a fixed point at a probe does below.
            if(try_step(j,at_vertex[j],next)){if(solved())return;continue;}
            if(!inside()&&try_step(j,at_vertex[(j+1)%m],next)){if(solved())return;continue;}
            std::size_t closed_form_run=0;
            for(;;) {
                detail::cycle_checkpoint();
                if constexpr(std::is_same_v<S,double>)
                    if(search_instrument.width>0&&(right-left)*edge.external().length()<=search_instrument.width/2)break;
                if(inside()&&closed_form_run<kClosedFormRun) {
                    ++closed_form_run;const S t=*next;next.reset();if(probe(t))break;continue;
                }
                closed_form_run=0;
                next.reset();
                const S mid=(left+right)/2;
                if(mid==left||mid==right)break; // Only reachable in finite arithmetic.
                if(probe(mid))break;
                if constexpr(std::is_same_v<S,double>)if(search_instrument.width>0)continue;
                const S candidate=simplest_rational(left,right);
                if(candidate>left&&candidate<right&&probe(candidate))break;
            }
        } catch(const std::exception &error) {
            if(!floating_failure)throw;
            *floating_failure=error.what();
        }
        if(solved())return;
    }
}

// refine_contacts=false: the boundary-anchor method alone (paper 1, Algorithm
// 4.1). The descriptor of a binary64 cycle records, at each contact, the
// feature that the local optimality conditions select between its two
// neighbours (a vertex, an edge or a straight passage), so that a reflection
// rounded off its edge line stays a reflection; the anchor gets the given
// feature. It only proposes a cycle, which the certificate decides.
using DPolygon=std::vector<ConvexArithmeticPoint<double>>;
// kLocal gives the anchor its own local feature too.
constexpr int kLocal=std::numeric_limits<int>::min();
std::vector<int> local_descriptor(const std::vector<DPolygon> &p,const DPolygon &q,
        std::size_t anchor,int anchor_feature) {
    const std::size_t k=p.size();std::vector<int> feature(k,-1);
    for(std::size_t i=0;i<k;++i) {
        if(i==anchor&&anchor_feature!=kLocal){feature[i]=anchor_feature;continue;}
        try {feature[i]=detail::CycleRefinement<double>::coordinate(q[(i+k-1)%k],q[(i+1)%k],q[i],p[i]).second;}
        catch(const std::runtime_error &){feature[i]=-1;}
    }
    return feature;
}
std::optional<std::size_t> vertex_at(const DPolygon &p,const ConvexArithmeticPoint<double> &x) {
    for(std::size_t j=0;j<p.size();++j)if(p[j]==x)return j;
    return std::nullopt;
}
// close() pins a vertex feature at the contact's current point: put a
// binary64 contact that only approximates its vertex on it first.
template<class S>
void snap_vertices(const std::vector<std::vector<ConvexArithmeticPoint<S>>> &polygons,const std::vector<int> &feature,
        std::vector<ConvexArithmeticPoint<S>> &q) {
    for(std::size_t i=0;i<q.size();++i)
        if(feature[i]>=0&&feature[i]%2==0)q[i]=polygons[i][std::size_t(feature[i])/2];
}
// close() with pivots: a binary64 contact next to a vertex can carry the
// feature of an incident edge, and the exact (or binary64) reflection across
// that edge then falls beyond the vertex, so close() fails. With pivots, the
// contact is pinned at that blocking vertex and the descriptor closed again,
// as the feature sweeps do; each pivot turns an edge into a vertex, so at
// most k occur. The result is still only a proposal for the certificate.
// *pivoted, when given, says whether a pivot was needed.
template<class S,class Regions>
bool close_descriptor(const Regions &polygons,std::vector<int> feature,std::vector<ConvexArithmeticPoint<S>> &q,bool pivots,
        bool *pivoted=nullptr) {
    if(pivoted)*pivoted=false;
    if(!pivots)return detail::CycleRefinement<S>::close(polygons,feature,q);
    for(std::size_t pivot=0;pivot<=q.size();++pivot) {
        auto blocking=feature;
        if(detail::CycleRefinement<S>::close(polygons,feature,q,&blocking))return true;
        if(blocking==feature)return false;
        feature=std::move(blocking);
        if(pivoted)*pivoted=true;
    }
    return false;
}
// The anchor's other closed form on edge j: the cycle passes straight through
// the edge (its neighbours on opposite sides of the edge line) instead of
// reflecting on it. The descriptor is closed with the anchor straight, and
// the anchor is placed where the segment between its neighbours crosses edge
// j; *t receives that parameter. This is where an eligible polygon's
// boundary optimum lies when the optimal cycle enters the polygon (Lemma 3.1).
template<class S,class Regions>
bool close_straight(const Regions &polygons,std::vector<int> feature,std::vector<ConvexArithmeticPoint<S>> &q,
        std::size_t anchor,std::size_t j,bool pivots,S *t=nullptr) {
    const std::size_t k=q.size();
    if(k<3)return false;
    feature[anchor]=-1;
    snap_vertices(polygons,feature,q);
    try {if(!close_descriptor<S>(polygons,feature,q,pivots))return false;}
    catch(const std::runtime_error &){return false;}
    const std::size_t before=(anchor+k-1)%k;std::size_t after=(anchor+1)%k;
    while(after!=before&&q[after]==q[before])after=(after+1)%k;
    if(after==before)return false;
    const auto &region=polygons[anchor];const std::size_t m=region.size();
    const auto a=region[j],e=region[(j+1)%m]-a,o=q[before],d=q[after]-o;
    const S determinant=d.cross(e);
    if(determinant==0)return false;
    const S s=(a-o).cross(e)/determinant,u=(a-o).cross(d)/determinant;
    if(s<0||s>1||u<0||u>1)return false;
    q[anchor]=a+e*u;
    if(t)*t=u;
    return true;
}
// A block of coincident visit points need not follow its polygons' own
// features: it may be pinned at a corner of their common region, such as a
// crossing of two edges, which no polygon's descriptor records. The block
// descriptor replaces each block's features by the face of that region that
// holds its local optimum between its neighbours (move_zero_blocks: a vertex
// there pins the block). True when q has a block and this changed something.
template<class S>
bool block_descriptor(const std::vector<std::vector<ConvexArithmeticPoint<S>>> &polygons,
        std::vector<ConvexArithmeticPoint<S>> &q,std::vector<int> &feature) {
    const std::size_t k=q.size();bool block=false;
    for(std::size_t i=0;i<k&&!block;++i)block=q[i]==q[(i+1)%k];
    if(!block)return false;
    const auto before=feature;
    try {detail::CycleRefinement<S>::move_zero_blocks(polygons,q,feature);}
    catch(const std::runtime_error &){return false;}
    return feature!=before;
}
// Step 2.2 of Algorithm S4.2: a binary64 candidate, read as binary rationals, is
// rebuilt from its descriptor by unfolding (the closed-form step of the
// rational search) and certified exactly, each descriptor once per anchor.
// The anchor's feature is the given one (a reflection on the probed edge, or
// its vertex); with coincident visit points the block descriptor is tried
// next, and last the anchor's own local feature, which differs when an
// optimal cycle passes straight through the anchor polygon.
struct DescriptorRebuilds {
    std::set<std::vector<long long>> tried;
    bool pivots=false; // ConvexCycleDoubleOptions::descriptor_pivots
    bool straight=true; // ConvexCycleDoubleOptions::straight_anchor
    // Contacts that share a point, as (polygon, point) runs of equal points,
    // read off the binary64 trace on demand (see trace_blocks).
    std::function<std::vector<std::pair<std::size_t,ConvexRationalPoint>>()> shared;
    double polygon_scale=-1;
    template<class Verify>
    bool operator()(const ConvexRationalPolygons &polygons,std::size_t anchor,const std::vector<int> &feature,
            int local_anchor,const DPolygon &q,Verify verify,std::size_t &count,ConvexRationalPolygon &exact,
            ConvexCycleCertificateResult &certificate) {
        ConvexRationalPolygon lifted;lifted.reserve(q.size());
        for(const auto &v:q)lifted.emplace_back(v.external());
        auto attempt=[&](ConvexRationalPolygon candidate,const std::vector<int> &features,int kind) {
            // A block pinned at a corner (kFixed) is identified by its point.
            std::vector<long long> key(features.begin(),features.end());key.push_back(int(anchor));key.push_back(kind);
            for(std::size_t i=0;i<features.size();++i)if(features[i]==detail::CycleRefinement<R>::kFixed) {
                const auto point=candidate[i].external();
                key.push_back(std::bit_cast<long long>(point.x));key.push_back(std::bit_cast<long long>(point.y));
            }
            if(!tried.insert(std::move(key)).second)return false;
            ++count;
            snap_vertices(polygons,features,candidate);
            try {if(!close_descriptor<R>(polygons,features,candidate,pivots))return false;}
            catch(const std::runtime_error &){return false;}
            auto c=verify(candidate);
            if(c.status!=ConvexCycleCertificateStatus::Optimal)return false;
            exact=std::move(candidate);certificate=c;return true;
        };
        if(attempt(lifted,feature,0))return true;
        auto blocks=feature;auto moved=lifted;
        // Contacts that meet at a point come out apart in binary64: the
        // TPP's repair projects each contact into its own polygon. The
        // trace says which contacts share a bend (a vertex, or a crossing of
        // two edges, both exact), and these are proposed as one block, at the
        // binary64 contact of the first (move_zero_blocks then finds the
        // exact face of their common region).
        std::vector<char> pinned(q.size(),0);
        if(shared) {
            const auto runs=shared();
            for(std::size_t r=0;r<runs.size();++r) {
                const std::size_t c=runs[r].first;pinned[c]=1;
                const bool head=r==0||!(runs[r].second==runs[r-1].second);
                moved[c]=head?lifted[c]:moved[runs[r-1].first];
            }
        }
        // What the trace does not decide (a straight passage through a
        // corner, a probe near an optimum with a block): contacts the repair
        // cannot separate, which moves each one by at most 64 eps times the
        // largest coordinate of the path and the polygons, so two contacts
        // of one path point end at most twice that apart. Only a proposal:
        // the certificate decides.
        {
            if(polygon_scale<0) {
                polygon_scale=1;
                for(const auto &poly:polygons)for(const auto &v:poly) {
                    const auto e=v.external();polygon_scale=std::max({polygon_scale,std::abs(e.x),std::abs(e.y)});
                }
            }
            double scale=polygon_scale;
            for(const auto &v:q)scale=std::max({scale,std::abs(v.external().x),std::abs(v.external().y)});
            const double tolerance=2*64*std::numeric_limits<double>::epsilon()*scale;
            const std::size_t k=q.size();
            auto near=[&](std::size_t i,std::size_t j) {
                const auto a=q[i].external(),b=q[j].external();
                return std::hypot(a.x-b.x,a.y-b.y)<=tolerance;
            };
            // A pinned contact keeps its point.
            auto join=[&](std::size_t from,std::size_t to) {
                if(moved[from]==moved[to])return;
                if(pinned[to]&&!pinned[from])moved[from]=moved[to];
                else if(!pinned[to])moved[to]=moved[from];
            };
            // From the anchor outwards, both ways around the cycle, then the rest.
            for(std::size_t r=0;r+1<k;++r) {
                const std::size_t i=(anchor+r)%k,n=(i+1)%k;
                if(!near(i,n)&&!(moved[i]==moved[n]))break;
                join(i,n);
            }
            for(std::size_t r=0;r+1<k;++r) {
                const std::size_t i=(anchor+k-r)%k,n=(i+k-1)%k;
                if(!near(i,n)&&!(moved[i]==moved[n]))break;
                join(i,n);
            }
            for(std::size_t i=0;i<k;++i) {
                const std::size_t n=(i+1)%k;
                if(n!=anchor&&near(i,n))join(i,n);
            }
        }
        const bool has_blocks=block_descriptor(polygons,moved,blocks);
        if(has_blocks&&attempt(moved,blocks,1))return true;
        // The anchor straight through its edge, with the polygon descriptor
        // and with the block one.
        if(straight&&feature[anchor]>=0&&feature[anchor]%2==1) {
            const std::size_t j=std::size_t(feature[anchor])/2;
            auto straight=[&](ConvexRationalPolygon candidate,const std::vector<int> &features,int kind) {
                std::vector<long long> key(features.begin(),features.end());key.push_back(int(anchor));key.push_back(kind);
                for(std::size_t i=0;i<features.size();++i)if(features[i]==detail::CycleRefinement<R>::kFixed) {
                    const auto point=candidate[i].external();
                    key.push_back(std::bit_cast<long long>(point.x));key.push_back(std::bit_cast<long long>(point.y));
                }
                if(!tried.insert(std::move(key)).second)return false;
                ++count;
                if(!close_straight<R>(polygons,features,candidate,anchor,j,pivots))return false;
                auto c=verify(candidate);
                if(c.status!=ConvexCycleCertificateStatus::Optimal)return false;
                exact=std::move(candidate);certificate=c;return true;
            };
            if(straight(lifted,feature,3))return true;
            if(has_blocks&&straight(moved,blocks,4))return true;
        }
        if(local_anchor==feature[anchor])return false;
        auto own=feature;own[anchor]=local_anchor;
        return attempt(std::move(lifted),own,2);
    }
};
// boundary_order 5: the exact cycle with the geometry of a binary64 one, read from the
// tour and not from each contact. Visit points closer than `near` are one point. Where
// the tour turns there, the edges through it of the polygons visited there say what it
// is: a vertex or the crossing of two edges (an exact point), or a reflection on one
// edge. The exact points and the reflections between them give the tour in closed form
// (unfolding), and the other visits are placed on its segments, in order. Only a
// proposal: the exact certificate decides. Each geometry is tried once.
struct GeometricRebuild {
    std::set<std::vector<long long>> tried;
    struct Bend{bool fixed;Point x;Point a,e;std::size_t first,last;}; // contacts first..last (cyclic) at the bend
    bool operator()(const ConvexRationalPolygons &polygons,const std::vector<Vector2> &q,double near,ConvexRationalPolygon &exact) {
        const std::size_t k=q.size();
        for(const auto &region:polygons)if(region.size()<3)return false;
        auto distance=[](Vector2 a,Vector2 b){return std::hypot(a.x-b.x,a.y-b.y);};
        std::size_t start=k;
        for(std::size_t i=0;i<k&&start==k;++i)if(distance(q[(i+k-1)%k],q[i])>near)start=i;
        if(start==k)return false;
        struct Group{std::size_t first,size;};std::vector<Group> groups;
        for(std::size_t r=0;r<k;++r) {
            const std::size_t i=(start+r)%k;
            if(r==0||distance(q[(i+k-1)%k],q[i])>near)groups.push_back({i,1});else ++groups.back().size;
        }
        const std::size_t n=groups.size();if(n<2)return false;
        std::vector<Bend> bends;std::vector<long long> key;
        for(std::size_t g=0;g<n;++g) {
            const auto x=q[groups[g].first],in=x-q[groups[(g+n-1)%n].first],out=q[groups[(g+1)%n].first]-x;
            const double a=std::hypot(in.x,in.y),b=std::hypot(out.x,out.y);
            const double turn=std::hypot(in.x/a-out.x/b,in.y/a-out.y/b);
            if(turn<=1e-7+4*near*(1/a+1/b))continue;
            // The edges through x, of the polygons visited there.
            struct Active{std::size_t rank,polygon,edge;};std::vector<Active> active;
            for(std::size_t r=0;r<groups[g].size;++r) {
                const std::size_t i=(groups[g].first+r)%k;const auto &region=polygons[i];const std::size_t m=region.size();
                Vector2 u=region[0].external();
                for(std::size_t h=0;h<m;++h) {
                    const Vector2 v=region[(h+1)%m].external(),e=v-u,w=x-u;const double length=std::hypot(e.x,e.y);
                    const double along=(w.x*e.x+w.y*e.y)/length;
                    if(std::abs(e.x*w.y-e.y*w.x)/length<=2*near&&along>=-2*near&&along<=length+2*near)active.push_back({r,i,h});
                    u=v;
                }
            }
            if(active.empty())return false;
            const auto edge=[&](const Active &c){const auto &region=polygons[c.polygon];return std::pair{region[c.edge],Point(region[(c.edge+1)%region.size()]-region[c.edge])};};
            const auto [base,direction]=edge(active.front());
            Bend bend{false,base,base,direction,0,0};std::size_t first=active.front().rank,last=active.front().rank;
            for(std::size_t c=1;c<active.size();++c) {
                last=std::max(last,active[c].rank);
                if(bend.fixed)continue;
                const auto [other,along]=edge(active[c]);const R determinant=direction.cross(along);
                if(determinant==0)continue;
                bend.fixed=true;bend.x=base+direction*((other-base).cross(along)/determinant);
            }
            bend.first=(groups[g].first+first)%k;bend.last=(groups[g].first+last)%k;
            for(const auto &c:active){key.push_back((long long)c.polygon);key.push_back((long long)c.edge);}
            key.push_back(-1);bends.push_back(std::move(bend));
        }
        if(bends.size()<2||!tried.insert(key).second)return false;
        const std::size_t b=bends.size();
        auto reflect=[](const Bend &line,const Point &x)->Point {
            const Point w=x-line.a;const R t=w.dot(line.e)/line.e.dot(line.e);
            return line.a+line.e*(R(2)*t)-w;
        };
        auto meet=[](const Bend &line,const Point &from,const Point &to)->std::optional<Point> {
            const Point d=to-from;const R determinant=line.e.cross(d);
            if(determinant==0)return std::nullopt;
            return Point(line.a+line.e*((from-line.a).cross(d)/determinant));
        };
        std::size_t origin=b;
        for(std::size_t i=0;i<b&&origin==b;++i)if(bends[i].fixed)origin=i;
        if(origin==b) {
            // Reflections alone: with an odd number of them the tour lies, unfolded,
            // on the axis of their product (a glide reflection).
            if(b%2==0)return false;
            auto image=[&](Point x){x=reflect(bends[0],x);for(std::size_t i=b;i-->1;)x=reflect(bends[i],x);return x;};
            const Point zero{R(0),R(0)},at=image(zero),one=image(Point{R(1),R(0)})-at,two=image(Point{R(0),R(1)})-at;
            Point axis{R(1)+one.x,one.y};if(axis.x==0&&axis.y==0)axis=Point{two.x,R(1)+two.y};
            const Point middle=at*(R(1)/R(2));
            const auto x=meet(bends[0],middle,middle+axis);
            if(!x)return false;
            bends[0].x=*x;bends[0].fixed=true;origin=0;
        }
        for(std::size_t r=0;r<b;) {
            const std::size_t from=(origin+r)%b;std::size_t step=1;
            while(!bends[(from+step)%b].fixed)++step;
            // Between two exact points: images of the second one, then the crossings.
            std::vector<Point> images(step);Point target=bends[(from+step)%b].x;
            for(std::size_t i=step;i-->1;){target=reflect(bends[(from+i)%b],target);images[i]=target;}
            Point x=bends[from].x;
            for(std::size_t i=1;i<step;++i) {
                const auto next=meet(bends[(from+i)%b],x,images[i]);
                if(!next)return false;
                x=*next;bends[(from+i)%b].x=x;
            }
            r+=step;
        }
        exact.assign(k,bends[0].x);
        for(std::size_t i=0;i<b;++i) {
            const auto &bend=bends[i],&next=bends[(i+1)%b];
            for(std::size_t c=bend.first;;c=(c+1)%k){exact[c]=bend.x;if(c==bend.last)break;}
            const Point d=next.x-bend.x;R at=0;
            for(std::size_t c=(bend.last+1)%k;c!=next.first;c=(c+1)%k) {
                // The part of the segment inside this polygon, not before the last visit.
                R low=at,high=1;const auto &region=polygons[c];
                for(std::size_t h=0;h<region.size();++h) {
                    const Point e=region[(h+1)%region.size()]-region[h];
                    const R value=e.cross(bend.x-region[h]),slope=e.cross(d);
                    if(slope==0){if(value<0)return false;}
                    else {const R t=-value/slope;if(slope>0){if(t>low)low=t;}else if(t<high)high=t;}
                    if(low>high)return false;
                }
                at=low;exact[c]=bend.x+d*at;
            }
        }
        return true;
    }
};
// Binary64 bisection never meets an exact zero of the derivative, so a piece
// whose minimum is not global would be bisected down to representability.
// Step 2 instead ends a piece at a fixed point of the closed-form step: the
// probe its descriptor proposed returns that same descriptor and proposal.
// That descriptor's exact rebuild has then already failed the certificate.
// This only ends a binary64 search early; Step 3 remains complete.
struct ClosedFormFixedPoint {
    std::map<std::pair<std::size_t,std::size_t>,std::pair<std::vector<int>,double>> last;
    bool operator()(std::size_t anchor,std::size_t edge,const std::vector<int> &feature,double next) {
        auto &entry=last[{anchor,edge}];
        const bool fixed=entry.first==feature&&entry.second==next;
        entry={feature,next};
        return fixed;
    }
};
// The double contacts themselves passed the exact certificate.
// Algorithm S4.2 with a tolerance, Step 2.1 (ConvexCycleDoubleOptions::boundary_search_gap):
// U - L <= gap, with the sum L + gap rounded down so that rounding never
// accepts a larger gap.
bool certificate_closes_gap(const ConvexCycleCertificateResult &c,double gap) {
    if(c.status!=ConvexCycleCertificateStatus::Feasible&&c.status!=ConvexCycleCertificateStatus::Optimal)return false;
    if(!std::isfinite(c.upper_bound)||!std::isfinite(c.lower_bound))return false;
    return c.upper_bound<=std::nextafter(c.lower_bound+gap,-INFINITY);
}

void record_exact_contacts(ConvexCycleDoubleResult &result) {
    if(result.status!=ConvexCycleStatus::Optimal||!result.exact_contacts.empty())return;
    for(const auto &v:result.contacts)result.exact_contacts.emplace_back(v);
    result.exact_certificate=result.certificate;
}

// The rational search for disjoint polygons, after the feature sweeps when
// refine is true (the public solver) and without them when false (Step 3 of
// Algorithm S4.2).
ConvexCycleResult solve_cycle_disjoint_rational(const ConvexRationalPolygons &input,bool refine) {
    ConvexCycleResult result;
    if (input.size() < 2) return result;
    ConvexRationalPolygons polygons;
    try {
        if (!detail::prepare_cycle_polygons(input, polygons)) {
            result.status = ConvexCycleStatus::UnsupportedIntersection;
            return result;
        }
    } catch (const std::invalid_argument &) { return result; }

    const ConvexCycleCertificateGeometry prepared(polygons);
    if(refine)try {
        if(detail::CycleRefinement<R>::run(polygons,[&](const ConvexRationalPolygon &q) {
            ++result.oracle_calls;++result.certificate_checks;
            const auto c=detail::cycle_optimality_certificate(prepared,q);
            if(c.status!=ConvexCycleCertificateStatus::Optimal)return false;
            result.status=ConvexCycleStatus::Optimal;result.contacts=q;result.certificate=c;
            for(size_t i=0;i<q.size();++i){const auto d=q[(i+1)%q.size()]-q[i];result.squared_link_lengths.push_back(d.dot(d));}
            return true;
        }))return result;
    } catch(const std::runtime_error &) {} // Checked proposals never affect fallback correctness.

    const auto anchor = std::min_element(polygons.begin(), polygons.end(),
        [](const auto &a, const auto &b) { return a.size() < b.size(); });
    result.anchor_polygon = std::size_t(anchor - polygons.begin());
    const std::size_t k = polygons.size(), m = anchor->size();
    ConvexRationalPolygons remaining;
    for (std::size_t j = 1; j < k; ++j)
        remaining.push_back(polygons[(result.anchor_polygon + j) % k]);

    auto evaluate = [&](const Point &point) {
        detail::cycle_checkpoint();
        ++result.oracle_calls;++result.anchored_solves;
        const auto path = detail::solve_rational_disjoint_exact(point, point, remaining);
        if (path.contacts.size() != k - 1) throw std::runtime_error("Incomplete anchored cycle");
        ConvexRationalPolygon contacts(k);
        contacts[result.anchor_polygon] = point;
        for (std::size_t j = 1; j < k; ++j)
            contacts[(result.anchor_polygon + j) % k] = path.contacts[j - 1];
        const auto certificate = tpp_convex_verify_cycle_certificate(prepared, contacts);
        ++result.certificate_checks;
        if (certificate.status != ConvexCycleCertificateStatus::Optimal &&
            certificate.status != ConvexCycleCertificateStatus::Feasible)
            throw std::runtime_error("Infeasible rational anchored cycle");
        // A search direction is usable only when the existing fixed-source
        // oracle satisfies every free-contact support condition exactly.
        for (std::size_t i = 0; i < k; ++i) if (i != result.anchor_polygon)
            for (const auto &v : polygons[i])
                if (support_sign(contacts, i, v - contacts[i]) < 0)
                    throw std::runtime_error("Rational anchored path failed its support certificate");
        result.contacts = contacts;
        result.certificate = certificate;
        if (certificate.status == ConvexCycleCertificateStatus::Optimal) {
            result.status = ConvexCycleStatus::Optimal;
            for (std::size_t i = 0; i < k; ++i) {
                const auto d = contacts[(i + 1) % k] - contacts[i];
                result.squared_link_lengths.push_back(d.dot(d));
            }
        }
        return contacts;
    };
    auto solved = [&] { return result.status == ConvexCycleStatus::Optimal; };
    try {
        // The closed form of the anchored cycle's type, with the anchor
        // reflecting on edge j: its anchor is the next probe, and the cycle
        // itself is accepted only by the global certificate.
        auto step=[&](std::size_t j,const ConvexRationalPolygon &q,std::optional<R> &next) {
            ++result.closed_form_steps;
            auto feature=contact_features<R>(polygons,q);feature[result.anchor_polygon]=int(2*j+1);
            const auto a=(*anchor)[j],edge=(*anchor)[(j+1)%m]-a;
            auto closed=q;
            try {
                if(!detail::CycleRefinement<R>::close(polygons,feature,closed))return false;
            } catch(const std::runtime_error &) {return false;}
            next=(closed[result.anchor_polygon]-a).dot(edge)/edge.dot(edge);
            ++result.certificate_checks;
            const auto certificate=detail::cycle_optimality_certificate(prepared,closed);
            if(certificate.status!=ConvexCycleCertificateStatus::Optimal)return false;
            result.status=ConvexCycleStatus::Optimal;result.contacts=closed;result.certificate=certificate;
            result.squared_link_lengths.clear();
            for(std::size_t i=0;i<k;++i){const auto d=closed[(i+1)%k]-closed[i];result.squared_link_lengths.push_back(d.dot(d));}
            return true;
        };
        search_cycle<R>(polygons,result.anchor_polygon,evaluate,solved,nullptr,&result.bisection_probes,step);
        if(solved())return result;
    } catch (const std::runtime_error &error) {
        result.diagnostic=error.what();
        result.status = ConvexCycleStatus::OracleFailure;
        return result;
    }
    result.status = ConvexCycleStatus::OracleFailure;
    return result;
}
} // namespace

ConvexCycleResult tpp_convex_solve_cycle_disjoint(const ConvexRationalPolygons &input) {
    return solve_cycle_disjoint_rational(input,true);
}

ConvexCycleResult tpp_convex_solve_cycle_disjoint(const std::vector<std::vector<Vector2>> &input) {
    ConvexRationalPolygons exact;
    for (const auto &polygon : input) {
        ConvexRationalPolygon p;
        for (auto point : polygon) {
            if (!point.is_finite()) return {};
            p.emplace_back(point);
        }
        exact.push_back(std::move(p));
    }
    return tpp_convex_solve_cycle_disjoint(exact);
}

namespace {
bool rational_inside(const Point &q,const ConvexRationalPolygon &p) {
    // Points and segments have no area: their edge halfplanes alone accept
    // the whole plane or a whole line.
    if(p.size()<=2)return detail::CycleRefinement<R>::inside(q,p);
    for(std::size_t j=0;j<p.size();++j)
        if((p[(j+1)%p.size()]-p[j]).cross(q-p[j])<0)return false;
    return true;
}

// Repair only an outward-rounded exported contact. The initial displacement
// comes from nextafter (one representable step), never from a chosen epsilon.
// This is output rounding, not an optimization or rational-solver fallback.
void round_contacts_inward(const ConvexRationalPolygons &polygons,std::vector<Vector2> &q) {
    for(std::size_t i=0;i<q.size();++i) {
        if(!q[i].is_finite())throw std::runtime_error("Nonfinite double contact");
        const Point original(q[i]);const auto &p=polygons[i];
        if(rational_inside(original,p))continue;
        Point center;for(const auto &v:p)center=center+v;
        center=center*(R(1)/p.size());const auto toward=center-original;
        R fraction=0;
        for(std::size_t j=0;j<p.size();++j) {
            const auto edge=p[(j+1)%p.size()]-p[j];const R side=edge.cross(original-p[j]);
            if(side<0)fraction=std::max(fraction,R(-side/edge.cross(toward)));
        }
        for(int coordinate=0;coordinate<2;++coordinate) {
            const R d=coordinate==0?toward.x:toward.y;if(d==0)continue;
            const double value=coordinate==0?q[i].x:q[i].y;
            const double adjacent=std::nextafter(value,d>0?std::numeric_limits<double>::infinity():
                                                           -std::numeric_limits<double>::infinity());
            if(!std::isfinite(adjacent))continue;
            fraction=std::max(fraction,R((R(adjacent)-R(value))/d));
        }
        fraction=std::min(fraction,R(1));
        for(;;) {
            const auto candidate=(original+toward*fraction).external();
            if(candidate.is_finite()&&rational_inside(Point(candidate),p)){q[i]=candidate;break;}
            if(fraction==1){q[i]=p.front().external();break;}
            fraction=std::min(R(1),R(2*fraction));
        }
    }
}
} // namespace

namespace {
// The binary64 search for pairwise disjoint polygons, which
// prepare_cycle_polygons has normalized and checked.
ConvexCycleDoubleResult solve_cycle_disjoint_double(ConvexCycleDoubleResult &result,
        const std::vector<std::vector<Vector2>> &input,const ConvexRationalPolygons &normalized,
        const ConvexCycleDoubleOptions &options) {
    using DPoint=ConvexArithmeticPoint<double>;
    using DPolygon=std::vector<DPoint>;
    std::vector<DPolygon> polygons;
    for(const auto &p:normalized){DPolygon q;for(const auto &v:p)q.emplace_back(v.external());polygons.push_back(q);}
    DPolygon initial;for(const auto &v:options.initial_contacts)initial.emplace_back(v);
    result.anchor_polygon=std::size_t(std::min_element(polygons.begin(),polygons.end(),
        [](const auto &a,const auto &b){return a.size()<b.size();})-polygons.begin());
    const auto k=polygons.size();std::vector<DPolygon> remaining;std::vector<std::vector<Vector2>> remaining_input;
    for(std::size_t j=1;j<k;++j) {
        remaining.push_back(polygons[(result.anchor_polygon+j)%k]);
        remaining_input.emplace_back();for(const auto &v:remaining.back())remaining_input.back().push_back(v.external());
    }
    // refine_contacts=false with rational recovery: Algorithm S4.2 of paper 1,
    // with one prepared geometry for its exact certificates.
    const bool method=!options.refine_contacts&&options.recover_arithmetic_failures;
    std::optional<ConvexCycleCertificateGeometry> prepared;
    auto geometry=[&]()->const ConvexCycleCertificateGeometry & {
        if(!prepared)prepared.emplace(input,options.interval_certificate);
        return *prepared;
    };
    auto verify_double=[&](const std::vector<Vector2> &contacts,double cut) {
        return method?tpp_convex_verify_cycle_certificate(geometry(),contacts,cut,options.interval_certificate):
                      tpp_convex_verify_cycle_certificate(input,contacts,cut,options.interval_certificate);
    };
    auto consider=[&](std::vector<Vector2> contacts) {
        detail::cycle_checkpoint();
        const double cut=(options.bound_first||options.interval_certificate)?options.lower_bound_cutoff:INFINITY;
        auto certificate=verify_double(contacts,cut);++result.certificate_checks;
        if(certificate.status==ConvexCycleCertificateStatus::InvalidCandidate) {
            round_contacts_inward(normalized,contacts);
            certificate=verify_double(contacts,cut);++result.certificate_checks;
        }
        result.certificate_cutoff_skips+=certificate.optimality_check_skipped;
        result.certificate_interval_uses+=certificate.interval_bounds_used;
        if(certificate.status!=ConvexCycleCertificateStatus::Feasible&&
           certificate.status!=ConvexCycleCertificateStatus::Optimal)
            throw std::runtime_error("Double candidate failed exact feasibility after rounding");
        if(result.contacts.empty()||certificate.upper_bound<result.certificate.upper_bound||
           (certificate.upper_bound==result.certificate.upper_bound&&certificate.lower_bound>result.certificate.lower_bound)||
           certificate.status==ConvexCycleCertificateStatus::Optimal||certificate.lower_bound>=options.lower_bound_cutoff) {
            result.contacts=std::move(contacts);result.certificate=certificate;
        }
        if(certificate.status==ConvexCycleCertificateStatus::Optimal)result.status=ConvexCycleStatus::Optimal;
        else if(certificate.lower_bound>=options.lower_bound_cutoff)result.status=ConvexCycleStatus::CertifiedBound;
    };
    auto solved=[&]{return result.status==ConvexCycleStatus::Optimal||result.status==ConvexCycleStatus::CertifiedBound||
                           result.status==ConvexCycleStatus::GapClosed||!result.exact_contacts.empty();};
    const bool gap_search=method&&options.boundary_search_gap&&options.max_gap>0;
    // Algorithm S4.2 with a tolerance (Step 2.1): accept a binary64 candidate whose
    // certificate closes the gap, before any exact rebuild.
    auto gap_closes=[&](const DPolygon &q) {
        if(!gap_search)return false;
        std::vector<Vector2> contacts;for(const auto &v:q)contacts.push_back(v.external());
        auto certificate=verify_double(contacts,INFINITY);++result.certificate_checks;
        if(certificate.status==ConvexCycleCertificateStatus::InvalidCandidate) {
            round_contacts_inward(normalized,contacts);
            certificate=verify_double(contacts,INFINITY);++result.certificate_checks;
        }
        if(!certificate_closes_gap(certificate,options.max_gap))return false;
        result.contacts=std::move(contacts);result.certificate=certificate;
        result.status=certificate.status==ConvexCycleCertificateStatus::Optimal?ConvexCycleStatus::Optimal:ConvexCycleStatus::GapClosed;
        return true;
    };
    auto recover_cycle=[&] {
        detail::cycle_checkpoint();
        detail::CyclePhaseScope recovery(detail::CyclePhase::RationalRecovery);
        ++result.rational_cycle_recoveries;
        // Step 3 of Algorithm S4.2 runs the rational search without sweeps.
        const auto recovered=solve_cycle_disjoint_rational(normalized,options.refine_contacts);
        if(method) {
            result.rational_anchored_solves+=recovered.anchored_solves;
            result.rational_bisection_probes+=recovered.bisection_probes;
            result.rational_closed_form_steps+=recovered.closed_form_steps;
        }
        if(recovered.status!=ConvexCycleStatus::Optimal){result.diagnostic=recovered.diagnostic;return false;}
        if(method) {
            result.method_step=3;result.exact_contacts=recovered.contacts;result.exact_certificate=recovered.certificate;
        }
        std::vector<Vector2> q;for(const auto &v:recovered.contacts)q.push_back(v.external());
        ++result.oracle_calls;consider(q);
        retain_exact_bound(result,recovered.certificate,options.lower_bound_cutoff);
        return !result.contacts.empty();
    };
    try {
        if(options.bound_first&&detail::cycle_cutoff_promising(normalized,options.initial_contacts,options.lower_bound_cutoff)) {
            ++result.initial_contact_checks;consider(options.initial_contacts);
            if(solved()){++result.initial_contact_accepts;return result;}
        }
        if(options.refine_contacts)detail::CycleRefinement<double>::run(polygons,
                [&](const DPolygon &q,const std::vector<int> &features,bool closed) {
            ++result.oracle_calls;
            std::vector<Vector2> candidate;for(const auto &v:q)candidate.push_back(v.external());
            consider(candidate);if(solved())return true;
            if(closed&&options.recover_arithmetic_failures&&!options.proposal_only) {
                detail::CyclePhaseScope recovery(detail::CyclePhase::RationalRecovery);
                ++result.rational_feature_recoveries;
                ConvexRationalPolygon lifted;for(auto v:candidate)lifted.emplace_back(v);
                if(detail::CycleRefinement<R>::close(normalized,features,lifted)) {
                    ++result.oracle_calls;++result.certificate_checks;
                    const auto exact_certificate=tpp_convex_verify_cycle_certificate(normalized,lifted);
                    if(exact_certificate.status==ConvexCycleCertificateStatus::Optimal) {
                        candidate.clear();for(const auto &v:lifted)candidate.push_back(v.external());
                        ++result.oracle_calls;consider(candidate);
                        retain_exact_bound(result,exact_certificate,options.lower_bound_cutoff);
                        return true;
                    }
                }
            }
            return false;
        },initial);
        if(solved()||result.status==ConvexCycleStatus::FloatingPointLimit)return result;
        // Exhausting the finite proposal does not prove convergence. With
        // recovery enabled, use the complete exact reduction now instead of
        // repeating rational repairs at many double anchor probes.
    } catch(const std::exception &error){result.diagnostic=error.what();}
    if(options.proposal_only) {
        result.status=ConvexCycleStatus::ProposalLimit;
        if(result.contacts.empty())result.certificate.upper_bound=INFINITY;
        return result;
    }
    if(options.refine_contacts&&options.recover_arithmetic_failures)try {
        if(recover_cycle())return result;
    } catch(const std::exception &error){result.diagnostic=error.what();}
    try {
        DescriptorRebuilds rebuilds;ClosedFormFixedPoint fixed_point;rebuilds.pivots=options.descriptor_pivots;rebuilds.straight=options.straight_anchor;
        auto rebuild=[&](std::size_t anchor,const std::vector<int> &feature,const DPolygon &q) {
            ConvexRationalPolygon exact;ConvexCycleCertificateResult certificate;
            const int local=local_descriptor(polygons,q,anchor,kLocal)[anchor];
            if(!rebuilds(normalized,anchor,feature,local,q,[&](const ConvexRationalPolygon &c) {
                    ++result.oracle_calls;++result.certificate_checks;
                    // Kept only when Optimal: no reporting bounds otherwise.
                    return detail::cycle_optimality_certificate(geometry(),c);
                },result.descriptor_rebuilds,exact,certificate))return false;
            std::vector<Vector2> rounded;for(const auto &v:exact)rounded.push_back(v.external());
            result.exact_contacts=std::move(exact);result.exact_certificate=certificate;
            ++result.oracle_calls;
            try {consider(std::move(rounded));} catch(const std::runtime_error &) {}
            retain_exact_bound(result,certificate,options.lower_bound_cutoff);
            return true;
        };
        // The closed form of the anchored cycle's descriptor, with the anchor
        // reflecting on edge j: its anchor proposes the next probe, and its
        // exact rebuild goes to the certificate. Binary64 contacts are not
        // certified themselves: they rarely are exact, and the rebuild of
        // their descriptor is what can pass.
        auto step=[&](std::size_t j,const DPolygon &q,std::optional<double> &next) {
            ++result.closed_form_steps;
            const std::size_t anchor=result.anchor_polygon,m=polygons[anchor].size();
            const auto feature=local_descriptor(polygons,q,anchor,int(2*j+1));
            auto closed=q;bool built=false;snap_vertices(polygons,feature,closed);
            bool pivoted=false;
            try {built=close_descriptor<double>(polygons,feature,closed,options.descriptor_pivots,&pivoted);}
            catch(const std::runtime_error &) {}
            if(built) {
                const auto a=polygons[anchor][j],edge=polygons[anchor][(j+1)%m]-a;
                next=(closed[anchor]-a).dot(edge)/edge.dot(edge);
                if(gap_closes(closed))return true;
            }
            if(rebuild(anchor,feature,q))return true;
            // A pivoted closed form is not the descriptor's own: its fixed
            // point says nothing about the piece, which goes on (bisection).
            return built&&!pivoted&&fixed_point(anchor,j,feature,*next);
        };
        auto evaluate=[&](const DPoint &point) {
            detail::cycle_checkpoint();
            ++result.oracle_calls;
            if(method)++result.anchored_solves;
            const auto path=[&] {
                try {
                    if(!method)return detail::DisjointArithmetic<double>::Solver(point,point,remaining).solve(true);
                    // Algorithm S4.2: the binary64 construction of the TPP flow.
                    const auto chain=detail::double_candidate_chain(point.external(),point.external(),remaining_input);
                    if(chain.size()!=k+1)throw std::runtime_error("Incomplete binary64 anchored chain");
                    detail::DisjointArithmetic<double>::Result converted;
                    for(std::size_t j=1;j<k;++j)converted.contacts.emplace_back(chain[j]);
                    return converted;
                }
                catch(const std::exception &) {
                    if(!options.recover_arithmetic_failures)throw;
                    detail::CyclePhaseScope recovery(detail::CyclePhase::RationalRecovery);
                    ++result.rational_anchor_recoveries;
                    ConvexRationalPolygons exact_remaining;
                    for(std::size_t j=1;j<k;++j)exact_remaining.push_back(normalized[(result.anchor_polygon+j)%k]);
                    const auto recovered=detail::solve_rational_disjoint_exact(Point(point.external()),Point(point.external()),exact_remaining);
                    detail::DisjointArithmetic<double>::Result converted;
                    for(const auto &q:recovered.contacts)converted.contacts.emplace_back(q.external());
                    return converted;
                }
            }();
            if(path.contacts.size()!=k-1)throw std::runtime_error("Incomplete double anchored cycle");
            DPolygon q(k);q[result.anchor_polygon]=point;
            for(std::size_t j=1;j<k;++j)q[(result.anchor_polygon+j)%k]=path.contacts[j-1];
            if(!method) {
                std::vector<Vector2> candidate;for(const auto &v:q)candidate.push_back(v.external());
                consider(std::move(candidate));
                return q;
            }
            // At a vertex of the anchor polygon where F does not decrease
            // along either edge, the anchored cycle with that vertex pinned
            // is rebuilt exactly.
            if(const auto j=vertex_at(polygons[result.anchor_polygon],point)) {
                const auto &a=polygons[result.anchor_polygon];const std::size_t m=a.size();
                int forward=0,backward=0;
                try {
                    forward=support_sign(q,result.anchor_polygon,a[(*j+1)%m]-a[*j]);
                    backward=support_sign(q,result.anchor_polygon,a[*j]-a[(*j+m-1)%m]);
                } catch(const std::runtime_error &) {forward=backward=0;}
                if(forward>=0&&backward<=0&&!gap_closes(q))
                    rebuild(result.anchor_polygon,local_descriptor(polygons,q,result.anchor_polygon,int(2**j)),q);
            }
            return q;
        };
        if(method) {
            search_cycle<double>(polygons,result.anchor_polygon,evaluate,solved,&result.diagnostic,&result.bisection_probes,step);
            if(solved()){result.method_step=2;record_exact_contacts(result);}
        } else search_cycle<double>(polygons,result.anchor_polygon,evaluate,solved,&result.diagnostic);
        if(!solved())result.status=result.contacts.empty()?ConvexCycleStatus::OracleFailure:ConvexCycleStatus::FloatingPointLimit;
    } catch(const std::runtime_error &error) {
        result.status=ConvexCycleStatus::OracleFailure;result.diagnostic=error.what();
    }
    if(!solved()&&options.recover_arithmetic_failures)try {
        if(!recover_cycle())result.status=ConvexCycleStatus::OracleFailure;
    } catch(const std::exception &error){result.status=ConvexCycleStatus::OracleFailure;result.diagnostic=error.what();}
    return result;
}
} // namespace

ConvexCycleDoubleResult tpp_convex_solve_cycle_disjoint_double(const std::vector<std::vector<Vector2>> &input,
        const ConvexCycleDoubleOptions &options) {
    ConvexCycleDoubleResult result;
    const InstrumentScope instrument(options);
    return instrument.finish(detail::run_cycle_execution(result,options,[&]() -> ConvexCycleDoubleResult {
    if(input.size()<2)return result;
    if(std::isnan(options.lower_bound_cutoff)||(!options.initial_contacts.empty()&&options.initial_contacts.size()!=input.size())||
       !std::all_of(options.initial_contacts.begin(),options.initial_contacts.end(),[](auto q){return q.is_finite();}))return result;
    ConvexRationalPolygons normalized;
    for(const auto &polygon:input)for(auto v:polygon)if(!v.is_finite())return result;
    try {
        if(!detail::prepare_cycle_polygons(input,normalized)) {
            result.status=ConvexCycleStatus::UnsupportedIntersection;return result;
        }
    } catch(const std::invalid_argument &){return result;}
    return solve_cycle_disjoint_double(result,input,normalized,options);
    }));
}

namespace {
// Exact orientation of binary64 points: the int128 determinant, or rationals.
int exact_orientation(Vector2 a,Vector2 b,Vector2 q) {
    if(const auto sign=detail::dyadic_orientation(a,b,q))return *sign;
    const R d=(Point(b)-Point(a)).cross(Point(q)-Point(a));
    return d>0?1:d<0?-1:0;
}
// Whether q meets int(p), exactly. p is convex, counterclockwise, without
// repeated vertices; q is a convex polygon (counterclockwise), a segment or a
// point. Two convex sets with disjoint interiors are weakly separated by the
// line of an edge of one of them (for a segment, its own line), so q misses
// int(p) exactly when such a line leaves them on opposite closed sides.
// The vertex of the convex polygon r (counterclockwise) farthest to the left of
// the directed line from a to b, decided exactly. The search starts at the
// binary64 guess `start` and climbs to a strictly better neighbor, crossing
// plateaus of equal value, so the guess only saves time: along a convex
// polygon the signed distance to a line is unimodal.
size_t farthest_left(Vector2 a,Vector2 b,const std::vector<Vector2> &r,size_t start) {
    const size_t n=r.size();
    // The sign of (b-a) x (r[w]-r[v]): binary64 when its value exceeds an a
    // priori bound of its rounding error (two rounded differences, two
    // products and a subtraction: under 4u of the sum of the products' sizes,
    // taken as 8u here), and in rational arithmetic otherwise.
    const double dx=b.x-a.x,dy=b.y-a.y;
    auto compare=[&](size_t w,size_t v) {
        const double ex=r[w].x-r[v].x,ey=r[w].y-r[v].y,t1=dx*ey,t2=dy*ex,size=std::abs(t1)+std::abs(t2);
        const double c=t1-t2;
        if(size>0x1p-900&&std::abs(c)>0x1p-50*size)return c>0?1:-1;
        const R exact=(Point(b)-Point(a)).cross(Point(r[w])-Point(r[v]));return exact>0?1:exact<0?-1:0;
    };
    size_t v=start%n;
    for(size_t moves=0;moves<2*n;++moves) {
        const size_t f=(v+1)%n,g=(v+n-1)%n;
        if(compare(f,v)>0){v=f;continue;}
        if(compare(g,v)>0){v=g;continue;}
        size_t w=f,count=0;
        while(count<n&&compare(w,v)==0){w=(w+1)%n;++count;}
        if(count<n&&compare(w,v)>0){v=w;continue;}
        break;
    }
    return v;
}
// Whether no vertex of r lies strictly to the left (side 1) or strictly to the
// right (side -1) of the line from a to b; guess is updated for the next call.
bool closed_outside(Vector2 a,Vector2 b,const std::vector<Vector2> &r,int side,size_t &guess) {
    const Vector2 from=side>0?a:b,to=side>0?b:a;
    const Vector2 d=to-from;
    // Binary64 rotating pointer: advance while the next vertex is farther.
    const size_t n=r.size();
    for(size_t steps=0;steps<n;++steps) {
        const size_t f=(guess+1)%n;
        if(d.cross(r[f]-r[guess])>0)guess=f;else break;
    }
    if(exact_orientation(from,to,r[guess])>0)return false; // a vertex strictly left
    guess=farthest_left(from,to,r,guess);
    return exact_orientation(from,to,r[guess])<=0;
}
bool meets_interior(const std::vector<Vector2> &p,const std::vector<Vector2> &q) {
    if(p.size()<3)return false; // no interior
    // Rotating calipers: as the edges of p turn counterclockwise, the vertex
    // of q farthest to their left moves counterclockwise, so the guesses
    // advance about |p|+|q| steps in all, and every decision is exact.
    size_t guess=0;
    {
        const Vector2 d=p[1]-p[0];double best=-INFINITY;
        for(size_t v=0;v<q.size();++v){const double c=d.cross(q[v]-p[0]);if(c>best){best=c;guess=v;}}
    }
    for(size_t j=0;j<p.size();++j)if(closed_outside(p[j],p[(j+1)%p.size()],q,1,guess))return false;
    if(q.size()==2) {
        size_t g1=0,g2=0;
        return !closed_outside(q[0],q[1],p,1,g1)&&!closed_outside(q[0],q[1],p,-1,g2);
    }
    if(q.size()>=3) {
        size_t back=0;
        const Vector2 d=q[1]-q[0];double best=-INFINITY;
        for(size_t v=0;v<p.size();++v){const double c=d.cross(p[v]-q[0]);if(c>best){best=c;back=v;}}
        for(size_t j=0;j<q.size();++j)if(closed_outside(q[j],q[(j+1)%q.size()],p,1,back))return false;
    }
    return true;
}
} // namespace

namespace detail {
// The one boundary that Algorithm 3.1 (Step 1) searches for polygons that are not
// pairwise disjoint (ConvexCycleAnchorChoice), or none: every boundary.
// Eligibility is exact; the order among eligible polygons is a heuristic.
std::optional<size_t> eligible_anchor(const std::vector<std::vector<Vector2>> &p,ConvexCycleAnchorChoice choice) {
    const size_t k=p.size();
    if(choice==ConvexCycleAnchorChoice::EveryBoundary||k<2)return std::nullopt;
    std::optional<size_t> best;
    for(size_t i=0;i<k;++i) {
        if(p[i].size()<2)continue; // a point region is searched alone already
        // Eligible (Lemma 3.1): one cyclic neighbour misses int(P_i). A link
        // from that neighbour's visit point to an interior visit point of P_i
        // crosses the boundary, and visiting P_i there is no longer.
        if(meets_interior(p[i],p[(i+k-1)%k])&&meets_interior(p[i],p[(i+1)%k]))continue;
        if(!best||p[i].size()<p[*best].size())best=i;
    }
    return best;
}
// Rational regions: their binary64 vertices, when every vertex is one, and
// otherwise every boundary (the rational path keeps its earlier behavior).
std::optional<size_t> eligible_anchor(const ConvexRationalPolygons &p,ConvexCycleAnchorChoice choice) {
    if(choice==ConvexCycleAnchorChoice::EveryBoundary)return std::nullopt;
    std::vector<std::vector<Vector2>> binary;binary.reserve(p.size());
    for(const auto &polygon:p) {
        auto &q=binary.emplace_back();q.reserve(polygon.size());
        for(const auto &v:polygon){const Vector2 w=v.external();if(!w.is_finite()||Point(w)!=v)return std::nullopt;q.push_back(w);}
    }
    return eligible_anchor(binary,choice);
}
} // namespace detail

namespace {
// A point common to all regions, or nothing, decided exactly: Seidel's
// randomized incremental linear program in the plane, over the halfplanes of
// every edge (and the lines and ends of segments, and the coordinates of
// points), with the lexicographic maximum of (x, y) as the unique optimum. Its
// expected time is linear in the number of halfplanes, where clipping the
// regions one by another took quadratic time on regions with many vertices.
// The order is random but fixed, so the result is reproducible.
// With `leading`, the program first runs on the first `leading` regions alone:
// when they have no common point, neither do all of them. Callers pass the
// regions after which the binary64 intersection became empty, which on
// small polygons finds the empty set sooner than the program over every
// halfplane. The answer is the same.
ConvexRationalPolygon common_region_of(const ConvexRationalPolygons &p) {
    struct Half{Point g;R h;}; // g.x >= h
    std::vector<Half> halves;
    R lo_x=0,lo_y=0,hi_x=0,hi_y=0;bool first=true;
    for(const auto &region:p)for(const auto &v:region) {
        if(first){lo_x=hi_x=v.x;lo_y=hi_y=v.y;first=false;}
        lo_x=std::min(lo_x,v.x);hi_x=std::max(hi_x,v.x);lo_y=std::min(lo_y,v.y);hi_y=std::max(hi_y,v.y);
    }
    if(first)return {};
    lo_x-=1;lo_y-=1;hi_x+=1;hi_y+=1;
    for(const auto &region:p) {
        const size_t m=region.size();
        if(m==0)return {};
        if(m==1) {
            const Point c=region[0];
            halves.push_back({Point{R(1),R(0)},c.x});halves.push_back({Point{R(-1),R(0)},-c.x});
            halves.push_back({Point{R(0),R(1)},c.y});halves.push_back({Point{R(0),R(-1)},-c.y});
        } else if(m==2) {
            const Point a=region[0],b=region[1],e=b-a,g{-e.y,e.x};
            halves.push_back({g,g.dot(a)});halves.push_back({Point{-g.x,-g.y},-g.dot(a)});
            halves.push_back({e,e.dot(a)});halves.push_back({Point{-e.x,-e.y},-e.dot(b)});
        } else for(size_t j=0;j<m;++j) {
            const Point a=region[j],e=region[(j+1)%m]-a,g{-e.y,e.x};
            halves.push_back({g,g.dot(a)});
        }
    }
    std::mt19937 shuffle_rng(20261127);
    std::shuffle(halves.begin(),halves.end(),shuffle_rng);
    const std::array<Half,4> box{Half{Point{R(1),R(0)},lo_x},Half{Point{R(-1),R(0)},-hi_x},Half{Point{R(0),R(1)},lo_y},Half{Point{R(0),R(-1)},-hi_y}};
    Point v{hi_x,hi_y};
    for(size_t i=0;i<halves.size();++i) {
        if(i%256==0)detail::cycle_checkpoint();
        const auto &[g,h]=halves[i];
        if(g.dot(v)>=h)continue;
        // The new optimum lies on the line g.x = h: a linear program in t.
        const Point u{-g.y,g.x};
        const Point origin=g.x!=0?Point{h/g.x,R(0)}:Point{R(0),h/g.y};
        bool has_lo=false,has_hi=false;R t_lo=0,t_hi=0;
        auto bound=[&](const Half &c)->bool {
            const R slope=c.g.dot(u),rhs=c.h-c.g.dot(origin);
            if(slope>0){const R t=rhs/slope;if(!has_lo||t>t_lo){t_lo=t;has_lo=true;}}
            else if(slope<0){const R t=rhs/slope;if(!has_hi||t<t_hi){t_hi=t;has_hi=true;}}
            else if(rhs>0)return false;
            return true;
        };
        for(const auto &c:box)if(!bound(c))return {};
        for(size_t j=0;j<i;++j)if(!bound(halves[j]))return {};
        if(!has_lo||!has_hi||t_lo>t_hi)return {};
        const bool up=u.x!=0?u.x>0:u.y>0;
        const R t=up?t_hi:t_lo;
        v=origin+u*t;
    }
    return {v};
}
ConvexRationalPolygon common_region(const ConvexRationalPolygons &p,size_t leading=0) {
    if(leading>=2&&leading<p.size()&&common_region_of(ConvexRationalPolygons(p.begin(),p.begin()+ptrdiff_t(leading))).empty())return {};
    return common_region_of(p);
}
// The complete boundary-anchor reduction, shared by both arithmetic backends.
// The independent restriction checker includes the zero-link subgradient disk.
// Step(anchor,edge,q,next) solves the anchored cycle q's own combinatorial
// type in closed form, with the anchor reflecting on that edge: the cycle is
// accepted if the global certificate proves it, and its anchor parameter is
// the next probe on the edge (Newton's role: when a probe has the type of the
// edge's minimizer, the next probe lands on it exactly). Midpoints and the
// simplest rationals keep the termination guarantee.
// Endpoint(anchor,left,right,a,b), when given, is Step 2's restricted
// endpoint test (ConvexCycleDoubleOptions::endpoint_certificate): it runs
// only on a piece about to be bisected, after the closed-form steps at its
// ends, and true skips the piece. The rational search keeps Restricted, which
// runs before the derivative signs.
template<class S,class Evaluate,class Restricted,class Refine,class Solved,class Step,class Endpoint=std::nullptr_t,class Geometric=std::nullptr_t>
void search_intersecting_boundaries(const std::vector<std::vector<ConvexArithmeticPoint<S>>> &p,
        Evaluate evaluate_anchor,Restricted restricted,Refine refine,Solved solved,Step step,
        size_t &anchor_index,std::string &diagnostic,size_t *probes=nullptr,Endpoint endpoint=nullptr,
        std::optional<size_t> only=std::nullopt,bool ends_first=true,bool first_pass=true,
        Geometric geometric=nullptr) {
    using P=ConvexArithmeticPoint<S>;using Polygon=std::vector<P>;const size_t k=p.size();
    // Check a representative boundary point of every region before spending
    // unbounded rational reconstruction work on one anchor's first edge.
    // These are the same anchored problems and exact acceptance conditions as
    // below; only their order changes. Reuse their contacts in the full search.
    std::vector<Polygon> first_contacts(k);
    // Every tour visits every region. A point is visited at itself, so the
    // anchored TPP at the point is the CTPP: it is searched alone, in both
    // steps (Step 3 then costs one exact TPP). A segment has no interior, so
    // it is always eligible (eligible_anchor), and is searched on one of its
    // two coincident edges.
    std::optional<size_t> point;
    for(size_t i=0;i<k&&!point;++i)if(p[i].size()==1)point=i;
    // With an eligible polygon (only), its boundary alone is searched
    // (Lemma 3.1); otherwise every boundary. first_pass: first one anchored
    // TPP at a vertex of every boundary, which seeds the contact refinement
    // (refine_contacts); Algorithm S4.2 alone has no use for it.
    std::vector<size_t> order,searched;
    if(point)order.push_back(*point);
    else if(only&&!first_pass)order.push_back(*only);
    else for(size_t i=0;i<k;++i)order.push_back(i);
    if(only&&!point)searched.push_back(*only);else searched=order;
    // boundary_order: the shortest tour so far, and the boundary to search next. A tour
    // bends only where it touches a boundary, so the polygons at which it bends come
    // first (the sharpest bend), its own anchor, where a bend means nothing, after them,
    // and then the others. Only the order depends on this (binary64 decisions).
    const bool adaptive=search_instrument.order>0&&!only&&!point&&!first_pass;
    std::vector<Vector2> best_tour;double best_length=INFINITY;size_t best_anchor=0;
    auto evaluate=[&](size_t anchor,const P &x) {
        auto q=evaluate_anchor(anchor,x);
        if(adaptive&&q.size()==k) {
            std::vector<Vector2> tour;tour.reserve(k);for(const auto &v:q)tour.push_back(v.external());
            double length=0;
            for(size_t i=0;i<k;++i){const auto d=tour[(i+1)%k]-tour[i];length+=std::hypot(d.x,d.y);}
            if(length<best_length){best_length=length;best_tour=std::move(tour);best_anchor=anchor;}
        }
        return q;
    };
    auto bend=[&](size_t i)->double {
        if(best_tour.empty())return 0;
        const auto x=best_tour[i];const double near=1e-9*best_length;
        auto apart=[&](size_t j){const auto d=best_tour[j]-x;return std::hypot(d.x,d.y)>near;};
        size_t before=1,after=1;
        while(before<k&&!apart((i+k-before)%k))++before;
        while(after<k&&!apart((i+after)%k))++after;
        if(before==k||after==k)return 0;
        double distance=INFINITY;
        for(size_t j=0;j<p[i].size();++j) {
            const auto a=p[i][j].external(),e=p[i][(j+1)%p[i].size()].external()-a,w=x-a;
            const double t=std::clamp(w.dot(e)/std::max(e.dot(e),1e-300),0.0,1.0);const auto d=w-e*t;
            distance=std::min(distance,std::hypot(d.x,d.y));
        }
        if(distance>near)return 0;
        const auto in=x-best_tour[(i+k-before)%k],out=best_tour[(i+after)%k]-x;
        const double turn=1-in.dot(out)/(std::hypot(in.x,in.y)*std::hypot(out.x,out.y));
        return i==best_anchor?1e-6*turn:turn;
    };
    if(adaptive&&search_instrument.order>=2)order.resize(1);
    auto as_double=[](const S &v)->double{if constexpr(std::is_same_v<S,double>)return v;else return v.template convert_to<double>();};
    // Orders 3 and 4: F_i is convex and u_in - u_out is a subgradient of it at the
    // anchor, so F_i(x) + g.(y - x) bounds from below every tour through y. A piece on
    // which this exceeds the shortest tour so far (by more than rounding) has no optimal
    // point. Order 4 also interrupts the search of a piece after a few probes and takes
    // it up again, smallest bound first, once every boundary has had its turn.
    const bool by_value=adaptive&&search_instrument.order>=3&&search_instrument.order<=5,by_turns=adaptive&&(search_instrument.order==4||search_instrument.order==5);
    struct Support{double value=-INFINITY;Vector2 slope{};};
    auto support=[&](size_t anchor,const Polygon &q) {
        Support result;if(!by_value||q.size()!=k)return result;
        const auto x=q[anchor].external();size_t before=(anchor+k-1)%k,after=(anchor+1)%k;
        while(before!=anchor&&q[before]==q[anchor])before=(before+k-1)%k;
        while(after!=anchor&&q[after]==q[anchor])after=(after+1)%k;
        if(before==anchor||after==anchor)return result;
        const auto in=x-q[before].external(),out=q[after].external()-x;
        const double a=std::hypot(in.x,in.y),b=std::hypot(out.x,out.y);
        if(!(a>0)||!(b>0))return result;
        double length=0;
        for(size_t i=0;i<k;++i){const auto d=q[(i+1)%k].external()-q[i].external();length+=std::hypot(d.x,d.y);}
        result.value=length;result.slope=in/a-out/b;return result;
    };
    auto too_long=[&](double bound){return by_value&&bound>best_length*(1+1e-9);};
    struct Suspended{size_t anchor,j;S left,right;Polygon end_left,end_right;double bound;size_t budget;};
    std::vector<Suspended> suspended;
        auto derivative=[&](size_t anchor,const Polygon &q,const P &e) {
            size_t before=(anchor+k-1)%k,after=(anchor+1)%k;
            while(before!=anchor&&q[before]==q[anchor])before=(before+k-1)%k;
            while(after!=anchor&&q[after]==q[anchor])after=(after+1)%k;
            return direction_support_sign(q[anchor]-q[before],q[after]-q[anchor],e);
        };
        auto bisect_piece=[&](size_t anchor,size_t j,S left,S right,Polygon end_left,Polygon end_right,size_t budget)->bool {
            // The closed-form step, unless switched off (bisection alone).
            auto cf=[&](auto&&... args)->bool{return search_instrument.closed_form&&step(std::forward<decltype(args)>(args)...);};
            const P a=p[anchor][j],e=p[anchor][(j+1)%p[anchor].size()]-a;
                if(restricted(anchor,end_left,a+e*left,a+e*right)||
                   restricted(anchor,end_right,a+e*left,a+e*right))return false;
                try {
                    if(derivative(anchor,end_left,e)>=0||derivative(anchor,end_right,e)<=0)return false;
                    // The bound of the bracket: where the two supporting lines meet.
                    Support at_left=support(anchor,end_left),at_right=support(anchor,end_right);
                    auto bracket_bound=[&]()->double {
                        const auto direction=e.external();const double width=as_double(right-left);
                        const double down=at_left.slope.dot(direction),up=at_right.slope.dot(direction);
                        if(!(at_left.value>-INFINITY)||!(at_right.value>-INFINITY)||!(up>down))return -INFINITY;
                        const double t=std::clamp((at_left.value-at_right.value+up*width)/(up-down),0.0,width);
                        return std::max(at_left.value+down*t,at_right.value-up*(width-t));
                    };
                    if(too_long(bracket_bound()))return false;
                    ++search_instrument.pieces_searched;
                    size_t spent=0;
                    std::optional<S> next;
                    auto inside=[&]{return next&&*next>left&&*next<right;};
                    // As in search_cycle: a fixed point at an end ends only this piece.
                    if(cf(anchor,j,end_left,next)){return solved();}
                    bool from_right=false;
                    if(!inside()){if(cf(anchor,j,end_right,next))return solved();from_right=true;}
                    if constexpr(!std::is_same_v<Endpoint,std::nullptr_t>)
                        if(endpoint(anchor,end_left,end_right,a+e*left,a+e*right)){return solved();}
                    // A complete endpoint restriction certificate handles the
                    // nondifferentiable endpoints. Otherwise the minimizer is
                    // interior and the endpoint subgradients have strict signs.
                    std::size_t closed_form_run=0;
                    // Binary64: the derivative sign at the route whose step
                    // proposed `next`, and whether the next bisection probe
                    // is the geometric one (see below).
                    int proposer=from_right?1:-1;bool geometric_turn=true;
                    for(;;) {
                        detail::cycle_checkpoint();
                        if(by_value) {
                            const double bound=bracket_bound();
                            if(too_long(bound))return false;
                            if(by_turns&&spent>=budget) {
                                suspended.push_back({anchor,j,left,right,std::move(end_left),std::move(end_right),bound,2*budget});
                                return false;
                            }
                        }
                        if constexpr(std::is_same_v<S,double>)
                            if(search_instrument.width>0&&(right-left)*e.external().length()<=search_instrument.width/2)break;
                        auto probe=[&](const S &t) {
                            if(probes)++*probes;
                            const auto q=evaluate(anchor,a+e*t);
                            if(solved()||refine(q))return true;
                            const int d=derivative(anchor,q,e);
                            ++spent;
                            if constexpr(!std::is_same_v<Geometric,std::nullptr_t>)
                                if(search_instrument.order>=5&&spent>=3&&geometric(q,as_double(right-left)*std::hypot(e.external().x,e.external().y)))return true;
                            if(d<0){left=t;if(by_value){end_left=q;at_left=support(anchor,q);}}
                            else if(d>0){right=t;if(by_value){end_right=q;at_right=support(anchor,q);}}
                            proposer=d;
                            return d==0||cf(anchor,j,q,next);
                        };
                        if(inside()&&closed_form_run<kClosedFormRun) {
                            ++closed_form_run;const S t=*next;next.reset();if(probe(t))break;continue;
                        }
                        if constexpr(std::is_same_v<S,double>) {
                            // The closed form of the last probe's descriptor has
                            // its minimum beyond an end of the bracket, on the
                            // side its derivative sign points to. F is convex,
                            // so if that descriptor holds up to the end, the
                            // minimum on the bracket is at or next to that end,
                            // where bisection halves the bracket down to an ulp
                            // (corpus berlin_n005 seed 3094 k = 4: 72 probes on
                            // one piece; barcelona_n030 seed 1663 k = 8: 43).
                            // Every other bisection probe is then at the
                            // geometric mean of the largest and smallest
                            // distances from that end: the bracket width, and
                            // the least change of t that moves the point
                            // a + t e in binary64 (an ulp of a coordinate over
                            // that coordinate of e; the ulp of t itself is far
                            // smaller near t = 0). A minimum next to the end is
                            // reached in O(log log) probes, and otherwise the
                            // midpoints still halve the bracket, at most twice
                            // as slowly. A minimum beyond the other end
                            // contradicts the sign: that descriptor does not
                            // hold there, and the bisection is plain.
                            int toward=0;
                            if(next&&!inside())toward=*next>=right&&proposer<0?1:*next<=left&&proposer>0?-1:0;
                            if(toward&&geometric_turn&&!(search_instrument.width>0)) {
                                geometric_turn=false;
                                const S end=toward>0?right:left;
                                const auto x=(a+e*end).external(),direction=e.external();
                                S unit=std::abs(std::nextafter(end,toward>0?left:right)-end);
                                for(const auto [c,dc]:{std::pair{x.x,direction.x},std::pair{x.y,direction.y}})
                                    if(dc!=0)unit=std::max(unit,std::abs(std::nextafter(c,INFINITY)-c)/std::abs(dc));
                                const S distance=std::sqrt((right-left)*unit);
                                const S t=toward>0?right-distance:left+distance;
                                if(t>left&&t<right) {
                                    next.reset();closed_form_run=0;
                                    if(probe(t))break;
                                    continue;
                                }
                            }
                            geometric_turn=true;
                        }
                        closed_form_run=0;
                        next.reset();
                                const S midpoint=(left+right)/2;
                        if(midpoint==left||midpoint==right)break; // Binary64 representability only.
                        if constexpr(std::is_same_v<S,double>) {
                            // Nor a probe at the same binary64 point as an end
                            // (near t = 0, t itself keeps halving far below
                            // the resolution of a + t e).
                            const P m=a+e*midpoint;
                            if(m==a+e*left||m==a+e*right)break;
                        }
                        if(probe(midpoint))break;
                        if constexpr(std::is_same_v<S,double>)if(search_instrument.width>0)continue;
                        const S candidate=simplest_rational(left,right);
                        if(candidate>left&&candidate<right&&probe(candidate))break;
                    }
                    if(solved())return true;
                } catch(const std::runtime_error &error){diagnostic=error.what();}
            return false;
        };
    for(const size_t anchor:order)try {
        anchor_index=anchor;
        first_contacts[anchor]=evaluate(anchor,p[anchor].front());
        if(solved()||refine(first_contacts[anchor]))return;
    } catch(const std::runtime_error &error){diagnostic=error.what();}
    for(size_t position=0;position<searched.size();++position) {
        detail::cycle_checkpoint();
        if(adaptive&&position+1<searched.size()) {
            size_t chosen=position;double most=bend(searched[position]);
            for(size_t r=position+1;r<searched.size();++r)if(const double value=bend(searched[r]);value>most){most=value;chosen=r;}
            std::rotate(searched.begin()+ptrdiff_t(position),searched.begin()+ptrdiff_t(chosen),searched.begin()+ptrdiff_t(chosen)+1);
        }
        const size_t anchor=searched[position];
        anchor_index=anchor;
        // A point region is its own only anchor, already evaluated above.
        if(p[anchor].size()<2)continue;
        // The boundary is split into pieces at its crossings with the other
        // boundaries. Candidate edges of the other polygons come from a grid
        // of their bounding boxes, so splitting takes about linear time
        // instead of testing every pair of edges. The tests themselves are
        // exact, as before; the grid only skips pairs whose boxes, widened
        // by a relative margin, do not meet.
        const size_t edges=p[anchor].size()==2?1:p[anchor].size();
        struct Box{double x0,y0,x1,y1;};
        auto box=[&](const P &u,const P &w)->Box{
            const double ux=as_double(u.x),uy=as_double(u.y),wx=as_double(w.x),wy=as_double(w.y);
            Box b{std::min(ux,wx),std::min(uy,wy),std::max(ux,wx),std::max(uy,wy)};
            const double pad=1e-9*(1+std::max({std::abs(b.x0),std::abs(b.y0),std::abs(b.x1),std::abs(b.y1)}));
            b.x0-=pad;b.y0-=pad;b.x1+=pad;b.y1+=pad;return b;
        };
        std::vector<std::pair<size_t,size_t>> others;std::vector<Box> other_boxes;
        double lo_x=INFINITY,lo_y=INFINITY,hi_x=-INFINITY,hi_y=-INFINITY;
        for(size_t i=0;i<k;++i)if(i!=anchor)for(size_t h=0;h<p[i].size();++h) {
            others.push_back({i,h});other_boxes.push_back(box(p[i][h],p[i][(h+1)%p[i].size()]));
            const auto &b=other_boxes.back();lo_x=std::min(lo_x,b.x0);lo_y=std::min(lo_y,b.y0);hi_x=std::max(hi_x,b.x1);hi_y=std::max(hi_y,b.y1);
        }
        const size_t cells_per_side=std::max<size_t>(1,std::min<size_t>(4096,size_t(std::sqrt(double(others.size()+1)))));
        const double cell_w=std::max((hi_x-lo_x)/double(cells_per_side),1e-300),cell_h=std::max((hi_y-lo_y)/double(cells_per_side),1e-300);
        auto cell_range=[&](const Box &b,size_t &x0,size_t &x1,size_t &y0,size_t &y1) {
            auto clamp=[&](double v,double lo,double w){const double c=std::floor((v-lo)/w);return size_t(std::clamp(c,0.0,double(cells_per_side-1)));};
            x0=clamp(b.x0,lo_x,cell_w);x1=clamp(b.x1,lo_x,cell_w);y0=clamp(b.y0,lo_y,cell_h);y1=clamp(b.y1,lo_y,cell_h);
        };
        std::vector<std::vector<size_t>> grid(cells_per_side*cells_per_side);
        for(size_t o=0;o<others.size();++o) {
            size_t x0,x1,y0,y1;cell_range(other_boxes[o],x0,x1,y0,y1);
            for(size_t x=x0;x<=x1;++x)for(size_t y=y0;y<=y1;++y)grid[x*cells_per_side+y].push_back(o);
        }
        std::vector<size_t> stamp(others.size(),size_t(-1));
        auto split_edge=[&](size_t j) {
            const P a=p[anchor][j],e=p[anchor][(j+1)%p[anchor].size()]-a;
            std::vector<S> cuts{0,1};
            const Box mine=box(a,a+e);
            if(!(mine.x1<lo_x||mine.x0>hi_x||mine.y1<lo_y||mine.y0>hi_y)) {
                size_t x0,x1,y0,y1;cell_range(mine,x0,x1,y0,y1);
                for(size_t x=x0;x<=x1;++x)for(size_t y=y0;y<=y1;++y)for(const size_t o:grid[x*cells_per_side+y]) {
                    if(stamp[o]==j)continue;
                    stamp[o]=j;
                    const auto &ob=other_boxes[o];
                    if(ob.x1<mine.x0||ob.x0>mine.x1||ob.y1<mine.y0||ob.y0>mine.y1)continue;
                    const auto [i,h]=others[o];
                    const P b=p[i][h],f=p[i][(h+1)%p[i].size()]-b;const S determinant=e.cross(f);
                    if(determinant!=0) {
                        const S t=(b-a).cross(f)/determinant,u=(b-a).cross(e)/determinant;
                        if(t>0&&t<1&&u>=0&&u<=1)cuts.push_back(t);
                    } else if(e.cross(b-a)==0) {
                        const S t=(b-a).dot(e)/e.dot(e);if(t>0&&t<1)cuts.push_back(t);
                    }
                }
            }
            std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
            return cuts;
        };
        std::vector<std::vector<S>> all_cuts(edges);
        for(size_t j=0;j<edges;++j)all_cuts[j]=split_edge(j);
        auto end_route=[&](const P &point,Polygon &route)->bool {
            try {
                if(point==p[anchor].front()&&!first_contacts[anchor].empty())route=first_contacts[anchor];
                else {route=evaluate(anchor,point);if(solved()||refine(route))return true;}
            } catch(const std::runtime_error &error){diagnostic=error.what();route.clear();}
            return false;
        };
        if(!ends_first) {
            // Edge by edge: the ends of each piece, then its search.
            for(size_t j=0;j<edges;++j) {
                const P a=p[anchor][j],e=p[anchor][(j+1)%p[anchor].size()]-a;
                const auto &cuts=all_cuts[j];std::vector<Polygon> ends(cuts.size());
                search_instrument.pieces+=cuts.size()-1;search_instrument.piece_ends+=cuts.size();
                search_instrument.piece_ends_evaluated+=cuts.size();
                for(size_t r=0;r<cuts.size();++r)if(end_route(a+e*cuts[r],ends[r]))return;
                for(size_t r=1;r<cuts.size();++r)
                    if(!ends[r-1].empty()&&!ends[r].empty()&&bisect_piece(anchor,j,cuts[r-1],cuts[r],ends[r-1],ends[r],8))return;
            }
            continue;
        }
        // The piece ends in boundary order; for a polygon the list is cyclic
        // and the end t=1 of an edge is the start of the next one.
        struct End{size_t edge;S t;P point;};
        std::vector<End> points;
        for(size_t j=0;j<edges;++j) {
            const P a=p[anchor][j],e=p[anchor][(j+1)%p[anchor].size()]-a;
            const size_t last=edges==1?all_cuts[j].size():all_cuts[j].size()-1;
            for(size_t r=0;r<last;++r)points.push_back({j,all_cuts[j][r],a+e*all_cuts[j][r]});
        }
        const bool cyclic=edges>1;const size_t n_points=points.size(),n_pieces=cyclic?n_points:n_points-1;
        std::vector<Polygon> routes(n_points);std::vector<char> tried(n_points,0),alive(n_pieces,1);
        search_instrument.pieces+=n_pieces;search_instrument.piece_ends+=n_points;
        auto piece_after=[&](size_t v)->std::optional<size_t>{if(cyclic||v+1<n_points)return v;return std::nullopt;};
        auto piece_before=[&](size_t v)->std::optional<size_t>{if(cyclic)return (v+n_pieces-1)%n_pieces;if(v>0)return v-1;return std::nullopt;};
        auto needed=[&](size_t v){
            if(tried[v])return false;
            const auto b=piece_before(v),a=piece_after(v);
            return (b&&alive[*b])||(a&&alive[*a]);
        };
        // Subgradient cuts (paper 1, Lemma 3.3): with u_in and u_out the
        // last nonzero segment before the anchor x and the first one after it,
        // u_in - u_out is a subgradient of F_i at x whenever F_i(x) > 0 (drop
        // the polygons visited at x at both ends: the shorter TPP bounds F_i
        // from below and equals it at x), so every minimizer y has
        // (u_in - u_out).(y - x) <= 0, and a piece whose two ends lie strictly
        // beyond is discarded. The next end is the middle of the longest run
        // of ends still needed.
        for(;;) {
            detail::cycle_checkpoint();
            size_t best_start=0,best_length=0;
            {
                size_t run=0,start=0;
                const size_t span=cyclic?2*n_points:n_points;
                for(size_t step=0;step<span;++step) {
                    const size_t v=step%n_points;
                    if(needed(v)){if(run==0)start=v;++run;if(run>best_length&&run<=n_points){best_length=run;best_start=start;}}
                    else run=0;
                }
            }
            if(best_length==0)break;
            const size_t v=(best_start+best_length/2)%n_points;
            tried[v]=1;++search_instrument.piece_ends_evaluated;
            if(end_route(points[v].point,routes[v]))return;
            const Polygon &q=routes[v];
            if(q.empty())continue;
            const P x=points[v].point;
            size_t before=(anchor+k-1)%k,after=(anchor+1)%k;
            while(after!=anchor&&q[after]==x)after=(after+1)%k;
            while(before!=anchor&&q[before]==x)before=(before+k-1)%k;
            if(after==anchor||before==anchor||!search_instrument.cuts)continue;
            if(const auto at=support(anchor,q);at.value>-INFINITY) {
                std::vector<char> beyond(n_points);
                for(size_t w=0;w<n_points;++w)beyond[w]=too_long(at.value+at.slope.dot((points[w].point-x).external()));
                for(size_t c=0;c<n_pieces;++c)if(beyond[c]&&beyond[(c+1)%n_points])alive[c]=0;
            }
            try {
                std::vector<int> side(n_points);
                for(size_t w=0;w<n_points;++w)side[w]=w==v||points[w].point==x?0:direction_support_sign(x-q[before],q[after]-x,points[w].point-x);
                for(size_t c=0;c<n_pieces;++c)if(alive[c]&&side[c]>0&&side[(c+1)%n_points]>0)alive[c]=0;
            } catch(const std::runtime_error &){}
        }
        for(size_t c=0;c<n_pieces;++c)if(!alive[c])++search_instrument.pieces_cut;
        for(size_t c=0;c<n_pieces;++c) {
            if(!alive[c])continue;
            const size_t w=(c+1)%n_points;
            if(routes[c].empty()||routes[w].empty())continue;
            const size_t j=points[c].edge;
            const S right=points[w].edge==j&&(!cyclic||w!=0||edges==1)&&points[w].t>points[c].t?points[w].t:S(1);
            if(bisect_piece(anchor,j,points[c].t,right,routes[c],routes[w],8))return;
        }
    }
    while(!suspended.empty()) {
        const auto next=std::min_element(suspended.begin(),suspended.end(),[](const Suspended &a,const Suspended &b){return a.bound<b.bound;});
        Suspended piece=std::move(*next);suspended.erase(next);
        if(too_long(piece.bound))continue;
        anchor_index=piece.anchor;
        if(bisect_piece(piece.anchor,piece.j,piece.left,piece.right,std::move(piece.end_left),std::move(piece.end_right),piece.budget))return;
    }
}
ConvexCycleResult solve_intersecting_cycle(ConvexCycleResult &result,const ConvexRationalPolygons &p,bool refine=true,
        const ConvexRationalPolygon &initial={},double cutoff=std::numeric_limits<double>::infinity(),bool bound_first=false,
        ConvexCycleAnchorChoice choice=ConvexCycleAnchorChoice::FewestVertices,
        bool straight=true,bool vertex_rebuild=true,bool ends_first=true) {
    const size_t k=p.size();
    const ConvexCycleCertificateGeometry prepared(p);
    auto solved=[&] {return result.status==ConvexCycleStatus::Optimal||result.status==ConvexCycleStatus::CertifiedBound;};
    auto consider=[&](const ConvexRationalPolygon &q) {
        detail::cycle_checkpoint();
        ++result.oracle_calls;++result.certificate_checks;
        const auto c=tpp_convex_verify_cycle_certificate(prepared,q,bound_first?cutoff:INFINITY);
        result.certificate_cutoff_skips+=c.optimality_check_skipped;
        if(c.status==ConvexCycleCertificateStatus::Optimal||
           (c.status==ConvexCycleCertificateStatus::Feasible&&c.lower_bound>=cutoff)) {
            result.contacts=q;result.certificate=c;
            result.status=c.status==ConvexCycleCertificateStatus::Optimal?ConvexCycleStatus::Optimal:ConvexCycleStatus::CertifiedBound;
            result.squared_link_lengths.clear();
            for(size_t i=0;i<k;++i){const auto d=q[(i+1)%k]-q[i];result.squared_link_lengths.push_back(d.dot(d));}
            return true;
        }
        if(c.status==ConvexCycleCertificateStatus::Feasible &&
           (result.contacts.empty()||c.upper_bound<result.certificate.upper_bound)) {
            result.contacts=q;result.certificate=c;
        }
        return false;
    };
    if(bound_first&&detail::cycle_cutoff_promising(p,initial,cutoff)&&consider(initial))return result;
    const auto intersection=common_region(p);
    if(!intersection.empty()){consider(ConvexRationalPolygon(k,intersection.front()));return result;}
    try {if(refine&&detail::CycleRefinement<R>::run(p,consider,initial))return result;}
    catch(const std::runtime_error &error){result.diagnostic=error.what();}

    // Preserve the cold finite proposal when an inherited configuration fails;
    // a poor hint must not force an otherwise easy solve into boundary maps.
    if(refine&&!initial.empty())try {
        if(detail::CycleRefinement<R>::run(p,consider))return result;
    } catch(const std::runtime_error &error){result.diagnostic=error.what();}

    ConvexRationalPolygons checked;
    if(refine&&detail::prepare_cycle_polygons(p,checked))return tpp_convex_solve_cycle_disjoint(p);

    // A containing polygon need not have an optimal boundary contact. The
    // general search visits every boundary; prefix/suffix visits at x are free.
    auto evaluate=[&](size_t anchor,const Point &x) {
        detail::cycle_checkpoint();
        ++result.anchored_solves;
        size_t first=1,last=k-1;
        while(first<=last&&rational_inside(x,p[(anchor+first)%k]))++first;
        while(last>=first&&rational_inside(x,p[(anchor+last)%k]))--last;
        ConvexRationalPolygons remaining;
        for(size_t r=first;r<=last;++r)remaining.push_back(p[(anchor+r)%k]);
        ConvexRationalPolygon q(k,x);
        if(!remaining.empty()) {
            const auto path=detail::anchored_rational_contacts(x,x,remaining);
            if(path.size()!=remaining.size())throw std::runtime_error("Incomplete intersecting cycle");
            for(size_t r=first;r<=last;++r)q[(anchor+r)%k]=path[r-first];
        }
        consider(q);
        if(solved())return q;
        // At a vertex of the anchor, as Step 2's vertex rebuild: the block
        // descriptor with the vertex pinned (a block of coincident visit
        // points pinned where two edges cross is in no polygon's descriptor).
        if(!refine&&vertex_rebuild) {
            const auto &region=p[anchor];
            for(size_t j=0;j<region.size();++j)if(region[j]==x) {
                auto feature=contact_features<R>(p,q);feature[anchor]=int(2*j);
                auto moved=q;auto blocks=feature;
                if(block_descriptor(p,moved,blocks)) {
                    bool built=false;
                    try {built=detail::CycleRefinement<R>::close(p,blocks,moved);} catch(const std::runtime_error &) {}
                    if(built&&consider(moved))return q;
                }
                break;
            }
        }
        auto fixed=p;fixed[anchor]={x};
        if(tpp_convex_verify_cycle_certificate(fixed,q).status!=ConvexCycleCertificateStatus::Optimal)
            throw std::runtime_error("Anchored path failed its exact support certificate");
        return q;
    };
    auto restricted=[&](size_t anchor,const ConvexRationalPolygon &q,const Point &a,const Point &b) {
        auto regions=p;regions[anchor]={a,b};
        return tpp_convex_verify_cycle_certificate(regions,q).status==ConvexCycleCertificateStatus::Optimal;
    };
    auto step=[&](size_t anchor,size_t j,const ConvexRationalPolygon &q,std::optional<R> &next) {
        if(q.empty())return false;
        ++result.closed_form_steps;
        auto feature=contact_features<R>(p,q);feature[anchor]=int(2*j+1);
        const auto a=p[anchor][j],e=p[anchor][(j+1)%p[anchor].size()]-a;
        if(!refine) {
            // Without sweeps (Step 3 of Algorithm S4.2), a block of coincident
            // visit points also goes to the certificate with its block
            // descriptor, which can pin it where two edges cross. Only the
            // per-polygon descriptor proposes the next probe: its proposal
            // depends on the descriptor alone, which termination needs (a
            // block's pin depends on the current contacts).
            auto closed=q;bool built=false;
            try {built=detail::CycleRefinement<R>::close(p,feature,closed);} catch(const std::runtime_error &) {}
            if(built)next=(closed[anchor]-a).dot(e)/e.dot(e);
            if(built&&consider(closed))return true;
            // The anchor straight through the edge: it proposes the next
            // probe when the reflection does not close (descriptor alone).
            if(straight) {
                auto crossing=q;R u;
                if(close_straight<R>(p,feature,crossing,anchor,j,false,&u)) {
                    if(!built)next=u;
                    if(consider(crossing))return true;
                }
            }
            auto moved=q;auto blocks=feature;bool built_blocks=false;
            const bool has_blocks=block_descriptor(p,moved,blocks);
            if(has_blocks)
                try {built_blocks=detail::CycleRefinement<R>::close(p,blocks,moved);} catch(const std::runtime_error &) {}
            if(built_blocks&&consider(moved))return true;
            if(straight&&has_blocks) {
                auto crossing=q;auto f=feature;
                block_descriptor(p,crossing,f);
                if(close_straight<R>(p,f,crossing,anchor,j,false)&&consider(crossing))return true;
            }
            return false;
        }
        auto closed=q;
        try {if(!detail::CycleRefinement<R>::close(p,feature,closed))return false;}
        catch(const std::runtime_error &){return false;}
        next=(closed[anchor]-a).dot(e)/e.dot(e);
        return consider(closed);
    };
    search_intersecting_boundaries<R>(p,evaluate,restricted,
        [&](const ConvexRationalPolygon &q){return refine&&detail::CycleRefinement<R>::run(p,consider,q);},
        solved,step,result.anchor_polygon,result.diagnostic,&result.bisection_probes,nullptr,
        detail::eligible_anchor(p,choice),ends_first,refine);
    if(solved())return result;
    result.status=ConvexCycleStatus::OracleFailure;
    if(result.diagnostic.empty())result.diagnostic="No globally certified cycle constructed";
    return result;
}
} // namespace

ConvexCycleResult tpp_convex_solve_cycle(const ConvexRationalPolygons &input,const ConvexCycleOptions &options) {
    ConvexCycleResult result;
    const InstrumentScope instrument(options);
    return instrument.finish(detail::run_cycle_execution(result,options,[&]() -> ConvexCycleResult {
    if(input.size()<2||std::isnan(options.lower_bound_cutoff))return {};
    if(!options.initial_contacts.empty()&&options.initial_contacts.size()!=input.size())return {};
    ConvexRationalPolygons normalized;
    try {detail::prepare_cycle_polygons(input,normalized,false);}
    catch(const std::invalid_argument &error) {
        result.diagnostic=error.what();return result;
    }
    try {return solve_intersecting_cycle(result,normalized,options.refine_contacts,options.initial_contacts,options.lower_bound_cutoff,options.bound_first,
        options.anchor_choice,options.straight_anchor,options.straight_anchor,options.anchor_ends_first);}
    catch(const std::exception &error) {
        result.status=ConvexCycleStatus::OracleFailure;
        result.diagnostic=error.what();return result;
    }

    }));
}

ConvexCycleResult tpp_convex_solve_cycle(const std::vector<std::vector<Vector2>> &input,const ConvexCycleOptions &options) {
    ConvexRationalPolygons exact;
    for(const auto &p:input) {
        ConvexRationalPolygon q;
        for(auto v:p){if(!v.is_finite())return {};q.emplace_back(v);}
        exact.push_back(std::move(q));
    }
    return tpp_convex_solve_cycle(exact,options);
}
namespace {
// The exact path: binary64 construction whose candidates pass the exact
// certificate, with counted rational recoveries and the boundary search.
ConvexCycleDoubleResult solve_cycle_double_exact(ConvexCycleDoubleResult &result,
        const std::vector<std::vector<Vector2>> &input,const ConvexCycleDoubleOptions &options) {
    ConvexRationalPolygons normalized;
    std::vector<std::vector<Vector2>> binary_regions;
    std::optional<ConvexCycleCertificateGeometry> prepared;
    try {
        if(options.workspace) {
            prepared.emplace(options.workspace->prepare(input,options.interval_certificate));
            normalized=prepared->polygons();
        } else {
            for(const auto &poly:input)for(auto v:poly)if(!v.is_finite())return result;
            detail::prepare_cycle_polygons(input,normalized,false,&binary_regions);
            if(options.interval_certificate)prepared.emplace(input,true);
        }
    } catch(const std::invalid_argument &error){result.diagnostic=error.what();return result;}
    // refine_contacts=false with rational recovery: Algorithm S4.2 of paper 1,
    // with one prepared geometry for its exact certificates.
    const bool method=!options.refine_contacts&&options.recover_arithmetic_failures;
    if(method&&!options.proposal_only)try {
        // Pairwise disjoint polygons: one boundary, by the disjoint search
        // (pairwise disjoint polygons have no common point).
        // normalized is already normalized and checked.
        if(options.workspace?detail::cycle_polygons_disjoint(normalized):detail::cycle_polygons_disjoint(binary_regions))return solve_cycle_disjoint_double(result,input,normalized,options);
        if(!prepared)prepared.emplace(input,options.interval_certificate);
    } catch(const std::invalid_argument &error){result.diagnostic=error.what();return result;}
    auto verify=[&](const auto &q) {
        return prepared?tpp_convex_verify_cycle_certificate(*prepared,q):tpp_convex_verify_cycle_certificate(normalized,q);
    };
    std::vector<int> candidate_features;
    using Kernel=detail::CycleRefinement<double>;
    Kernel::Polygons p;for(const auto &poly:normalized){Kernel::Polygon q;for(const auto &v:poly)q.emplace_back(v.external());p.push_back(q);}
    Kernel::Polygon initial;for(const auto &v:options.initial_contacts)initial.emplace_back(v);
    auto consider=[&](std::vector<Vector2> q) {
        detail::cycle_checkpoint();
        ++result.oracle_calls;++result.certificate_checks;
        const double cut=(options.bound_first||options.interval_certificate)?options.lower_bound_cutoff:INFINITY;
        auto c=prepared?tpp_convex_verify_cycle_certificate(*prepared,q,cut,options.interval_certificate):tpp_convex_verify_cycle_certificate(input,q,cut,options.interval_certificate);
        if(c.status==ConvexCycleCertificateStatus::InvalidCandidate) {
            round_contacts_inward(normalized,q);c=prepared?tpp_convex_verify_cycle_certificate(*prepared,q,cut,options.interval_certificate):tpp_convex_verify_cycle_certificate(input,q,cut,options.interval_certificate);++result.certificate_checks;
        }
        result.certificate_cutoff_skips+=c.optimality_check_skipped;
        result.certificate_interval_uses+=c.interval_bounds_used;
        if(c.status==ConvexCycleCertificateStatus::Optimal||c.status==ConvexCycleCertificateStatus::Feasible) {
            if(c.status==ConvexCycleCertificateStatus::Optimal||c.lower_bound>=options.lower_bound_cutoff||result.contacts.empty()||c.upper_bound<result.certificate.upper_bound||
               (c.upper_bound==result.certificate.upper_bound&&c.lower_bound>result.certificate.lower_bound)) {
                result.contacts=q;result.certificate=c;result.active_features=candidate_features;
            }
            if(c.status==ConvexCycleCertificateStatus::Optimal){result.status=ConvexCycleStatus::Optimal;return true;}
            if(c.lower_bound>=options.lower_bound_cutoff){result.status=ConvexCycleStatus::CertifiedBound;return true;}
        }
        return false;
    };
    auto recover_cycle=[&] {
        detail::cycle_checkpoint();
        detail::CyclePhaseScope recovery(detail::CyclePhase::RationalRecovery);
        ++result.rational_cycle_recoveries;
        ConvexRationalPolygon warm;
        const auto &proposal=result.contacts.empty()?options.initial_contacts:result.contacts;
        for(const auto &q:proposal)warm.emplace_back(q);
        ConvexCycleResult recovered;
        // Step 3 of Algorithm S4.2 runs the rational search without sweeps.
        auto count=[&] {
            if(!method)return;
            result.rational_anchored_solves+=recovered.anchored_solves;
            result.rational_bisection_probes+=recovered.bisection_probes;
            result.rational_closed_form_steps+=recovered.closed_form_steps;
        };
        try {
            recovered=solve_intersecting_cycle(recovered,normalized,options.refine_contacts,warm,options.lower_bound_cutoff,options.bound_first,
                options.anchor_choice,options.straight_anchor,options.straight_anchor,options.anchor_ends_first);
        } catch(const detail::CycleInterrupted &) {
            count();
            if(recovered.certificate.status==ConvexCycleCertificateStatus::Feasible||
               recovered.certificate.status==ConvexCycleCertificateStatus::Optimal)
                result.certificate.lower_bound=std::max(result.certificate.lower_bound,recovered.certificate.lower_bound);
            throw;
        }
        count();
        result.certificate_cutoff_skips+=recovered.certificate_cutoff_skips;
        if(recovered.status!=ConvexCycleStatus::Optimal&&recovered.status!=ConvexCycleStatus::CertifiedBound){result.diagnostic=recovered.diagnostic;return false;}
        if(method&&recovered.status==ConvexCycleStatus::Optimal) {
            result.method_step=3;result.exact_contacts=recovered.contacts;result.exact_certificate=recovered.certificate;
        }
        std::vector<Vector2> q;for(const auto &v:recovered.contacts)q.push_back(v.external());
        consider(q);
        retain_exact_bound(result,recovered.certificate,options.lower_bound_cutoff);
        return !result.contacts.empty();
    };
    try {
        if(options.bound_first&&detail::cycle_cutoff_promising(normalized,options.initial_contacts,options.lower_bound_cutoff)) {
            ++result.initial_contact_checks;
            if(consider(options.initial_contacts)){++result.initial_contact_accepts;return result;}
        }
        auto joint=p.front();
        size_t leading=1; // the regions whose binary64 intersection was computed
        for(;leading<p.size()&&!joint.empty();++leading)joint=Kernel::intersect(std::move(joint),p[leading]);
        if(!joint.empty()&&consider(std::vector<Vector2>(p.size(),joint.front().external()))) {
            if(method){result.method_step=1;record_exact_contacts(result);}
            return result;
        }
        if(options.recover_arithmetic_failures&&!options.proposal_only) {
            // A common point may exist but have no binary64 representation.
            // Resolve that zero-cycle feature before attempting anchor search.
            const auto exact_joint=common_region(normalized,joint.empty()?leading:0);
            if(!exact_joint.empty()) {
                ++result.rational_cycle_recoveries;++result.oracle_calls;++result.certificate_checks;
                const auto q=ConvexRationalPolygon(p.size(),exact_joint.front());
                const auto exact_certificate=prepared?detail::cycle_optimality_certificate(*prepared,q):verify(q);
                if(exact_certificate.status==ConvexCycleCertificateStatus::Optimal) {
                    if(method){result.method_step=1;result.exact_contacts=q;result.exact_certificate=exact_certificate;}
                    if(consider(std::vector<Vector2>(p.size(),q.front().external())))return result;
                    if(!result.contacts.empty()||method){result.status=ConvexCycleStatus::FloatingPointLimit;return result;}
                }
            }
        }
        auto refine_candidate=[&](const Kernel::Polygon &q,const std::vector<int> &features,bool closed) {
            if(options.retain_active_features)candidate_features=features;
            std::vector<Vector2> candidate;for(const auto &v:q)candidate.push_back(v.external());
            if(consider(candidate))return true;
            if(closed&&options.recover_arithmetic_failures&&!options.proposal_only) {
                // Filtered construction: reconstruct just the proposed feature
                // tuple, not a second optimization search. Its certificate
                // distinguishes rounding limits from a wrong active feature.
                detail::CyclePhaseScope recovery(detail::CyclePhase::RationalRecovery);
                ++result.rational_feature_recoveries;
                ConvexRationalPolygon lifted;for(const auto &v:candidate)lifted.emplace_back(v);
                if(detail::CycleRefinement<R>::close(normalized,features,lifted)) {
                    ++result.oracle_calls;++result.certificate_checks;
                    const auto exact_certificate=prepared?detail::cycle_optimality_certificate(*prepared,lifted):verify(lifted);
                    if(exact_certificate.status==ConvexCycleCertificateStatus::Optimal) {
                        candidate.clear();for(const auto &v:lifted)candidate.push_back(v.external());
                        consider(candidate);
                        retain_exact_bound(result,exact_certificate,options.lower_bound_cutoff);
                        if(!result.contacts.empty())return true;
                    }
                }
            }
            return false;
        };
        try {if(options.refine_contacts&&Kernel::run(p,refine_candidate,initial,options.initial_features))return result;}
        catch(const std::exception &error){result.diagnostic=error.what();}
        if(options.proposal_only) {
            result.status=ConvexCycleStatus::ProposalLimit;
            if(result.contacts.empty())result.certificate.upper_bound=INFINITY;
            return result;
        }
        ConvexRationalPolygons checked;
        if(options.refine_contacts&&detail::prepare_cycle_polygons(normalized,checked)) {
            auto disjoint=tpp_convex_solve_cycle_disjoint_double(input,options);
            disjoint.certificate_cutoff_skips+=result.certificate_cutoff_skips;
            disjoint.certificate_interval_uses+=result.certificate_interval_uses;
            disjoint.initial_contact_checks+=result.initial_contact_checks;
            disjoint.initial_contact_accepts+=result.initial_contact_accepts;
            return disjoint;
        }
        if(options.refine_contacts&&options.recover_arithmetic_failures)try {
            if(recover_cycle())return result;
        } catch(const std::exception &error){result.diagnostic=error.what();}
        auto solved=[&]{return result.status==ConvexCycleStatus::Optimal||result.status==ConvexCycleStatus::FloatingPointLimit||
                               result.status==ConvexCycleStatus::CertifiedBound||result.status==ConvexCycleStatus::GapClosed||
                               !result.exact_contacts.empty();};
        const bool gap_search=method&&options.boundary_search_gap&&options.max_gap>0;
        // Algorithm S4.2 with a tolerance (Step 2.1): accept a binary64 candidate whose
        // certificate closes the gap, before any exact rebuild.
        auto gap_closes=[&](const Kernel::Polygon &q) {
            if(!gap_search)return false;
            std::vector<Vector2> contacts;for(const auto &v:q)contacts.push_back(v.external());
            ++result.oracle_calls;++result.certificate_checks;
            auto c=prepared?tpp_convex_verify_cycle_certificate(*prepared,contacts,INFINITY,options.interval_certificate):
                            tpp_convex_verify_cycle_certificate(input,contacts,INFINITY,options.interval_certificate);
            if(c.status==ConvexCycleCertificateStatus::InvalidCandidate) {
                round_contacts_inward(normalized,contacts);++result.certificate_checks;
                c=prepared?tpp_convex_verify_cycle_certificate(*prepared,contacts,INFINITY,options.interval_certificate):
                           tpp_convex_verify_cycle_certificate(input,contacts,INFINITY,options.interval_certificate);
            }
            if(!certificate_closes_gap(c,options.max_gap))return false;
            result.contacts=std::move(contacts);result.certificate=c;
            result.status=c.status==ConvexCycleCertificateStatus::Optimal?ConvexCycleStatus::Optimal:ConvexCycleStatus::GapClosed;
            return true;
        };
        DescriptorRebuilds rebuilds;ClosedFormFixedPoint fixed_point;rebuilds.pivots=options.descriptor_pivots;rebuilds.straight=options.straight_anchor;
        // The bends of each anchored binary64 path, by anchor and point, and
        // the range of polygons its TPP visited (the others contain x).
        struct Bends{std::vector<detail::DirectionalTraceStep> steps;size_t first=1,last=0;};
        std::map<std::pair<size_t,std::pair<double,double>>,Bends> bends_at;
        // A bend at a vertex (of a polygon, or a crossing of two edges) is an
        // exact point, and so is the anchor. A neighbouring polygon whose
        // boundary passes through it is entered there, so its contact is
        // that point too: they form a block. (A point inside the neighbour is
        // no block: the path enters it elsewhere.) The test is exact:
        // binary64 points by exact orientations, crossings in rationals.
        auto trace_blocks=[&](size_t anchor,Vector2 x,const Bends &bends) {
            using Exact=detail::CycleRefinement<R>;
            const size_t k=p.size(),first=bends.first,last=bends.last;
            std::vector<std::pair<size_t,ConvexRationalPoint>> runs;
            // orient(i,j): the sign of (v_j - v_i) x (b - v_i), by the fan
            // from v_0 in O(log m).
            auto on_boundary=[](size_t m,auto orient) {
                const int s1=orient(0,1),sm=orient(0,m-1);
                if(s1<0||sm>0)return false;
                size_t lo=1,hi=m-1;
                while(hi-lo>1){const size_t mid=lo+(hi-lo)/2;if(orient(0,mid)>=0)lo=mid;else hi=mid;}
                const int se=orient(lo,lo+1);
                return se>=0&&(se==0||s1==0||sm==0);
            };
            auto boundary=[&](const ConvexRationalPoint &b,size_t c) {
                const auto &poly=normalized[c];
                if(poly.size()<3)return Exact::inside(b,poly);
                return on_boundary(poly.size(),[&](size_t i,size_t j){const R d=(poly[j]-poly[i]).cross(b-poly[i]);return d>0?1:d<0?-1:0;});
            };
            auto boundary_binary=[&](Vector2 b,size_t c) {
                const auto &poly=p[c];
                if(poly.size()<3)return boundary(ConvexRationalPoint(b),c);
                return on_boundary(poly.size(),[&](size_t i,size_t j){return exact_orientation(poly[i].external(),poly[j].external(),b);});
            };
            const ConvexRationalPoint a(x);
            for(size_t r=first;r<=last&&boundary_binary(x,(anchor+r)%k);++r)runs.emplace_back((anchor+r)%k,a);
            for(size_t r=last;r>=first&&boundary_binary(x,(anchor+r)%k);--r)runs.emplace_back((anchor+r)%k,a);
            for(const auto &step:bends.steps) {
                const size_t level=step.level-1,own=(anchor+first+level)%k,defining=(anchor+first+step.defining_polygon)%k;
                ConvexRationalPoint b;
                if(!step.vertex_is_edge_intersection)b=ConvexRationalPoint(step.defining_point);
                else {
                    const auto &P=normalized[own],&Q=normalized[defining];
                    const auto u=P[step.original_edge],e=P[(step.original_edge+1)%P.size()]-u;
                    const auto v=Q[step.defining_edge],f=Q[(step.defining_edge+1)%Q.size()]-v;
                    const R den=e.cross(f);if(den==0)continue;
                    b=u+e*((v-u).cross(f)/den);
                }
                // A crossing lies on the boundary of the polygon that defines it.
                auto in=[&](size_t c) {
                    return step.vertex_is_edge_intersection?(c==defining||boundary(b,c)):boundary_binary(step.defining_point,c);
                };
                std::vector<size_t> members;
                for(size_t r=level;r>0&&in((anchor+first+r-1)%k);--r)members.push_back((anchor+first+r-1)%k);
                for(size_t r=level+1;first+r<=last&&in((anchor+first+r)%k);++r)members.push_back((anchor+first+r)%k);
                if(members.empty())continue;
                runs.emplace_back(own,b);for(size_t c:members)runs.emplace_back(c,b);
            }
            return runs;
        };
        auto rebuild=[&](size_t anchor,const std::vector<int> &feature,const Kernel::Polygon &q) {
            ConvexRationalPolygon exact;ConvexCycleCertificateResult certificate;
            const int local=local_descriptor(p,q,anchor,kLocal)[anchor];
            const Vector2 x=q[anchor].external();
            if(const auto it=bends_at.find({anchor,{x.x,x.y}});it!=bends_at.end())
                rebuilds.shared=[&,anchor,x,bends=&it->second]{return trace_blocks(anchor,x,*bends);};
            else rebuilds.shared=nullptr;
            if(!rebuilds(normalized,anchor,feature,local,q,[&](const ConvexRationalPolygon &c) {
                    ++result.oracle_calls;++result.certificate_checks;
                    // Kept only when Optimal: no reporting bounds otherwise.
                    return prepared?detail::cycle_optimality_certificate(*prepared,c):verify(c);
                },result.descriptor_rebuilds,exact,certificate))return false;
            std::vector<Vector2> rounded;for(const auto &v:exact)rounded.push_back(v.external());
            result.exact_contacts=std::move(exact);result.exact_certificate=certificate;
            consider(std::move(rounded));
            retain_exact_bound(result,certificate,options.lower_bound_cutoff);
            return true;
        };
        // Exact anchored TPPs are deferred: a vertex candidate whose binary64
        // route rebuilds to no certified cycle, and a closed-form step that
        // closes nothing, are recorded (once per anchor, edge and
        // descriptor) and solved exactly only when the binary64 search ends
        // without a certified cycle, shortest binary64 cycle first. Most of
        // them are not the optimum, and the search certifies another cycle.
        struct Deferred{double length;size_t anchor,j;bool vertex;Kernel::Polygon q;};
        std::vector<Deferred> deferred;std::set<std::vector<long long>> deferred_steps;
        auto cycle_length=[](const Kernel::Polygon &q) {
            double total=0;
            for(size_t i=0;i<q.size();++i) {
                const auto a=q[i].external(),b=q[(i+1)%q.size()].external();
                total+=std::hypot(a.x-b.x,a.y-b.y);
            }
            return total;
        };
        auto evaluate=[&](size_t anchor,const Kernel::P &x) {
            detail::cycle_checkpoint();
            if(method)++result.anchored_solves;
            const size_t k=p.size();size_t first=1,last=k-1;
            while(first<=last&&Kernel::inside(x,p[(anchor+first)%k]))++first;
            while(last>=first&&Kernel::inside(x,p[(anchor+last)%k]))--last;
            std::vector<std::vector<Vector2>> remaining;
            for(size_t r=first;r<=last;++r) {
                std::vector<Vector2> polygon;for(const auto &v:p[(anchor+r)%k])polygon.push_back(v.external());
                remaining.push_back(std::move(polygon));
            }
            Kernel::Polygon q(k,x);
            if(!remaining.empty()) {
                const auto path=[&] {
                    try {
                        if(!method)return detail::solve_intersecting_map_contacts_unchecked_double(x.external(),x.external(),remaining,false);
                        // Algorithm S4.2: the binary64 construction of the TPP flow.
                        auto &bends=bends_at[{anchor,{x.external().x,x.external().y}}];
                        bends.first=first;bends.last=last;bends.steps.clear();
                        auto chain=detail::double_candidate_chain(x.external(),x.external(),remaining,&bends.steps);
                        if(chain.size()!=remaining.size()+2)throw std::runtime_error("Incomplete binary64 anchored chain");
                        return std::vector<Vector2>(chain.begin()+1,chain.end()-1);
                    }
                    catch(const std::exception &) {
                        if(!options.recover_arithmetic_failures)throw;
                        detail::CyclePhaseScope recovery(detail::CyclePhase::RationalRecovery);
                        ++result.rational_anchor_recoveries;
                        ConvexRationalPolygons regions;
                        for(size_t r=first;r<=last;++r)regions.push_back(normalized[(anchor+r)%k]);
                        const auto exact_path=detail::anchored_rational_contacts(Point(x.external()),Point(x.external()),regions);
                        std::vector<Vector2> path;for(const auto &v:exact_path)path.push_back(v.external());return path;
                    }
                }();
                if(path.size()!=remaining.size())throw std::runtime_error("Incomplete double intersecting cycle");
                for(size_t r=first;r<=last;++r)q[(anchor+r)%k]=Kernel::P(path[r-first]);
            }
            if(!method) {
                std::vector<Vector2> candidate;for(const auto &v:q)candidate.push_back(v.external());consider(candidate);
                return q;
            }
            // At a vertex of the anchor polygon the anchored cycle with that
            // vertex pinned is rebuilt exactly, unless the vertex lies in no
            // other polygon (F is then differentiable along both edges near
            // it) and F decreases along one of them.
            if(const auto j=vertex_at(p[anchor],x)) {
                // F need not be differentiable at a vertex on the boundary of
                // another polygon, where membership changes. A vertex in the
                // interior of every other polygon that contains it is tested
                // by the signs along its two edges, with the last nonzero
                // segment before it and the first one after it: the
                // polygons visited at x then contain a neighborhood of x, so
                // the route through the nearest other visit points bounds F
                // from above near x and touches it at x, and F is
                // differentiable there with gradient u_in - u_out (the
                // argument of Lemma 3.2 in the plane).
                bool candidate=false;
                for(size_t i=0;i<k&&!candidate;++i) {
                    if(i==anchor||!Kernel::inside(x,p[i]))continue;
                    const auto &r=p[i];const size_t n=r.size();
                    if(n<3){candidate=true;break;} // a point or a segment has no interior
                    for(size_t e=0;e<n&&!candidate;++e)candidate=exact_orientation(r[e].external(),r[(e+1)%n].external(),x.external())<=0;
                }
                if(!candidate) {
                    const auto &a=p[anchor];const size_t m=a.size();
                    size_t after=1,before=1;
                    while(after<k&&q[(anchor+after)%k]==x)++after;
                    while(before<k&&q[(anchor+k-before)%k]==x)++before;
                    int forward=0,backward=0;
                    try {
                        if(after==k||before==k)throw std::runtime_error("No nonzero segment at the anchor");
                        const auto in=x-q[(anchor+k-before)%k],out=q[(anchor+after)%k]-x;
                        forward=direction_support_sign(in,out,a[(*j+1)%m]-a[*j]);
                        backward=direction_support_sign(in,out,a[*j]-a[(*j+m-1)%m]);
                    } catch(const std::runtime_error &) {forward=backward=0;}
                    candidate=forward>=0&&backward<=0;
                }
                if(candidate&&!gap_closes(q)&&!rebuild(anchor,local_descriptor(p,q,anchor,int(2**j)),q)
                   &&!remaining.empty()&&options.recover_arithmetic_failures)
                    // The binary64 route only proposes. Contacts that meet at
                    // a crossing of two boundaries can miss their block; at a
                    // vertex the exact anchored TPP decides (deferred).
                    deferred.push_back({cycle_length(q),anchor,*j,true,q});
            }
            return q;
        };
        auto restricted=[&](size_t anchor,const Kernel::Polygon &q,const Kernel::P &a,const Kernel::P &b) {
            // Binary64 contacts rarely pass an exact test; Algorithm S4.2
            // decides a piece by the derivative signs at its ends.
            if(method)return false;
            auto regions=input;regions[anchor]={a.external(),b.external()};
            std::vector<Vector2> candidate;for(const auto &v:q)candidate.push_back(v.external());
            return tpp_convex_verify_cycle_certificate(regions,candidate).status==ConvexCycleCertificateStatus::Optimal;
        };
        // The exact anchored route at the anchor point of q (the binary64 one
        // only proposes): contacts that meet at a crossing of two boundaries
        // come out an ulp apart in binary64, and no descriptor closes them.
        auto exact_route=[&](size_t anchor,const Kernel::Polygon &q) {
            const size_t k=p.size();const auto x=q[anchor];size_t first=1,last=k-1;
            while(first<=last&&Kernel::inside(x,p[(anchor+first)%k]))++first;
            while(last>=first&&Kernel::inside(x,p[(anchor+last)%k]))--last;
            auto exact=q;
            if(first>last)return exact;
            detail::CyclePhaseScope recovery(detail::CyclePhase::RationalRecovery);
            ++result.rational_anchor_recoveries;
            ConvexRationalPolygons regions;
            for(size_t r=first;r<=last;++r)regions.push_back(normalized[(anchor+r)%k]);
            const auto path=detail::anchored_rational_contacts(Point(x.external()),Point(x.external()),regions);
            for(size_t r=first;r<=last;++r)exact[(anchor+r)%k]=Kernel::P(path[r-first].external());
            return exact;
        };
        bool exact_step=false;
        auto step=[&](size_t anchor,size_t j,const Kernel::Polygon &q,std::optional<double> &next) {
            if(q.empty())return false;
            if(method) {
                // The descriptor's closed form proposes the next probe, and
                // its exact rebuild goes to the certificate.
                ++result.closed_form_steps;
                const auto feature=local_descriptor(p,q,anchor,int(2*j+1));
                const auto a=p[anchor][j],e=p[anchor][(j+1)%p[anchor].size()]-a;
                // Only the per-polygon descriptor proposes the next probe (see
                // the rational step); the rebuild also tries the block one.
                auto closed=q;bool built=false,pivoted=false;snap_vertices(p,feature,closed);
                try {built=close_descriptor<double>(p,feature,closed,options.descriptor_pivots,&pivoted);} catch(const std::runtime_error &) {}
                if(built)next=(closed[anchor]-a).dot(e)/e.dot(e);
                if(built&&gap_closes(closed))return true;
                // Without a reflection, the anchor straight through the edge
                // proposes the next probe.
                auto straight=q;double u=0;bool crossed=false;
                if(!built&&options.straight_anchor)crossed=close_straight<double>(p,feature,straight,anchor,j,options.descriptor_pivots,&u);
                if(crossed) {
                    next=u;
                    if(gap_closes(straight))return true;
                }
                if(rebuild(anchor,feature,q))return true;
                if(crossed){auto f=feature;f[anchor]=-1;return fixed_point(anchor,j,f,*next);}
                if(built&&!pivoted)return fixed_point(anchor,j,feature,*next);
                // Nothing closed from the binary64 route: from the exact one,
                // deferred.
                if(!exact_step&&options.recover_arithmetic_failures) {
                    std::vector<long long> key(feature.begin(),feature.end());
                    key.push_back((long long)anchor);key.push_back((long long)j);
                    if(deferred_steps.insert(std::move(key)).second)deferred.push_back({cycle_length(q),anchor,j,false,q});
                }
                return false;
            }
            auto feature=contact_features<double>(p,q);feature[anchor]=int(2*j+1);
            auto closed=q;
            try {
                if(!Kernel::close(p,feature,closed))return false;
            } catch(const std::runtime_error &){return false;}
            const auto a=p[anchor][j],e=p[anchor][(j+1)%p[anchor].size()]-a;
            next=(closed[anchor]-a).dot(e)/e.dot(e);
            std::vector<Vector2> candidate;for(const auto &v:closed)candidate.push_back(v.external());
            return consider(candidate);
        };
        // Step 2's restricted endpoint certificate (endpoint_certificate).
        // The anchored cycle at an end is rebuilt exactly from its
        // descriptor (with pivots), with the anchor and every contact at the
        // anchor's point pinned there (kFixed): a cycle through the regions with the
        // piece [a,b] (binary64 points) as the anchor's region. If it passes
        // the exact certificate of that problem, no anchor on the piece gives
        // a shorter cycle, and the piece is skipped instead of bisected; the
        // global certificate then decides whether it is also the optimum.
        // Only the search order changes: Step 3 is complete.
        auto endpoint=[&](size_t anchor,const Kernel::Polygon &left_end,const Kernel::Polygon &right_end,
                          const Kernel::P &a,const Kernel::P &b) {
            if(!method||!options.endpoint_certificate)return false;
            constexpr int fixed=detail::CycleRefinement<R>::kFixed;
            ConvexRationalPolygons regions=normalized;
            regions[anchor]={Point(a.external()),Point(b.external())};
            for(const Kernel::Polygon *end:{&left_end,&right_end}) {
                const auto &q=*end;
                auto feature=local_descriptor(p,q,anchor,fixed);
                for(size_t i=0;i<q.size();++i)if(q[i]==q[anchor])feature[i]=fixed;
                ConvexRationalPolygon lifted;lifted.reserve(q.size());
                for(const auto &v:q)lifted.emplace_back(v.external());
                snap_vertices(normalized,feature,lifted);
                ++result.endpoint_certificates;
                try {if(!close_descriptor<R>(normalized,feature,lifted,true))continue;}
                catch(const std::runtime_error &) {continue;}
                ++result.certificate_checks;
                if(tpp_convex_verify_cycle_certificate(regions,lifted).status!=ConvexCycleCertificateStatus::Optimal)continue;
                ++result.endpoint_skips;
                ++result.oracle_calls;++result.certificate_checks;
                const auto certificate=prepared?detail::cycle_optimality_certificate(*prepared,lifted):verify(lifted);
                if(certificate.status==ConvexCycleCertificateStatus::Optimal) {
                    std::vector<Vector2> rounded;for(const auto &v:lifted)rounded.push_back(v.external());
                    result.exact_contacts=std::move(lifted);result.exact_certificate=certificate;
                    consider(std::move(rounded));
                    retain_exact_bound(result,certificate,options.lower_bound_cutoff);
                }
                return true;
            }
            return false;
        };
        const auto eligible=detail::eligible_anchor(normalized,options.anchor_choice);
        GeometricRebuild geometric_rebuild;
        search_intersecting_boundaries<double>(p,evaluate,restricted,
            [&](const Kernel::Polygon &q){return options.refine_contacts&&Kernel::run(p,refine_candidate,q);},
            solved,step,result.anchor_polygon,result.diagnostic,method?&result.bisection_probes:nullptr,endpoint,
            eligible,options.anchor_ends_first,options.refine_contacts,
            [&](const Kernel::Polygon &q,double bracket) {
                if(!method)return false;
                std::vector<Vector2> contacts;double scale=1;
                for(const auto &v:q){contacts.push_back(v.external());scale=std::max({scale,std::abs(contacts.back().x),std::abs(contacts.back().y)});}
                ConvexRationalPolygon exact;
                if(!geometric_rebuild(normalized,contacts,std::max(1e-9*scale,2*bracket),exact))return false;
                ++result.descriptor_rebuilds;++result.oracle_calls;++result.certificate_checks;
                const auto certificate=prepared?detail::cycle_optimality_certificate(*prepared,exact):verify(exact);
                if(certificate.status!=ConvexCycleCertificateStatus::Optimal)return false;
                std::vector<Vector2> rounded;for(const auto &v:exact)rounded.push_back(v.external());
                result.exact_contacts=std::move(exact);result.exact_certificate=certificate;
                consider(std::move(rounded));
                retain_exact_bound(result,certificate,options.lower_bound_cutoff);
                return solved();
            });
        if(!solved()&&!deferred.empty()) {
            std::stable_sort(deferred.begin(),deferred.end(),[](const Deferred &a,const Deferred &b){return a.length<b.length;});
            for(const auto &d:deferred) {
                detail::cycle_checkpoint();
                result.anchor_polygon=d.anchor;
                const auto exact=exact_route(d.anchor,d.q);
                if(d.vertex)rebuild(d.anchor,local_descriptor(p,exact,d.anchor,int(2*d.j)),exact);
                else {
                    std::optional<double> next;exact_step=true;
                    step(d.anchor,d.j,exact,next);exact_step=false;
                }
                if(solved())break;
            }
        }
        if(solved()) {
            if(method){result.method_step=2;record_exact_contacts(result);}
            return result;
        }
    } catch(const std::exception &error){result.diagnostic=error.what();}
    if(options.proposal_only) {
        result.status=ConvexCycleStatus::ProposalLimit;
        if(result.contacts.empty())result.certificate.upper_bound=INFINITY;
        return result;
    }
    try {
        if(options.recover_arithmetic_failures) {
            if(!recover_cycle())result.status=ConvexCycleStatus::OracleFailure;
            return result;
        }
    } catch(const std::exception &error){result.status=ConvexCycleStatus::OracleFailure;result.diagnostic=error.what();return result;}
    result.status=result.contacts.empty()?ConvexCycleStatus::OracleFailure:ConvexCycleStatus::FloatingPointLimit;
    return result;
}
} // namespace

namespace {
// Algorithm S4.2 with a tolerance, in binary64 first (Step 2.1, boundary_search_gap). The
// regions are normalized in binary64 with proved signs, as the binary64 stage
// does; the search is Step 2's (the binary64 TPP construction for each
// anchored cycle, closed-form steps, bisection; one boundary when the regions
// are proved pairwise apart, every boundary otherwise); and every candidate's
// bounds are proved in interval arithmetic, each operation rounded to nearest
// and widened outward by one ulp (detail::CycleBounds). The candidates
// are those the exact path would certify (vertex candidates, and closed-form
// steps with the descriptors of DescriptorRebuilds) and the bisection probes
// that shorten the best anchored cycle; the duals of coincident blocks come
// from reachability (cycle_dual_by_reachability). Nothing is rational. True
// with GapClosed when a candidate's proved interval closes the gap; false
// leaves the call to the exact path. The cutoff is not used here.
bool float_first_boundary_search(ConvexCycleDoubleResult &result,const std::vector<std::vector<Vector2>> &input,
        const ConvexCycleDoubleOptions &options) {
    using Kernel=detail::CycleRefinement<double>;
    if(!detail::cycle_interval_environment()||!(options.max_gap>0))return false;
    const size_t k=input.size();
    std::vector<detail::FloatRegion> owned;owned.reserve(k);
    for(const auto &polygon:input) {
        auto region=detail::binary_region(polygon);
        // Points and segments, or undecided signs: the exact path.
        if(!region||region->size()<3)return false;
        owned.push_back(std::move(*region));
    }
    std::vector<const detail::FloatRegion*> regions;std::vector<Vector2> means;Vector2 reference{};
    for(const auto &region:owned){regions.push_back(&region);means.push_back(detail::vertex_mean(region));reference+=means.back()/double(k);}
    if(!reference.is_finite())return false;
    detail::CycleBounds bounds{regions,means,reference,options.max_gap,INFINITY};
    bounds.block_reachability=true;
    std::vector<DPolygon> p;
    for(const auto &region:owned){DPolygon q;for(const auto &v:region)q.emplace_back(v);p.push_back(std::move(q));}
    bool closed=false;
    auto prove=[&](const DPolygon &q) {
        std::vector<Vector2> contacts;contacts.reserve(k);for(const auto &v:q)contacts.push_back(v.external());
        ++result.certificate_checks;
        return closed=bounds.prove_proposal(contacts);
    };
    auto finish=[&](int step) {
        result.contacts=bounds.contacts;
        result.certificate.status=ConvexCycleCertificateStatus::Feasible;
        result.certificate.lower_bound=bounds.lower;result.certificate.upper_bound=bounds.upper;
        result.certificate.optimality_check_skipped=result.certificate.interval_bounds_used=true;
        result.status=ConvexCycleStatus::GapClosed;result.method_step=step;
        return true;
    };
    auto solved=[&]{return closed;};
    const bool width_mode=options.boundary_search_width>0;
    search_instrument.width=width_mode?options.boundary_search_width:0;
    try {
        // Step 1: a common point gives the zero cycle.
        auto joint=p.front();
        for(size_t i=1;i<k&&!joint.empty();++i)joint=Kernel::intersect(std::move(joint),p[i]);
        if(!joint.empty()&&prove(DPolygon(k,joint.front())))return finish(1);
    } catch(const std::exception &) {}
    bool apart=true;
    for(size_t i=0;i<k&&apart;++i)for(size_t j=i+1;j<k&&apart;++j)
        apart=Kernel::separated_toward(p[i],p[j],means[j]-means[i])||Kernel::separated_toward(p[j],p[i],means[i]-means[j]);
    ClosedFormFixedPoint fixed_point;
    // The closed form of the anchored cycle's descriptor, with the anchor
    // reflecting on edge j: its anchor proposes the next probe, and the cycle
    // itself goes to the interval proof.
    auto closed_form=[&](size_t anchor,size_t j,const DPolygon &q,std::optional<double> &next) {
        ++result.closed_form_steps;
        const auto feature=local_descriptor(p,q,anchor,int(2*j+1));
        auto candidate=q;bool built=false;snap_vertices(p,feature,candidate);
        try {built=close_descriptor<double>(p,feature,candidate,options.descriptor_pivots);} catch(const std::runtime_error &) {}
        if(built) {
            const auto a=p[anchor][j],e=p[anchor][(j+1)%p[anchor].size()]-a;
            next=(candidate[anchor]-a).dot(e)/e.dot(e);
            if(prove(candidate))return true;
        }
        // The anchor straight through the edge (see close_straight).
        bool crossed=false;
        if(options.straight_anchor) {
            auto crossing=q;double u=0;
            crossed=close_straight<double>(p,feature,crossing,anchor,j,options.descriptor_pivots,&u);
            if(crossed&&!built)next=u;
            if(crossed&&prove(crossing))return true;
            auto f=feature;auto moved=q;
            if(block_descriptor(p,moved,f)&&close_straight<double>(p,f,moved,anchor,j,options.descriptor_pivots)&&prove(moved))return true;
        }
        // As the exact rebuild does (DescriptorRebuilds): the block
        // descriptor, then the anchor's own local feature, which differs when
        // an optimal cycle passes straight through the anchor polygon.
        auto attempt=[&](DPolygon c,const std::vector<int> &f) {
            snap_vertices(p,f,c);bool ok=false;
            try {ok=close_descriptor<double>(p,f,c,options.descriptor_pivots);} catch(const std::runtime_error &) {}
            return ok&&prove(c);
        };
        auto blocks=feature;auto moved=q;
        if(block_descriptor(p,moved,blocks)&&attempt(std::move(moved),blocks))return true;
        const auto own=local_descriptor(p,q,anchor,kLocal);
        if(own[anchor]!=feature[anchor]){auto f=feature;f[anchor]=own[anchor];if(attempt(q,f))return true;}
        // Unlike Step 2 of the exact path, a pivoted closed form's fixed point
        // also ends the piece here: an open search hands over to the exact
        // path, and ending early is what keeps the tolerant mode fast.
        if(!built&&crossed){auto f=feature;f[anchor]=-1;return fixed_point(anchor,j,f,*next);}
        return built&&fixed_point(anchor,j,feature,*next);
    };
    // The anchored cycle at x by the binary64 TPP construction, with the
    // polygons that contain x skipped; at a vertex where F does not decrease
    // along either edge (or that lies in another polygon) it goes to the proof.
    // Elsewhere, at a bisection probe or at a crossing with another polygon's
    // boundary, so does every cycle that shortens the best anchored one: a
    // minimum at a kink of F, which the closed-form steps never land on, then
    // ends the search once the gap closes.
    double best_anchored=INFINITY;
    // Algorithm 3.1 with a tolerance (width_mode): the shortest anchored cycle
    // of every kind, returned in Step 4 when no candidate passes the test.
    double best_length=INFINITY;DPolygon best_cycle;
    auto remember=[&](const DPolygon &q) {
        if(!width_mode)return;
        double length=0;
        for(size_t i=0;i<k;++i)length+=(q[(i+1)%k].external()-q[i].external()).length();
        if(length<best_length){best_length=length;best_cycle=q;}
    };
    auto anchored=[&](size_t anchor,const ConvexArithmeticPoint<double> &x) {
        detail::cycle_checkpoint();
        ++result.anchored_solves;
        size_t first=1,last=k-1;
        while(first<=last&&Kernel::inside(x,p[(anchor+first)%k]))++first;
        while(last>=first&&Kernel::inside(x,p[(anchor+last)%k]))--last;
        DPolygon q(k,x);
        if(first<=last) {
            std::vector<std::vector<Vector2>> remaining;
            for(size_t r=first;r<=last;++r)remaining.push_back(owned[(anchor+r)%k]);
            const auto chain=detail::double_candidate_chain(x.external(),x.external(),remaining);
            if(chain.size()!=remaining.size()+2)throw std::runtime_error("Incomplete binary64 anchored chain");
            for(size_t r=first;r<=last;++r)q[(anchor+r)%k]=ConvexArithmeticPoint<double>(chain[r-first+1]);
        }
        if(const auto j=vertex_at(p[anchor],x)) {
            bool candidate=false;
            for(size_t i=0;i<k&&!candidate;++i)candidate=i!=anchor&&Kernel::inside(x,p[i]);
            if(!candidate) {
                const auto &a=p[anchor];const size_t m=a.size();
                int forward=0,backward=0;
                try {
                    forward=support_sign(q,anchor,a[(*j+1)%m]-a[*j]);
                    backward=support_sign(q,anchor,a[*j]-a[(*j+m-1)%m]);
                } catch(const std::runtime_error &) {forward=backward=0;}
                candidate=forward>=0&&backward<=0;
            }
            if(candidate)prove(q);
            remember(q);
            return q;
        }
        remember(q);
        double length=0;
        for(size_t i=0;i<k;++i)length+=(q[(i+1)%k].external()-q[i].external()).length();
        if(length<best_anchored){best_anchored=length;prove(q);}
        return q;
    };
    try {
        if(apart) {
            // Pairwise apart: one boundary, the polygon with fewest vertices.
            result.anchor_polygon=size_t(std::min_element(p.begin(),p.end(),
                [](const auto &a,const auto &b){return a.size()<b.size();})-p.begin());
            const size_t anchor=result.anchor_polygon;
            search_cycle<double>(p,anchor,[&](const ConvexArithmeticPoint<double> &x){return anchored(anchor,x);},solved,
                &result.diagnostic,&result.bisection_probes,
                [&](size_t j,const DPolygon &q,std::optional<double> &next){return closed_form(anchor,j,q,next);});
        } else {
            // The eligible polygon, decided exactly on the binary64 regions.
            std::optional<size_t> only;
            if(options.anchor_choice!=ConvexCycleAnchorChoice::EveryBoundary) {
                std::vector<std::vector<Vector2>> binary;
                for(const auto &q:p){auto &r=binary.emplace_back();for(const auto &v:q)r.push_back(v.external());}
                only=detail::eligible_anchor(binary,options.anchor_choice);
            }
            search_intersecting_boundaries<double>(p,anchored,[](size_t,const DPolygon &,const auto &,const auto &){return false;},
                [](const DPolygon &){return false;},solved,closed_form,result.anchor_polygon,result.diagnostic,&result.bisection_probes,
                nullptr,only,options.anchor_ends_first,false);
        }
    } catch(const detail::CycleInterrupted &) {throw;}
    catch(const std::exception &error){result.diagnostic=error.what();}
    search_instrument.width=0;
    if(closed)return finish(2);
    if(width_mode&&!best_cycle.empty()) {
        result.contacts.clear();for(const auto &v:best_cycle)result.contacts.push_back(v.external());
        result.certificate.status=ConvexCycleCertificateStatus::Feasible;
        result.certificate.lower_bound=NAN;result.certificate.upper_bound=best_length;
        result.status=ConvexCycleStatus::ToleranceReached;result.method_step=4;
        return true;
    }
    return false;
}
} // namespace

ConvexCycleProposalResult tpp_convex_certify_cycle_proposal(const std::vector<std::vector<Vector2>> &input,
        const std::vector<Vector2> &contacts) {
    ConvexCycleProposalResult result;
    if(input.size()<2||contacts.size()!=input.size()||
       !std::all_of(contacts.begin(),contacts.end(),[](const Vector2 &v){return v.is_finite();})) {
        result.status=ConvexCycleStatus::InvalidInput;return result;
    }
    ConvexRationalPolygons normalized;std::vector<std::vector<Vector2>> binary;
    try {detail::prepare_cycle_polygons(input,normalized,false,&binary);}
    catch(const std::invalid_argument &error) {
        result.status=ConvexCycleStatus::InvalidInput;result.diagnostic=error.what();return result;
    }
    std::vector<DPolygon> p;
    for(const auto &polygon:binary){auto &q=p.emplace_back();for(const auto &v:polygon)q.emplace_back(v);}
    DPolygon q;for(const auto &v:contacts)q.emplace_back(v);
    const ConvexCycleCertificateGeometry prepared(normalized);
    const auto feature=local_descriptor(p,q,0,kLocal);
    DescriptorRebuilds rebuilds;rebuilds.pivots=true;rebuilds.straight=true;
    auto verify=[&](const ConvexRationalPolygon &c){return detail::cycle_optimality_certificate(prepared,c);};
    try {
        for(std::size_t anchor=0;anchor<p.size();++anchor) {
            ConvexRationalPolygon exact;ConvexCycleCertificateResult certificate;
            if(rebuilds(normalized,anchor,feature,feature[anchor],q,verify,result.rebuilds,exact,certificate)) {
                result.status=ConvexCycleStatus::Optimal;result.exact_contacts=std::move(exact);result.certificate=certificate;
                return result;
            }
        }
    } catch(const std::exception &error){result.diagnostic=error.what();}
    if(result.diagnostic.empty())result.diagnostic="No rebuilt descriptor passed the exact certificate";
    return result;
}

ConvexCycleDoubleResult tpp_convex_solve_cycle_double(const std::vector<std::vector<Vector2>> &input,
        const ConvexCycleDoubleOptions &options) {
    ConvexCycleDoubleResult result;
    const InstrumentScope instrument(options);
    return instrument.finish(detail::run_cycle_execution(result,options,[&]() -> ConvexCycleDoubleResult {
    if(input.size()<2)return result;
    if(std::isnan(options.lower_bound_cutoff)||std::isnan(options.max_gap)||
       (!options.initial_contacts.empty()&&options.initial_contacts.size()!=input.size())||
       !std::all_of(options.initial_contacts.begin(),options.initial_contacts.end(),[](auto q){return q.is_finite();}))return result;
    // Binary64 stage: no rational preparation, no exact KKT and no recovery
    // when its proved interval closes the requested gap or reaches the cutoff.
    double float_lower=0;
    const bool boundary_gap=options.boundary_search_gap&&!options.refine_contacts&&options.recover_arithmetic_failures;
    if(options.max_gap>0&&boundary_gap) {
        // Algorithm S4.2 in binary64 first (Step 2.1); the exact path below only when it
        // ends open, keeping the work counted.
        ConvexCycleDoubleResult fast;
        if(float_first_boundary_search(fast,input,options))return fast;
        result.anchored_solves+=fast.anchored_solves;result.bisection_probes+=fast.bisection_probes;
        result.closed_form_steps+=fast.closed_form_steps;result.certificate_checks+=fast.certificate_checks;
    }
    if(options.max_gap>0&&!boundary_gap) {
        ConvexCycleFloatOptions stage_options;
        stage_options.cutoff=options.lower_bound_cutoff;stage_options.max_gap=options.max_gap;
        stage_options.polish=options.float_polish;stage_options.workspace=options.workspace;
        if(options.region_ids.size()==input.size())stage_options.region_ids=&options.region_ids;
        if(!options.initial_contacts.empty())stage_options.initial_contacts=&options.initial_contacts;
        if(!options.initial_features.empty())stage_options.initial_features=&options.initial_features;
        const auto stage=tpp_convex_solve_cycle_float_certified(input,stage_options);
        result.float_candidates=stage.candidates;result.float_polish_attempted=stage.polish_attempted;
        result.float_newton_iterations=stage.newton_iterations;result.float_barrier_levels=stage.barrier_levels;
        const bool closed=stage.status==ConvexFloatOracleStatus::GapClosed||stage.status==ConvexFloatOracleStatus::CutoffReached;
        if(closed||stage.interrupted) {
            result.contacts=stage.contacts;
            result.certificate.status=ConvexCycleCertificateStatus::Feasible;
            result.certificate.lower_bound=stage.lower_bound;
            result.certificate.upper_bound=stage.upper_bound;
            result.certificate.optimality_check_skipped=result.certificate.interval_bounds_used=true;
        }
        if(closed) {
            result.float_interval_closed=stage.construction_closed;result.float_polish_closed=stage.polish_closed;
            result.status=stage.lower_bound>=options.lower_bound_cutoff?ConvexCycleStatus::CertifiedBound:ConvexCycleStatus::GapClosed;
            if(options.retain_active_features)result.active_features=stage.active_features;
            return result;
        }
        if(stage.interrupted)throw detail::CycleInterrupted{};
        if(stage.status==ConvexFloatOracleStatus::Open)float_lower=stage.lower_bound;
    }
    try {
        auto out=solve_cycle_double_exact(result,input,options);
        // A proved bound of the same constraints; it never promotes Optimal.
        if(float_lower>out.certificate.lower_bound&&out.status!=ConvexCycleStatus::Optimal) {
            out.certificate.lower_bound=float_lower;
            if(out.status==ConvexCycleStatus::FloatingPointLimit&&float_lower>=options.lower_bound_cutoff)
                out.status=ConvexCycleStatus::CertifiedBound;
        }
        return out;
    } catch(const detail::CycleInterrupted &) {
        result.certificate.lower_bound=std::max(result.certificate.lower_bound,float_lower);
        throw;
    }
    }));
}
} // namespace tpp
