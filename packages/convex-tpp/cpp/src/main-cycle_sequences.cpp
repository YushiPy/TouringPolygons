// Fixed-order convex cycles through random sequences of regions: the
// boundary-anchor method of paper 1 (Algorithm S4.2 of its supplement:
// refine_contacts=false, gap zero, no polish) against Gurobi's SOCP. Section 4
// of paper 1; run it
// through `benchmarks/tpp.py paper1-cycles`.
//
// usage: tpp-convex-cycle-sequences INPUT.json REPETITIONS SECONDS [CONFIG [ANCHOR[,ANCHOR...]]]
// ANCHOR: which boundaries Algorithm 3.1 (Step 1) searches when the polygons are not
// pairwise disjoint: eligible (default; the eligible polygon with fewest
// vertices, Lemma 3.1, and every boundary when none is) or every, with
// "-peredge" (edge by edge: ends, then bisection, the earlier order) and
// "-reflect" (the closed-form step without the straight anchor), in this order.
// Experiments of paper 1 (Sections 4.2 and 4.3), suffixes in any order after these:
// "-nocuts" (no subgradient cuts: every piece is searched), "-noclosed" (no
// closed-form steps: bisection alone) and "-rational" (the whole method in
// rational arithmetic, tpp_convex_solve_cycle, instead of binary64 first).
// The construction of the anchored TPPs (note of 09/12), a suffix after the
// others: "-eager" (every cone first, Dror et al.'s order), "-tanjiang" (Tan
// and Jiang's scans on every TPP) or "-tjint" (ours on pairwise disjoint
// polygons and Tan and Jiang's on the others); without one, ours.
// CONFIG "solo" is "exact" without Gurobi and its certification;
// "solo-tolerant" is "tolerant" without Gurobi; "solo-width" is Algorithm
// 3.1 with the tolerance eps of Corollary 3.5, without Gurobi (Section 4.4
// of the 08/12 draft; the submitted paper does not report it): the tolerant gap (1e-6 times the perimeter through the vertex
// means) is the width eps of the bisection (boundary_search_width), and the
// tour optimality test is the proved gap at 1e-6 of it (rounding level);
// without a passing tour it returns the shortest anchored cycle unproved;
// "uncertified" is "exact" without the certification of Gurobi's points
// (the scalability runs of the 08/12 draft, where only the two solvers' times
// were compared; the submitted paper has no such section).
// "scaled" is "uncertified" on the instance multiplied by the power of two
// 2^-p, with p the smallest integer such that every |coordinate| <= 2^p, so
// that every coordinate lies in [-1, 1] and the scaling is exact in binary64
// (note of 09/12 on Section 4.4, the comparison with Gurobi: are Gurobi's absolute tolerances the reason
// why "below" and "outside" are 0% on the rings?). Its lines carry "scale".
// Every exact run of ours also reports, untimed, how degenerate its optimal
// tour is: "vertex_contacts", the visit points equal to a vertex of their
// polygon, and "coincident_contacts", the visit points equal to another
// visit point of the tour (exact comparisons).
// "vertices" and "vertices-nopass" are older names of "eligible".
// CONFIG: exact (default; gap zero, as in paper 1); tolerant (Algorithm S4.2
// with a gap of 1e-6 times the perimeter of the cycle through the polygons'
// vertex means, Gurobi's default scale, as the tolerant run of
// tpp-convex-path-benchmark: boundary_search_gap, so Algorithm S4.2 runs in
// binary64 first (Step 2.1), on regions normalized in binary64, and returns at
// the first candidate whose bounds, proved in interval arithmetic (each
// operation rounded to nearest and widened outward by one ulp), close the gap; the
// exact path only when it ends open); oracle
// (the same gap given to the branch and bound's binary64 stage, whose
// proposals come from the coordinate-descent sweeps, before Algorithm S4.2).
// INPUT.json: {"instances": [{"name": ..., "polygons": [[[x, y], ...], ...]}]}
// One JSON line per instance and repetition. Within a repetition the two
// solvers run in a rotating order. The calls of either one shorter than 0.05 s
// are repeated back to back: "seconds" (Gurobi: "total") is the first call and
// "mean" the average of the block that follows it. SECONDS caps each of our calls (Interrupted, status 6).
// Gurobi: the model with unit normals, default parameters and one thread,
// built at every call, as in tpp-convex-vertex-scaling. Its memory is capped at
// three quarters of the machine's (status 17, MEM_LIMIT, past it), so that an
// instance too large for Gurobi is reported instead of killed by the system.
// The work runs on a thread with a 1 GiB stack: the directional maps of
// intersecting polygons recurse once per polygon (about 1 KB of stack per
// level), and 16384 polygons overflow the 8 MB of the main thread. The stack
// is reserved, not committed: pages are used only when touched.
#include "solvers/gmp_pool.h"
#include "tpp_convex.h"
#include "tpp/convex/rational.h"
#if TPP_ENABLE_GUROBI
#include <gurobi_c++.h>
#endif
#include <pthread.h>
#include <unistd.h>
#include <boost/property_tree/json_parser.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>

namespace {
using Polygons=std::vector<std::vector<Vector2>>;
using Clock=std::chrono::steady_clock;
double since(Clock::time_point began){return std::chrono::duration<double>(Clock::now()-began).count();}
void json(std::ostream &out,double value){if(std::isfinite(value))out<<value;else out<<"null";}

struct GurobiRun{int status=0;double objective=std::numeric_limits<double>::quiet_NaN(),build=0,optimize=0,total=0;std::vector<Vector2> points;double mean=0,mean_build=0,mean_optimize=0;size_t calls=0;};

// Gurobi's visit points against their polygons (paper 1, Section 4.4, note of
// 08/12): each binary64 point is tested in rational arithmetic, exactly, and
// for each point outside its polygon the distance to the polygon is computed
// in binary64 (a magnitude, not a proof). Untimed.
struct Feasibility{size_t outside=0;double max_distance=0;};
Feasibility feasibility(const Polygons &p,const std::vector<Vector2> &points) {
    using R=tpp::ConvexRational;Feasibility out;
    if(points.size()!=p.size())return out;
    for(size_t i=0;i<p.size();++i) {
        const auto &poly=p[i];const auto q=points[i];const size_t m=poly.size();
        auto cross=[&](Vector2 a,Vector2 b,Vector2 c){return (R(b.x)-R(a.x))*(R(c.y)-R(a.y))-(R(b.y)-R(a.y))*(R(c.x)-R(a.x));};
        bool inside=true;
        if(m==1)inside=poly[0].x==q.x&&poly[0].y==q.y;
        else {
            R area=0;for(size_t j=0;j<m;++j)area+=R(poly[j].x)*R(poly[(j+1)%m].y)-R(poly[(j+1)%m].x)*R(poly[j].y);
            const int orientation=area>0?1:(area<0?-1:0);
            if(orientation==0) {
                // Degenerate (a segment): inside if collinear with and between two vertices.
                inside=false;
                for(size_t j=0;j<m&&!inside;++j)for(size_t l=j+1;l<m&&!inside;++l) {
                    const auto a=poly[j],b=poly[l];
                    if(cross(a,b,q)!=0)continue;
                    const R t=(R(q.x)-R(a.x))*(R(b.x)-R(a.x))+(R(q.y)-R(a.y))*(R(b.y)-R(a.y));
                    const R len=(R(b.x)-R(a.x))*(R(b.x)-R(a.x))+(R(b.y)-R(a.y))*(R(b.y)-R(a.y));
                    inside=t>=0&&t<=len;
                }
            } else
                for(size_t j=0;j<m&&inside;++j)if(orientation*cross(poly[j],poly[(j+1)%m],q)<0)inside=false;
        }
        if(inside)continue;
        ++out.outside;
        double best=std::numeric_limits<double>::infinity();
        for(size_t j=0;j<m;++j) {
            const auto a=poly[j],b=poly[(j+1)%m],d=b-a,w=q-a;
            const double len=d.dot(d);
            const double t=len>0?std::clamp(w.dot(d)/len,0.0,1.0):0.0;
            const auto e=q-(a+d*t);best=std::min(best,std::sqrt(e.dot(e)));
        }
        out.max_distance=std::max(out.max_distance,best);
    }
    return out;
}
#if TPP_ENABLE_GUROBI
GurobiRun gurobi(const Polygons &p,GRBEnv &env,double seconds=std::numeric_limits<double>::infinity()) {
    GurobiRun run;const auto began=Clock::now();
    GRBModel model(env);model.set(GRB_IntParam_Threads,1);
    model.set(GRB_DoubleParam_MemLimit,0.75*double(sysconf(_SC_PHYS_PAGES))*double(sysconf(_SC_PAGESIZE))/1e9);
    // The same cap as our calls (the scalability runs of the 08/12 draft): status 9 (TIME_LIMIT) past it.
    if(std::isfinite(seconds))model.set(GRB_DoubleParam_TimeLimit,seconds);
    try {
    const size_t k=p.size();std::vector<std::array<GRBVar,2>> q(k);
    for(size_t i=0;i<k;++i) {
        q[i]={model.addVar(-GRB_INFINITY,GRB_INFINITY,0,GRB_CONTINUOUS),model.addVar(-GRB_INFINITY,GRB_INFINITY,0,GRB_CONTINUOUS)};
        for(size_t j=0;j<p[i].size();++j) {
            // Unit normals: Gurobi's feasibility tolerance is then a distance.
            const auto a=p[i][j],d=p[i][(j+1)%p[i].size()]-a;
            const double length=std::sqrt(d.dot(d));
            if(!(length>0))continue;
            const auto e=d*(1/length);
            model.addConstr(e.y*q[i][0]-e.x*q[i][1]<=e.y*a.x-e.x*a.y);
        }
    }
    GRBLinExpr objective=0;
    for(size_t i=0;i<k;++i) {
        GRBVar d[2]={model.addVar(-GRB_INFINITY,GRB_INFINITY,0,GRB_CONTINUOUS),model.addVar(-GRB_INFINITY,GRB_INFINITY,0,GRB_CONTINUOUS)};
        for(int j=0;j<2;++j)model.addConstr(d[j]==q[(i+1)%k][j]-q[i][j]);
        const auto length=model.addVar(0,GRB_INFINITY,0,GRB_CONTINUOUS);
        model.addGenConstrNorm(length,d,2,2.0);objective+=length;
    }
    model.setObjective(objective,GRB_MINIMIZE);
    // Gurobi applies model changes lazily, at update() or optimize(): update()
    // here keeps that work in build, so optimize is the solve alone. total
    // still runs from the model's creation to the end of optimize().
    model.update();
    run.build=since(began);
    const auto optimizing=Clock::now();model.optimize();run.optimize=since(optimizing);
    run.status=model.get(GRB_IntAttr_Status);
    if(model.get(GRB_IntAttr_SolCount))run.objective=model.get(GRB_DoubleAttr_ObjVal);
    run.total=since(began);
    if(model.get(GRB_IntAttr_SolCount))
        for(size_t i=0;i<k;++i)run.points.push_back({q[i][0].get(GRB_DoubleAttr_X),q[i][1].get(GRB_DoubleAttr_X)});
    } catch(const GRBException &e) {
        if(e.getErrorCode()!=GRB_ERROR_OUT_OF_MEMORY)throw;
        run=GurobiRun{};run.status=GRB_MEM_LIMIT;run.total=since(began);
    }
    return run;
}
// The rule of ours: a first call under 0.05 s is repeated until the additional
// calls take 0.05 s in total, and their means are the times of the run. Every
// call builds the model again. The solution is that of the first call.
GurobiRun gurobi_repeated(const Polygons &p,GRBEnv &env,double seconds) {
    GurobiRun run=gurobi(p,env,seconds);
    run.mean=run.total;run.mean_build=run.build;run.mean_optimize=run.optimize;
    if(run.total<0.05&&run.status!=GRB_MEM_LIMIT) {
        double total=0,build=0,optimize=0;
        do{const auto again=gurobi(p,env,seconds);total+=again.total;build+=again.build;optimize+=again.optimize;++run.calls;}while(total<0.05);
        run.mean=total/double(run.calls);run.mean_build=build/double(run.calls);run.mean_optimize=optimize/double(run.calls);
    }
    return run;
}
#else
// Built without Gurobi: only the configurations without it (solo, solo-tolerant,
// solo-width) run, which is all that the steps components, components-large,
// arithmetic and cycles-constructions of paper 1 need.
struct GRBEnv{};
GurobiRun gurobi_repeated(const Polygons &,GRBEnv &,double=0){throw std::logic_error("built without Gurobi");}
#endif

// Gurobi with certification (paper 1, Section 4): Gurobi's visit points, rebuilt
// from their descriptor in rational arithmetic and certified exactly
// (tpp_convex_certify_cycle_proposal). Only the certification is timed here;
// the baseline's time is Gurobi's plus this one.
struct CertifiedRun{tpp::ConvexCycleProposalResult result;double seconds=0,mean=0;size_t calls=0;bool ran=false;};
CertifiedRun certify(const Polygons &p,const std::vector<Vector2> &points) {
    CertifiedRun run;if(points.size()!=p.size())return run;
    run.ran=true;auto began=Clock::now();
    run.result=tpp::tpp_convex_certify_cycle_proposal(p,points);
    run.seconds=since(began);
    if(run.seconds<0.05) {
        began=Clock::now();
        do{tpp::tpp_convex_certify_cycle_proposal(p,points);++run.calls;}while(since(began)<0.05);
        run.mean=since(began)/double(run.calls);
    } else run.mean=run.seconds;
    return run;
}

struct OursRun{tpp::ConvexCycleDoubleResult result;std::optional<tpp::ConvexCycleResult> rational;double seconds=0,mean=0;size_t calls=0;};
struct Anchor{tpp::ConvexCycleAnchorChoice choice=tpp::ConvexCycleAnchorChoice::FewestVertices;bool straight=true,ends_first=true,cuts=true,closed=true,rational=false;int order=0;
    tpp::ConvexHybridConstruction construction=tpp::ConvexHybridConstruction::Lazy;};
Anchor anchor_rule(const std::string &name) {
    Anchor a;std::string base=name;
    for(auto [suffix,construction]:{std::pair{std::string("-eager"),tpp::ConvexHybridConstruction::Eager},
            std::pair{std::string("-tanjiang"),tpp::ConvexHybridConstruction::TanJiang},
            std::pair{std::string("-tjint"),tpp::ConvexHybridConstruction::TanJiangIntersecting}})
        if(base.ends_with(suffix)){a.construction=construction;base.resize(base.size()-suffix.size());break;}
    for(bool more=true;more;) {
        more=false;
        for(auto [suffix,flag]:{std::pair{std::string("-nocuts"),&a.cuts},std::pair{std::string("-noclosed"),&a.closed}})
            if(base.ends_with(suffix)){*flag=false;base.resize(base.size()-suffix.size());more=true;}
        for(auto [suffix,value]:{std::pair{std::string("-bends"),1},std::pair{std::string("-lazy"),2},std::pair{std::string("-value"),3},std::pair{std::string("-turns"),4},std::pair{std::string("-geometry"),5},std::pair{std::string("-rebuild"),6}})
            if(base.ends_with(suffix)){a.order=value;base.resize(base.size()-suffix.size());more=true;}
        if(base.ends_with("-rational")){a.rational=true;base.resize(base.size()-9);more=true;}
    }
    if(base.ends_with("-reflect")){a.straight=false;base.resize(base.size()-8);}
    if(base.ends_with("-peredge")){a.ends_first=false;base.resize(base.size()-8);}
    if(base=="every")a.choice=tpp::ConvexCycleAnchorChoice::EveryBoundary;
    else if(base=="eligible"||base=="vertices"||base=="vertices-nopass")a.choice=tpp::ConvexCycleAnchorChoice::FewestVertices;
    else throw std::invalid_argument("unknown anchor rule "+name);
    return a;
}

OursRun ours_rational(const Polygons &p,double seconds,const Anchor &anchor) {
    tpp::ConvexCycleOptions options;
    options.anchor_choice=anchor.choice;options.straight_anchor=anchor.straight;options.anchor_ends_first=anchor.ends_first;
    options.refine_contacts=false;options.max_seconds=seconds;
    options.subgradient_cuts=anchor.cuts;options.closed_form_steps=anchor.closed;options.boundary_order=anchor.order;
    options.tpp_construction=anchor.construction;
    OursRun run;
    auto began=Clock::now();
    run.rational=tpp::tpp_convex_solve_cycle(p,options);
    run.seconds=since(began);
    if(run.seconds<0.05) {
        began=Clock::now();
        do{tpp::tpp_convex_solve_cycle(p,options);++run.calls;}while(since(began)<0.05);
        run.mean=since(began)/double(run.calls);
    } else run.mean=run.seconds;
    return run;
}

OursRun ours(const Polygons &p,double seconds,double gap,bool boundary_search,const Anchor &anchor,bool width=false) {
    if(anchor.rational)return ours_rational(p,seconds,anchor);
    // The paper's method (tpp_convex_cycle_paper_options), with the variations
    // that the configurations and anchor rules ask for. The gap is set apart
    // from boundary_search: the oracle configuration has a gap without it.
    tpp::ConvexCycleDoubleOptions options=tpp::tpp_convex_cycle_paper_options();
    options.subgradient_cuts=anchor.cuts;options.closed_form_steps=anchor.closed;options.boundary_order=anchor.order;
    options.tpp_construction=anchor.construction;
    options.anchor_choice=anchor.choice;options.straight_anchor=anchor.straight;options.anchor_ends_first=anchor.ends_first;
    options.max_gap=gap;options.max_seconds=seconds;
    if(boundary_search)options.boundary_search_gap=true;
    if(width){options.boundary_search_gap=true;options.boundary_search_width=gap;options.max_gap=1e-6*gap;}
    OursRun run;
    auto began=Clock::now();
    run.result=tpp::tpp_convex_solve_cycle_double(p,options);
    run.seconds=since(began);
    if(run.seconds<0.05) {
        began=Clock::now();
        do{tpp::tpp_convex_solve_cycle_double(p,options);++run.calls;}while(since(began)<0.05);
        run.mean=since(began)/double(run.calls);
    } else run.mean=run.seconds;
    return run;
}

// The degeneracy of an exact optimal tour (note of 09/12): visit points at a
// vertex of their polygon and visit points shared with another polygon.
void print_degeneracy(const Polygons &p,const tpp::ConvexRationalPolygon &contacts) {
    if(contacts.size()!=p.size())return;
    using R=tpp::ConvexRational;
    size_t at_vertex=0,coincident=0;
    for(size_t i=0;i<p.size();++i) {
        for(const auto &v:p[i])if(contacts[i].x==R(v.x)&&contacts[i].y==R(v.y)){++at_vertex;break;}
        for(size_t j=0;j<p.size();++j)if(j!=i&&contacts[i].x==contacts[j].x&&contacts[i].y==contacts[j].y){++coincident;break;}
    }
    std::cout<<",\"vertex_contacts\":"<<at_vertex<<",\"coincident_contacts\":"<<coincident;
}
void print_pieces(const auto &r) {
    std::cout<<",\"pieces\":"<<r.pieces<<",\"pieces_cut\":"<<r.pieces_cut<<",\"piece_ends\":"<<r.piece_ends
        <<",\"piece_ends_evaluated\":"<<r.piece_ends_evaluated<<",\"pieces_searched\":"<<r.pieces_searched;
}
void print(const OursRun &run,const Polygons &p) {
    if(run.rational) {
        const auto &r=*run.rational;
        std::cout<<",\"ours\":{\"seconds\":"<<run.seconds<<",\"mean\":"<<run.mean<<",\"calls\":"<<run.calls
            <<",\"status\":"<<int(r.status)<<",\"step\":3,\"exact\":"<<(r.status==tpp::ConvexCycleStatus::Optimal?"true":"false")
            <<",\"rational_only\":true,\"lower\":";json(std::cout,r.certificate.lower_bound);
        std::cout<<",\"upper\":";json(std::cout,r.certificate.upper_bound);
        std::cout<<",\"anchor\":"<<r.anchor_polygon<<",\"anchored\":"<<r.anchored_solves<<",\"probes\":"<<r.bisection_probes
            <<",\"closed_form\":"<<r.closed_form_steps<<",\"certificate_checks\":"<<r.certificate_checks;
        print_pieces(r);
        if(r.status==tpp::ConvexCycleStatus::Optimal)print_degeneracy(p,r.contacts);
        std::cout<<",\"construction\":"<<r.timings.construction_seconds<<",\"certification\":"<<r.timings.certification_seconds<<"}";
        return;
    }
    const auto &r=run.result;
    std::cout<<",\"ours\":{\"seconds\":"<<run.seconds<<",\"mean\":"<<run.mean<<",\"calls\":"<<run.calls
        <<",\"status\":"<<int(r.status)<<",\"step\":"<<r.method_step<<",\"exact\":"<<(r.exact_contacts.empty()?"false":"true")
        <<",\"lower\":";json(std::cout,r.certificate.lower_bound);
    std::cout<<",\"upper\":";json(std::cout,r.certificate.upper_bound);
    std::cout<<",\"exact_lower\":";json(std::cout,r.exact_contacts.empty()?NAN:r.exact_certificate.lower_bound);
    std::cout<<",\"exact_upper\":";json(std::cout,r.exact_contacts.empty()?NAN:r.exact_certificate.upper_bound);
    std::cout<<",\"anchor\":"<<r.anchor_polygon<<",\"anchored\":"<<r.anchored_solves<<",\"probes\":"<<r.bisection_probes
        <<",\"closed_form\":"<<r.closed_form_steps<<",\"rebuilds\":"<<r.descriptor_rebuilds
        <<",\"endpoint_certificates\":"<<r.endpoint_certificates<<",\"endpoint_skips\":"<<r.endpoint_skips
        <<",\"rational_anchor_recoveries\":"<<r.rational_anchor_recoveries<<",\"rational_cycle_recoveries\":"<<r.rational_cycle_recoveries
        <<",\"rational_anchored\":"<<r.rational_anchored_solves<<",\"rational_probes\":"<<r.rational_bisection_probes
        <<",\"rational_closed_form\":"<<r.rational_closed_form_steps<<",\"certificate_checks\":"<<r.certificate_checks
        <<",\"construction\":"<<r.timings.construction_seconds<<",\"certification\":"<<r.timings.certification_seconds
        <<",\"recovery\":"<<r.timings.rational_recovery_seconds;
    print_pieces(r);
    if(!r.exact_contacts.empty())print_degeneracy(p,r.exact_contacts);
    std::cout<<"}";
}
}

int run(int argc,char **argv) {
    try {
        if(argc<4||argc>6)throw std::invalid_argument("usage: tpp-convex-cycle-sequences INPUT.json REPETITIONS SECONDS [exact|uncertified|scaled|tolerant|oracle|solo|solo-tolerant|solo-width [ANCHOR]]");
        const std::string config=argc>=5?argv[4]:"exact";
        // ANCHOR may list several rules, separated by commas: each repetition
        // runs all of them and Gurobi in a rotating order, one line per rule.
        std::vector<std::string> anchor_names;
        {
            std::string list=argc==6?argv[5]:"eligible";size_t start=0;
            for(size_t comma;(comma=list.find(',',start))!=std::string::npos;start=comma+1)anchor_names.push_back(list.substr(start,comma-start));
            anchor_names.push_back(list.substr(start));
        }
        std::vector<Anchor> anchors;for(const auto &n:anchor_names)anchors.push_back(anchor_rule(n));
        const bool with_gurobi=config!="solo"&&config!="solo-tolerant"&&config!="solo-width";
        const bool tolerant=config=="tolerant"||config=="solo-tolerant";
        if(config!="exact"&&config!="uncertified"&&config!="scaled"&&config!="tolerant"&&config!="oracle"&&config!="solo"&&config!="solo-tolerant"&&config!="solo-width")throw std::invalid_argument("unknown configuration "+config);
        const int repeats=std::stoi(argv[2]);if(repeats<1)throw std::invalid_argument("Positive repetition count required");
        const double seconds=std::stod(argv[3]);
        // The instances are read first and the parsed JSON released: its tree
        // takes several times the memory of the polygons (gigabytes for 2^23 points).
        std::vector<std::pair<std::string,Polygons>> instances;std::vector<int> scales;
        {
            boost::property_tree::ptree input;read_json(argv[1],input);
            for(const auto &[key,item]:input.get_child("instances")) {
                Polygons p;
                for(const auto &[key2,polygon]:item.get_child("polygons")) {
                    std::vector<Vector2> region;
                    for(const auto &[key3,point]:polygon){auto it=point.begin();const double x=it++->second.get_value<double>();region.push_back({x,it->second.get_value<double>()});}
                    p.push_back(std::move(region));
                }
                if(config=="scaled") {
                    double largest=0;
                    for(const auto &region:p)for(auto v:region)largest=std::max({largest,std::abs(v.x),std::abs(v.y)});
                    // The smallest p with largest <= 2^p: largest = f 2^e, f in [1/2, 1).
                    int power=0;
                    if(largest>0){const double f=std::frexp(largest,&power);if(f==0.5)--power;}
                    for(auto &region:p)for(auto &v:region)v={std::ldexp(v.x,-power),std::ldexp(v.y,-power)};
                    scales.push_back(power);
                }
                instances.emplace_back(item.get<std::string>("name"),std::move(p));
            }
        }
#if TPP_ENABLE_GUROBI
        GRBEnv env(true);env.set(GRB_IntParam_OutputFlag,0);env.start();
#else
        if(with_gurobi)throw std::invalid_argument("built without Gurobi: only the configurations solo, solo-tolerant and solo-width run");
        GRBEnv env;
#endif
        std::cout<<std::setprecision(17);
        // First touch of Gurobi's environment, once per process, on the cycle
        // through the first three polygons: the whole instance would cost as
        // much as the measured call (minutes for the largest instances of the 08/12 scalability runs).
        if(with_gurobi&&!instances.empty()) {
            const auto &first=instances.front().second;
            gurobi(Polygons(first.begin(),first.begin()+std::min<size_t>(3,first.size())),env);
        }
        for(size_t index=0;index<instances.size();++index) {
            const auto &[name,p]=instances[index];
            const std::string scale=scales.empty()?"":",\"scale\":"+std::to_string(-scales[index]);
            size_t vertices=0,largest=0;
            for(const auto &region:p){vertices+=region.size();largest=std::max(largest,region.size());}
            double gap=0;
            if(config!="exact"&&config!="uncertified"&&config!="scaled"&&config!="solo") {
                std::vector<Vector2> means;
                for(const auto &region:p){Vector2 c{0,0};for(auto v:region)c=c+v;means.push_back(c*(1.0/region.size()));}
                double perimeter=0;
                for(size_t i=0;i<means.size();++i){const auto d=means[(i+1)%means.size()]-means[i];perimeter+=std::sqrt(d.dot(d));}
                gap=1e-6*perimeter;
            }
            const size_t solvers=anchors.size()+(with_gurobi?1:0);
            for(int repeat=0;repeat<repeats;++repeat) {
                std::vector<OursRun> mine(anchors.size());GurobiRun socp;
                for(size_t turn=0;turn<solvers;++turn) {
                    const size_t which=(turn+size_t(repeat))%solvers;
                    if(which<anchors.size())mine[which]=ours(p,seconds,gap,tolerant,anchors[which],config=="solo-width");
                    else socp=gurobi_repeated(p,env,seconds);
                }
                const CertifiedRun proof=config=="exact"?certify(p,socp.points):CertifiedRun{};
                if(!with_gurobi) {
                    for(size_t a=0;a<anchors.size();++a) {
                        std::cout<<"{\"name\":\""<<name<<"\",\"k\":"<<p.size()<<",\"vertices\":"<<vertices<<",\"largest\":"<<largest
                            <<",\"repeat\":"<<repeat<<",\"config\":\""<<config<<"\",\"anchor_rule\":\""<<anchor_names[a]<<"\",\"gap\":"<<gap<<scale;
                        print(mine[a],p);
                        std::cout<<"}"<<std::endl;
                    }
                    continue;
                }
                for(size_t a=0;a<anchors.size();++a) {
                    std::cout<<"{\"name\":\""<<name<<"\",\"k\":"<<p.size()<<",\"vertices\":"<<vertices<<",\"largest\":"<<largest
                        <<",\"repeat\":"<<repeat<<",\"config\":\""<<config<<"\",\"anchor_rule\":\""<<anchor_names[a]<<"\",\"gap\":"<<gap<<scale;
                    print(mine[a],p);
                    std::cout<<",\"gurobi\":{\"status\":"<<socp.status<<",\"objective\":";json(std::cout,socp.objective);
                    std::cout<<",\"build\":"<<socp.build<<",\"optimize\":"<<socp.optimize<<",\"total\":"<<socp.total
                        <<",\"mean\":"<<socp.mean<<",\"mean_build\":"<<socp.mean_build<<",\"mean_optimize\":"<<socp.mean_optimize<<",\"calls\":"<<socp.calls;
                    if(!socp.points.empty()) {
                        const auto f=feasibility(p,socp.points);
                        std::cout<<",\"outside\":"<<f.outside<<",\"max_outside_distance\":"<<f.max_distance;
                    }
                    if(proof.ran) {
                        std::cout<<",\"certified\":{\"status\":"<<int(proof.result.status)<<",\"seconds\":"<<proof.seconds
                            <<",\"mean\":"<<proof.mean<<",\"calls\":"<<proof.calls<<",\"rebuilds\":"<<proof.result.rebuilds<<",\"upper\":";
                        json(std::cout,proof.result.status==tpp::ConvexCycleStatus::Optimal?proof.result.certificate.upper_bound:NAN);
                        std::cout<<"}";
                    }
                    std::cout<<"}}"<<std::endl;
                }
            }
        }
#if TPP_ENABLE_GUROBI
    } catch(const GRBException &e){std::cerr<<"Gurobi: "<<e.getMessage()<<'\n';return 2;
#endif
    } catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
    return 0;
}

int main(int argc,char **argv) {
    // Before any GMP allocation (solvers/gmp_pool.h).
    tpp::detail::install_gmp_pool();
    struct Call{int argc;char **argv;int status=1;} call{argc,argv};
    pthread_attr_t attributes;pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes,size_t(1)<<30);
    pthread_t thread;
    if(pthread_create(&thread,&attributes,[](void *data)->void*{auto &c=*static_cast<Call*>(data);c.status=run(c.argc,c.argv);return nullptr;},&call)!=0)
        {std::cerr<<"could not start the worker thread\n";return 1;}
    pthread_join(thread,nullptr);pthread_attr_destroy(&attributes);
    return call.status;
}
