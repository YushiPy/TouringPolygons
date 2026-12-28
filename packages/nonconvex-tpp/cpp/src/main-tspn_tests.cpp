#include "tpp/nonconvex/unordered.h"
#include "tpp/convex/cycle.h"
#include "tpp/nonconvex/decomposition.h"
#include "solvers/unordered_geometry.h"
#include "solvers/unordered_bounds.h"
#include "solvers/unordered_portfolio.h"
#include "solvers/unordered_cycle_oracle.h"
#include "solvers/unordered_dyadic_support.h"
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <new>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using Polygon=std::vector<Vector2>;
using Polygons=std::vector<Polygon>;
void require(bool condition,const std::string &message) {if(!condition)throw std::runtime_error(message);}
Polygon box(double x,double y,double w=1,double h=1) {return {{x,y},{x+w,y},{x+w,y+h},{x,y+h}};}
void check_oracle_profile(const tpp::UnorderedTppSolveResult &r) {
    const auto calls=std::accumulate(r.oracle_call_histogram.begin(),r.oracle_call_histogram.end(),size_t{0});
    const auto seconds=std::accumulate(r.oracle_seconds_histogram.begin(),r.oracle_seconds_histogram.end(),0.0);
    const double tolerance=1e-9*std::max(1.0,r.convex_oracle_seconds);
    const double phases=r.cycle_construction_seconds+r.cycle_certification_seconds+r.cycle_rational_recovery_seconds;
    require(phases<=r.convex_oracle_seconds+tolerance,"Exclusive cycle work fits accumulated oracle time");
    require(r.cycle_construction_seconds>=0&&r.cycle_certification_seconds>=0&&r.cycle_rational_recovery_seconds>=0,
        "Exclusive cycle work remains nonnegative");
    require(calls==r.oracle_profiled_calls,"Oracle timing histogram accounts for every profiled call");
    require(r.oracle_profiled_calls<=r.calls,"Profiled oracle requests are included in total calls");
    require(std::isfinite(seconds)&&std::abs(seconds-r.convex_oracle_seconds)<=tolerance,
        "Oracle timing histogram sums to convex oracle seconds");
    require(r.oracle_max_call_seconds<=r.convex_oracle_seconds+tolerance,
        "Maximum oracle call duration is bounded by accumulated time");
    require(r.oracle_fallback_call_seconds<=r.convex_oracle_seconds+tolerance,
        "Fallback-attributed complete-call time is bounded by oracle total");
}
bool covered(const Polygon &q,const Polygons &p) {
    return q.size()>=2&&q.front()==q.back()&&std::all_of(p.begin(),p.end(),[&](const auto &region) {
        return tpp::unordered_detail::contact(q,region,1e-8).distance<=1e-8;
    });
}
std::pair<double,double> enumerate(const Polygons &p) {
    if(p.size()<2)return {0,0};
    std::vector<std::vector<Polygon>> pieces;
    for(auto region:p) {
        if(region.size()<=2){pieces.push_back({region});continue;}  // point or segment
        double area=0;for(size_t i=0;i<region.size();++i)area+=region[i].cross(region[(i+1)%region.size()]);
        if(area<0)std::reverse(region.begin(),region.end());
        pieces.push_back(tpp::decompose_polygon(region));
    }
    std::vector<size_t> order(p.size());std::iota(order.begin(),order.end(),0);
    double lower=INFINITY,upper=INFINITY;
    do {
        Polygons selected;
        std::function<void(size_t)> visit=[&](size_t i) {
            if(i==p.size()) {
                const auto r=tpp::tpp_convex_solve_cycle(selected);
                if(r.status!=tpp::ConvexCycleStatus::Optimal){std::string shape;for(const auto &q:selected){shape+="[";for(auto v:q)shape+="("+std::to_string(v.x)+","+std::to_string(v.y)+")";shape+="]";}throw std::runtime_error("Enumeration cycle oracle: status "+std::to_string(int(r.status))+" sizes "+shape+r.diagnostic);}
                lower=std::min(lower,r.certificate.lower_bound);upper=std::min(upper,r.certificate.upper_bound);return;
            }
            for(const auto &piece:pieces[order[i]]){selected.push_back(piece);visit(i+1);selected.pop_back();}
        };
        visit(0);
    } while(std::next_permutation(order.begin()+1,order.end()));
    return {lower,upper};
}
size_t ils_iterations=0;
size_t cases=0,interrupted=0,decomposed=0,parallel_batches=0,portfolio_cases=0,portfolio_limited=0;
void check(const Polygons &p) {
    const auto [lower,upper]=enumerate(p);
    const auto r=tpp::tpp_nonconvex_tspn_solve(p);
    for(auto storage:{tpp::UnorderedSequenceStorage::Native,tpp::UnorderedSequenceStorage::Deltas}) {
        tpp::UnorderedTppSolveOptions options;options.sequence_storage=storage;
        const auto alternative=tpp::tpp_nonconvex_tspn_solve(p,options);
        require(alternative.lower_bound==r.lower_bound&&alternative.upper_bound==r.upper_bound
            &&alternative.calls==r.calls&&alternative.nodes==r.nodes&&alternative.order==r.order,
            "Cycle sequence storage preserves bounds and search order");
    }
    check_oracle_profile(r);
    require(covered(r.path,p),"TSPN output is a feasible closed tour");
    {
        for(size_t block:{size_t(1),size_t(3)}) {
            tpp::UnorderedTppSolveOptions ils;ils.primal_ils_fraction=0.02;ils.max_seconds=2;
            ils.primal_ils_block=block;ils.primal_ils_reverse=block>1;ils.primal_ils_kicks=block>1?3:1;
            ils.primal_ils_reheat=block>1;ils.primal_ils_polish=block>1?0.05:0;ils.primal_ils_window=block>1?3:0;
            if(block>1){ils.max_seconds=std::numeric_limits<double>::infinity();ils.primal_ils_stagnation=100;}
            ils.primal_ils_swap=block>1;ils.primal_ils_candidates=block>1?2:0;ils.primal_ils_reorder=block>1&&p.size()%2?3:0;
            const auto searched=tpp::tpp_nonconvex_tspn_solve(p,ils);
            require(covered(searched.path,p)&&searched.exact&&std::abs(searched.upper_bound-upper)<=1e-7+1e-9*upper,
                    "Primal ILS keeps a feasible tour and the exhaustive optimum");
            ils_iterations+=searched.primal_ils_iterations;
        }
    }
    require(r.exact&&r.lower_bound<=upper+1e-7&&r.upper_bound>=lower-1e-7&&
            std::abs(r.upper_bound-upper)<=1e-7+1e-9*upper,"TSPN exhaustive order/piece comparison");
    require(r.calls==r.relaxation_calls+r.refinement_calls+r.initial_convex_refinement_calls,"Oracle accounting");
    decomposed+=r.decomposition_branches>0;
    tpp::UnorderedTppSolveOptions parallel;parallel.threads=2;parallel.sequence_storage=tpp::UnorderedSequenceStorage::Deltas;
    const auto concurrent=tpp::tpp_nonconvex_tspn_solve(p,parallel);
    check_oracle_profile(concurrent);
    require(covered(concurrent.path,p)&&concurrent.exact&&concurrent.threads==2&&
            concurrent.lower_bound<=upper+1e-7&&concurrent.upper_bound>=lower-1e-7&&
            std::abs(concurrent.upper_bound-upper)<=1e-7+1e-9*upper,"Parallel TSPN exhaustive comparison");
    parallel_batches+=concurrent.parallel_oracle_batches;
    for(size_t threads:{1,2})for(size_t cap:{0,1,3,10}) {
        tpp::UnorderedTppSolveOptions options;options.max_calls=cap;options.threads=threads;options.sequence_storage=tpp::UnorderedSequenceStorage::Deltas;
        const auto limited=tpp::tpp_nonconvex_tspn_solve(p,options);
        check_oracle_profile(limited);
        require(covered(limited.path,p)&&limited.calls<=cap&&limited.lower_bound<=upper+1e-7&&
                limited.upper_bound>=lower-1e-7,"Interrupted cycle frontier bounds");++interrupted;
    }
    tpp::UnorderedTppSolveOptions dfs;
    dfs.search_strategy=tpp::UnorderedSearchStrategy::DfsBfs;
    const auto alternative=tpp::tpp_nonconvex_tspn_solve(p,dfs);
    check_oracle_profile(alternative);
    require(covered(alternative.path,p)&&alternative.exact&&alternative.lower_bound<=upper+1e-7&&
        std::abs(alternative.upper_bound-upper)<=1e-7+1e-9*upper,"DFS/BFS root and frontier exhaustive comparison");
    for(bool sharing:{false,true}) {
        tpp::UnorderedTppSolveOptions options;options.portfolio=true;options.portfolio_share_incumbents=sharing;options.sequence_storage=tpp::UnorderedSequenceStorage::Deltas;
        const auto cooperative=tpp::tpp_nonconvex_tspn_solve(p,options);
        check_oracle_profile(cooperative);
        require(covered(cooperative.path,p)&&cooperative.exact&&cooperative.threads==2&&
            cooperative.portfolio_workers==2&&cooperative.portfolio_runs.size()==2&&
            cooperative.lower_bound<=upper+1e-7&&std::abs(cooperative.upper_bound-upper)<=1e-7+1e-9*upper,
            "Two-search portfolio exhaustive comparison");
        require(cooperative.calls==cooperative.relaxation_calls+cooperative.refinement_calls+
            cooperative.initial_convex_refinement_calls,"Portfolio sums both workers' oracle calls");
        require(cooperative.portfolio_winner<2&&
            cooperative.portfolio_runs[cooperative.portfolio_winner].termination==tpp::UnorderedTppTermination::Optimal,
            "Only a completed proof cancels the peer");
        require(cooperative.seconds>=cooperative.portfolio_proof_seconds&&cooperative.portfolio_join_seconds>=0,
            "Timing includes cooperative shutdown");
        for(const auto &run:cooperative.portfolio_runs)require(run.error.empty(),"Portfolio worker must not fail");
        if(!sharing)require(cooperative.portfolio_incumbent_publications==0&&cooperative.portfolio_incumbent_imports==0,
            "Independent race does not exchange incumbents");
        ++portfolio_cases;
        for(size_t cap:{0,1,3,10}) {
            options.max_calls=cap;
            const auto partial=tpp::tpp_nonconvex_tspn_solve(p,options);
            check_oracle_profile(partial);
            require(covered(partial.path,p)&&partial.calls<=cap&&partial.lower_bound<=upper+1e-7&&
                partial.upper_bound>=lower-1e-7,"Shared call cap and interrupted portfolio frontier");
            require(partial.calls==partial.portfolio_runs[0].calls+partial.portfolio_runs[1].calls,
                "No hidden per-worker call budget");
            if(!partial.exact)require(partial.termination==tpp::UnorderedTppTermination::CallLimit&&
                partial.portfolio_winner==std::numeric_limits<size_t>::max(),"Call limit is not a proof");
            ++portfolio_limited;
        }
    }
    for(int mode=0;mode<18;++mode) {
        tpp::UnorderedTppSolveOptions optimized;
        optimized.sequence_storage=tpp::UnorderedSequenceStorage::Deltas;
        optimized.cycle_cache=mode==0||mode==13;
        optimized.cycle_dual_reuse=mode==1||mode==13;
        optimized.cycle_active_features=mode==2||mode==13;
        optimized.cycle_lazy=mode==3||mode==13;
        optimized.cycle_separated_root=mode==4||mode==13;
        optimized.cycle_strong_branching=mode==5||mode==13;
        optimized.cycle_one_tree=mode==6||mode==13;
        optimized.cycle_learned_branching=mode==7||mode==13;
        optimized.cycle_memo=mode==8||mode==13;
        optimized.cycle_bound_first=mode==9||mode==13;
        optimized.cycle_dual_screen=mode==10||mode==13;
        optimized.cycle_interval_certificate=mode==11||mode==13;
        optimized.cycle_share_bounds=mode==12||mode==13;
        optimized.cycle_proposal_bound=mode==14||mode==13;
        optimized.cycle_primal_starts=mode==15||mode==13;
        optimized.multi_insertion_bound=mode>=16||mode==13;
        if(mode==17){optimized.cycle_lazy=true;optimized.dive_interval=0;}
        if(mode==12)optimized.portfolio=true;
        for(size_t cap:{size_t(1),size_t(3),std::numeric_limits<size_t>::max()}) {
            optimized.max_calls=cap;
            const auto run=tpp::tpp_nonconvex_tspn_solve(p,optimized);
            check_oracle_profile(run);
            require(covered(run.path,p)&&run.calls<=cap&&run.lower_bound<=upper+1e-7&&run.upper_bound>=lower-1e-7,
                "Optimization frontier certificate mode="+std::to_string(mode));
            if(cap==std::numeric_limits<size_t>::max())require(run.exact&&std::abs(run.upper_bound-upper)<=1e-7+1e-9*upper,
                "Optimization exhaustive objective mode="+std::to_string(mode));
        }
        if(mode==13) {
            optimized.max_calls=3;optimized.portfolio=true;
            const auto partial=tpp::tpp_nonconvex_tspn_solve(p,optimized);
            require(covered(partial.path,p)&&partial.calls<=3&&partial.lower_bound<=upper+1e-7&&partial.upper_bound>=lower-1e-7,
                "Combined optimizations preserve portfolio interruption bounds");
            optimized.portfolio=false;optimized.threads=2;optimized.cycle_lazy=false;
            const auto parallel=tpp::tpp_nonconvex_tspn_solve(p,optimized);
            require(covered(parallel.path,p)&&parallel.calls<=3&&parallel.lower_bound<=upper+1e-7&&parallel.upper_bound>=lower-1e-7,
                "Prepared cache is private to each sibling worker");
        }
    }
    tpp::UnorderedTppSolveOptions supplied;supplied.initial_path=r.path;
    supplied.convex_initial_refinement=true;supplied.bidirectional_initial_heuristic=true;
    const auto again=tpp::tpp_nonconvex_tspn_solve(p,supplied);
    require(covered(again.path,p)&&again.exact&&std::abs(again.upper_bound-upper)<1e-6,"Free initial tour may start anywhere");
    auto reversed=p;std::reverse(reversed.begin(),reversed.end());
    for(auto &region:reversed)std::reverse(region.begin(),region.end());
    supplied.initial_path.reset();
    const auto metamorphic=tpp::tpp_nonconvex_tspn_solve(reversed,supplied);
    require(covered(metamorphic.path,reversed)&&metamorphic.exact&&std::abs(metamorphic.upper_bound-upper)<1e-6,
            "Region/winding reversal and cyclic initial refinement");
    ++cases;
}
void portfolio_protocol() {
    using tpp::unordered_detail::PortfolioControl;
    PortfolioControl budget(97,INFINITY,true);
    std::atomic<size_t> accepted{0};
    auto consume=[&]{while(budget.reserve_call())accepted.fetch_add(1);};
    {std::jthread a(consume),b(consume),c(consume),d(consume);}
    require(accepted==97&&budget.calls==97,"Atomic global call reservations never overrun");
    require(!budget.proved(),"Exhausting the budget does not cancel as proven");
    PortfolioControl incumbent(100,INFINITY,true);
    auto publish=[&](int parity){for(int i=20-parity;i>=1;i-=2) {
        Polygon path{{0,0},{double(i),0},{0,0}};incumbent.publish(path,2*i);
    }};
    {std::jthread a([&]{publish(0);}),b([&]{publish(1);});}
    Polygon received;
    require(incumbent.receive(INFINITY,received)&&tpp::unordered_detail::path_length(received)==2,
        "Concurrent incumbent snapshot carries the corresponding best path");
    require(!incumbent.receive(2,received),"Unchanged incumbents require no transfer");
    {
        const Polygons regions{box(0,0),box(3,0)};
        PortfolioControl::CycleKey key;
        for(size_t i=0;i<regions.size();++i) {
            std::vector<std::pair<double,double>> coordinates;
            for(auto q:regions[i])coordinates.emplace_back(q.x,q.y);
            key.emplace_back(i,std::move(coordinates));
        }
        auto entry=[&](Polygon contacts) {
            const auto certificate=tpp::tpp_convex_verify_cycle_certificate(regions,contacts);
            tpp::unordered_detail::CycleMemo::Entry value;
            value.contacts=std::move(contacts);value.lower_bound=certificate.lower_bound;value.upper_bound=certificate.upper_bound;
            return value;
        };
        const auto longer=entry({{0,0},{4,0}}),shorter=entry({{1,0},{3,0}});
        {std::jthread a([&]{for(int i=0;i<32;++i)incumbent.store_cycle(key,longer);}),
            b([&]{for(int i=0;i<32;++i)incumbent.store_cycle(key,shorter);});}
        const auto cached=incumbent.find_cycle(key);
        require(cached&&cached->lower_bound==4&&cached->upper_bound==4&&
            tpp::tpp_convex_verify_cycle_certificate(regions,cached->contacts).status==tpp::ConvexCycleCertificateStatus::Optimal,
            "Shared relaxation cache retains a consistent best certified contact snapshot");
        auto changed=key;changed[1].second.front().first+=1;
        require(!incumbent.find_cycle(changed),"Equal local labels cannot alias different shared geometry");
        PortfolioControl isolated(100,INFINITY,false);isolated.store_cycle(key,shorter);
        require(!isolated.find_cycle(key),"No-sharing also disables relaxation-result exchange");
        auto extended=key;extended.insert(extended.begin()+1,{7,{{1,4},{2,4},{2,5},{1,5}}});
        for(int reverse=0;reverse<2;++reverse)for(int rotation=0;rotation<3;++rotation) {
            size_t queries=0,hits=0;
            require(incumbent.compatible_cycle_bound(extended,INFINITY,queries,hits)==4&&hits==1,
                "Certified subcycle bound survives insertion, reversal and rotation");
            std::rotate(extended.begin(),extended.begin()+1,extended.end());
            if(rotation==2)std::reverse(extended.begin(),extended.end());
        }
        size_t queries=0,hits=0;
        require(isolated.compatible_cycle_bound(extended,0,queries,hits)==0&&queries==0,
            "No-sharing disables compatible-bound queries");
        require(incumbent.compatible_cycle_bound(changed,INFINITY,queries,hits)==0,
            "Different geometry cannot import a subset bound");
        std::atomic<bool> bounds_consistent{true};
        {std::jthread publisher([&]{for(int i=0;i<32;++i)incumbent.store_cycle(key,i%2?shorter:longer);}),
            reader([&]{for(int i=0;i<32;++i) {
                size_t q=0,h=0;
                if(incumbent.compatible_cycle_bound(extended,INFINITY,q,h)!=4)bounds_consistent=false;
            }});}
        require(bounds_consistent,"Concurrent interned-bound publication preserves exact geometry IDs and the strongest lower bound");
        PortfolioControl orders(100,INFINITY,true);
        auto ordered=extended;ordered.push_back({9,{{6,7}}});
        Polygons order_regions;Polygon order_contacts;
        for(const auto &item:ordered) {
            Polygon region;for(auto [x,y]:item.second)region.push_back({x,y});
            order_contacts.push_back(region.front());order_regions.push_back(std::move(region));
        }
        const auto order_certificate=tpp::tpp_convex_verify_cycle_certificate(order_regions,order_contacts);
        auto certified_entry=shorter;certified_entry.contacts=order_contacts;
        certified_entry.lower_bound=order_certificate.lower_bound;certified_entry.upper_bound=order_certificate.upper_bound;
        orders.store_cycle(PortfolioControl::canonical_key(ordered),certified_entry);
        auto different=ordered;std::swap(different[1],different[2]);
        require(orders.compatible_cycle_bound(different,INFINITY,queries,hits)==0,
            "A different cyclic order cannot import the stronger cycle's bound");
        require(orders.compatible_cycle_bound(key,INFINITY,queries,hits)==0,
            "A bound on a larger constraint set cannot flow to a smaller one");
    }
    incumbent.finish_proof(1);incumbent.finish_proof(0);
    require(incumbent.winner==1&&!incumbent.reserve_call(),"First proof stops new oracle calls");
    const Polygons p{box(0,0),box(5,0),box(5,5)};
    tpp::UnorderedTppSolveOptions zero;zero.portfolio=true;zero.max_seconds=0;
    const auto timed=tpp::tpp_nonconvex_tspn_solve(p,zero);
    require(covered(timed.path,p)&&timed.calls==0&&!timed.exact&&
        timed.termination==tpp::UnorderedTppTermination::TimeLimit&&
        timed.portfolio_winner==std::numeric_limits<size_t>::max(),"Timeout keeps a feasible unproven tour");
    for(int invalid=0;invalid<2;++invalid) {
        tpp::UnorderedTppSolveOptions bad;bad.portfolio=true;
        if(invalid==0)bad.threads=2;else bad.max_seconds=std::numeric_limits<double>::quiet_NaN();
        bool rejected=false;try{tpp::tpp_nonconvex_tspn_solve(p,bad);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"Invalid portfolio options rejected");
    }
}
void insertion_bounds() {
    const Polygons p{box(-4,0),box(0,4),box(4,0)};const auto inserted=box(0,-4);
    std::mt19937 rng(290927);std::uniform_real_distribution<double> pos(-10,10);
    for(size_t n=1;n<=p.size();++n) {
        Polygons regions(p.begin(),p.begin()+n);std::vector<const Polygon*> refs;
        for(const auto &r:regions)refs.push_back(&r);
        std::vector<double> optima;
        for(size_t i=0;i<n;++i) {
            auto child=regions;child.insert(child.begin()+i+1,inserted);
            const auto solved=tpp::tpp_convex_solve_cycle(child);
            require(solved.status==tpp::ConvexCycleStatus::Optimal,"Bound reference optimum");
            optima.push_back(solved.certificate.upper_bound);
        }
        for(size_t trial=0;trial<80;++trial) {
            Polygon hints;for(size_t i=0;i<n;++i)hints.push_back({pos(rng),pos(rng)});
            if(trial%3==0)std::fill(hints.begin(),hints.end(),hints.front());
            hints.push_back(hints.front());
            const auto bounds=tpp::unordered_detail::insertion_lower_bounds(hints,refs,inserted,true);
            const auto exact=tpp::unordered_detail::rational_cycle_insertion_bounds(hints,refs,inserted);
            for(size_t i=0;i<n;++i) {
                require(bounds[i]<=optima[i]&&exact[i]<=optima[i],"Cyclic dual bound, including closing edge");
                require(std::abs(bounds[i]-exact[i])<=1e-12*(1+exact[i]),"Binary64 cyclic insertion bound matches the rational one");
            }
            tpp::ConvexRationalPolygon dual;
            for(size_t i=0;i<n;++i)dual.emplace_back(tpp::ConvexRational(int(rng()%3)-1)/2,tpp::ConvexRational(int(rng()%3)-1)/2);
            const auto reused=tpp::unordered_detail::insertion_lower_bounds(hints,refs,inserted,true,dual);
            for(size_t i=0;i<n;++i)require(reused[i]>=exact[i]&&reused[i]<=optima[i],"Inherited subunit dual remains a valid stronger bound");
        }
    }
    // Points, segments and polygons, arbitrary and coincident contacts: the
    // binary64 bounds stay below every child optimum and within rounding of
    // the exact rational bounds.
    std::uniform_int_distribution<int> coord(-8,8),kind(0,2);
    auto region=[&] {
        const double x=coord(rng)+0.125*(rng()%8),y=coord(rng)-0.0625*(rng()%16);
        switch(kind(rng)) {
            case 0: return Polygon{{x,y}};
            case 1: return Polygon{{x,y},{x+1+double(rng()%3)/3,y+double(rng()%3)/7}};
            default: return box(x,y,0.5+double(rng()%3),1.0/3);
        }
    };
    size_t compared=0;
    for(size_t trial=0;trial<120;++trial) {
        const size_t n=1+trial%5;
        Polygons regions;for(size_t i=0;i<n;++i)regions.push_back(region());
        const auto added=region();
        std::vector<const Polygon*> refs;for(const auto &r:regions)refs.push_back(&r);
        for(size_t hint=0;hint<4;++hint) {
            Polygon contacts;
            for(size_t i=0;i<n;++i)contacts.push_back(hint==0?regions[i].front():Vector2{pos(rng),pos(rng)});
            if(hint==3)std::fill(contacts.begin(),contacts.end(),contacts.front());
            contacts.push_back(contacts.front());
            const auto bounds=tpp::unordered_detail::insertion_lower_bounds(contacts,refs,added,true);
            const auto exact=tpp::unordered_detail::rational_cycle_insertion_bounds(contacts,refs,added);
            for(size_t i=0;i<n;++i) {
                require(std::abs(bounds[i]-exact[i])<=1e-12*(1+exact[i]),"Binary64 cyclic insertion bound matches the rational one (points, segments)");
                if(hint)continue;
                auto child=regions;child.insert(child.begin()+i+1,added);
                const auto solved=tpp::tpp_convex_solve_cycle(child);
                require(solved.status==tpp::ConvexCycleStatus::Optimal,"Insertion reference optimum");
                require(bounds[i]<=solved.certificate.upper_bound,"Binary64 cyclic insertion bound below the child optimum");
                ++compared;
            }
        }
    }
    require(compared>=300,"Insertion bounds compared with child optima");
}
// The multi-insertion bound must stay below the optimum of every completion
// of a partial order, for arbitrary reference contacts (including coincident
// ones). Completions are enumerated: every interleaving of the missing regions
// into the fixed order, each solved exactly by the convex cycle oracle.
size_t multi_insertion_checks=0;
void multi_insertion_bounds() {
    std::mt19937 rng(71007);std::uniform_int_distribution<int> coord(-8,8),kind(0,2);
    auto region=[&] {
        const double x=coord(rng),y=coord(rng);
        switch(kind(rng)) {
            case 0: return Polygon{{x,y}};
            case 1: return Polygon{{x,y},{x+1+double(rng()%3),y+double(rng()%3)}};
            default: return box(x,y,1+double(rng()%2),1);
        }
    };
    auto optimum=[&](const Polygons &order) {
        const auto r=tpp::tpp_convex_solve_cycle(order);
        require(r.status==tpp::ConvexCycleStatus::Optimal,"Multi-insertion reference optimum");
        return r.certificate.upper_bound;
    };
    for(size_t trial=0;trial<60;++trial) {
        const bool path=trial%2;
        const size_t fixed=path?1+trial%3:3+trial%2,absent=2+trial%2;
        Polygons sequence,missing;
        for(size_t i=0;i<fixed;++i)sequence.push_back(region());
        for(size_t i=0;i<absent;++i)missing.push_back(region());
        const Vector2 start{double(coord(rng)),double(coord(rng))};
        const Vector2 target=trial%4==1?start:Vector2{double(coord(rng)),double(coord(rng))};
        // Smallest completion: interleave the missing regions (in every order)
        // into the fixed sequence; an open path is the cycle through the two
        // endpoint singletons minus the constant closing edge.
        double best=INFINITY;
        std::vector<size_t> perm(absent);std::iota(perm.begin(),perm.end(),0);
        do {
            std::function<void(size_t,size_t,Polygons&)> place=[&](size_t a,size_t b,Polygons &built) {
                if(a==fixed&&b==absent) {
                    Polygons cycle=built;
                    if(path){cycle.insert(cycle.begin(),Polygon{start});cycle.push_back(Polygon{target});}
                    // Upper bounds of the completion optima (closing link
                    // subtracted with a lower bound of its length).
                    const double closing=path?tpp::tpp_convex_distance_lower(start,target):0.0;
                    best=std::min(best,std::nextafter(optimum(cycle)-closing,INFINITY));
                    return;
                }
                // Cycles keep region 0 first (rotation); paths are open.
                if(a<fixed&&(path||a>0||b==0)){built.push_back(sequence[a]);place(a+1,b,built);built.pop_back();}
                if(b<absent&&(path||a>0)){built.push_back(missing[perm[b]]);place(a,b+1,built);built.pop_back();}
            };
            Polygons built;place(0,0,built);
        } while(std::next_permutation(perm.begin(),perm.end()));
        std::vector<const Polygon*> refs,absent_refs;
        for(const auto &r:sequence)refs.push_back(&r);
        for(const auto &r:missing)absent_refs.push_back(&r);
        std::uniform_real_distribution<double> pos(-10,10);
        for(size_t hint=0;hint<6;++hint) {
            Polygon contacts;
            if(path)contacts.push_back(start);
            for(size_t i=0;i<fixed;++i)contacts.push_back(hint==0?sequence[i].front():Vector2{pos(rng),pos(rng)});
            if(hint%3==2)std::fill(contacts.begin()+path,contacts.end(),contacts[path]);
            contacts.push_back(path?target:contacts.front());
            const double bound=path
                ?tpp::unordered_detail::path_multi_insertion_bound(tpp::unordered_detail::path_insertion_dual(contacts,refs),contacts,refs,absent_refs)
                :tpp::unordered_detail::cycle_multi_insertion_bound(contacts,refs,absent_refs);
            require(bound<=best,"Multi-insertion bound below every completion ("+std::string(path?"path":"cycle")+")");
            ++multi_insertion_checks;
        }
    }
}
void dyadic_support_exactness() {
    using R=tpp::ConvexRational;
    using I=tpp::ConvexInteger;
    using P=tpp::ConvexRationalPoint;
    using tpp::unordered_detail::DyadicSupportPolygon;

    const double largest=std::numeric_limits<double>::max();
    const double smallest=std::numeric_limits<double>::denorm_min();
    const Vector2 origin{-largest,largest};
    // The exact translated difference between opposite finite extremes is
    // larger than binary64. Mixing subnormals forces the shared dyadic scale
    // to retain the full input exponent range.
    const Polygon extremes{{largest,-largest},{-largest,largest},
                           {smallest,-smallest},{-smallest,smallest},{0,0}};
    const DyadicSupportPolygon prepared(extremes,origin);
    I denominator_x=1;denominator_x<<=240;
    I denominator_y=1;denominator_y<<=307;
    const std::vector<P> normals{
        P{R(0),R(0)},P{R(1),R(0)},P{R(-1),R(0)},P{R(0),R(1)},P{R(0),R(-1)},
        P{R(7)/R(3),R(-11)/R(5)},
        P{R(1)/R(denominator_x),R(-3)/R(denominator_y)},
        P{R(-19)/R(denominator_y),R(23)/R(denominator_x)}};
    auto compare_all_vertices=[&](const Polygon &polygon,Vector2 center,const P &normal,
                                  const DyadicSupportPolygon &fast,const std::string &label) {
        R expected=(P(polygon.front())-P(center)).dot(normal);
        for(size_t i=1;i<polygon.size();++i)
            expected=std::min(expected,(P(polygon[i])-P(center)).dot(normal));
        require(fast.support(normal)==expected,label);
    };
    for(const auto &normal:normals)
        compare_all_vertices(extremes,origin,normal,prepared,"Dyadic support equals exact rational all-vertex minimum");

    const Polygon tied{{-2,-3},{-2,3},{2,-3},{2,3}};
    const DyadicSupportPolygon tied_prepared(tied,{0,0});
    compare_all_vertices(tied,{0,0},P{R(1),R(0)},tied_prepared,
        "Exact integer support preserves tied minima");
    compare_all_vertices(tied,{0,0},P{R(1)/R(denominator_x),R(1)/R(denominator_x)},tied_prepared,
        "Common normal denominator is exact");

    std::mt19937 rng(1012026);
    std::uniform_int_distribution<int> coordinate(-100,100),numerator(-31,31),denominator(1,29);
    for(size_t trial=0;trial<32;++trial) {
        const Vector2 center{double(coordinate(rng))/8,double(coordinate(rng))/16};
        Polygon polygon;
        for(size_t i=0;i<7;++i)
            polygon.push_back({double(coordinate(rng))/32,double(coordinate(rng))/64});
        const DyadicSupportPolygon random_prepared(polygon,center);
        const P normal{R(numerator(rng))/R(denominator(rng)),
                       R(numerator(rng))/R(denominator(rng))};
        compare_all_vertices(polygon,center,normal,random_prepared,
            "Prepared support matches a direct exact rational scan");
    }
}
void replacement_bounds() {
    using namespace tpp;
    const Polygons p{box(-4,0,3,3),box(0,4,3,3),box(4,0,3,3)};
    std::mt19937 rng(260930);std::uniform_int_distribution<int> coord(-8,8);
    for(size_t n=1;n<=p.size();++n) {
        Polygons regions(p.begin(),p.begin()+n);std::vector<const Polygon *> refs;
        for(const auto &r:regions)refs.push_back(&r);
        for(size_t position=0;position<n;++position) {
            const auto origin=regions[position].front();
            const Polygons pieces{box(origin.x,origin.y,1,1),box(origin.x+2,origin.y+2,1,1)};
            std::vector<double> optima(2,0);
            for(size_t j=0;j<2&&n>1;++j) {
                auto child=regions;child[position]=pieces[j];
                const auto solved=tpp_convex_solve_cycle(child);
                require(solved.status==ConvexCycleStatus::Optimal,"Replacement exact reference optimum");
                optima[j]=solved.certificate.upper_bound;
            }
            for(size_t trial=0;trial<12;++trial) {
                Polygon contacts;for(size_t i=0;i<n;++i)contacts.push_back({double(coord(rng)),double(coord(rng))});
                if(trial%3==0)std::fill(contacts.begin(),contacts.end(),contacts.front());
                contacts.push_back(contacts.front());
                ConvexRationalPolygon inherited(n,ConvexRationalPoint{ConvexRational(1)/2,ConvexRational(1)/2});
                const auto bounds=unordered_detail::cycle_replacement_lower_bounds(contacts,refs,pieces,position,inherited);
                for(size_t j=0;j<2;++j)require(bounds[j]<=optima[j],"Replacement dual valid for arbitrary and coincident parent contacts");
            }
        }
    }
}
}

void one_tree_bounds() {
    using R=tpp::ConvexRational;
    using namespace tpp::unordered_detail;
    std::mt19937 random(20260930);bool strengthened=false;
    for(size_t n=2;n<=6;++n)for(size_t sample=0;sample<8;++sample) {
        std::vector<std::vector<R>> costs(n,std::vector<R>(n));
        for(size_t i=0;i<n;++i)for(size_t j=0;j<i;++j)
            costs[i][j]=costs[j][i]=R(1+random()%20)+R(random()%4)/R(tpp::ConvexInteger(1)<<70);
        std::vector<size_t> order(n);std::iota(order.begin(),order.end(),0);R optimum=0;bool first=true;
        do {
            R value=0;for(size_t i=0;i<n;++i)value+=costs[order[i]][order[(i+1)%n]];
            if(first||value<optimum){optimum=value;first=false;}
        } while(std::next_permutation(order.begin()+1,order.end()));
        const double upper=std::nextafter(optimum.convert_to<double>(),INFINITY);
        const auto base=held_karp_bound(costs,upper,1),bound=held_karp_bound(costs,upper);
        require(R(bound.lower_bound)<=optimum,"Exact one-tree lower bound versus exhaustive graph cycles");
        require(bound.lower_bound>=base.lower_bound,"Ascent retains the best certified bound");
        strengthened|=bound.lower_bound>base.lower_bound;
        const auto arbitrary_target=held_karp_bound(costs,upper/2);
        require(R(arbitrary_target.lower_bound)<=optimum,"Incumbent below node optimum cannot invalidate the dual");
        if(n>=3)require(held_karp_bound(costs,upper,32,[]{return true;}).lower_bound==0,"Stopped ascent is conservative");
    }
    require(strengthened,"Held-Karp ascent improves an unpenalized one-tree");
    Polygons p{box(0,0),box(4,5)};
    CycleOneTreeWorkspace workspace;
    std::vector<const Polygon *> regions{&p[0],&p[1]};
    const auto first=workspace.bound(regions,20),cached=workspace.bound(regions,20);
    require(first.lower_bound==10&&first.distance_queries==1&&cached.cached&&cached.lower_bound==10,
        "Exact support distance on the 3-4-5 gap and cached two-region cycle");
    const Polygon contained=box(0.2,0.2,.2,.2);regions[1]=&contained;
    require(workspace.bound(regions,20).lower_bound==0,"Intersecting regions admit zero pair distance");
    const Polygon strip{{-.5,.4},{1.5,.4},{1.5,.6},{-.5,.6}};regions[1]=&strip;
    require(workspace.bound(regions,20).lower_bound==0,"Crossing edges with no interior vertices cannot yield positive separation");
    std::cout<<"One-tree graph enumeration, exact rounding and geometric support tests passed.\n";
}
void memo_cycle_keys() {
    using Key=std::vector<std::pair<size_t,size_t>>;
    auto canonical=[](const Key &input) {
        Key key;for(auto i:tpp::unordered_detail::canonical_cycle_indices(input))key.push_back(input[i]);return key;
    };
    const Key input{{4,3},{1,2},{7,0},{2,5}};const auto reference=canonical(input);
    auto rotated=input;
    for(size_t i=0;i<input.size();++i) {
        require(canonical(rotated)==reference,"Cyclic memo key transports rotations");
        auto reversed=rotated;std::reverse(reversed.begin(),reversed.end());
        require(canonical(reversed)==reference,"Cyclic memo key transports reversal");
        std::rotate(rotated.begin(),rotated.begin()+1,rotated.end());
    }
    auto changed=input;changed[0].second++;
    require(canonical(changed)!=reference,"Memo never aliases different decomposition pieces");
    changed=input;std::swap(changed[0],changed[1]);
    require(canonical(changed)!=reference,"Memo never aliases a different visit order");
}
void cycle_relaxation_interruptions() {
    const Polygons regions{box(-5,0,2,2),box(0,4,2,2),box(5,0,2,2),box(-1,-3,3,2)};
    const auto exact=tpp::tpp_convex_solve_cycle(regions);
    require(exact.status==tpp::ConvexCycleStatus::Optimal,"Adapter interruption fixture has an exact cycle reference");
    const double exact_lower=exact.certificate.lower_bound,exact_upper=exact.certificate.upper_bound;

    tpp::DynamicConvexTppWorkspace immediate_workspace;
    const auto immediate=tpp::solve_relaxation(true,{0,0},{0,0},regions,immediate_workspace,
        1e-7,INFINITY,INFINITY,{},nullptr,{},false,false,false,[]{return true;});
    require(immediate.time_limited&&immediate.path.empty()&&immediate.lower_bound==0&&
        std::isinf(immediate.upper_bound),"Immediate cycle stop returns an empty conservative relaxation");

    size_t checkpoints=0;
    auto count_checkpoints=[&]{++checkpoints;return false;};
    tpp::DynamicConvexTppWorkspace probe_workspace;
    const auto probe=tpp::solve_relaxation(true,{0,0},{0,0},regions,probe_workspace,
        1e-7,INFINITY,INFINITY,{},nullptr,{},false,false,false,count_checkpoints);
    require(!probe.time_limited&&covered(probe.path,regions)&&checkpoints>1,
        "Cycle adapter exposes deterministic checkpoints on a complete fixture");
    const size_t stop_after=checkpoints-1;
    checkpoints=0;
    auto stop_during_oracle=[&]{return ++checkpoints>=stop_after;};
    tpp::DynamicConvexTppWorkspace interrupted_workspace;
    const auto interrupted_result=tpp::solve_relaxation(true,{0,0},{0,0},regions,interrupted_workspace,
        1e-7,INFINITY,INFINITY,{},nullptr,{},false,false,false,stop_during_oracle);
    require(checkpoints==stop_after&&interrupted_result.time_limited,
        "Cycle stop callback interrupts at a deterministic fixture checkpoint");
    require(covered(interrupted_result.path,regions)&&std::isfinite(interrupted_result.upper_bound),
        "Interrupted cycle relaxation retains only a feasible certified path");
    require(interrupted_result.lower_bound<=exact_upper+1e-7&&interrupted_result.upper_bound>=exact_lower-1e-7&&
        std::abs(tpp::unordered_detail::path_length(interrupted_result.path)-interrupted_result.upper_bound)<=1e-7,
        "Interrupted cycle relaxation preserves compatible certified bounds");

    tpp::DynamicConvexTppWorkspace complete_workspace;
    const auto completed=tpp::solve_relaxation(true,{0,0},{0,0},regions,complete_workspace,
        1e-7,INFINITY,INFINITY);
    require(!completed.time_limited&&covered(completed.path,regions)&&
        completed.lower_bound<=exact_upper+1e-7&&completed.upper_bound>=exact_lower-1e-7,
        "A fresh default cycle relaxation completes normally after an interrupted call");
}
void cycle_proposal_bound_contract() {
    const Polygons regions{box(-5,0,2,2),box(0,4,2,2),box(5,0,2,2),box(-1,-3,3,2)};
    const auto exact=tpp::tpp_convex_solve_cycle(regions);
    require(exact.status==tpp::ConvexCycleStatus::Optimal,"Proposal-bound fixture has an exact cycle reference");
    tpp::ConvexCycleDoubleOptions disjoint_options;disjoint_options.proposal_only=true;
    const auto disjoint=tpp::tpp_convex_solve_cycle_disjoint_double(regions,disjoint_options);
    require((disjoint.status==tpp::ConvexCycleStatus::Optimal||disjoint.status==tpp::ConvexCycleStatus::ProposalLimit)&&
        disjoint.rational_feature_recoveries==0&&disjoint.rational_cycle_recoveries==0&&disjoint.rational_anchor_recoveries==0,
        "Disjoint finite proposal cannot launch rational recovery or claim unchecked optimality");
    disjoint_options.refine_contacts=false;
    const auto empty_proposal=tpp::tpp_convex_solve_cycle_disjoint_double(regions,disjoint_options);
    require(empty_proposal.status==tpp::ConvexCycleStatus::ProposalLimit&&empty_proposal.contacts.empty()&&
        empty_proposal.certificate.lower_bound==0&&std::isinf(empty_proposal.certificate.upper_bound),
        "Empty proposal carries a conservative interval rather than a zero-cost feasible claim");

    tpp::ConvexCycleDoubleOptions interrupted_options;
    interrupted_options.proposal_only=true;
    interrupted_options.stop_requested=[]{return true;};
    const auto interrupted=tpp::tpp_convex_solve_cycle_double(regions,interrupted_options);
    require(interrupted.status==tpp::ConvexCycleStatus::Interrupted,
        "A canceled finite proposal remains Interrupted rather than ProposalLimit");
    require(interrupted.contacts.empty()||
        (interrupted.certificate.lower_bound<=exact.certificate.upper_bound&&
         interrupted.certificate.upper_bound>=exact.certificate.lower_bound),
        "Interrupted proposal exposes only compatible certified bounds");

    // Pick a fixture where the finite proposal pass itself has a certified,
    // small but not necessarily closed interval. That makes both the accepted
    // and full-recovery adapter paths observable without timing assumptions.
    const std::vector<Polygons> proposal_fixtures{
        regions,
        {{{0,0},{3,0},{2.5,1.5},{0.2,2}},{{6,1},{8,0.5},{9,2.5},{6.5,3}},
         {{11,-1},{13,0},{12.5,2},{10.5,1.5}},{{5,-5},{7,-5.5},{8,-3.5},{5.5,-3}}},
        {{{-3,0},{0,-1},{1,2},{-2,3}},{{4,1},{7,0},{8,3},{5,4}},
         {{10,-2},{13,-1},{12,2},{9,1}},{{4,-5},{7,-4},{6,-1},{3,-2}}}
    };
    Polygons accepted_regions, fallback_regions;
    size_t proposal_checkpoints=0;
    for(const auto &fixture:proposal_fixtures) {
        tpp::ConvexCycleDoubleOptions options;options.proposal_only=true;
        size_t checks=0;options.stop_requested=[&]{++checks;return false;};
        const auto proposal=tpp::tpp_convex_solve_cycle_double(fixture,options);
        if(proposal.status!=tpp::ConvexCycleStatus::ProposalLimit||proposal.contacts.empty())continue;
        const double gap=proposal.certificate.upper_bound-proposal.certificate.lower_bound;
        if(accepted_regions.empty()&&gap>=0.0&&gap<=1e-6)accepted_regions=fixture;
        if(fallback_regions.empty()&&gap>0.0) {
            fallback_regions=fixture;proposal_checkpoints=checks;
        }
    }
    require(!accepted_regions.empty()&&!fallback_regions.empty(),
        "Fixtures exercise a certified ProposalLimit at both loose and strict declared gaps");

    tpp::DynamicConvexTppWorkspace accepted_workspace;
    const auto accepted=tpp::solve_relaxation(true,{0,0},{0,0},accepted_regions,accepted_workspace,
        1e-6,INFINITY,INFINITY,{},nullptr,{},false,false,false,{},true);
    require(accepted.proposal_calls==1&&accepted.proposal_accepts==1&&!accepted.used_fallback&&
        !accepted.time_limited&&covered(accepted.path,accepted_regions)&&
        accepted.upper_bound-accepted.lower_bound<=1e-6,
        "A certified ProposalLimit meeting the declared tolerance is accepted without rational recovery");
    require(accepted.cycle_timings.rational_recovery_seconds==0.0,
        "Accepted double-only proposal performs no rational recovery");

    tpp::DynamicConvexTppWorkspace workspace;
    const auto tight=tpp::solve_relaxation(true,{0,0},{0,0},regions,workspace,
        0.0,INFINITY,INFINITY,{},nullptr,{},false,false,false,{},true);
    require(tight.proposal_calls==1&&tight.proposal_accepts<=tight.proposal_calls,
        "Tight-bound adapter records one finite proposal and no phantom acceptance");
    require(covered(tight.path,regions)&&
        std::abs(tpp::unordered_detail::path_length(tight.path)-tight.upper_bound)<=1e-7&&
        tight.lower_bound<=exact.certificate.upper_bound+1e-7&&
        tight.upper_bound>=exact.certificate.lower_bound-1e-7,
        "Proposal plus any required complete recovery preserves a feasible path and valid interval");
    if(tight.proposal_accepts) {
        require(tight.dual_cutoff_pruned||tight.upper_bound-tight.lower_bound<=0.0,
            "Proposal is accepted only when its certified interval meets the declared tolerance or cutoff");
    } else if(!tight.time_limited) {
        tpp::DynamicConvexTppWorkspace full_workspace;
        const auto full=tpp::solve_relaxation(true,{0,0},{0,0},regions,full_workspace,
            0.0,INFINITY,INFINITY);
        const double equivalence_tolerance=1e-7*std::max(1.0,full.upper_bound);
        require(tight.used_fallback||
            (std::abs(tight.lower_bound-full.lower_bound)<=equivalence_tolerance&&
             std::abs(tight.upper_bound-full.upper_bound)<=equivalence_tolerance),
            "Unaccepted proposal recovers or matches the complete adapter's certified bounds");
    }

    size_t stage_checks=0;
    auto stop_at_full_phase=[&]{return ++stage_checks>proposal_checkpoints;};
    tpp::DynamicConvexTppWorkspace interrupted_workspace;
    const auto between_phases=tpp::solve_relaxation(true,{0,0},{0,0},fallback_regions,interrupted_workspace,
        0.0,INFINITY,INFINITY,{},nullptr,{},false,false,false,stop_at_full_phase,true);
    require(between_phases.time_limited&&between_phases.proposal_calls==1&&between_phases.proposal_accepts==0&&
        covered(between_phases.path,fallback_regions)&&std::isfinite(between_phases.upper_bound),
        "Cancellation at the full-phase boundary preserves the certified proposal path");
    const auto fallback_exact=tpp::tpp_convex_solve_cycle(fallback_regions);
    require(fallback_exact.status==tpp::ConvexCycleStatus::Optimal,
        "Interrupted full-phase fixture has an exact cycle reference");
    require(between_phases.lower_bound<=fallback_exact.certificate.upper_bound+1e-7&&
        between_phases.upper_bound>=fallback_exact.certificate.lower_bound-1e-7,
        "Cancellation between proposal and recovery retains compatible bounds");

    const auto [enumerated_lower,enumerated_upper]=enumerate(regions);
    tpp::UnorderedTppSolveOptions no_calls;
    no_calls.max_calls=0;
    const auto baseline_start=tpp::tpp_nonconvex_tspn_solve(regions,no_calls);
    no_calls.cycle_primal_starts=true;
    const auto primal_start=tpp::tpp_nonconvex_tspn_solve(regions,no_calls);
    require(covered(baseline_start.path,regions)&&covered(primal_start.path,regions)&&
        baseline_start.calls==0&&primal_start.calls==0&&
        primal_start.upper_bound<=baseline_start.upper_bound+1e-7&&
        primal_start.cycle_primal_start_candidates>0,
        "Optional primal starts preserve a feasible zero-call incumbent and improve or retain its bound");

    tpp::UnorderedTppSolveOptions options;
    options.cycle_proposal_bound=true;
    options.cycle_primal_starts=true;
    const auto searched=tpp::tpp_nonconvex_tspn_solve(regions,options);
    require(searched.cycle_proposal_calls>0&&searched.cycle_proposal_accepts<=searched.cycle_proposal_calls,
        "B&B routes relaxation calls through the opt-in proposal-bound adapter");
    require(searched.cycle_primal_start_candidates>0,
        "Combined proposal-bound and primal-start options exercise the primal candidate generator");
    require(searched.exact&&covered(searched.path,regions)&&
        searched.lower_bound<=enumerated_upper+1e-7&&searched.upper_bound>=enumerated_lower-1e-7&&
        std::abs(searched.upper_bound-enumerated_upper)<=1e-7+1e-9*enumerated_upper,
        "Proposal-bound B&B retains exact exhaustive order/piece result");
}
// A frontier budget smaller than one node overflows on every push. Finishing
// subtrees depth first must still close the gap at the unbudgeted optimum, by
// default and with lazy children (shared proposals). Discarding instead halves
// the frontier on every push: the bounds must still enclose the optimum, and a
// closed gap must agree with the unbudgeted search.
size_t frontier_budget_checks=0;
void frontier_budget() {
    std::mt19937 rng(91026);std::uniform_int_distribution<int> coord(0,30);
    size_t trims=0,completions=0;
    for(size_t trial=0;trial<12;++trial) {
        Polygons p;
        for(size_t i=0;i<8+trial%4;++i)p.push_back(box(coord(rng),coord(rng),1+rng()%3,1+rng()%2));
        if(trial%3==0)p.push_back({{double(coord(rng)),double(coord(rng))}});
        tpp::UnorderedTppSolveOptions exact;exact.max_frontier_bytes=0;exact.relative_gap=1e-9;
        const auto reference=tpp::tpp_nonconvex_tspn_solve(p,exact);
        require(reference.exact,"Unbudgeted reference closes");
        for(const bool lazy:{false,true}) {
            tpp::UnorderedTppSolveOptions finish=exact;finish.max_frontier_bytes=1;
            finish.cycle_lazy=finish.lazy_oracles=lazy;
            const auto finished=tpp::tpp_nonconvex_tspn_solve(p,finish);
            require(finished.exact&&finished.termination==tpp::UnorderedTppTermination::Optimal,"Finishing subtrees closes the gap");
            require(covered(finished.path,p),"Finishing subtrees keeps a feasible tour");
            require(std::abs(finished.upper_bound-reference.upper_bound)<=1e-8*(1+reference.upper_bound),
                "Finishing subtrees reaches the unbudgeted optimum");
            require(finished.frontier_discarded_nodes==0&&!std::isfinite(finished.frontier_discarded_bound),"Finishing subtrees discards nothing");
            completions+=finished.frontier_completions;
            ++frontier_budget_checks;
        }
        tpp::UnorderedTppSolveOptions tight=exact;tight.max_frontier_bytes=1;
        tight.frontier_overflow=tpp::UnorderedFrontierOverflow::Discard;
        const auto bounded=tpp::tpp_nonconvex_tspn_solve(p,tight);
        require(covered(bounded.path,p),"Budgeted search keeps a feasible tour");
        require(bounded.lower_bound<=reference.upper_bound+1e-9*(1+reference.upper_bound),"Budgeted lower bound stays below the optimum");
        require(bounded.upper_bound>=reference.lower_bound-1e-9*(1+reference.lower_bound),"Budgeted upper bound stays above the optimum");
        trims+=bounded.frontier_trims;
        require(bounded.exact==(bounded.termination==tpp::UnorderedTppTermination::Optimal),"Budget termination is consistent");
        require(bounded.exact||bounded.termination==tpp::UnorderedTppTermination::MemoryLimit,"An open budgeted search reports MemoryLimit");
        require(!bounded.exact||bounded.lower_bound<=bounded.frontier_discarded_bound||!std::isfinite(bounded.frontier_discarded_bound)
            ||bounded.frontier_discarded_bound>=bounded.upper_bound-1e-9*bounded.upper_bound-1e-7,"A closed gap is not capped by discarded nodes");
        ++frontier_budget_checks;
    }
    require(trims>0,"A one-byte budget trims the frontier");
    require(completions>0,"A one-byte budget finishes subtrees depth first");
}
// Subtree threads with a one-byte budget get the root as their only seed, so
// idle threads live on donations; they must close at the unbudgeted optimum,
// by default and with lazy children. A search stopped by a call cap leaves a
// checkpoint; resumed with another thread count it closes at the same optimum
// and removes the file. A checkpoint written with a 1% gap keeps the bound of
// the subtrees it pruned: resumed with that gap the bound stays below the
// optimum, and a resume asking for a smaller gap is refused.
size_t subtree_checks=0,checkpoint_resumes=0,loose_resumes=0;
void loose_resume(const Polygons &p,double optimum,const std::string &file) {
    tpp::UnorderedTppSolveOptions loose;loose.relative_gap=0.01;loose.max_frontier_bytes=1;loose.subtree_threads=1;
    loose.checkpoint_file=file;loose.cycle_lazy=loose.lazy_oracles=true;loose.max_calls=10;
    std::filesystem::remove(file);
    const auto stopped=tpp::tpp_nonconvex_tspn_solve(p,loose);
    if(stopped.exact||!std::filesystem::exists(file))return;
    auto tighter=loose;tighter.relative_gap=1e-9;tighter.max_calls=std::numeric_limits<size_t>::max();
    bool refused=false;
    try{tpp::tpp_nonconvex_tspn_solve(p,tighter);}catch(const std::invalid_argument &){refused=true;}
    require(refused,"A resume asking for a smaller gap than its checkpoint's is refused");
    auto same=loose;same.max_calls=std::numeric_limits<size_t>::max();
    const auto resumed=tpp::tpp_nonconvex_tspn_solve(p,same);
    require(resumed.checkpoint_resumed&&covered(resumed.path,p)&&resumed.lower_bound<=optimum+1e-9*(1+optimum),
        "A bound resumed from a checkpoint that pruned with a gap stays below the optimum");
    ++loose_resumes;
}
void subtree_threads() {
    std::mt19937 rng(91027);std::uniform_int_distribution<int> coord(0,30);
    const auto directory=std::filesystem::temp_directory_path()/
        ("tpp-subtree-tests-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory);
    {
        // Ten rectangles whose 1% checkpoint, resumed, used to claim 82.6559
        // against an optimum of 82.4447 (review of 2026-10-27).
        Polygons p;
        for(const auto &[x,y,w,h]:std::vector<std::array<double,4>>{{15,6,3,1},{19,28,2,2},{2,11,2,1},{15,10,3,1},{24,13,2,1},
            {26,22,1,1},{3,26,1,1},{25,6,3,1},{7,13,3,2},{12,2,2,2}})p.push_back(box(x,y,w,h));
        tpp::UnorderedTppSolveOptions exact;exact.max_frontier_bytes=0;exact.relative_gap=1e-9;
        const auto reference=tpp::tpp_nonconvex_tspn_solve(p,exact);
        require(reference.exact,"Unbudgeted reference closes");
        loose_resume(p,reference.upper_bound,(directory/"loose-review.ckpt").string());
        require(loose_resumes==1,"The review's checkpoint case leaves a checkpoint to resume");
    }
    size_t donations=0;
    for(size_t trial=0;trial<10;++trial) {
        Polygons p;
        for(size_t i=0;i<8+trial%4;++i)p.push_back(box(coord(rng),coord(rng),1+rng()%3,1+rng()%2));
        if(trial%3==0)p.push_back({{double(coord(rng)),double(coord(rng))}});
        tpp::UnorderedTppSolveOptions exact;exact.max_frontier_bytes=0;exact.relative_gap=1e-9;
        const auto reference=tpp::tpp_nonconvex_tspn_solve(p,exact);
        require(reference.exact,"Unbudgeted reference closes");
        auto at_optimum=[&](const tpp::UnorderedTppSolveResult &r) {
            return r.exact&&r.termination==tpp::UnorderedTppTermination::Optimal&&covered(r.path,p)
                &&std::abs(r.upper_bound-reference.upper_bound)<=1e-8*(1+reference.upper_bound);
        };
        for(const bool lazy:{false,true})for(const size_t threads:{size_t(2),size_t(4)}) {
            auto options=exact;options.max_frontier_bytes=1;options.subtree_threads=threads;
            options.cycle_lazy=options.lazy_oracles=lazy;
            const auto threaded=tpp::tpp_nonconvex_tspn_solve(p,options);
            require(at_optimum(threaded),"Subtree threads close at the unbudgeted optimum");
            require(threaded.subtree_threads==threads&&threaded.subtree_seeds>=1,"The frontier went to the subtree threads");
            donations+=threaded.subtree_donations;++subtree_checks;
        }
        const auto file=(directory/("trial-"+std::to_string(trial)+".ckpt")).string();
        auto first=exact;first.max_frontier_bytes=1;first.subtree_threads=2;first.checkpoint_file=file;
        first.cycle_lazy=first.lazy_oracles=true;first.max_calls=std::max<size_t>(3,reference.calls/3);
        const auto partial=tpp::tpp_nonconvex_tspn_solve(p,first);
        require(covered(partial.path,p),"A capped subtree search keeps a feasible tour");
        require(partial.lower_bound<=reference.upper_bound+1e-9*(1+reference.upper_bound),"A capped subtree bound stays below the optimum");
        if(partial.exact) { require(!std::filesystem::exists(file),"A closed search leaves no checkpoint");continue; }
        require(std::filesystem::exists(file)&&partial.checkpoint_writes>=1,"An open search leaves a checkpoint");
        auto second=first;second.max_calls=std::numeric_limits<size_t>::max();second.subtree_threads=3;
        const auto resumed=tpp::tpp_nonconvex_tspn_solve(p,second);
        require(resumed.checkpoint_resumed&&at_optimum(resumed),"A resumed search closes at the optimum");
        require(resumed.checkpoint_prior_nodes>=1,"A resumed search knows the work already done");
        require(!std::filesystem::exists(file),"A closed search removes its checkpoint");
        ++checkpoint_resumes;
        loose_resume(p,reference.upper_bound,(directory/("loose-"+std::to_string(trial)+".ckpt")).string());
    }
    require(donations>0,"Busy subtree threads give nodes to idle ones");
    require(checkpoint_resumes>0,"Some capped searches resumed from their checkpoints");
    std::filesystem::remove_all(directory);
}
// A subtree thread that throws loses its open nodes. No checkpoint may be
// written after that: the file stays the last good one, and resuming it closes
// at the optimum. Faults are injected at every point where a thread holds
// nodes that the shared state does not, in one and in two threads, and in the
// middle of a checkpoint's own write.
size_t fault_checks=0;
std::string file_bytes(const std::string &file) {
    std::ifstream in(file,std::ios::binary);
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
void failed_subtree_threads() {
    const auto directory=std::filesystem::temp_directory_path()/
        ("tpp-fault-tests-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory);
    const auto file=(directory/"fault.ckpt").string();
    std::mt19937 rng(91222);std::uniform_int_distribution<int> coord(0,30);
    const std::vector<std::string> points={"expand","donate","copy","acknowledge","acknowledged","release","leave","left","write"};
    std::map<std::string,size_t> injected;
    for(size_t trial=0;trial<4;++trial) {
        Polygons p;
        for(size_t i=0;i<10;++i)p.push_back(box(coord(rng),coord(rng),1+rng()%3,1+rng()%2));
        tpp::UnorderedTppSolveOptions exact;exact.max_frontier_bytes=0;exact.relative_gap=1e-9;
        const auto reference=tpp::tpp_nonconvex_tspn_solve(p,exact);
        require(reference.exact,"Fault injection: the reference closes");
        // A poor initial tour, so that lost nodes would change the result.
        Polygon poor;for(const auto &region:p)poor.push_back(region[0]);
        poor.push_back(poor.front());
        for(const auto &point:points)for(const size_t failures:{size_t(1),size_t(2)}) {
            if(point=="write"&&failures>1)continue;
            const bool leaving=point=="release"||point=="leave"||point=="left";
            auto options=exact;options.max_frontier_bytes=1;options.subtree_threads=3;options.initial_path=poor;
            options.cycle_lazy=options.lazy_oracles=true;
            options.checkpoint_file=file;options.checkpoint_interval_seconds=1e-6;
            if(leaving)options.max_calls=std::max<size_t>(20,reference.calls);
            std::atomic<size_t> left_to_fail{failures},attempts{0};
            std::atomic<bool> good{false},faulted{false};
            bool late=false,wrote_late=false;std::string last;
            options.subtree_fault=[&](const char *name,size_t) {
                const std::string here=name;
                if(here=="checkpoint") { late=faulted;attempts+=late; }
                if(here=="written") { wrote_late|=late;last=file_bytes(file);good=true; }
                if(here=="expand") {
                    // Slow enough for some checkpoints, and after a fault the
                    // surviving threads wait for the next attempt.
                    std::this_thread::sleep_for(std::chrono::microseconds(300));
                    for(int k=0;k<200&&faulted&&attempts<2;++k)std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if(here==point&&good) {
                    size_t count=left_to_fail;
                    while(count&&!left_to_fail.compare_exchange_weak(count,count-1));
                    if(count) { faulted=true;throw std::bad_alloc(); }
                }
            };
            std::filesystem::remove(file);
            bool failed=false;
            try { tpp::tpp_nonconvex_tspn_solve(p,options); } catch(const std::bad_alloc &) { failed=true; }
            require(failed==faulted,"Fault injection: the run reports the failed thread");
            if(!failed)continue;
            // A thread that throws after leaving its nodes lost none of them.
            require(point=="left"||!wrote_late,"Fault injection: no checkpoint after a failed thread ("+point+")");
            require(!last.empty()&&file_bytes(file)==last,"Fault injection: the last good checkpoint stays ("+point+")");
            require(!std::filesystem::exists(file+".tmp"),"Fault injection: no partial checkpoint is left");
            auto resume=options;resume.subtree_fault=nullptr;resume.initial_path.reset();resume.checkpoint_interval_seconds=600;
            resume.max_calls=std::numeric_limits<size_t>::max();
            const auto resumed=tpp::tpp_nonconvex_tspn_solve(p,resume);
            require(resumed.checkpoint_resumed&&resumed.exact&&covered(resumed.path,p)
                &&std::abs(resumed.upper_bound-reference.upper_bound)<=1e-8*(1+reference.upper_bound)
                &&resumed.lower_bound<=reference.upper_bound,"Fault injection: the resumed search closes at the optimum ("+point+")");
            ++injected[point];++fault_checks;
        }
    }
    for(const auto &point:points)require(injected[point]>0,"Fault injection: no fault reached "+point);
    std::filesystem::remove_all(directory);
}
// A checkpoint stores convex pieces as indices. A resume that would number them
// differently (holes kept or filled, vertices merged with another tolerance,
// another decomposition), a file of an older format and a damaged file are
// refused; the unchanged search resumes and closes.
size_t checkpoint_refusals=0;
void checkpoint_identity() {
    const auto directory=std::filesystem::temp_directory_path()/
        ("tpp-identity-tests-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory);
    const auto file=(directory/"identity.ckpt").string();
    std::mt19937 rng(91223);std::uniform_int_distribution<int> coord(0,24);
    size_t decomposed=0,trial=0;
    // The random instances depend on the standard library, and few checkpoints have an
    // open node that names a piece: draw more instances until one does.
    for(;trial<6||(decomposed==0&&trial<200);++trial) {
        std::vector<tpp::TspnRegion> regions;
        for(size_t i=0;i<9;++i) {
            const double x=coord(rng),y=coord(rng);
            if(i%3==0)regions.push_back({{box(x,y,8,8),{box(x+1,y+1,6,6)}}});  // a frame
            else regions.push_back({{Polygon{{x,y},{x+6,y},{x+6,y+1},{x+1,y+1},{x+1,y+6},{x,y+6}},{}}});  // an L
        }
        tpp::UnorderedTppSolveOptions exact;exact.max_frontier_bytes=0;exact.relative_gap=1e-9;
        const auto reference=tpp::tpp_nonconvex_tspn_solve_regions(regions,exact);
        require(reference.exact,"Checkpoint identity: the reference closes");
        auto options=exact;options.max_frontier_bytes=1;options.subtree_threads=2;options.checkpoint_file=file;
        options.max_calls=std::max<size_t>(3,reference.calls/2);
        std::filesystem::remove(file);
        if(tpp::tpp_nonconvex_tspn_solve_regions(regions,options).exact)continue;
        const auto saved=file_bytes(file);
        options.max_calls=std::numeric_limits<size_t>::max();
        auto refused=[&](const tpp::UnorderedTppSolveOptions &changed,const std::string &what) {
            const auto before=file_bytes(file);
            bool thrown=false;
            try { tpp::tpp_nonconvex_tspn_solve_regions(regions,changed); } catch(const std::exception &) { thrown=true; }
            require(thrown,"Checkpoint identity: refused with "+what);
            require(file_bytes(file)==before,"Checkpoint identity: a refused file is not touched");
            ++checkpoint_refusals;
        };
        auto holes=options;holes.region_hole_removal=false;refused(holes,"holes kept");
        auto tolerance=options;tolerance.feasibility_tolerance*=2;refused(tolerance,"another tolerance");
        auto store=[&](const std::string &bytes) { std::ofstream(file,std::ios::binary)<<bytes; };
        for(const char format:{'1','2'}) { auto old=saved;old[7]=format;store(old);refused(options,"an older format"); }
        for(size_t k=0;k<8;++k) { auto damaged=saved;damaged[8+(rng()%(saved.size()-8))]^=char(1<<(rng()%8));store(damaged);refused(options,"a damaged file"); }
        store(saved.substr(0,saved.size()-3));refused(options,"a truncated file");
        // Another hash of the pieces of every decomposed region, with a valid checksum.
        auto other=saved;uint64_t points=0;std::memcpy(&points,&saved[62],8);
        const size_t hashes=62+8+16*points+8;bool any=false;
        for(size_t j=0;j<regions.size();++j) {
            uint64_t hash=0;std::memcpy(&hash,&other[hashes+8*j],8);
            if(hash) { hash^=2;any=true;std::memcpy(&other[hashes+8*j],&hash,8); }
        }
        uint64_t checksum=1469598103934665603ULL;
        for(size_t i=8;i+8<other.size();++i) { checksum^=static_cast<unsigned char>(other[i]);checksum*=1099511628211ULL; }
        std::memcpy(&other[other.size()-8],&checksum,8);
        if(any) {
            // Refused if an open node names a piece; otherwise no index is used.
            store(other);bool thrown=false;
            try {
                const auto resumed=tpp::tpp_nonconvex_tspn_solve_regions(regions,options);
                require(resumed.exact&&std::abs(resumed.upper_bound-reference.upper_bound)<=1e-8*(1+reference.upper_bound),
                    "Checkpoint identity: a resume without named pieces closes at the optimum");
            } catch(const std::invalid_argument &) { thrown=true; }
            decomposed+=thrown;checkpoint_refusals+=thrown;
        }
        store(saved);
        const auto resumed=tpp::tpp_nonconvex_tspn_solve_regions(regions,options);
        require(resumed.checkpoint_resumed&&resumed.exact&&std::abs(resumed.upper_bound-reference.upper_bound)<=1e-8*(1+reference.upper_bound),
            "Checkpoint identity: the unchanged search resumes and closes at the optimum");
    }
    require(decomposed>0,"Checkpoint identity: another numbering of the pieces is refused");
    std::filesystem::remove_all(directory);
}
// Holes and disconnected regions (docs/algorithms/tspn.md).
using Regions=std::vector<tpp::TspnRegion>;
double signed_area(const Polygon &ring) {
    double area=0;for(size_t i=0;i<ring.size();++i)area+=ring[i].cross(ring[(i+1)%ring.size()]);return area/2;
}
tpp::unordered_detail::RegionShape shape_of(const tpp::TspnRegion &region) {
    tpp::unordered_detail::RegionShape shape;
    for(const auto &component:region) {
        auto outer=component.outer;
        if(outer.size()>=3&&signed_area(outer)<0)std::reverse(outer.begin(),outer.end());
        shape.components.push_back(outer);
        auto holes=component.holes;
        for(auto &hole:holes)if(signed_area(hole)<0)std::reverse(hole.begin(),hole.end());
        shape.holes.push_back(holes);
    }
    return shape;
}
bool covered_regions(const Polygon &q,const Regions &regions) {
    return q.size()>=2&&q.front()==q.back()&&std::all_of(regions.begin(),regions.end(),[&](const auto &region) {
        return tpp::unordered_detail::region_contact(q,shape_of(region),1e-8).distance<=1e-8;
    });
}
// Exhaustive cyclic orders and pieces, the pieces from the same decomposition.
std::pair<double,double> enumerate_regions(const Regions &regions) {
    if(regions.size()<2)return {0,0};
    std::vector<std::vector<Polygon>> pieces;
    for(const auto &region:regions)pieces.push_back(tpp::unordered_detail::region_convex_pieces(shape_of(region)));
    std::vector<size_t> order(regions.size());std::iota(order.begin(),order.end(),0);
    double lower=INFINITY,upper=INFINITY;
    do {
        Polygons selected;
        std::function<void(size_t)> visit=[&](size_t i) {
            if(i==regions.size()) {
                const auto r=tpp::tpp_convex_solve_cycle(selected);
                require(r.status==tpp::ConvexCycleStatus::Optimal,"Region enumeration cycle oracle");
                lower=std::min(lower,r.certificate.lower_bound);upper=std::min(upper,r.certificate.upper_bound);return;
            }
            for(const auto &piece:pieces[order[i]]){selected.push_back(piece);visit(i+1);selected.pop_back();}
        };
        visit(0);
    } while(std::next_permutation(order.begin()+1,order.end()));
    return {lower,upper};
}
size_t region_cases=0,region_decompositions=0,region_hole_fills=0;
void check_regions(const Regions &regions,bool hole_kept=true) {
    const auto [lower,upper]=enumerate_regions(regions);
    auto agrees=[&](const tpp::UnorderedTppSolveResult &r,bool exact) {
        return covered_regions(r.path,regions)&&r.lower_bound<=upper+1e-7&&r.upper_bound>=lower-1e-7
            &&(!exact||(r.exact&&std::abs(r.upper_bound-upper)<=1e-7+1e-9*upper));
    };
    const auto r=tpp::tpp_nonconvex_tspn_solve_regions(regions);
    require(agrees(r,true),"Regions: B&B against exhaustive orders and pieces");
    require(!hole_kept||r.general_regions>0,"Regions: a general region remains");
    region_hole_fills+=r.region_holes_filled;
    for(auto storage:{tpp::UnorderedSequenceStorage::Native,tpp::UnorderedSequenceStorage::Deltas}) {
        tpp::UnorderedTppSolveOptions options;options.sequence_storage=storage;
        const auto alternative=tpp::tpp_nonconvex_tspn_solve_regions(regions,options);
        require(alternative.lower_bound==r.lower_bound&&alternative.upper_bound==r.upper_bound&&alternative.calls==r.calls,
            "Regions: sequence storage preserves the search");
    }
    tpp::UnorderedTppSolveOptions parallel;parallel.threads=2;
    require(agrees(tpp::tpp_nonconvex_tspn_solve_regions(regions,parallel),true),"Regions: parallel siblings");
    tpp::UnorderedTppSolveOptions dfs;dfs.search_strategy=tpp::UnorderedSearchStrategy::DfsBfs;
    require(agrees(tpp::tpp_nonconvex_tspn_solve_regions(regions,dfs),true),"Regions: DFS/BFS");
    tpp::UnorderedTppSolveOptions portfolio;portfolio.portfolio=true;
    require(agrees(tpp::tpp_nonconvex_tspn_solve_regions(regions,portfolio),true),"Regions: portfolio");
    tpp::UnorderedTppSolveOptions ils;ils.primal_ils_fraction=0.02;ils.max_seconds=2;ils.primal_ils_reorder=3;ils.primal_ils_swap=true;
    require(agrees(tpp::tpp_nonconvex_tspn_solve_regions(regions,ils),true),"Regions: primal ILS");
    tpp::UnorderedTppSolveOptions heuristics;heuristics.bidirectional_initial_heuristic=true;heuristics.sampled_perimeter_initial_heuristic=true;
    heuristics.relocate_initial_heuristic=true;heuristics.cycle_primal_starts=true;
    require(agrees(tpp::tpp_nonconvex_tspn_solve_regions(regions,heuristics),true),"Regions: initial heuristics");
    for(size_t cap:{0,1,3,10}) {
        tpp::UnorderedTppSolveOptions options;options.max_calls=cap;
        const auto limited=tpp::tpp_nonconvex_tspn_solve_regions(regions,options);
        require((limited.path.empty()||covered_regions(limited.path,regions))&&limited.calls<=cap
            &&limited.lower_bound<=upper+1e-7&&limited.upper_bound>=lower-1e-7,"Regions: interrupted bounds");
    }
    region_decompositions+=r.decomposition_branches>0;
    ++region_cases;
}
void holed_decompositions() {
    std::mt19937 rng(171226);
    std::uniform_real_distribution<double> unit(0,1);
    std::uniform_int_distribution<int> grid(-4,3);
    size_t checked=0;
    for(size_t trial=0;trial<200;++trial) {
        Polygon outer;
        if(trial%3==0)outer=box(-6,-6,12,12);
        else {
            // A star polygon whose edges stay outside the disk of radius 5.2.
            const size_t m=12+trial%9;
            for(size_t i=0;i<m;++i) {
                const double angle=2*M_PI*(i+0.4*unit(rng))/m,radius=6+4*unit(rng);
                outer.push_back({radius*std::cos(angle),radius*std::sin(angle)});
            }
        }
        if(trial%2)std::reverse(outer.begin(),outer.end());
        Polygons holes;
        for(size_t attempt=0;attempt<4+trial%5;++attempt) {
            // Integer boxes and L-shapes (many collinear configurations), each in [-4,3.5].
            const double x=trial%4==1?grid(rng):-3.5+6*unit(rng),y=trial%4==1?grid(rng):-3.5+6*unit(rng);
            Polygon hole=attempt%3==2?Polygon{{x,y},{x+1,y},{x+1,y+.5},{x+.5,y+.5},{x+.5,y+1},{x,y+1}}:box(x,y,1,1);
            bool apart=true;
            for(const auto &other:holes) {
                double ax=INFINITY,ay=INFINITY,bx=-INFINITY,by=-INFINITY;for(auto v:other){ax=std::min(ax,v.x);ay=std::min(ay,v.y);bx=std::max(bx,v.x);by=std::max(by,v.y);}
                if(!(x+1<ax||x>bx||y+1<ay||y>by))apart=false;
            }
            if(!apart)continue;
            if(attempt%2)std::reverse(hole.begin(),hole.end());
            holes.push_back(hole);
        }
        const auto pieces=tpp::decompose_polygon_with_holes(outer,holes);
        double area=std::abs(signed_area(outer)),covered_area=0;
        for(const auto &hole:holes)area-=std::abs(signed_area(hole));
        std::vector<Vector2> inputs=outer;for(const auto &hole:holes)inputs.insert(inputs.end(),hole.begin(),hole.end());
        for(const auto &piece:pieces) {
            require(piece.size()>=3,"Hole decomposition: pieces are polygons");
            for(size_t i=0;i<piece.size();++i) {
                require(tpp::unordered_detail::turn_sign(piece[i],piece[(i+1)%piece.size()],piece[(i+2)%piece.size()])>=0,
                    "Hole decomposition: convex counterclockwise pieces");
                require(std::find(inputs.begin(),inputs.end(),piece[i])!=inputs.end(),"Hole decomposition: input vertices only");
            }
            covered_area+=signed_area(piece);
        }
        require(std::abs(covered_area-area)<=1e-9*area,"Hole decomposition: pieces have the region's area");
        // Interior points lie in exactly one piece's interior (or on piece boundaries).
        for(size_t sample=0;sample<200;++sample) {
            const Vector2 q{-10+20*unit(rng),-10+20*unit(rng)};
            const bool in_region=tpp::unordered_detail::strictly_inside(q,outer)&&std::none_of(holes.begin(),holes.end(),
                [&](const auto &hole){return tpp::unordered_detail::strictly_inside(q,hole)||tpp::unordered_detail::contact(Polygon{q,q},hole,0).distance<=0;});
            size_t strictly=0,closed=0;
            for(const auto &piece:pieces) {
                strictly+=tpp::unordered_detail::strictly_inside(q,piece);
                closed+=tpp::unordered_detail::contact(Polygon{q,q},piece,0).distance<=0;
            }
            require(strictly<=1,"Hole decomposition: piece interiors are disjoint");
            require(!in_region||closed>=1,"Hole decomposition: pieces cover the region");
            require(in_region||strictly==0||!tpp::unordered_detail::strictly_inside(q,outer)||closed>=1,"Hole decomposition: no piece interior outside the region");
            if(strictly)require(in_region,"Hole decomposition: no piece interior in a hole or outside");
        }
        ++checked;
    }
    require(checked==200,"Hole decompositions checked");
}
void holes_and_components() {
    using tpp::TspnRegion;
    auto plain=[](Polygon p){return TspnRegion{{p,{}}};};
    const TspnRegion ring{{box(0,0,10,10),{box(2,2,6,6)}}};
    // The other regions lie in the hole: the tour must reach the hole's boundary.
    const Regions courtyard{ring,plain(box(3,4.5,1,1)),plain(box(6,4.5,1,1))};
    const auto r=tpp::tpp_nonconvex_tspn_solve_regions(courtyard);
    require(r.exact&&std::abs(r.upper_bound-(2+2*std::sqrt(7.25)))<=1e-7&&r.region_holes==1&&r.region_holes_filled==0
        &&r.general_regions==1,"Courtyard: the hole's boundary is visited");
    check_regions(courtyard);
    // A region outside the hole: no tour needs it, and the hole is filled.
    const Regions outside{ring,plain(box(3,4.5,1,1)),plain(box(6,4.5,1,1)),plain(box(12,4,1,1))};
    const auto filled=tpp::tpp_nonconvex_tspn_solve_regions(outside);
    const auto solid=tpp::tpp_nonconvex_tspn_solve({box(0,0,10,10),box(3,4.5,1,1),box(6,4.5,1,1),box(12,4,1,1)});
    require(filled.region_holes_filled==1&&filled.general_regions==0&&filled.upper_bound==solid.upper_bound
        &&filled.lower_bound==solid.lower_bound&&filled.calls==solid.calls&&filled.path==solid.path,
        "A hole no tour needs is filled: the search of the plain polygon");
    // Plain regions through the regions API: identical searches.
    for(const auto &p:{Polygons{box(0,0,2,2),box(1,1,2,2),box(.5,.5,1,1)},Polygons{{{0,0},{6,0},{6,6},{4,6},{4,2},{2,2},{2,6},{0,6}},box(2.5,3,1,1)},
        Polygons{{{1.5,.5}},box(0,0,3,3),{{-2,5},{4,6}}}}) {
        Regions regions;for(const auto &q:p)regions.push_back(plain(q));
        const auto a=tpp::tpp_nonconvex_tspn_solve(p),b=tpp::tpp_nonconvex_tspn_solve_regions(regions);
        require(a.upper_bound==b.upper_bound&&a.lower_bound==b.lower_bound&&a.calls==b.calls&&a.nodes==b.nodes&&a.path==b.path
            &&a.cycle_point_anchor==b.cycle_point_anchor,"Plain regions: the same search");
    }
    // Disconnected regions: either component may be visited.
    check_regions({TspnRegion{{box(0,0),{}},{box(10,0),{}}},plain(box(4,4)),plain(box(8,6))},false);
    check_regions({TspnRegion{{box(0,0),{}},{box(10,0),{}},{Polygon{{5,9}},{}}},plain(box(4,4)),plain(box(6,-3))},false);
    check_regions({TspnRegion{{Polygon{{0,0},{0,6}},{}},{Polygon{{9,0}},{}}},plain(box(4,2)),TspnRegion{{box(2,7),{}},{box(7,-2),{}}}},false);
    // Several components with holes, including a component inside another's hole.
    check_regions({TspnRegion{{box(0,0,10,10),{box(2,2,6,6)}},{box(4.5,4.5,1,1),{}}},plain(box(3,3,1,1)),plain(box(6,3.5,1,1))});
    // Each box lies outside the other hole, which is then filled.
    check_regions({TspnRegion{{box(0,0,10,10),{box(1,1,3,8),box(6,1,3,8)}}},plain(box(2,4,1,1)),plain(box(7,4,1,1))},false);
    check_regions({TspnRegion{{{{0,0},{9,0},{9,9},{5,9},{5,6},{4,6},{4,9},{0,9}},{box(1,1,2,2),box(6,1,2,3)}}},
        plain(box(1.5,1.5,1,1)),plain(box(6.5,1.5,1,2))},false);
    // Both holes stay: each other region has a component in each hole.
    const TspnRegion two_holes{{box(0,0,10,10),{box(1,1,3,8),box(6,1,3,8)}}};
    const Regions split{two_holes,TspnRegion{{box(2,4,1,1),{}},{box(7,4,1,1),{}}},TspnRegion{{box(2,6,1,1),{}},{box(7,2,1,1),{}}}};
    const auto both=tpp::tpp_nonconvex_tspn_solve_regions(split);
    require(both.region_holes==2&&both.region_holes_filled==0,"Two holes that every other region meets stay");
    check_regions(split);
    // A point region anchors the tour; the hole stays (both others meet it).
    const Regions anchored{ring,TspnRegion{{Polygon{{4,5}},{}}},plain(box(6,4.5,1,1))};
    const auto a=tpp::tpp_nonconvex_tspn_solve_regions(anchored);
    require(a.exact&&a.cycle_point_anchor==1&&covered_regions(a.path,anchored)&&a.general_regions==1
        &&std::abs(a.upper_bound-enumerate_regions(anchored).second)<=1e-7,"A point anchor with a holed region");
    // Endpoint paths: the fixed endpoints count as regions outside a hole.
    const auto inside=tpp::tpp_nonconvex_unordered_solve_regions({4,5},{6,5},{ring});
    require(inside.exact&&std::abs(inside.upper_bound-6)<=1e-9&&inside.region_holes_filled==0,
        "Endpoint path from a hole: the hole's boundary");
    const auto across=tpp::tpp_nonconvex_unordered_solve_regions({-1,5},{6,5},{ring});
    require(across.exact&&std::abs(across.upper_bound-7)<=1e-9&&across.region_holes_filled==1,"Endpoint outside: the hole is filled");
    // Random rings with boxes inside and outside the hole, and split regions.
    std::mt19937 rng(171227);std::uniform_int_distribution<int> coord(3,6);
    for(size_t trial=0;trial<8;++trial) {
        Regions regions{TspnRegion{{box(0,0,10,10),{box(2,2,6,6)}}}};
        for(size_t i=0;i<1+trial%2;++i)regions.push_back(plain(box(coord(rng),coord(rng),1,1)));
        if(trial%3==1)regions.push_back(TspnRegion{{box(coord(rng),coord(rng),1,1),{}},{box(-4,coord(rng),1,1),{}}});
        if(trial%4==3)regions.push_back(TspnRegion{{Polygon{{double(coord(rng)),4}},{}},{box(12,2,1,1),{}}});
        check_regions(regions,false);
    }
    // Invalid inputs.
    for(const auto &bad:{Regions{TspnRegion{}},Regions{TspnRegion{{box(0,0),{}}},TspnRegion{{Polygon{{0,0},{1,1}},{box(0,0)}}}},
        Regions{TspnRegion{{box(0,0,4,4),{Polygon{{1,1},{2,2},{3,3}}}}},plain(box(1,1))}}) {
        bool rejected=false;try{tpp::tpp_nonconvex_tspn_solve_regions(bad);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"Invalid regions rejected");
    }
}
void strict_certificate() {
    using tpp::unordered_detail::segments_meet;using tpp::unordered_detail::path_meets_region;
    using tpp::unordered_detail::path_meets_shape;using tpp::unordered_detail::RegionShape;
    require(segments_meet({0,0},{2,2},{0,2},{2,0})&&segments_meet({0,0},{1,0},{1,0},{2,5})&&segments_meet({0,0},{4,0},{1,0},{2,0})
        &&!segments_meet({0,0},{1,0},{2,0},{3,0})&&segments_meet({1,1},{1,1},{0,0},{2,2})&&!segments_meet({1,1},{1,1},{0,0},{2,2.5}),
        "Strict: closed segments, collinear and degenerate cases");
    // A segment one ulp short of the square does not meet it; one that ends on its edge does.
    require(!path_meets_region({{-1,.5},{std::nextafter(0.0,-1.0),.5}},box(0,0,1,1))&&path_meets_region({{-1,.5},{0,.5}},box(0,0,1,1))
        &&path_meets_region({{.2,.2},{.3,.3}},box(0,0,1,1))&&path_meets_region({{-1,-1},{1,1}},{{0,0}})
        &&!path_meets_region({{-1,-1},{1,std::nextafter(1.0,2.0)}},{{0,0}}),"Strict: exact visits of points and polygons");
    const RegionShape ring{{box(0,0,10,10)},{{box(2,2,6,6)}}};
    require(!path_meets_shape({{3,3},{5,5},{3,3}},ring)&&path_meets_shape({{3,3},{8,8},{3,3}},ring)
        &&path_meets_shape({{1,1},{1.5,1.5}},ring)&&!path_meets_shape({{-3,-3},{-1,-1}},ring),"Strict: a tour inside a hole misses the ring");
    // Random instances far from the origin, whose normalization rounds every vertex.
    std::mt19937 rng(20261217);std::uniform_real_distribution<double> pos(0,20),size(.5,3);
    for(size_t trial=0;trial<40;++trial) {
        const double offset=trial%2?123456.789:0.1;
        Polygons p;
        for(size_t i=0;i<4+trial%5;++i) {
            const double x=offset+pos(rng),y=offset+pos(rng),w=size(rng),h=size(rng);
            if(i%3==2)p.push_back({{x,y},{x+w,y},{x+w,y+h},{x+w/2,y+h/3},{x,y+h}});
            else p.push_back(box(x,y,w,h));
        }
        tpp::UnorderedTppSolveOptions plain,strict;plain.strict_certificate=false;require(strict.strict_certificate,"Strict: the default");
        plain.relative_gap=strict.relative_gap=1e-7;
        const auto a=tpp::tpp_nonconvex_tspn_solve(p,plain),b=tpp::tpp_nonconvex_tspn_solve(p,strict);
        for(const auto &region:p)require(path_meets_region(b.path,region),"Strict: every region met exactly");
        require(b.path.front()==b.path.back(),"Strict: closed tour");
        double length=0;for(size_t i=0;i+1<b.path.size();++i)length+=b.path[i].distance_to(b.path[i+1]);
        require(b.upper_bound>=length&&b.lower_bound<=a.lower_bound&&b.lower_bound<=b.upper_bound,"Strict: bounds enclose the tour");
        require(b.upper_bound-a.upper_bound<=1e-9*(1+a.upper_bound)&&a.lower_bound-b.lower_bound<=1e-9*(1+a.lower_bound),
            "Strict: bounds within rounding of the plain ones");
        require(a.exact==b.exact,"Strict: same certificate status at a gap above rounding");
    }
    // A large tolerance accepts tours that miss regions; the strict tour reaches them.
    tpp::UnorderedTppSolveOptions loose;loose.feasibility_tolerance=1e-2;loose.strict_certificate=true;loose.relative_gap=1e-3;
    const Polygons far{box(0,0,1,1),box(5,0,1,1),box(2.5,4,1,1),{{2.9,-0.004},{3.1,-0.004},{3.0,-0.2}}};
    const auto r=tpp::tpp_nonconvex_tspn_solve(far,loose);
    for(const auto &region:far)require(path_meets_region(r.path,region),"Strict: a loose tolerance still meets every region exactly");
}
// The strict certificate's detours split a segment of the tour at a rounded
// point, which can lose a region that the whole segment only touched. The
// repair must go on until every region is met. Two reduced cases that used to
// end with "a region is not met exactly", then rotated instances with many
// aligned vertices, where the same happened about twice in a thousand.
void strict_detours_keep_regions() {
    tpp::UnorderedTppSolveOptions options;options.max_calls=60;options.absolute_gap=0;options.relative_gap=1e-3;
    auto check=[&](const Polygons &p) {
        const auto r=tpp::tpp_nonconvex_tspn_solve(p,options);
        for(const auto &region:p)require(tpp::unordered_detail::path_meets_region(r.path,region),"Strict detours: every region met exactly");
        double length=0;for(size_t i=0;i+1<r.path.size();++i)length+=r.path[i].distance_to(r.path[i+1]);
        require(r.path.front()==r.path.back()&&r.lower_bound<=r.upper_bound&&r.upper_bound>=length,"Strict detours: a closed tour within its bounds");
    };
    check({
        {{1931.0649286705143,1274.9413711711115},{1963.3914542366329,1258.8169876224899},{1944.4360593551926,1273.8400700255343}},
        {{1409.7827470566767,655.55386150376421},{1443.0270235774433,650.57208685904129},{1432.1118686017007,672.41174122825305}},
        {{1298.6719194202983,723.04003773237423},{1337.5820788137969,735.09198761496702},{1338.030797871626,770.50453696130955}},
        {{1223.4584360972112,768.72298779481775},{1207.7698118616063,785.27191735518466},{1185.8516944356679,791.56446282603963}},
        {{1633.7137996776858,519.5432601814889},{1644.185260098388,521.37315544014859}},
        {{1690.9366060426191,952.7886299567715},{1716.5775662663987,937.21489698093842},{1777.8342493046755,1038.069340527805},{1752.1932890808957,1053.6430735036381}},
        {{1595.6167014768175,1244.6843575609391},{1619.7948668237964,1244.0391285673679}},
        {{1988.7780915747721,1005.8871185981657},{2082.6968744207661,1089.2433554897568}}});
    check({
        {{1630.9011711075912,954.46163913993291},{1646.956128236694,901.85709226817789},{1762.6861313545551,937.17799795220424},{1746.631174225452,989.78254482395914}},
        {{1700.667257541329,725.87097182448849},{1808.137453257091,685.48338669222505}},
        {{1818.5982153623759,339.46666389377901},{1840.1867684743274,311.55278966370395},{1845.7203644571759,336.2434623053839}},
        {{1046.5246878403057,813.74871932032283},{1037.6369729306093,849.72104929328907},{1024.9234727938763,884.52574602050231}},
        {{1357.496356881818,479.98739583670522},{1383.6625114417623,395.96607499761632},{1367.0154469907654,452.22354581654076}},
        {{1691.0342832638676,757.43369994754141},{1792.137893631477,826.97548573590461},{1669.4330682174382,828.21072664772089}},
        {{984.25890014416882,332.61778944511769},{1097.6977276552448,265.82233740747995}},
        {{1287.349044776849,24.680516243997886},{1343.2518613000595,-28.308870474214359},{1366.5582497126672,25.504913729015357}}});
    std::mt19937_64 rng(91224);std::uniform_real_distribution<double> unit(0,1);
    for(size_t trial=0;trial<1500;++trial) {
        const double angle=6.28*unit(rng),c=std::cos(angle),s=std::sin(angle),offset=double(rng()%3)*1e3*unit(rng);
        auto at=[&](double x,double y) { return Vector2{x*c-y*s+offset,x*s+y*c+offset}; };
        Polygons p;
        for(size_t i=0,n=5+rng()%30;i<n;++i) {
            const double x=double(rng()%1000),y=200*double(rng()%5),w=double(1+rng()%125),h=double(1+rng()%125);
            switch(rng()%3) {
                case 0:p.push_back({at(x,y),at(x+w,y),at(x+w,y+h),at(x,y+h)});break;
                case 1:p.push_back({at(x,y),at(x+w,y+h/2),at(x+w/3,y+h)});break;
                default:p.push_back({at(x,y),at(x+w,y+h)});
            }
        }
        check(p);
    }
}
// Found by comparing the solver with brute force on small random instances
// (2026-12): each case below used to end with a wrong or uncertified result.
void brute_force_regressions() {
    using tpp::unordered_detail::path_meets_region;
    auto length_of=[](const Polygon &path) {
        long double total=0;
        for(size_t i=0;i+1<path.size();++i)total+=std::hypot((long double)path[i+1].x-path[i].x,(long double)path[i+1].y-path[i].y);
        return total;
    };
    auto options=[](double absolute,double relative) {
        tpp::UnorderedTppSolveOptions o;o.absolute_gap=absolute;o.relative_gap=relative;return o;
    };
    auto expect=[&](const Polygons &p,const tpp::UnorderedTppSolveOptions &o,double optimum,const std::string &name) {
        const auto r=tpp::tpp_nonconvex_tspn_solve(p,o);
        for(const auto &region:p)require(path_meets_region(r.path,region),name+": every region met exactly");
        require(r.upper_bound>=length_of(r.path)&&r.lower_bound<=r.upper_bound,name+": the bounds enclose the tour");
        require(std::abs(r.upper_bound-optimum)<=1e-5*optimum&&r.upper_bound-r.lower_bound<=1e-3*r.upper_bound,name+": the optimum");
        return r;
    };
    // Disjoint collinear segments whose cross product rounds to a nonzero
    // value do not touch, whatever the evaluation order or FMA contraction.
    std::mt19937_64 rng(1222);std::uniform_real_distribution<double> unit(0,1);
    for(size_t trial=0;trial<20000;++trial) {
        const double k=double(1+rng()%9),l=double(rng()%9),scale=trial%2?.1:1;
        auto at=[&](double t){return Vector2{k*t*scale,l*t*scale};};
        const Polygon path{at(6),at(9)},segment{at(0),at(3)};
        const double distance=3*scale*std::hypot(k,l);
        require(std::abs(tpp::unordered_detail::contact(path,segment,0).distance-distance)<=1e-12*distance,"Collinear: segment contact");
        // A triangle beside the line, touching it along its first edge.
        const Polygon triangle{at(0),at(3),at(2)+Vector2{-l,k}*.3*scale};
        require(std::abs(tpp::unordered_detail::contact(path,triangle,0).distance-distance)<=1e-9*distance,"Collinear: polygon contact");
        require(tpp::segment_segment_intersection_safe(at(6),at(9),at(0),at(3)).x==std::numeric_limits<double>::infinity(),
            "Collinear: no intersection point");
    }
    const auto gap=options(0,1e-3);
    require(expect({{{6,6}},{{9,9}},{{0,0},{3,3},{2,4}}},gap,12*std::sqrt(2.),"Collinear").exact,"Collinear: certified");
    // The nearest vertex is about 1e-16 from the tour, but the perpendicular
    // steps first cross the region at its far edge.
    require(expect({
        {{6.837676780254314,1.2935012128264933},{5.311168378645709,1.996587582408487},{5.6449188975315305,1.5508989132586215},{4.9038500649873225,0.9947040151038428},{5.463845138278294,0.7780308616952285},{5.288098562988845,0.4117149712710596}},
        {{5.166995258862652,3.9869497525308866},{4.620301985214528,3.332604604262415},{4.679866061173844,3.0157493366368726},{5.941397405997895,3.246709707552275}},
        {{3.4847211577284716,0.061319724560348905},{4.146172319690272,0.6154711442270465},{2.718426929289222,0.43855381830910006},{1.902387583572912,-0.35132570921330236},{2.586584313665081,-0.5540080676708795}},
        {{3.8832250108768167,5.48647142813891},{3.761555923785824,5.609319546264999},{3.704670106194885,5.228084908746795},{3.41690891346207,5.23597206632354},{3.326581467322412,5.01084320013469},{3.937633862632782,4.962629964423847}},
        {{4.567347401001824,1.2109912320099212},{3.956836281425058,0.8857769482415713},{4.463935631985238,0.42235399087320913},{4.580914996392982,0.5320435814495958}},
        {{4.116127004179238,4.340607898187726},{3.9936787014703974,4.4021910535771145},{3.82560947537019,4.684517419135766},{3.3485761909783727,4.527636182823279},{3.104650955471083,4.083891744570093}}},
        gap,9.316429990483,"Detour at a vertex").exact,"Detour at a vertex: certified");
    // The same at a region with a hole, whose hole's boundary is the nearest.
    const Regions holed{{{box(-5,-5,10,10),{box(-3,-3,6,6)}}},
        {{{{-0.8929820536716169,-0.7164040818547699},{-0.12702442858743623,-0.7164040818547699}},{}},
         {{{-0.5813846618483086,-0.18687384288044273},{-0.5711923314648681,-0.34189854104815115},{-0.12602159424411444,-0.3999240733858558}},{}},
         {{{8.139717593454373,8.07333995418531},{7.772079553105191,8.12413053834806},{8.005468060117677,7.794351815789444}},{}}},
        {{{{0.8115253469504722,-0.13044034229357426}},{}}}};
    const auto holed_result=tpp::tpp_nonconvex_tspn_solve_regions(holed,gap);
    require(holed_result.exact&&std::abs(holed_result.upper_bound-6.2968322)<=1e-5,"Detour at a hole's vertex");
    // Lengths at any scale: squares that underflow, coordinates whose rounding
    // exceeds the tolerance, and coordinates whose squares overflow (refused).
    for(const double scale:{1e-310,1e-300,1e-170,1e-159,1e-100,1e-8,1.,1e9,1e100,1e150}) {
        auto at=[&](double x,double y,double w,double h) {return box(x*scale,y*scale,w*scale,h*scale);};
        const auto r=tpp::tpp_nonconvex_tspn_solve({at(0,0,1,1),at(3,0,1,1),at(1.5,3,1,1)},options(0,1e-3));
        require(r.upper_bound>=length_of(r.path)&&r.upper_bound>0&&r.lower_bound<=r.upper_bound,"Scale: a valid upper bound");
        // The feasibility tolerance is in input units: far below it, the search
        // may stop short of the gap, with valid bounds.
        require(scale<1||(r.exact&&std::abs(r.upper_bound/scale-2-2*std::sqrt(5.))<1e-2),"Scale: certified");
    }
    for(const double scale:{1e155,1e160,1e200,1e300}) {
        bool refused=false;
        try {tpp::tpp_nonconvex_tspn_solve({box(0,0,scale,scale),box(3*scale,0,scale,scale),{{5*scale,5*scale}}});}
        catch(const std::invalid_argument &) {refused=true;}
        require(refused,"Scale: coordinates above the limit are refused");
    }
    const Polygons far{{{2877080168.4689317,1651203641.6104772},{130827974.0203695,2112839224.0665698},{1181741229.5495036,297933779.8158082},{2563189735.370303,795770423.9980121}},
        {{5487017824.0808,3912956201.5244446},{5405362147.01665,4198384107.250666},{4965685080.453344,3691160222.9169664},{5612672458.449093,3404621126.5569096},{5776421174.304933,3181646617.490637}},
        {{1018969252.6091474,4127977592.404887},{556550549.1140503,4407240032.253108},{-147059309.02960485,4448301293.336359},{-55965593.12154281,4149596458.865867},{323323655.7865064,4091574764.324471},{338999419.97455853,4013992947.3063054},{709373316.1806254,3945211520.0280046}},
        {{5405086491.702208,1464470171.2206693},{4112888310.9793735,586864476.0950186}},
        {{5126195605.982904,1391216092.3474214},{5059134402.916334,1537011392.845199},{3896874550.082977,1575817035.3173492},{4922228071.71796,444377426.30617636}}};
    for(const bool strict:{true,false}) {
        auto o=options(1e-7,1e-9);o.strict_certificate=strict;
        const auto r=tpp::tpp_nonconvex_tspn_solve(far,o);
        require(r.exact&&std::abs(r.upper_bound-11723499005.8884)<1,"Coordinates near 1e9: certified");
        o.initial_path=r.path;
        require(tpp::tpp_nonconvex_tspn_solve(far,o).exact,"Coordinates near 1e9: the tour is accepted as an initial path");
    }
    // Two regions that share an area, met by the tour at two points an ulp apart.
    const auto common=tpp::tpp_nonconvex_tspn_solve({
        {{1.6872664492109977,0.6931069781752004},{0.4338800120238029,0.6568458905917779},{0.6762336252020067,0.36143434427671906},{1.4971942907481237,0.14622194426919066},{2.0390535024031515,0.1554780258799573}},
        {{2.8731356703057593,0.6127172467443153},{0.8081094292902236,0.23044924427591557},{2.822810007117557,0.137195742945094}}},gap);
    require(common.exact&&common.upper_bound==0,"A shared area: a tour of length zero");
    // The same far from the origin, and with the shared area away from the tour,
    // which found two components that only touch.
    const auto shifted=tpp::tpp_nonconvex_tspn_solve({{{1e9+.1,-1e9},{1e9+4.3,-1e9+.7},{1e9+2.2,-1e9+3.1}},{{1e9+1.1,-1e9+.3},{1e9+5.7,-1e9+1.9},{1e9+.9,-1e9+4.7}}},gap);
    require(shifted.exact&&shifted.upper_bound==0,"A shared area far from the origin");
    const auto elsewhere=tpp::tpp_nonconvex_tspn_solve_regions({
        {{{{1.608383447841866,3.3957676510362163},{1.3199328082948576,4.233915611868551}},{}},
         {{{2.166139282147391,4.9872089591709425},{0.8113338074775716,4.851116515717253},{2.1187142146292253,4.888743913251073}},{}},
         {{{4.71515351843313,5.780494614280475},{3.7251669150786784,5.877466848552924},{3.961354281149413,5.053393111804036},{4.4714098738387,5.101095461740537}},{}}},
        {{{{3.142127572672398,6.396402302602394},{1.4220445931661085,7.854868456162572},{0.316875377695242,4.900878651815165}},{}},
         {{{3.63099687109022,4.530804394178116},{2.8299488030664524,5.211321426366866},{1.6271796737811162,5.283537526485995},{1.2873770032817737,4.941048032637456},{1.1817092398580222,3.61106477489844}},{}}}},gap);
    require(elsewhere.exact&&elsewhere.upper_bound==0,"A shared area away from the tour");
    // Zero gaps: a leaf solved to rounding must not end the search while other
    // nodes have lower bounds far below its tour (here 31.3 against 35.8).
    const Polygons aligned{{{22,11}},{{6,3},{10,5}},{{22,11},{26,13},{25,15}},{{12,6},{14,7}},{{2,1},{8,4}},{{24,12},{30,15},{29,17}}};
    using Strategy=tpp::UnorderedSearchStrategy;
    for(const auto &[strategy,bytes,threads]:{std::tuple{Strategy::BestBoundDive,size_t(4)<<30,size_t(1)},
            {Strategy::DfsBfs,size_t(4)<<30,size_t(1)},{Strategy::BestBoundDive,size_t(1),size_t(1)},{Strategy::BestBoundDive,size_t(1),size_t(2)}}) {
        auto o=options(0,0);
        o.search_strategy=strategy;o.max_frontier_bytes=bytes;o.subtree_threads=threads;
        const auto r=expect(aligned,o,16*std::sqrt(5.),"Zero gaps");
        require(r.upper_bound-r.lower_bound<=1e-11*r.upper_bound,"Zero gaps: every node searched");
    }
    // One oracle call whose rational boundary search bisected without end on a
    // piece without the optimum: a requested gap now ends it.
    const Polygons stalled{
        {{-0x1.854da156e9a81p-3,-0x1.56ffdf96a546ep-4},{-0x1.54230977f9b06p-3,-0x1.fbdd08a1c3294p-4},{0x1.250df3f3a642dp-4,-0x1.fffffffffffffp-2},{0x1.702b0a1062303p-3,-0x1.b1b37ae54aa27p-2},{0x1.937ed6197600ap-2,0x1.dc3b98877ccdfp-3}},
        {{-0x1.093a8fb9d6b37p-2,-0x1.60dee68be0a58p-4},{-0x1.29ba40e1b5f7bp-4,-0x1.a8286441d86d6p-3},{0x1.5d2b23f9c19bbp-2,-0x1.6b3bc6487aa01p-6},{0x1.c20a2813a81p-3,0x1.3d3fb66a98396p-2}},
        {{0x1.fa9882a481221p-4,0x1p-1},{0x1.8bab7a0e65466p-3,-0x1.5eb6e264c971cp-2},{0x1.728f7fc692434p-2,-0x1.2ae2b1dc497b6p-2},{0x1.e4e36998649ap-2,-0x1.34a736551fd14p-4}},
        {{-0x1.e4e369986499fp-2,0x1.57e16f4105964p-6},{-0x1.093feb3372b9cp-2,-0x1.80848d9481203p-2},{0x1.c26158aac187ap-3,-0x1.15cb451f716edp-2},{-0x1.3ba89bcd32ecfp-4,0x1.de678758e9306p-4}},
        {{0x1.3da919d93d49dp-9,-0x1.dfb76d555236dp-4},{0x1.48e2f8f5e0824p-2,-0x1.b87938189810cp-4},{0x1.2aba2df314d4ap-2,0x1.45870f2124d97p-4}}};
    tpp::ConvexCycleDoubleOptions call;call.max_gap=6.48823e-9;call.max_seconds=20;
    const auto closed=tpp::tpp_convex_solve_cycle_double(stalled,call);
    require(closed.status==tpp::ConvexCycleStatus::GapClosed||closed.status==tpp::ConvexCycleStatus::Optimal,"Oracle call: the requested gap ends it");
    require(closed.certificate.upper_bound-closed.certificate.lower_bound<=call.max_gap,"Oracle call: within the gap");
}
int main() {
    try {
        frontier_budget();
        subtree_threads();
        failed_subtree_threads();
        checkpoint_identity();
        strict_detours_keep_regions();
        brute_force_regressions();
        memo_cycle_keys();
        cycle_relaxation_interruptions();
        cycle_proposal_bound_contract();
        one_tree_bounds();
        portfolio_protocol();
        insertion_bounds();
        multi_insertion_bounds();
        dyadic_support_exactness();
        replacement_bounds();
        holed_decompositions();
        holes_and_components();
        strict_certificate();
        check({});check({box(0,0)});check({box(0,0,10,10),box(12,4,1,2)});
        require(std::abs(tpp::tpp_nonconvex_tspn_solve({box(0,0,10,10),box(12,4,1,2)}).upper_bound-4)<1e-8,
                "No artificial fixed endpoint in TSPN");
        check({box(0,0,2,2),box(1,1,2,2),box(.5,.5,1,1)});
        check({box(0,0),box(5,0),box(5,5),box(0,5)});
        check({{{0,0},{6,0},{6,6},{4,6},{4,2},{2,2},{2,6},{0,6}},box(2.5,3,1,1)});
        check({{{0,0},{3,0},{3,1},{1,1},{1,3},{0,3}},box(5,0),box(4,5),box(-2,4)});
        // Points and segments: a point region anchors the tour (closed endpoint
        // search); segment-only instances use the convex cycle oracle directly.
        const Polygon point_region{{3,3}};
        check({point_region,box(0,0),box(6,0),box(3,6)});
        require(tpp::tpp_nonconvex_tspn_solve({box(0,0),point_region,box(6,0)}).cycle_point_anchor==1,
                "A point region anchors the tour");
        check({{{1.5,.5}},box(0,0,3,3),{{-2,5},{4,6}}});
        check({{{0,0},{4,0}},box(6,2),box(-3,5),{{2,8},{5,9}}});
        check({{{0,-2},{0,4}},box(-1,0,2,2),{{3,1},{3,1}},{{5,-1},{7,3}}});
        check({{{0,0},{4,4}},{{0,4},{4,0}},{{2,2}}});
        require(tpp::tpp_nonconvex_tspn_solve({{{0,0},{4,0}},{{0,3},{4,3}}}).cycle_point_anchor==std::numeric_limits<size_t>::max()
                &&std::abs(tpp::tpp_nonconvex_tspn_solve({{{0,0},{4,0}},{{0,3},{4,3}}}).upper_bound-6)<1e-9,
                "Two parallel segments: twice their distance, no anchor");
        tpp::UnorderedTppSolveOptions hinted;hinted.initial_path=Polygon{{0,0},{3,3},{6,0},{6.5,0.5},{3,6},{0,0}};
        const auto anchored_hint=tpp::tpp_nonconvex_tspn_solve({point_region,box(0,0),box(6,0),box(3,6)},hinted);
        require(anchored_hint.exact&&covered(anchored_hint.path,{point_region,box(0,0),box(6,0),box(3,6)}),
                "A closed initial tour is rotated to the point anchor");
        std::mt19937 rng(260927);std::uniform_int_distribution<int> coord(-6,6);
        for(size_t trial=0;trial<10;++trial) {
            Polygons p;
            for(size_t i=0;i<3+trial%3;++i) {
                const int x=coord(rng),y=coord(rng);
                if(i%3==0)p.push_back(box(x,y,2,2));
                else if(i%3==1)p.push_back({{double(x),double(y)},{double(x+coord(rng)%3+1),double(y+coord(rng)%3)}});
                else p.push_back(trial%2?Polygon{{double(x),double(y)}}:box(x,y,1,1));
            }
            check(p);
        }
        for(size_t trial=0;trial<12;++trial) {
            Polygons p;for(size_t i=0;i<2+trial%4;++i)p.push_back(box(coord(rng),coord(rng),2,2));
            check(p);
        }
        require(decomposed>0,"Nonconvex decomposition branching exercised");
        require(ils_iterations>0,"Primal ILS exercised");
        require(parallel_batches>0,"Concurrent cyclic oracle batches exercised");
        tpp::UnorderedTppSolveOptions bad;bad.initial_path=Polygon{{0,0},{1,0}};
        bool rejected=false;try {tpp::tpp_nonconvex_tspn_solve({box(0,0)},bad);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"Open supplied tour rejected");
        std::cout<<"TSPN tests passed: "<<cases<<" exhaustive cases with 1 and 2 threads, "<<interrupted<<" interrupted searches, "
                 <<portfolio_cases<<" portfolios, "<<portfolio_limited<<" shared-budget searches, "<<decomposed<<" decomposition cases, "<<parallel_batches<<" concurrent oracle batches, 240 arbitrary-hint plus 240 inherited-dual checks; 1026 optimization/call-cap comparisons, "<<multi_insertion_checks<<" multi-insertion bound checks, "<<frontier_budget_checks<<" frontier-budget searches, "<<subtree_checks<<" subtree-thread searches, "<<checkpoint_resumes<<" checkpoint resumes ("<<loose_resumes<<" from a 1% gap), "<<fault_checks<<" faults injected in subtree threads, "<<checkpoint_refusals<<" checkpoints refused and 38 combined concurrency checks; 200 decompositions with holes and "<<region_cases<<" exhaustive region cases ("<<region_decompositions<<" decomposing, "<<region_hole_fills<<" holes filled).\n";
    } catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
