#include <chrono>
#include <cstdlib>
#include "solvers/gmp_pool.h"
#include "tpp_convex.h"
#include "tpp/convex/float_oracle.h"
#include "solvers/cycle_refinement.h"
#include "solvers/float_proof.h"

#include <boost/property_tree/json_parser.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {
using Polygon = std::vector<Vector2>;
using Polygons = std::vector<Polygon>;
using tpp::ConvexCycleStatus;

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
Polygon box(double x0, double y0, double x1, double y1) {
    return {{x0,y0},{x1,y0},{x1,y1},{x0,y1}};
}
bool solved(const tpp::ConvexCycleResult &result) {
    return result.status == ConvexCycleStatus::Optimal;
}
tpp::ConvexRationalPolygons exact(const Polygons &polygons) {
    tpp::ConvexRationalPolygons result;
    for(const auto &p:polygons) {
        tpp::ConvexRationalPolygon q;for(auto v:p)q.emplace_back(v);result.push_back(q);
    }
    return result;
}
// Instances of the suites below, for boundary_anchor_method().
std::vector<std::pair<std::string,Polygons>> anchor_method_cases;
double largest_double_gap=0,largest_double_difference=0;
std::size_t compared_double_cases=0;
std::size_t total_anchor_recoveries=0;
tpp::ConvexCycleDoubleResult compare_double(const Polygons &polygons,const tpp::ConvexCycleResult &exact_result,
                                           const std::string &name,bool recovery=true) {
    const auto result=tpp::tpp_convex_solve_cycle_disjoint_double(polygons,{recovery});
    require(result.status==ConvexCycleStatus::Optimal||result.status==ConvexCycleStatus::FloatingPointLimit,
            name+": double failed: "+result.diagnostic);
    const auto certificate=tpp::tpp_convex_verify_cycle_certificate(polygons,result.contacts);
    require(certificate.status==tpp::ConvexCycleCertificateStatus::Optimal||
            certificate.status==tpp::ConvexCycleCertificateStatus::Feasible,name+": double exactly feasible");
    require(result.certificate.upper_bound==certificate.upper_bound,name+": double certificate matches output");
    require(certificate.lower_bound<=exact_result.certificate.upper_bound &&
            exact_result.certificate.lower_bound<=certificate.upper_bound,name+": exact/double intervals overlap");
    const auto filtered=tpp::tpp_convex_verify_cycle_certificate(polygons,result.contacts,INFINITY,true);
    require(filtered.status==certificate.status&&filtered.lower_bound<=exact_result.certificate.upper_bound&&
        filtered.upper_bound>=exact_result.certificate.lower_bound,name+": interval certificate encloses independently solved optimum");
    if(result.status==ConvexCycleStatus::Optimal)
        require(certificate.status==tpp::ConvexCycleCertificateStatus::Optimal,name+": no approximate Optimal status");
    const double difference=std::abs(certificate.upper_bound-exact_result.certificate.upper_bound);
    const double scale=std::max(1.0,exact_result.certificate.upper_bound);
    // Regression allowance measured in binary64 rounding units; never passed
    // to either solver and never used to declare a solution optimal.
    require(difference<=128*polygons.size()*std::numeric_limits<double>::epsilon()*scale,
            name+": double objective differs beyond rounding error");
    largest_double_gap=std::max(largest_double_gap,certificate.upper_bound-certificate.lower_bound);
    largest_double_difference=std::max(largest_double_difference,difference);
    ++compared_double_cases;
    total_anchor_recoveries+=result.rational_anchor_recoveries;
    if(!recovery)require(result.rational_anchor_recoveries==0,"strict double never calls rational recurrence");
    return result;
}
tpp::ConvexCycleResult check(const Polygons &polygons, const std::string &name) {
    anchor_method_cases.emplace_back(name,polygons);
    const auto result = tpp::tpp_convex_solve_cycle_disjoint(polygons);
    require(solved(result), name + ": uncertified result, status=" + std::to_string(int(result.status))+": "+result.diagnostic);
    const auto certificate = tpp::tpp_convex_verify_cycle_certificate(exact(polygons), result.contacts);
    require(certificate.status == tpp::ConvexCycleCertificateStatus::Optimal, name + ": exact optimality");
    require(result.contacts.size() == polygons.size(), name + ": one ordered contact per polygon");
    require(certificate.upper_bound == result.certificate.upper_bound, name + ": incumbent upper bound");
    require(result.certificate.lower_bound <= result.certificate.upper_bound, name + ": ordered bounds");
    require(result.certificate_checks == result.oracle_calls, name + ": every candidate checked");
    require(result.squared_link_lengths.size()==polygons.size(),name+": exact objective representation");
    for(std::size_t i=0;i<polygons.size();++i) {
        const auto d=result.contacts[(i+1)%polygons.size()]-result.contacts[i];
        require(result.squared_link_lengths[i]==d.dot(d),name+": exact squared link");
    }
    compare_double(polygons,result,name);
    return result;
}
void known_cycles() {
    // Changing the exact arithmetic backend must not reinterpret binary64
    // input as a decimal approximation, including subnormal coordinates.
    using Integer=tpp::ConvexInteger;
    using Rational=tpp::ConvexRational;
    const Rational next=Rational(1)+Rational(1)/Rational(Integer(1)<<52);
    require(Rational(std::nextafter(1.0,2.0))==next,"exact binary64 import above one");
    require(Rational(std::nextafter(-1.0,-2.0))==-next,"exact negative binary64 import");
    require(Rational(std::numeric_limits<double>::denorm_min())==Rational(1)/Rational(Integer(1)<<1074),
            "exact subnormal binary64 import");
    for (std::size_t k=2;k<=5;++k) {
        Polygons polygons;
        for (std::size_t i=0;i<k;++i) polygons.push_back(box(3*i,-1,3*i+1,1));
        // Chosen anchor lies between the extreme polygons, so it can be a
        // straight-through contact rather than a bend.
        if (k>2) std::rotate(polygons.begin(),polygons.begin()+1,polygons.end());
        const auto result=check(polygons,"collinear "+std::to_string(k));
        const double expected=2*(3*double(k-1)-1);
        require(result.certificate.lower_bound<=expected && result.certificate.upper_bound>=expected,"known round trip enclosed");
        require(result.certificate.upper_bound-expected<1e-8,"known round trip objective");
    }
    const Polygons crossing{box(-4,-4,-3,-3),box(3,3,4,4),box(-4,3,-3,4),box(3,-4,4,-3)};
    const auto cross=check(crossing,"self-intersecting cycle");
    const double expected=12+12*std::sqrt(2.0);
    require(std::abs(cross.certificate.upper_bound-expected)<1e-8,"crossing cycle retains fixed order");
    const auto &q=cross.contacts;
    require((q[1]-q[0]).cross(q[2]-q[0])*(q[1]-q[0]).cross(q[3]-q[0])<0 &&
            (q[3]-q[2]).cross(q[0]-q[2])*(q[3]-q[2]).cross(q[1]-q[2])<0,"cycle really crosses");

    // The closest point is in the interior of a slanted anchor edge, not at a
    // vertex. Its non-dyadic contact must remain rational in the exact result.
    const Polygons edge{{{0,0},{5,2},{0,-3}},{{1,4},{2,6},{0,6}}};
    const auto reflected=check(edge,"oblique edge interior");
    const double edge_expected=36/std::sqrt(29.0);
    require(std::abs(reflected.certificate.upper_bound-edge_expected)<1e-8,"oblique edge objective");
    require(reflected.oracle_calls>0,"nonvertex construction exercised");
    require(std::none_of(edge[0].begin(),edge[0].end(),[&](auto v){return tpp::ConvexRationalPoint(v)==reflected.contacts[0];}),"nonvertex optimum");

    using R=tpp::ConvexRational;
    require(reflected.contacts[0]==tpp::ConvexRationalPoint(R(65)/29,R(26)/29),"exact non-dyadic contact");
    require(reflected.squared_link_lengths[0]==R(324)/29,"exact irrational objective representation");

    const Polygons narrow_pair{
        {{31.21,1.64},{34.26,16.72},{27.33,18.1},{24.29,3.02}},
        {{7.05,6.27},{10.04,21.09},{2.99,22.5},{0,7.68}}};
    const auto pair=check(narrow_pair,"near-parallel two-region projection");
    require(pair.oracle_calls==1,"two-region distance avoids anchored search");
    const auto general_pair=tpp::tpp_convex_solve_cycle(exact(narrow_pair));
    require(solved(general_pair)&&general_pair.oracle_calls==1,"general cycle shares two-region projection");
    const auto double_pair=tpp::tpp_convex_solve_cycle_double(narrow_pair);
    require(double_pair.status==ConvexCycleStatus::Optimal||double_pair.status==ConvexCycleStatus::FloatingPointLimit,
            "filtered two-region projection is certified");
    require(double_pair.rational_anchor_recoveries==0&&double_pair.rational_cycle_recoveries==0,
            "filtered two-region projection needs no complete rational search");

    const Polygons all_edges{box(1,-1,5,0),
        {{0.4,1},{1.4,3.5},{0.9,3.7},{-0.1,1.2}},
        {{5.2,1},{2.8,4},{3.3,4.4},{5.7,1.4}}};
    const auto floating=check(all_edges,"all-edge floating Fagnano cycle");
    for(std::size_t i=0;i<all_edges.size();++i)
        require(std::none_of(all_edges[i].begin(),all_edges[i].end(),[&](auto v){return tpp::ConvexRationalPoint(v)==floating.contacts[i];}),
                "floating optimum has no polygon vertex contact");

    // Exact rational input, beyond binary64's coordinate resolution. Translation must
    // preserve the certificate even when every rounded point would coincide.
    auto rational_input=exact(edge);
    const R offset=R(tpp::ConvexInteger(1)<<80)+R(1)/7;
    for(auto &polygon:rational_input)for(auto &q:polygon){q.x+=offset;q.y+=offset;}
    const auto translated=tpp::tpp_convex_solve_cycle_disjoint(rational_input);
    require(translated.status==ConvexCycleStatus::Optimal,"rational input needs no floating geometry");
    require(translated.contacts[0]==tpp::ConvexRationalPoint(offset+R(65)/29,offset+R(26)/29),"exact translated contact");

    for(int exponent:{-1100,1100}) {
        const R scale=exponent>0?R(tpp::ConvexInteger(1)<<exponent):
                                 R(1)/R(tpp::ConvexInteger(1)<<(-exponent));
        auto scaled=exact(Polygons{box(0,0,1,1),box(3,0,4,1)});
        for(auto &polygon:scaled)for(auto &q:polygon)q=q*scale;
        const auto huge=tpp::tpp_convex_solve_cycle_disjoint(scaled);
        require(huge.status==ConvexCycleStatus::Optimal,"rational solve beyond floating exponent range");
        require(huge.squared_link_lengths[0]==4*scale*scale,"exact objective beyond floating exponent range");
        if(exponent<0)require(huge.certificate.lower_bound==0&&huge.certificate.upper_bound==std::numeric_limits<double>::denorm_min(),
                "reporting bounds scale down to the actual binary64 range");
        else require(std::isinf(huge.certificate.upper_bound)&&huge.certificate.lower_bound==std::numeric_limits<double>::max(),
                "reporting bounds enclose overflow without changing exact construction");
    }
    check({{{0,0},{0.5,0},{1,0},{1,1},{0,1},{0,0}},box(3,0,4,1)},"collinear and closing vertices");

}
void invalid_inputs() {
    const auto invalid=ConvexCycleStatus::InvalidInput, unsupported=ConvexCycleStatus::UnsupportedIntersection;
    auto status=[](const Polygons &p){return tpp::tpp_convex_solve_cycle_disjoint(p).status;};
    require(status({})==invalid && status({box(0,0,1,1)})==invalid,"k>=2 required");
    require(status({{},box(3,0,4,1)})==invalid,"empty polygon rejected");
    require(status({{{0,0},{1,0},{2,0}},box(3,0,4,1)})==invalid,"zero area rejected");
    require(status({{{0,0},{2,0},{1,0.5},{2,2},{0,2}},box(3,0,4,1)})==invalid,"concavity rejected");
    require(status({box(0,0,1,1),box(1,0,2,1)})==unsupported,"edge touching rejected");
    require(status({box(0,0,1,1),box(1,1,2,2)})==unsupported,"vertex touching rejected");
    require(status({box(0,0,2,2),box(1,1,3,3)})==unsupported,"overlap rejected");
    require(status({box(0,0,3,3),box(1,1,2,2)})==unsupported,"containment rejected");
    require(status({box(0,0,1,1),box(4,0,5,1),box(0.5,0.5,2,2),box(8,0,9,1)})==unsupported,
            "nonadjacent intersections rejected");
    require(status({{{0,3},{-2,-3},{3,1},{-3,1},{2,-3}},box(10,0,11,1)})==invalid,
            "consistent local turns do not make a multiply-wound star convex");
    auto p=Polygons{box(0,0,1,1),box(3,0,4,1)};
    p[0][0].x=std::numeric_limits<double>::infinity();
    require(status(p)==invalid,"nonfinite rejected");
}
Polygon points(const boost::property_tree::ptree &array) {
    Polygon result;
    for (const auto &[key,item]:array) {
        auto it=item.begin();const double x=it++->second.get_value<double>();
        result.push_back({x,it->second.get_value<double>()});
    }
    return result;
}
void references() {
    using boost::property_tree::ptree;
    ptree inputs,reference_data;
    const std::string directory=TPP_CYCLE_REFERENCE_DIR;
    read_json(directory+"/instances.json",inputs);
    read_json(directory+"/reference.json",reference_data);
    std::cout<<"name,k,lower,upper,gap,gurobi_objective,error,oracle_calls,milliseconds\n";
    for (const auto &[key,instance]:inputs.get_child("instances")) {
        const auto name=instance.get<std::string>("name");Polygons p;
        for (const auto &[unused,polygon]:instance.get_child("polygons"))p.push_back(points(polygon));
        const ptree *reference=nullptr;
        for (const auto &[unused,row]:reference_data.get_child("instances"))
            if(row.get<std::string>("name")==name)reference=&row;
        require(reference && reference->get<int>("status")==2,"optimal Gurobi reference found");
        const double objective=reference->get<double>("objective"), bound=reference->get<double>("objective_bound");
        const auto began=std::chrono::steady_clock::now();
        const auto result=check(p,name);
        const auto strict=tpp::tpp_convex_solve_cycle_disjoint_double(p,{false});
        require(strict.rational_anchor_recoveries==0,"strict double never uses exact recovery");
        if(strict.status==ConvexCycleStatus::Optimal) {
            require(strict.certificate.status==tpp::ConvexCycleCertificateStatus::Optimal,"strict success certified");
            require(strict.certificate.lower_bound<=result.certificate.upper_bound &&
                    result.certificate.lower_bound<=strict.certificate.upper_bound,"strict exact result agrees");
        } else {
            require(strict.status==ConvexCycleStatus::FloatingPointLimit||strict.status==ConvexCycleStatus::OracleFailure,
                    "strict arithmetic failure is explicit");
            if(!strict.contacts.empty()) {
                const auto cert=tpp::tpp_convex_verify_cycle_certificate(p,strict.contacts);
                require(cert.status==tpp::ConvexCycleCertificateStatus::Feasible,"strict limited result is feasible");
                require(cert.lower_bound<=result.certificate.upper_bound&&result.certificate.lower_bound<=cert.upper_bound,
                        "strict certificate exposes its arithmetic error");
            }
        }
        std::cout<<"strict_double,"<<name<<",status="<<int(strict.status)<<",diagnostic="<<strict.diagnostic<<'\n';
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count();
        const auto reference_certificate=tpp::tpp_convex_verify_cycle_certificate(p,points(reference->get_child("feasible_contacts")));
        require(reference_certificate.status==tpp::ConvexCycleCertificateStatus::Feasible,"reference independently certified");
        require(result.certificate.lower_bound<=reference_certificate.upper_bound && reference_certificate.lower_bound<=result.certificate.upper_bound,
                name+": independent certified intervals overlap");
        // Gurobi's reported equality of objective and bound is numerical. The
        // saved config's intended tolerance is smaller than its observed error
        // on some records. Compare against the independently certified interval.
        const double reference_gap=reference_certificate.upper_bound-reference_certificate.lower_bound;
        const double tolerance=reference_data.get<double>("comparison_tolerance.absolute")+
            reference_data.get<double>("comparison_tolerance.relative")*std::abs(objective);
        require(std::abs(result.certificate.upper_bound-objective)<=reference_gap+tolerance,name+": Gurobi objective comparison");
        require(bound<=result.certificate.upper_bound+reference_gap+tolerance && objective>=result.certificate.lower_bound-tolerance,
                name+": numerical Gurobi bound comparison");
        require(std::abs(result.certificate.upper_bound-objective)<2e-6,name+": objective regression tolerance");
        std::cout<<std::setprecision(17)<<name<<','<<p.size()<<','<<result.certificate.lower_bound<<','<<result.certificate.upper_bound<<','
                 <<result.certificate.upper_bound-result.certificate.lower_bound<<','<<objective<<','<<result.certificate.upper_bound-objective<<','
                 <<result.oracle_calls<<','<<ms<<'\n';
        for (std::size_t shift=0;shift<p.size();++shift) {
            auto variant=p;
            std::rotate(variant.begin(),variant.begin()+shift,variant.end());
            if(shift%2)std::reverse(variant.begin(),variant.end());
            for (auto &polygon:variant) {
                std::reverse(polygon.begin(),polygon.end());
                polygon.push_back(polygon.front());
            }
            const auto transformed=check(variant,name+" rotated/reversed");
            require(std::abs(transformed.certificate.upper_bound-result.certificate.upper_bound)<2e-8,"cyclic/reversal invariance");
        }
    }
}
void active_contact_regressions() {
    boost::property_tree::ptree input;
    read_json(TPP_CYCLE_REGRESSION_FILE,input);
    size_t cases=0,cutoffs=0,rational_cutoffs=0;
    for(const auto &[unused,item]:input.get_child("instances")) {
        const auto name=item.get<std::string>("name");Polygons p;
        for(const auto &[key,polygon]:item.get_child("polygons"))p.push_back(points(polygon));
        const auto r=tpp::tpp_convex_solve_cycle(p);
        require(solved(r),name+": active contact certificate");
        require(r.oracle_calls<=2*p.size()+1,name+": bounded construction avoids extensive anchor search");
        require(tpp::tpp_convex_verify_cycle_certificate(exact(p),r.contacts).status==
                tpp::ConvexCycleCertificateStatus::Optimal,name+": independent rational verification");
        const auto d=tpp::tpp_convex_solve_cycle_double(p);
        const auto c=tpp::tpp_convex_verify_cycle_certificate(p,d.contacts);
        require(d.status==ConvexCycleStatus::Optimal||d.status==ConvexCycleStatus::FloatingPointLimit,
                name+": filtered double construction");
        require(d.rational_anchor_recoveries==0&&
                d.rational_cycle_recoveries<=item.get<size_t>("max_cycle_recoveries",0)&&
                d.rational_feature_recoveries<=2*(p.size()+1),
                name+": bounded recovery avoids repeated repairs of double anchors");
        if(item.get<bool>("retain_exact_bound",false))
            require(d.certificate.lower_bound>=r.certificate.lower_bound,
                    name+": exact recovery bound survives rounded zero links");
        require((c.status==tpp::ConvexCycleCertificateStatus::Feasible||c.status==tpp::ConvexCycleCertificateStatus::Optimal)&&
                c.lower_bound<=r.certificate.upper_bound&&r.certificate.lower_bound<=c.upper_bound,
                name+": independent double feasibility and overlapping bounds");
        tpp::ConvexCycleOptions rational_seed;
        tpp::ConvexCycleDoubleOptions double_seed;
        for(const auto &polygon:p) {
            rational_seed.initial_contacts.emplace_back(polygon.front());
            double_seed.initial_contacts.push_back(polygon.front());
        }
        const auto seeded=tpp::tpp_convex_solve_cycle(p,rational_seed);
        require(solved(seeded)&&seeded.certificate.lower_bound<=r.certificate.upper_bound&&
                r.certificate.lower_bound<=seeded.certificate.upper_bound,name+": rational seed preserves optimum");
        const auto floating_seeded=tpp::tpp_convex_solve_cycle_double(p,double_seed);
        const auto seeded_check=tpp::tpp_convex_verify_cycle_certificate(p,floating_seeded.contacts);
        require((seeded_check.status==tpp::ConvexCycleCertificateStatus::Optimal||
                 seeded_check.status==tpp::ConvexCycleCertificateStatus::Feasible)&&
                seeded_check.lower_bound<=r.certificate.upper_bound&&r.certificate.lower_bound<=seeded_check.upper_bound,
                name+": double seed preserves certified bounds");
        double_seed.lower_bound_cutoff=r.certificate.lower_bound/2;
        const auto cut=tpp::tpp_convex_solve_cycle_double(p,double_seed);
        require(cut.status==ConvexCycleStatus::CertifiedBound||cut.status==ConvexCycleStatus::Optimal,
                name+": cutoff has an explicit certified status");
        const auto cut_check=tpp::tpp_convex_verify_cycle_certificate(p,cut.contacts);
        require(cut.certificate.lower_bound>=double_seed.lower_bound_cutoff&&
                cut.certificate.lower_bound<=r.certificate.upper_bound&&r.certificate.lower_bound<=cut_check.upper_bound&&
                (cut_check.status==tpp::ConvexCycleCertificateStatus::Optimal||cut_check.status==tpp::ConvexCycleCertificateStatus::Feasible),
                name+": independent cutoff verification");
        cutoffs+=cut.status==ConvexCycleStatus::CertifiedBound;
        rational_seed.lower_bound_cutoff=double_seed.lower_bound_cutoff;
        const auto rational_cut=tpp::tpp_convex_solve_cycle(p,rational_seed);
        const auto rational_cut_check=tpp::tpp_convex_verify_cycle_certificate(exact(p),rational_cut.contacts);
        require((rational_cut.status==ConvexCycleStatus::Optimal||rational_cut.status==ConvexCycleStatus::CertifiedBound)&&
                rational_cut.certificate.lower_bound>=rational_seed.lower_bound_cutoff&&
                rational_cut.certificate.lower_bound==rational_cut_check.lower_bound&&
                rational_cut.certificate.lower_bound<=r.certificate.upper_bound&&
                (rational_cut_check.status==tpp::ConvexCycleCertificateStatus::Optimal||
                 rational_cut_check.status==tpp::ConvexCycleCertificateStatus::Feasible),name+": independent rational cutoff");
        rational_cutoffs+=rational_cut.status==ConvexCycleStatus::CertifiedBound;
        rational_seed.lower_bound_cutoff=std::numeric_limits<double>::quiet_NaN();
        require(tpp::tpp_convex_solve_cycle(p,rational_seed).status==ConvexCycleStatus::InvalidInput,
                name+": reject NaN rational cutoff");
        ++cases;
    }
    require(cutoffs>0,"early certified bound exercised before exact optimality");
    require(rational_cutoffs>0,"rational recovery can stop at a nonoptimal certified bound");
    std::cout<<"Active contact regressions: "<<cases<<" rational/double relaxations passed.\n";
}
void random_cycles() {
    std::mt19937_64 random(93741);
    std::uniform_real_distribution<double> jitter(-0.3,0.3);
    for(std::size_t k=2;k<=5;++k)for(int sample=0;sample<10;++sample) {
        Polygons polygons;
        for(std::size_t i=0;i<k;++i) {
            const double angle=2*std::acos(-1.0)*i/k;
            const Vector2 c{6*std::cos(angle)+jitter(random),6*std::sin(angle)+jitter(random)};
            Polygon p;
            for(int j=0;j<3+int(i%3);++j) {
                const double direction=2*std::acos(-1.0)*j/(3+int(i%3))+0.2;
                p.push_back(c+Vector2{0.6*std::cos(direction),0.6*std::sin(direction)});
            }
            polygons.push_back(p);
        }
        std::shuffle(polygons.begin(),polygons.end(),random);
        check(polygons,"random "+std::to_string(k)+"/"+std::to_string(sample));
    }
}
void boundary_recovery_regressions() {
    boost::property_tree::ptree input;read_json(TPP_CYCLE_REGRESSION_FILE,input);
    for(const auto &[unused,item]:input.get_child("recovery_regressions")) {
        const auto name=item.get<std::string>("name");Polygons p;
        for(const auto &[key,polygon]:item.get_child("polygons"))p.push_back(points(polygon));
        anchor_method_cases.emplace_back(name,p);
        tpp::ConvexCycleOptions exact_options;
        tpp::ConvexCycleDoubleOptions options;
        options.initial_contacts=points(item.get_child("initial_contacts"));
        options.lower_bound_cutoff=item.get<double>("cutoff");
        for(auto q:options.initial_contacts)exact_options.initial_contacts.emplace_back(q);
        const auto rational=tpp::tpp_convex_solve_cycle(p,exact_options);
        require(solved(rational),name+": rational boundary recovery");
        require(tpp::tpp_convex_verify_cycle_certificate(exact(p),rational.contacts).status==
                tpp::ConvexCycleCertificateStatus::Optimal,name+": independent rational optimality");
        auto anchored_options=exact_options;anchored_options.refine_contacts=false;
        anchored_options.lower_bound_cutoff=rational.certificate.lower_bound/2;
        const auto anchored_cut=tpp::tpp_convex_solve_cycle(p,anchored_options);
        const auto anchored_check=tpp::tpp_convex_verify_cycle_certificate(exact(p),anchored_cut.contacts);
        require((anchored_cut.status==ConvexCycleStatus::CertifiedBound||anchored_cut.status==ConvexCycleStatus::Optimal)&&
                anchored_cut.certificate.lower_bound>=anchored_options.lower_bound_cutoff&&
                anchored_cut.certificate.lower_bound==anchored_check.lower_bound&&
                anchored_cut.certificate.lower_bound<=rational.certificate.upper_bound,
                name+": boundary prepass respects exact cutoff without refinement");
        const auto floating=tpp::tpp_convex_solve_cycle_double(p,options);
        require(floating.status==ConvexCycleStatus::Optimal||floating.status==ConvexCycleStatus::FloatingPointLimit,
                name+": filtered boundary recovery");
        const auto verified=tpp::tpp_convex_verify_cycle_certificate(p,floating.contacts);
        require(verified.status==tpp::ConvexCycleCertificateStatus::Feasible||
                verified.status==tpp::ConvexCycleCertificateStatus::Optimal,name+": rounded contacts feasible");
        require(floating.certificate.upper_bound==verified.upper_bound&&
                floating.certificate.lower_bound>=rational.certificate.lower_bound&&
                floating.certificate.lower_bound<=rational.certificate.upper_bound&&
                rational.certificate.lower_bound<=verified.upper_bound,name+": retain independently audited exact bound");
        const double rounding=128*p.size()*std::numeric_limits<double>::epsilon()*std::max(1.0,verified.upper_bound);
        require(verified.upper_bound-rational.certificate.upper_bound<=rounding,name+": objective reporting roundoff");
        if(floating.status==ConvexCycleStatus::Optimal)
            require(verified.status==tpp::ConvexCycleCertificateStatus::Optimal,name+": no rounded optimality claim");
    }
    std::cout<<"Boundary recovery regressions passed.\n";
}
void intersecting_cycles() {
    {
        // Two touching regions can trap separate coordinate updates at the
        // top of their shared edge. Their zero-link block must slide jointly.
        const Polygons p{box(-2,-2,0,2),box(0,-2,2,2),box(-4,4,-3,5),box(-4,-6,-3,-5)};
        const Polygon seed{{0,2},{0,2},{-3,4},{-3,-5}};
        tpp::ConvexCycleOptions options;for(auto q:seed)options.initial_contacts.emplace_back(q);
        const auto r=tpp::tpp_convex_solve_cycle(p,options);
        require(solved(r)&&r.oracle_calls==1,"shared segment solved by one joint block update");
        require(r.contacts[0]==tpp::ConvexRationalPoint(0,tpp::ConvexRational(-1)/2)&&r.contacts[1]==r.contacts[0],
                "shared segment contact is exact");
        require(tpp::tpp_convex_verify_cycle_certificate(exact(p),r.contacts).status==
                tpp::ConvexCycleCertificateStatus::Optimal,"shared segment independent certificate");
        tpp::ConvexCycleDoubleOptions floating;floating.initial_contacts=seed;
        const auto d=tpp::tpp_convex_solve_cycle_double(p,floating);
        require(d.status==ConvexCycleStatus::Optimal&&d.oracle_calls==1,"double shares segment block update");
    }
    std::vector<Polygons> cases{
        {box(0,0,2,2),box(1,1,3,3)},
        {box(0,0,1,1),box(1,0,2,1)},
        {box(0,0,1,1),box(1,1,2,2)},
        {box(-10,-10,10,10),box(-4,0,-3,1),box(3,0,4,1)},
        {box(-3,-1,-2,0),box(0,-2,2,2),box(-2,-2,2,0),box(0,2,1,3)},
        {box(-3,-1,-2,0),box(0,-2,2,2),box(-2,-2,2,0),box(-1,-3,3,0),box(0,2,1,3)},
        {box(0,0,3,2),box(2,0,5,2),box(4,4,6,6),box(-1,4,1,6)},
        {box(-4,-4,-2,-2),box(2,2,4,4),box(-4,2,-2,4),box(2,-4,4,-2),box(-3,-3,3,3)},
        {{{1,0},{-1,1},{-3,-3}},{{0,1},{1,-1},{3,3}},{{0,0},{1,1},{-2,2}}},
        {box(-10,-10,10,0),{{2,4},{6,0},{12,6},{8,10}},{{0,0},{2,4},{-6,8},{-8,4}}}
    };
    for(size_t index=0;index<cases.size();++index) {
        auto p=cases[index];
        for(size_t shift=0;shift<p.size();++shift) {
            anchor_method_cases.emplace_back("intersections "+std::to_string(index)+"/"+std::to_string(shift),p);
            const auto result=tpp::tpp_convex_solve_cycle(p);
            const auto anchored=tpp::tpp_convex_solve_cycle(p,{false});
            require(solved(anchored),"unaccelerated intersection: "+std::to_string(index)+"/"+std::to_string(shift)+": "+anchored.diagnostic);
            require(anchored.certificate.lower_bound<=result.certificate.upper_bound&&
                    result.certificate.lower_bound<=anchored.certificate.upper_bound,"anchor/refinement objectives overlap");
            require(solved(result),"intersections "+std::to_string(index)+"/"+std::to_string(shift)+": "+result.diagnostic);
            require(tpp::tpp_convex_verify_cycle_certificate(exact(p),result.contacts).status==tpp::ConvexCycleCertificateStatus::Optimal,
                    "intersections independent exact certificate");
            const auto floating=tpp::tpp_convex_solve_cycle_double(p);
            require(floating.status==ConvexCycleStatus::Optimal||floating.status==ConvexCycleStatus::FloatingPointLimit,
                    "intersections double: "+floating.diagnostic);
            require(tpp::tpp_convex_verify_cycle_certificate(p,floating.contacts).upper_bound==floating.certificate.upper_bound,
                    "intersections double independent bound");
            require(std::abs(floating.certificate.upper_bound-result.certificate.upper_bound)<=
                    128*p.size()*std::numeric_limits<double>::epsilon()*std::max(1.0,result.certificate.upper_bound),
                    "intersections double rounding error");
            if(index<3||index==8)require(result.certificate.upper_bound==0,"common region has zero length");
            if(index==8) {
                const tpp::ConvexRationalPoint third{tpp::ConvexRational(1)/3,tpp::ConvexRational(1)/3};
                for(const auto &q:result.contacts)require(q==third,"nonrepresentable common point remains exact");
                require(floating.status==ConvexCycleStatus::FloatingPointLimit&&floating.certificate.upper_bound>0,
                        "double cannot represent the singleton intersection at (1/3,1/3)");
                require(floating.certificate.lower_bound==0,"universal zero bound keeps the tiny rounded-cycle gap sharp");
            }
            if(index==3||index==4||index==6||index==9) {
                const auto native=tpp::tpp_convex_solve_cycle_double(p,{false,false});
                require(native.status==ConvexCycleStatus::Optimal||native.status==ConvexCycleStatus::FloatingPointLimit,
                        "pure double boundary search with intersections: "+native.diagnostic);
                require(std::abs(native.certificate.upper_bound-result.certificate.upper_bound)<=
                        128*p.size()*std::numeric_limits<double>::epsilon()*std::max(1.0,result.certificate.upper_bound),
                        "pure double intersecting anchor objective: "+std::to_string(index)+"/"+std::to_string(shift));
                require(native.rational_anchor_recoveries==0&&native.rational_feature_recoveries==0&&native.rational_cycle_recoveries==0,
                        "pure double boundary search never recovers rationally");
                require(native.certificate.lower_bound<=result.certificate.upper_bound&&result.certificate.lower_bound<=native.certificate.upper_bound,
                        "pure double boundary objective");
            }
            std::rotate(p.begin(),p.begin()+1,p.end());
        }
    }
    for(int exponent:{-1100,1100}) {
        using R=tpp::ConvexRational;
        const R scale=exponent>0?R(tpp::ConvexInteger(1)<<exponent):R(1)/R(tpp::ConvexInteger(1)<<(-exponent));
        auto scaled=exact(cases[4]);for(auto &p:scaled)for(auto &q:p)q=q*scale;
        const auto result=tpp::tpp_convex_solve_cycle(scaled,{false});
        require(solved(result),"intersecting rational anchors beyond double exponent range: "+result.diagnostic);
        require(tpp::tpp_convex_verify_cycle_certificate(scaled,result.contacts).status==tpp::ConvexCycleCertificateStatus::Optimal,
                "scaled zero-link certificate");
    }
    // The three regions touch at the vertices of an acute triangle. Their
    // optimum is its orthic triangle, with all contacts on edge interiors.
    // The relevant anchor interval has coincident contacts at BOTH endpoints:
    // the old nonsmooth-interval skip could not solve this without refinement.
    const auto orthic=tpp::tpp_convex_solve_cycle(cases[9],{false});
    require(solved(orthic)&&orthic.oracle_calls>1,"nonsmooth endpoints bracket an interior rational root");
    require(std::abs(orthic.certificate.upper_bound-12*std::sqrt(10.0)/5)<1e-13,"orthic cycle objective");
    const auto p=exact(cases[4]);
    const tpp::ConvexRationalPolygon q{{-2,0},{0,0},{0,0},{0,2}};
    require(tpp::tpp_convex_verify_cycle_certificate(p,q).status==tpp::ConvexCycleCertificateStatus::Optimal,
            "zero link requires a subunit dual, unit directions alone are insufficient");
    auto bad=q;bad[1]={1,0};
    require(tpp::tpp_convex_verify_cycle_certificate(p,bad).status==tpp::ConvexCycleCertificateStatus::Feasible,
            "feasible nonoptimal zero-link neighbour must not be accepted");
    std::mt19937 random(47202);std::uniform_int_distribution<int> coordinate(-5,5),width(2,7);
    for(size_t k=2;k<=5;++k)for(size_t sample=0;sample<24;++sample) {
        Polygons regions;
        for(size_t i=0;i<k;++i) {
            const int x=coordinate(random),y=coordinate(random),w=width(random),h=width(random);
            auto polygon=box(x,y,x+w,y+h);
            if(sample>=12) {
                const int slope=int(i%3)+1;
                for(auto &v:polygon){const double dx=v.x-x,dy=v.y-y;v={x+2*dx-slope*dy,y+slope*dx+2*dy};}
            }
            regions.push_back(polygon);
        }
        anchor_method_cases.emplace_back("seeded intersections "+std::to_string(k)+"/"+std::to_string(sample),regions);
        const auto result=tpp::tpp_convex_solve_cycle(regions);
        const auto anchored=tpp::tpp_convex_solve_cycle(regions,{false});
        require(solved(anchored),"unaccelerated random overlap "+std::to_string(k)+"/"+std::to_string(sample)+": "+anchored.diagnostic);
        require(anchored.certificate.lower_bound<=result.certificate.upper_bound&&
                result.certificate.lower_bound<=anchored.certificate.upper_bound,"random anchor/refinement objective");
        require(solved(result),"random overlaps "+std::to_string(k)+"/"+std::to_string(sample)+": "+result.diagnostic);
        require(tpp::tpp_convex_verify_cycle_certificate(exact(regions),result.contacts).status==tpp::ConvexCycleCertificateStatus::Optimal,
                "random overlaps certificate");
        if(sample==0) {
            tpp::ConvexCycleOptions warm_options;
            for(const auto &region:regions)warm_options.initial_contacts.emplace_back(region.front());
            const auto warm=tpp::tpp_convex_solve_cycle(regions,warm_options);
            require(solved(warm)&&warm.certificate.lower_bound<=result.certificate.upper_bound&&
                result.certificate.lower_bound<=warm.certificate.upper_bound,"Warm and cold exact recovery intervals overlap");
        }
        const auto floating=tpp::tpp_convex_solve_cycle_double(regions);
        require(floating.status==ConvexCycleStatus::Optimal||floating.status==ConvexCycleStatus::FloatingPointLimit,
                "random overlaps double construction: "+floating.diagnostic);
        const auto certificate=tpp::tpp_convex_verify_cycle_certificate(regions,floating.contacts);
        require(certificate.status==tpp::ConvexCycleCertificateStatus::Optimal||certificate.status==tpp::ConvexCycleCertificateStatus::Feasible,
                "random overlaps double exact feasibility");
        require(certificate.upper_bound==floating.certificate.upper_bound&&
                floating.certificate.lower_bound>=certificate.lower_bound&&
                floating.certificate.lower_bound<=result.certificate.upper_bound,
                "random overlaps double result retains its independently solved rational lower bound");
        if(floating.status==ConvexCycleStatus::Optimal)require(certificate.status==tpp::ConvexCycleCertificateStatus::Optimal,
                "random overlaps double Optimal is exact");
        require(std::abs(certificate.upper_bound-result.certificate.upper_bound)<=
                128*k*std::numeric_limits<double>::epsilon()*std::max(1.0,result.certificate.upper_bound),
                "random overlaps double objective differs beyond reporting roundoff: "+std::to_string(k)+"/"+std::to_string(sample)+" status="+std::to_string(int(floating.status))+" upper="+std::to_string(certificate.upper_bound)+" exact="+std::to_string(result.certificate.upper_bound)+" recoveries="+std::to_string(floating.rational_cycle_recoveries)+": "+floating.diagnostic);
    }
    std::cout<<"Intersecting cycles: closed contacts, containment, subunit zero duals, cyclic shifts and 96 seeded cases passed.\n";
}
// Squares turned 45 degrees (diamonds) put edges, not vertices, in front of the
// cycle. F(x) below is the anchored optimum with the first region replaced by the
// point x: the boundary function the general search scans edge by edge.
Polygon diamond(double x,double y,double r) {
    return {{x+r,y},{x,y+r},{x-r,y},{x,y-r}};
}
double anchored(Polygons p,Vector2 x) {
    p[0]={x};
    const auto result=tpp::tpp_convex_solve_cycle(p);
    require(solved(result),"anchored cycle: "+result.diagnostic);
    return result.certificate.upper_bound;
}
void rotated_squares() {
    using R=tpp::ConvexRational;
    using P=tpp::ConvexRationalPoint;
    {
        // Four diamonds at the corners of a square. The inner edges are pairwise
        // parallel, so a whole family of rectangles is optimal, with length 8d-4r.
        // It includes the rectangle through the inner vertices: a search that only
        // tried vertices would pass this case by coincidence.
        const Polygons p{diamond(5,5,2),diamond(-5,5,2),diamond(-5,-5,2),diamond(5,-5,2)};
        anchor_method_cases.emplace_back("symmetric diamonds",p);
        const auto result=tpp::tpp_convex_solve_cycle(p);
        require(solved(result)&&std::abs(result.certificate.upper_bound-32)<1e-12,"symmetric diamonds objective 8d-4r");
        require(tpp::tpp_convex_verify_cycle_certificate(exact(p),result.contacts).status==
                tpp::ConvexCycleCertificateStatus::Optimal,"symmetric diamonds independent certificate");
        const tpp::ConvexRationalPolygon vertices{{5,3},{-5,3},{-5,-3},{5,-3}};
        require(tpp::tpp_convex_verify_cycle_certificate(exact(p),vertices).status==
                tpp::ConvexCycleCertificateStatus::Optimal,"symmetric diamonds: the vertex rectangle is optimal too");
        // F is convex on each edge but not along the closed boundary: the middle of
        // the outer edge is a strict local minimum, more than 4 above the optimum.
        const double middle=anchored(p,{6,6});
        require(middle>result.certificate.upper_bound+4,"outer-edge minimum is not global");
        for(double h:{0.01,0.1})
            require(anchored(p,{6+h,6-h})>middle&&anchored(p,{6-h,6+h})>middle,"outer-edge local minimum along the boundary");
    }
    {
        // Contacts on the first and third diamonds are interior to edges, by
        // reflection between the vertex contacts (0,0) and (-4,3):
        // length sqrt(65)+sqrt(85), contacts (18/13,-21/13) and (-40/9,-5/9).
        const Polygons p{diamond(4,-3,4),diamond(0,2,2),diamond(-6,-3,4),diamond(-4,6,3)};
        anchor_method_cases.emplace_back("asymmetric diamonds",p);
        const auto result=tpp::tpp_convex_solve_cycle(p);
        require(solved(result),"asymmetric diamonds: "+result.diagnostic);
        require(tpp::tpp_convex_verify_cycle_certificate(exact(p),result.contacts).status==
                tpp::ConvexCycleCertificateStatus::Optimal,"asymmetric diamonds independent certificate");
        const std::vector<P> expected{{R(18)/13,R(-21)/13},{0,0},{R(-40)/9,R(-5)/9},{-4,3}};
        for(std::size_t i=0;i<expected.size();++i)require(result.contacts[i]==expected[i],"asymmetric diamonds exact contact "+std::to_string(i));
        require(result.squared_link_lengths==std::vector<R>{R(765)/169,R(1625)/81,R(1040)/81,R(8500)/169},
                "asymmetric diamonds exact links");
        const double optimum=std::sqrt(65.0)+std::sqrt(85.0);
        require(std::abs(result.certificate.upper_bound-optimum)<1e-12,"asymmetric diamonds objective");
        for(const auto &v:p[0])require(anchored(p,v)>optimum+0.99,"every vertex anchor misses the optimum by more than 0.99");
        // The anchor search alone: every vertex anchor misses, so the optimum
        // comes from inside an edge, where the closed form of an anchored
        // cycle's type replaces the bisection's probes.
        tpp::ConvexCycleOptions anchors_only;anchors_only.refine_contacts=false;
        const auto searched=tpp::tpp_convex_solve_cycle(p,anchors_only);
        require(solved(searched)&&searched.squared_link_lengths==result.squared_link_lengths,"asymmetric diamonds by the anchor search alone");
        require(searched.bisection_probes<=1,"the closed-form step leaves at most one bisection probe");
        const auto floating=tpp::tpp_convex_solve_cycle_double(p);
        require((floating.status==ConvexCycleStatus::Optimal||floating.status==ConvexCycleStatus::FloatingPointLimit)&&
                std::abs(floating.certificate.upper_bound-optimum)<1e-12,"asymmetric diamonds in binary64");
    }
    std::cout<<"Rotated squares: flat optimum through vertices, non-global boundary minimum, interior-edge optimum (also by the anchor search alone) passed.\n";
}
// Regions with many vertices take O(log m) paths: fan membership proofs,
// supports from a certified extreme vertex, Dror et al.'s located coordinate
// update, a separation test before clipping, and regions prepared once per
// identifier. Each must agree with its linear counterpart; the support bound
// must stay below the exact minimum, also at the ties of an edge contact.
Polygon lattice_hull(std::mt19937 &random,size_t m,long cx,long cy,long radius,double squeeze) {
    std::uniform_real_distribution<double> angle(0,2*M_PI);
    std::vector<std::pair<long,long>> points;
    for(size_t j=0;j<m;++j) {
        const double t=angle(random);
        points.emplace_back(cx+std::lround(radius*std::cos(t)),cy+std::lround(squeeze*radius*std::sin(t)));
    }
    std::sort(points.begin(),points.end());points.erase(std::unique(points.begin(),points.end()),points.end());
    auto cross=[](auto o,auto a,auto b){return __int128(a.first-o.first)*(b.second-o.second)-__int128(a.second-o.second)*(b.first-o.first);};
    std::vector<std::pair<long,long>> lower,upper;
    for(auto q:points){while(lower.size()>=2&&cross(lower[lower.size()-2],lower.back(),q)<=0)lower.pop_back();lower.push_back(q);}
    for(auto it=points.rbegin();it!=points.rend();++it){while(upper.size()>=2&&cross(upper[upper.size()-2],upper.back(),*it)<=0)upper.pop_back();upper.push_back(*it);}
    lower.pop_back();upper.pop_back();lower.insert(lower.end(),upper.begin(),upper.end());
    Polygon result;for(auto [x,y]:lower)result.push_back({std::ldexp(double(x),-13),std::ldexp(double(y),-13)});
    return result;
}
// The O((m+n) log n) binary64 intersection against the edge-by-edge clip:
// overlapping, nested and disjoint lattice hulls; equal areas and outputs
// within the clip's region up to rounding.
void convex_intersections() {
    using Kernel=tpp::detail::CycleRefinement<double>;
    using KP=Kernel::P;
    std::mt19937 random(91022);std::uniform_real_distribution<double> unit(-1,1);
    auto area=[](const Kernel::Polygon &q){double a=0;for(size_t i=0;i<q.size();++i)a+=q[i].cross(q[(i+1)%q.size()]);return a/2;};
    size_t compared=0,fast=0,disjoint=0,nested=0,overlapping=0;
    for(int trial=0;trial<240;++trial) {
        const size_t m=trial%3==0?40:trial%3==1?300:2000;
        const long r1=(1L<<20)+long(std::abs(unit(random))*(1L<<20)),r2=(1L<<20)+long(std::abs(unit(random))*(1L<<20));
        const double reach=trial%4==0?0.2:trial%4==1?3.5:1.2;
        const long cx=long(unit(random)*reach*double(r1+r2)),cy=long(unit(random)*reach*double(r1+r2));
        const Polygon a=lattice_hull(random,m,0,0,r1,0.4+0.6*std::abs(unit(random)));
        const Polygon b=lattice_hull(random,m,cx,cy,r2,0.4+0.6*std::abs(unit(random)));
        Kernel::Polygon ka,kb;for(auto v:a)ka.emplace_back(v);for(auto v:b)kb.emplace_back(v);
        if(!Kernel::strictly_convex(ka)||!Kernel::strictly_convex(kb))continue;
        Kernel::Polygon clipped=ka;
        for(size_t j=0;j<kb.size()&&!clipped.empty();++j) {
            const KP o=kb[j],e=kb[(j+1)%kb.size()]-o;
            clipped=Kernel::clip(std::move(clipped),o,KP{-e.y,e.x});
        }
        const auto got=Kernel::intersect_convex(ka,kb);
        ++compared;
        if(!got)continue;
        ++fast;
        const double scale=double(std::max(r1,r2))*std::ldexp(1.0,-13);
        require(std::abs(area(*got)-area(clipped))<=1e-9*scale*scale,"convex intersection area equals the clip's");
        require(!got->empty()||std::abs(area(clipped))<=1e-9*scale*scale,"convex intersection empty only when the clip is");
        const double shared=area(clipped);
        (shared<=1e-9*scale*scale?disjoint:std::abs(shared-std::min(area(ka),area(kb)))<=1e-9*scale*scale?nested:overlapping)+=1;
        for(const auto &v:*got) {
            double outside=0;
            for(size_t j=0;j<clipped.size();++j) {
                const KP o=clipped[j],e=clipped[(j+1)%clipped.size()]-o;
                outside=std::max(outside,-e.cross(v-o)/std::sqrt(e.dot(e)));
            }
            if(clipped.size()>=3)require(outside<=1e-9*scale,"convex intersection vertex inside the clip's region");
        }
    }
    require(fast>=compared*9/10&&disjoint&&nested&&overlapping,"convex intersection settles most pairs of each kind");
    std::cout<<"Convex intersections: "<<fast<<" of "<<compared<<" pairs equal to the clip ("<<overlapping<<" overlapping, "
        <<nested<<" nested, "<<disjoint<<" disjoint).\n";
}
void logarithmic_queries() {
    using Kernel=tpp::detail::CycleRefinement<double>;
    using R=tpp::ConvexRational;
    std::mt19937 random(91021);std::uniform_real_distribution<double> unit(-1,1);
    size_t memberships=0,supports=0,ties=0,coordinates=0,separations=0;
    for(size_t m:{64u,300u,2000u,9000u}) {
        const Polygon p=lattice_hull(random,m,0,0,1L<<23,0.6);
        require(p.size()>=48,"lattice hull keeps most vertices");
        const auto region=tpp::detail::binary_region(p);
        require(region&&region->size()==p.size(),"strictly convex lattice hull");
        // Membership: vertices, edge midpoints, one ulp off them, interior and exterior points.
        std::vector<Vector2> points;
        for(size_t j=0;j<p.size();j+=std::max<size_t>(1,p.size()/97)) {
            const Vector2 a=p[j],b=p[(j+1)%p.size()],mid{(a.x+b.x)/2,(a.y+b.y)/2};
            points.insert(points.end(),{a,mid,{std::nextafter(mid.x,INFINITY),mid.y},{std::nextafter(mid.x,-INFINITY),mid.y},
                {mid.x,std::nextafter(mid.y,INFINITY)},{a.x*0.999,a.y*0.999},{a.x*1.001,a.y*1.001}});
        }
        for(int r=0;r<300;++r)points.push_back({unit(random)*1300,unit(random)*1300});
        for(auto q:points) {
            require(tpp::detail::proved_inside(q,*region)==tpp::detail::proved_inside_linear(q,*region),"fan membership equals edge loop");
            ++memberships;
        }
        // Supports: random directions, and each sampled edge's inward normal (a tie).
        auto exact_min=[&](Vector2 o,double nx,double ny) {
            R low;bool first=true;
            for(auto v:*region){const R t=(R(v.x)-R(o.x))*R(nx)+(R(v.y)-R(o.y))*R(ny);if(first||t<low){low=t;first=false;}}
            return low;
        };
        auto check_support=[&](Vector2 o,double nx,double ny,bool tie) {
            const auto fast=tpp::detail::support_bounds_logarithmic(*region,o,nx,ny);
            require(fast.has_value(),"certified support (a tie included)");
            const auto loop=tpp::detail::support_bounds_linear(*region,o,nx,ny);
            require(R(fast->lower)<=exact_min(o,nx,ny),"logarithmic support is a lower bound");
            require(fast->lower==loop.lower&&fast->upper==loop.upper,"logarithmic support equals the loop");
            ++supports;ties+=tie;
        };
        for(int r=0;r<200;++r)check_support({unit(random)*50,unit(random)*50},unit(random),unit(random),false);
        for(size_t j=0;j<p.size();j+=std::max<size_t>(1,p.size()/53)) {
            const Vector2 e=(*region)[(j+1)%region->size()]-(*region)[j];
            check_support({unit(random)*50,unit(random)*50},-e.y,e.x,true);
        }
        // Coordinate update: whenever the located answer exists, it is the loop's.
        std::vector<Kernel::P> kernel;for(auto v:*region)kernel.emplace_back(v);
        for(int r=0;r<400;++r) {
            const Kernel::P a{unit(random)*3000,unit(random)*3000},b{unit(random)*3000,unit(random)*3000},old{unit(random)*500,unit(random)*500};
            const auto loop=Kernel::coordinate_linear(a,b,old,kernel);
            if(const auto fast=Kernel::coordinate_logarithmic(a,b,old,kernel)) {
                require(fast->first==loop.first&&fast->second==loop.second,"located coordinate equals the loop");
                ++coordinates;
            }
        }
    }
    // Separation before clipping: whenever claimed, the exact intersection is empty.
    for(int r=0;r<60;++r) {
        const long gap=r%3==0?0:(r%3==1?1L<<21:1L<<24);
        const Polygon a=lattice_hull(random,800,0,0,1L<<23,1),b=lattice_hull(random,800,(2L<<23)+gap,r%2?(1L<<22):0,1L<<23,0.5);
        std::vector<Kernel::P> ka,kb;for(auto v:a)ka.emplace_back(v);for(auto v:b)kb.emplace_back(v);
        Vector2 ma{},mb{};for(auto v:a)ma+=v/double(a.size());for(auto v:b)mb+=v/double(b.size());
        if(Kernel::separated_toward(ka,kb,mb-ma)) {
            const auto ea=exact(Polygons{a}),eb=exact(Polygons{b});
            require(tpp::detail::CycleRefinement<R>::intersect(ea[0],eb[0]).empty(),"claimed separation is exact");
            ++separations;
        }
    }
    require(coordinates>500&&separations>20,"logarithmic paths exercised");
    // The whole binary64 stage: the same result with or without region identifiers,
    // and bounds around the exact rational optimum.
    for(int r=0;r<12;++r) {
        Polygons p;const size_t k=3+r%3;
        for(size_t i=0;i<k;++i) {
            const double t=2*M_PI*double(i)/double(k);const long d=r%2?(3L<<23):(7L<<22);
            p.push_back(lattice_hull(random,r<6?300:1500,std::lround(d*std::cos(t)),std::lround(d*std::sin(t)),1L<<23,0.4+0.1*double(i)));
        }
        double length=0;for(size_t i=0;i<k;++i){const Vector2 c=p[i][0]-p[(i+1)%k][0];length+=std::sqrt(c.dot(c));}
        tpp::ConvexCycleWorkspace hashed,identified;
        tpp::ConvexCycleDoubleOptions plain;plain.max_gap=2.5e-4*length;plain.interval_certificate=true;plain.workspace=&hashed;
        auto by_id=plain;by_id.workspace=&identified;for(size_t i=0;i<k;++i)by_id.region_ids.push_back(100+i);
        for(int repeat=0;repeat<2;++repeat) {
            const auto x=tpp::tpp_convex_solve_cycle_double(p,plain),y=tpp::tpp_convex_solve_cycle_double(p,by_id);
            require(x.status==ConvexCycleStatus::GapClosed&&y.status==ConvexCycleStatus::GapClosed,"large regions close in binary64");
            require(x.contacts==y.contacts&&x.certificate.lower_bound==y.certificate.lower_bound&&
                    x.certificate.upper_bound==y.certificate.upper_bound,"region identifiers change nothing");
        }
        if(r<6) {
            const auto exact_result=tpp::tpp_convex_solve_cycle(p);
            require(solved(exact_result),"exact large-region cycle");
            const auto y=tpp::tpp_convex_solve_cycle_double(p,by_id);
            require(y.certificate.lower_bound<=exact_result.certificate.upper_bound&&
                    exact_result.certificate.lower_bound<=y.certificate.upper_bound,"binary64 bounds enclose the exact optimum");
        }
    }
    std::cout<<"Logarithmic queries: "<<memberships<<" memberships, "<<supports<<" supports ("<<ties<<" edge ties), "
             <<coordinates<<" located coordinates, "<<separations<<" separations; identifiers and exact optima agree.\n";
}
// A regular m-gon with integer coordinates about (cx, cy), radius 2^40, its
// first vertex at angle `start`. Rounding moves a vertex by at most half a
// unit, far less than its sagitta R(1-cos(2pi/m)) (above 5000 up to
// m = 65536), so the polygon stays strictly convex. Sums of two coordinates
// are exact, so edge midpoints are exactly on the boundary.
Polygon regular_lattice(size_t m,double cx,double cy,double start) {
    const double radius=std::ldexp(1.0,40);
    Polygon p;
    for(size_t j=0;j<m;++j) {
        const double t=start+2*M_PI*double(j)/double(m);
        p.push_back({cx+std::round(radius*std::cos(t)),cy+std::round(radius*std::sin(t))});
    }
    return p;
}
// Membership proofs on the boundary of large strictly convex polygons, where
// signs are exactly zero. proved_inside must stay sound (checked against an
// exact rational fan search), agree with the edge loop, and read only a
// window of the polygon: it has no linear fallback. The wide polygon puts
// p[0] near the x axis, so (p[0], p[j], q) mixes coordinate exponents too far
// apart for the 128-bit determinant, while consecutive vertices do not: the
// case of the disk regions of vertex-scaling-fine (paper1_experiments.py).
void boundary_memberships() {
    using R=tpp::ConvexRational;
    using tpp::detail::proved_inside;using tpp::detail::proved_inside_linear;
    auto orient=[](Vector2 a,Vector2 b,Vector2 c) {
        const R d=(R(b.x)-R(a.x))*(R(c.y)-R(a.y))-(R(b.y)-R(a.y))*(R(c.x)-R(a.x));
        return d>0?1:d<0?-1:0;
    };
    // Exact closed membership in a strictly convex CCW polygon: the fan from p[0].
    auto exact_inside=[&](Vector2 q,const Polygon &p) {
        const size_t m=p.size();
        if(orient(p[0],p[1],q)<0||orient(p[0],p[m-1],q)>0)return false;
        size_t lo=1,hi=m-1;
        while(hi-lo>1){const size_t mid=lo+(hi-lo)/2;if(orient(p[0],p[mid],q)>=0)lo=mid;else hi=mid;}
        return orient(p[lo],p[lo+1],q)>=0;
    };
    std::mt19937 random(5309);
    const double offset=3*std::ldexp(1.0,40);
    size_t checked=0,boundary=0,undecided=0;
    for(size_t m:{16u,61u,4096u,65536u}) {
        // Narrow: every coordinate in [2^41, 2^42], so every sign is decided
        // exactly. Wide: centered at the origin.
        for(const bool narrow:{true,false}) {
            const Polygon input=regular_lattice(m,narrow?offset:0,narrow?offset:0,narrow?0.25:1e-7);
            const auto region=tpp::detail::binary_region(input);
            require(region&&*region==input,"regular lattice polygon is strictly convex");
            const Polygon &p=*region;
            std::vector<size_t> indices{0,1,2,m/4,m/2,m-3,m-2,m-1};
            for(size_t s=0;s<(m<100?m:60);++s)indices.push_back(m<100?s:random()%m);
            std::vector<std::pair<Vector2,bool>> points; // and whether it is on the boundary
            const Vector2 center{narrow?offset:0,narrow?offset:0};
            for(const size_t j:indices) {
                const Vector2 a=p[j],b=p[(j+1)%m],mid{(a.x+b.x)/2,(a.y+b.y)/2};
                for(const Vector2 x:{a,mid}) {
                    points.push_back({x,true});
                    // One ulp off in each direction, and a tiny radial step either way.
                    points.push_back({{std::nextafter(x.x,INFINITY),x.y},false});
                    points.push_back({{std::nextafter(x.x,-INFINITY),x.y},false});
                    points.push_back({{x.x,std::nextafter(x.y,INFINITY)},false});
                    points.push_back({{x.x,std::nextafter(x.y,-INFINITY)},false});
                    points.push_back({center+(x-center)*(1+0x1p-30),false});
                    points.push_back({center+(x-center)*(1-0x1p-30),false});
                }
            }
            std::uniform_real_distribution<double> unit(-1.2,1.2);
            for(int r=0;r<100;++r)points.push_back({center+Vector2{unit(random),unit(random)}*std::ldexp(1.0,40),false});
            for(const auto &[q,on_boundary]:points) {
                const bool proved=proved_inside(q,p),exact=exact_inside(q,p);
                require(!proved||exact,"proved membership is exact");
                require(proved||!proved_inside_linear(q,p),"the window proves what the edge loop proves");
                if(on_boundary)require(exact,"vertices and edge midpoints are on the boundary");
                if(narrow)require(proved==exact,"exactly decided signs decide membership");
                ++checked;boundary+=on_boundary&&proved;undecided+=exact&&!proved;
            }
        }
        // Collinear redundant vertices: the exact edge midpoints inserted (and
        // one vertex repeated) normalize to the same strictly convex polygon,
        // and the removed vertices are proved on its boundary.
        const Polygon strict=regular_lattice(m,offset,offset,0.25);
        Polygon redundant;
        for(size_t j=0;j<m;++j) {
            const Vector2 a=strict[j],b=strict[(j+1)%m];
            redundant.push_back(a);if(j==m/3)redundant.push_back(a);
            if(j%3!=1)redundant.push_back({(a.x+b.x)/2,(a.y+b.y)/2});
        }
        const auto region=tpp::detail::binary_region(redundant);
        require(region&&*region==strict,"collinear and repeated vertices are removed");
        for(size_t j=0;j<redundant.size();j+=std::max<size_t>(1,redundant.size()/200)) {
            const Vector2 q=redundant[j];
            require(proved_inside(q,*region)&&proved_inside_linear(q,*region),"removed collinear vertices are inside");
            for(const Vector2 outer:{Vector2{std::nextafter(q.x,INFINITY),q.y},Vector2{q.x,std::nextafter(q.y,INFINITY)},
                    Vector2{std::nextafter(q.x,-INFINITY),q.y},Vector2{q.x,std::nextafter(q.y,-INFINITY)}})
                require(proved_inside(outer,*region)==exact_inside(outer,*region),"one ulp off a collinear vertex is decided exactly");
            checked+=5;
        }
    }
    // Locality: a vertex z far from q moved halfway toward p[0] stays on its
    // ray from p[0], so the binary search is unchanged, but the dented polygon
    // puts q on the wrong side of an edge at z. The edge loop then rejects q;
    // a proof reading only its window does not notice. These q are vertices
    // of the wide polygon, where the sign of (p[0], p[j], q) is undecided (the
    // old fan's fallback to the loop).
    const size_t m=65536;
    const auto wide=tpp::detail::binary_region(regular_lattice(m,0,0,1e-7));
    require(wide&&wide->size()==m,"wide regular polygon");
    size_t local=0;
    for(const size_t j:{size_t(3*m/8+5),size_t(5*m/8+11),size_t(7*m/8+3)}) {
        const Vector2 q=(*wide)[j];
        require(!tpp::detail::dyadic_orientation((*wide)[0],q,q),"the fan sign at this vertex needs more than 128 bits");
        require(proved_inside(q,*wide),"vertex proved by its window");
        auto dented=*wide;
        const size_t z=(j+m/2)%m;
        dented[z]=(dented[0]+dented[z])/2;
        require(!proved_inside_linear(q,dented),"the dent excludes q for the edge loop");
        require(proved_inside(q,dented),"the proof reads only its window");
        ++local;
    }
    // q = p[0], which the window can prove when the loop cannot: p[0] at
    // angle -(1-2^-10) 2pi/m puts p[1].y 10 bits below p[0].y and p[m-1].y
    // within one bit. The loop needs (p[0], p[1], p[0]), beyond the 128-bit
    // determinant. The window holds p[0] as the endpoint of a chord (exactly
    // zero) and of the edge p[m-1]p[0], whose sign the determinant decides.
    const auto tilted=tpp::detail::binary_region(regular_lattice(4096,0,0,-(1-0x1p-10)*2*M_PI/4096));
    require(tilted&&tilted->size()==4096,"tilted regular polygon");
    const Vector2 o=(*tilted)[0];
    require(!tpp::detail::dyadic_orientation(o,(*tilted)[1],o)&&tpp::detail::dyadic_orientation((*tilted)[4095],o,o)==0,
            "only the edge after p[0] needs more than 128 bits");
    require(!proved_inside_linear(o,*tilted)&&proved_inside(o,*tilted),"p[0] proved by the window alone");
    std::cout<<"Boundary memberships: "<<checked<<" points ("<<boundary<<" boundary points proved, "<<undecided
             <<" inside but undecided), "<<local<<" window-only proofs.\n";
}
// Supports at near ties: n is an edge's inward normal tilted along the edge
// by 2^-26 or 2^-30, so one endpoint is lower by that fraction of |e|^2
// (|e| ~ 2^32.6): far above the interval's resolution, but below the
// rounding of t = (v-o).n for o at distance 2^60, about 2^8 |n|. The computed
// walk then often stops one vertex short (the old fallback to the loop), and
// the certified walk must finish it: a certified support equal to the loop's
// and enclosing the exact minimum.
void support_near_ties() {
    using R=tpp::ConvexRational;
    const size_t m=1024;
    const auto region=tpp::detail::binary_region(regular_lattice(m,0,0,0.25));
    require(region&&region->size()==m,"regular polygon for supports");
    const Polygon &p=*region;
    std::mt19937 random(7741);std::uniform_real_distribution<double> angle(0,2*M_PI);
    size_t cases=0;
    for(size_t j=0;j<m;j+=7)for(const double tilt:{0x1p-26,-0x1p-26,0x1p-30,-0x1p-30}) {
        const Vector2 e=p[(j+1)%m]-p[j];
        const double nx=-e.y+tilt*e.x,ny=e.x+tilt*e.y,phi=angle(random);
        const Vector2 o{std::ldexp(std::cos(phi),60),std::ldexp(std::sin(phi),60)};
        const auto fast=tpp::detail::support_bounds_logarithmic(p,o,nx,ny);
        require(fast.has_value(),"near-tie support certified without the loop");
        const auto loop=tpp::detail::support_bounds_linear(p,o,nx,ny);
        require(fast->lower==loop.lower&&fast->upper==loop.upper,"near-tie support equals the loop");
        R low;bool first=true;
        for(const auto &v:p){const R t=(R(v.x)-R(o.x))*R(nx)+(R(v.y)-R(o.y))*R(ny);if(first||t<low){low=t;first=false;}}
        require(R(fast->lower)<=low&&low<=R(fast->upper),"near-tie support encloses the exact minimum");
        ++cases;
    }
    std::cout<<"Support near ties: "<<cases<<" certified supports equal to the loop.\n";
}
void prepared_geometry_and_features() {
    using namespace tpp;
    Polygons p{box(-5,0,-3,2),box(0,4,2,6),box(5,0,7,2)};
    ConvexCycleWorkspace workspace;
    ConvexCycleDoubleOptions options;options.workspace=&workspace;options.retain_active_features=true;
    for(size_t pass=0;pass<5;++pass) {
        const auto reference=tpp_convex_solve_cycle(p);
        const auto result=tpp_convex_solve_cycle_double(p,options);
        const auto independent=tpp_convex_verify_cycle_certificate(p,result.contacts);
        const auto prepared=workspace.prepare(p);
        const auto cached=tpp_convex_verify_cycle_certificate(prepared,result.contacts);
        require(cached.status==independent.status&&cached.lower_bound==independent.lower_bound&&
            cached.upper_bound==independent.upper_bound,"Prepared verifier matches independent verifier");
        require(result.certificate.lower_bound<=reference.certificate.upper_bound&&
            reference.certificate.lower_bound<=result.certificate.upper_bound,"Cached feature proposal preserves objective interval");
        options.initial_contacts=result.contacts;options.initial_features=result.active_features;
        if(pass==0) { // Insert an overlapping region: duplicate the inherited split-link feature.
            p.insert(p.begin()+1,box(-1,0,1,3));
            options.initial_contacts.insert(options.initial_contacts.begin()+1,Vector2{0,1});
            if(!options.initial_features.empty())options.initial_features.insert(options.initial_features.begin()+1,-2);
        } else if(pass==1) { // Mutate the same container; pointer-keyed caches would be stale.
            for(auto &v:p[1])v.x+=1;
            if(!options.initial_features.empty())options.initial_features[1]=-2;
        } else if(pass==2) {
            std::reverse(p.begin(),p.end());options.initial_contacts.clear();options.initial_features.clear();
        } else if(pass==3) {
            for(auto &poly:p) {std::reverse(poly.begin(),poly.end());poly.push_back(poly.front());}
            options.initial_features.assign(p.size(),9999); // Bad hints must fall back safely.
        }
        ConvexRationalPolygon u(p.size(),ConvexRationalPoint(ConvexRational(1)/2,ConvexRational(1)/2));
        require(tpp_convex_cycle_dual_bound(workspace.prepare(p),u)==0,"Constant unit-disk field telescopes");
        u.front()={2,0};bool rejected=false;
        try{tpp_convex_cycle_dual_bound(workspace.prepare(p),u);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"Uncertified superunit dual is rejected");
    }
    require(workspace.size()>p.size(),"Content-keyed cache accounts for mutation and winding");
    workspace.clear();require(workspace.size()==0,"Explicit workspace lifetime");
    require(tpp_convex_solve_cycle_double(p).active_features.empty(),"Default solve does not export unused feature metadata");
    std::cout<<"Prepared geometry, stale/malformed features and dual feasibility tests passed.\n";
}
void bound_first_contacts() {
    using namespace tpp;
    const Polygons p{box(0,-1,1,1),box(2,-1,3,1)};
    ConvexCycleDoubleOptions options;options.bound_first=true;options.lower_bound_cutoff=1;
    options.initial_contacts={{0,0},{3,0}};
    const auto result=tpp_convex_solve_cycle_double(p,options);
    const auto check=tpp_convex_verify_cycle_certificate(p,result.contacts);
    require(result.status==ConvexCycleStatus::CertifiedBound&&result.initial_contact_checks==1&&
        result.initial_contact_accepts==1&&result.certificate_cutoff_skips==1&&
        check.status==ConvexCycleCertificateStatus::Feasible&&check.lower_bound>=options.lower_bound_cutoff,
        "Inherited suboptimal contacts suffice only for an independently verified cutoff");
    ConvexCycleOptions rational;rational.bound_first=true;rational.lower_bound_cutoff=1;
    for(auto q:options.initial_contacts)rational.initial_contacts.emplace_back(q);
    const auto exact=tpp_convex_solve_cycle(p,rational);
    require(exact.status==ConvexCycleStatus::CertifiedBound&&exact.certificate_cutoff_skips==1,
        "Rational and double paths share cutoff semantics");
    options.lower_bound_cutoff=INFINITY;
    const auto complete=tpp_convex_solve_cycle_double(p,options);
    require(complete.status==ConvexCycleStatus::Optimal&&complete.certificate.upper_bound==2,
        "An infinite cutoff still requires the complete optimum");
}
void cooperative_interruption() {
    using namespace tpp;
    const Polygons p{box(-5,0,-3,2),box(0,4,2,6),box(5,0,7,2),box(-1,-3,2,-1)};
    const auto optimum=tpp_convex_solve_cycle(p);
    require(optimum.status==ConvexCycleStatus::Optimal,"Interruption reference optimum");
    bool saw_double_candidate=false,saw_rational_candidate=false;
    // Interrupt at every checkpoint of this small solve: covers preparation,
    // candidate verification, active features and nested rational recovery.
    for(bool rational:{false,true}) {
        size_t full_checks=0;
        if(rational) {
            ConvexCycleOptions o;o.refine_contacts=false;o.stop_requested=[&]{++full_checks;return false;};
            require(tpp_convex_solve_cycle(p,o).status==ConvexCycleStatus::Optimal,"Callback never requests stop");
        } else {
            ConvexCycleDoubleOptions o;o.stop_requested=[&]{++full_checks;return false;};
            tpp_convex_solve_cycle_double(p,o);
        }
        for(size_t limit=1;limit<=full_checks;++limit) {
            size_t checks=0;
            auto stop=[&]{return ++checks>=limit;};
            if(rational) {
                ConvexCycleOptions o;o.refine_contacts=false;o.stop_requested=stop;
                const auto r=tpp_convex_solve_cycle(p,o);
                require(r.status==ConvexCycleStatus::Interrupted,"Rational checkpoint cannot claim completion");
                if(!r.contacts.empty()) {
                    saw_rational_candidate=true;
                    const auto c=tpp_convex_verify_cycle_certificate(exact(p),r.contacts);
                    require(c.status==ConvexCycleCertificateStatus::Optimal||c.status==ConvexCycleCertificateStatus::Feasible,
                        "Interrupted rational candidate retains exact membership");
                    require(r.certificate.lower_bound<=optimum.certificate.upper_bound&&
                        r.certificate.upper_bound>=optimum.certificate.lower_bound,"Interrupted rational interval encloses optimum");
                }
            } else {
                ConvexCycleDoubleOptions o;o.stop_requested=stop;
                const auto r=tpp_convex_solve_cycle_double(p,o);
                require(r.status==ConvexCycleStatus::Interrupted,"Double checkpoint cannot claim completion");
                if(!r.contacts.empty()) {
                    saw_double_candidate=true;
                    const auto c=tpp_convex_verify_cycle_certificate(p,r.contacts);
                    require(c.status==ConvexCycleCertificateStatus::Optimal||c.status==ConvexCycleCertificateStatus::Feasible,
                        "Interrupted double candidate retains exact membership");
                    require(r.certificate.lower_bound<=optimum.certificate.upper_bound&&
                        r.certificate.upper_bound>=optimum.certificate.lower_bound,"Interrupted double interval encloses optimum");
                }
                require(r.timings.construction_seconds>=0&&r.timings.certification_seconds>=0&&
                    r.timings.rational_recovery_seconds>=0,"Exclusive phase durations remain nonnegative on interruption");
            }
        }
    }
    require(saw_double_candidate&&saw_rational_candidate,"Interruption exercised previously certified candidates");
    ConvexCycleDoubleOptions zero;zero.max_seconds=0;
    const auto empty=tpp_convex_solve_cycle_double(p,zero);
    require(empty.status==ConvexCycleStatus::Interrupted&&empty.contacts.empty()&&empty.certificate.lower_bound==0&&
        std::isinf(empty.certificate.upper_bound),
        "Immediate deadline returns no invented candidate or positive bound");
    require(tpp_convex_solve_cycle(p).status==ConvexCycleStatus::Optimal,"Cancellation context restored after return");
}
} // namespace
// Points and segments are closed convex regions of the general cycle API.
void degenerate_regions() {
    auto solve=[](const Polygons &p,double expected,const std::string &name) {
        const auto r=tpp::tpp_convex_solve_cycle(p);
        require(solved(r),name+": status "+std::to_string(int(r.status))+" "+r.diagnostic);
        const auto c=tpp::tpp_convex_verify_cycle_certificate(exact(p),r.contacts);
        require(c.status==tpp::ConvexCycleCertificateStatus::Optimal,name+": independent certificate");
        if(!std::isnan(expected))require(std::abs(r.certificate.upper_bound-expected)<=1e-12*(1+expected),name+": objective");
        tpp::ConvexCycleDoubleOptions options;
        const auto d=tpp::tpp_convex_solve_cycle_double(p,options);
        require(d.status==ConvexCycleStatus::Optimal||d.status==ConvexCycleStatus::FloatingPointLimit,name+": double status");
        const double value=std::isnan(expected)?r.certificate.upper_bound:expected;
        require(d.certificate.lower_bound<=value+1e-9&&d.certificate.upper_bound>=value-1e-9,name+": double bounds");
    };
    solve({{{0,0},{4,0}},{{0,3},{4,3}}},6,"parallel segments");
    solve({{{0,0},{4,0}},{{2,5}}},10,"segment and point");
    solve({{{1,1}},{{4,5}}},10,"two points");
    solve({{{0,0},{4,4}},{{0,4},{4,0}},box(1,1,3,3)},0,"crossing segments in a box");
    solve({{{0,0},{4,0}},{{2,-1},{2,1}},{{2,0}}},0,"common point of segments and a point");
    // A segment touching a box corner and a distant point: the shared corner
    // is not common to all three regions (regression for the common-region
    // clip, which treated the point and the segment's line as unbounded).
    solve({box(5,-5,7,-3),{{6,-1},{7,-3}},{{-2,3}}},NAN,"touching segment and far point");
    solve({{{0,0},{2,0}},{{5,0},{7,0}},{{3,2}}},std::sqrt(5.0)+3+std::sqrt(8.0),"collinear segments and a point");
}

// Two overlapping neighbours whose shared optimal contact is a crossing of
// their edges, a corner of the common region but no vertex of either polygon.
// Feature reflection alone never reconstructs it; the rational boundary
// bisection then ran until its deadline (Paula's 10i400-206, 4 regions).
void common_region_corners() {
    std::mt19937 rng(20261006);std::uniform_real_distribution<double> unit(-1,1);
    size_t corners=0,cases=0;
    auto polygon=[](double cx,double cy,double r,double turn) {
        Polygon q;for(int i=0;i<5;++i){const double a=turn+i*2*M_PI/5;q.push_back({cx+r*std::cos(a),cy+r*std::sin(a)});}
        return q;
    };
    for(int trial=0;trial<200;++trial) {
        // Both other regions lie above the overlapping pair, so the tour
        // reaches up into it: the top of their lens is an edge crossing.
        const double gap=0.2+0.6*std::abs(unit(rng));
        const Polygons p{polygon(-0.5+unit(rng),6+unit(rng),0.5,unit(rng)),polygon(-gap,0,1,unit(rng)),
                         polygon(gap,0.3*unit(rng),1,unit(rng)),polygon(0.5+unit(rng),6+unit(rng),0.5,unit(rng))};
        anchor_method_cases.emplace_back("common-region corner "+std::to_string(trial),p);
        const auto exact_result=tpp::tpp_convex_solve_cycle(p);
        require(solved(exact_result),"common-region corner: rational status "+std::to_string(int(exact_result.status))+" "+exact_result.diagnostic);
        const auto floating=tpp::tpp_convex_solve_cycle_double(p);
        require(floating.status==ConvexCycleStatus::Optimal||floating.status==ConvexCycleStatus::FloatingPointLimit,
                "common-region corner: double status");
        require(floating.certificate.lower_bound<=exact_result.certificate.upper_bound+1e-9&&
                floating.certificate.upper_bound>=exact_result.certificate.lower_bound-1e-9,"common-region corner: bounds");
        const auto &q=exact_result.contacts;const auto rational=exact(p);
        auto vertex=[&](size_t i){return std::find(rational[i].begin(),rational[i].end(),q[i])!=rational[i].end();};
        corners+=q[1]==q[2]&&!vertex(1)&&!vertex(2)&&!(q[0]==q[1])&&!(q[2]==q[3]);++cases;
    }
    require(corners>0,"common-region corner optima exercised");
    std::cout<<"Common-region corners: "<<corners<<" of "<<cases<<" optima at an edge crossing\n";
}

// Binary64 stage of the cycle oracle: tpp_convex_solve_cycle_float_certified
// and ConvexCycleDoubleOptions::max_gap. Every interval must contain the exact
// rational optimum, closed calls meet their gap, and contacts are feasible
// (on a segment: within rounding error of an exact segment point).
struct FloatStageCounts {size_t interval=0,polish=0,open=0,checks=0,double_closed=0,double_exact=0;} float_counts;
bool float_closed(const tpp::ConvexCycleFloatResult &r) {
    return r.status==tpp::ConvexFloatOracleStatus::GapClosed||r.status==tpp::ConvexFloatOracleStatus::CutoffReached;
}
void require_float_contacts(const Polygons &p,const std::vector<Vector2> &q,const std::string &name) {
    require(q.size()==p.size(),name+": one contact per region");
    for(size_t i=0;i<p.size();++i) {
        Polygon region;
        for(auto v:p[i])if(region.empty()||!(v==region.back()))region.push_back(v);
        while(region.size()>1&&region.front()==region.back())region.pop_back();
        if(region.size()==2) {
            const auto a=region[0],e=region[1]-region[0],d=q[i]-a;
            const double size=std::max({std::abs(a.x),std::abs(a.y),std::abs(q[i].x),std::abs(q[i].y),e.length()});
            const double t=d.dot(e)/e.dot(e),eps=std::numeric_limits<double>::epsilon();
            require(std::abs(e.cross(d))<=16*eps*size*e.length()&&t>=-16*eps&&t<=1+16*eps,name+": segment contact rounds a segment point");
            continue;
        }
        const auto single=tpp::tpp_convex_verify_cycle_certificate(Polygons{p[i],p[i]},std::vector<Vector2>{q[i],q[i]});
        require(single.status==tpp::ConvexCycleCertificateStatus::Optimal||single.status==tpp::ConvexCycleCertificateStatus::Feasible,
                name+": contact exactly inside its region");
    }
}
void check_float_stage(const Polygons &p,const std::string &name) {
    const auto exact_result=tpp::tpp_convex_solve_cycle(p);
    require(solved(exact_result),name+": rational reference "+exact_result.diagnostic);
    const double lower=exact_result.certificate.lower_bound,upper=exact_result.certificate.upper_bound;
    const double scale=std::max(1.0,upper);
    for(double relative:{1e-3,1e-6,1e-9})for(bool construct:{true,false}) {
        tpp::ConvexCycleFloatOptions options;options.max_gap=relative*scale;options.construct=construct;
        const auto r=tpp::tpp_convex_solve_cycle_float_certified(p,options);
        const std::string label=name+" (gap "+std::to_string(relative)+(construct?"":", polish only")+")";
        require(r.status!=tpp::ConvexFloatOracleStatus::Unsupported,label+": supported input");
        require(r.lower_bound<=upper&&lower<=r.upper_bound,label+": float interval contains the exact optimum");
        ++float_counts.checks;
        if(!float_closed(r)){++float_counts.open;continue;}
        require(r.upper_bound-r.lower_bound<=options.max_gap,label+": closed gap");
        require(r.construction_closed!=r.polish_closed,label+": one closing stage");
        require(construct||r.polish_closed,label+": no construction when disabled");
        (r.construction_closed?float_counts.interval:float_counts.polish)++;
        require_float_contacts(p,r.contacts,label);
    }
    // A cutoff below the optimum, no gap: closing needs proved contacts too.
    if(lower>0) {
        tpp::ConvexCycleFloatOptions options;options.cutoff=0.9*lower;
        const auto r=tpp::tpp_convex_solve_cycle_float_certified(p,options);
        require(r.lower_bound<=upper&&lower<=r.upper_bound,name+" (cutoff): interval contains the optimum");
        if(float_closed(r)) {
            require(r.status==tpp::ConvexFloatOracleStatus::CutoffReached&&r.lower_bound>=options.cutoff&&std::isfinite(r.upper_bound),
                    name+" (cutoff): reached with a proved cycle");
            require_float_contacts(p,r.contacts,name+" (cutoff)");
        }
    }
    // The same stage inside the double API, then the exact path when it is open.
    for(double relative:{1e-6,1e-300}) {
        tpp::ConvexCycleDoubleOptions options;options.max_gap=relative*scale;
        const auto d=tpp::tpp_convex_solve_cycle_double(p,options);
        require(d.certificate.lower_bound<=upper&&lower<=d.certificate.upper_bound,name+": double API interval contains the optimum");
        if(d.status==ConvexCycleStatus::GapClosed) {
            ++float_counts.double_closed;
            require(d.float_interval_closed||d.float_polish_closed,name+": GapClosed names its stage");
            require(d.rational_cycle_recoveries+d.rational_anchor_recoveries+d.rational_feature_recoveries==0&&
                    d.certificate_checks==0,name+": GapClosed uses no exact certificate");
            require(d.certificate.upper_bound-d.certificate.lower_bound<=options.max_gap,name+": GapClosed meets max_gap");
            require_float_contacts(p,d.contacts,name);
        } else {
            ++float_counts.double_exact;
            require(d.status==ConvexCycleStatus::Optimal||d.status==ConvexCycleStatus::FloatingPointLimit,
                    name+": open binary64 stage falls back to the exact path: "+std::to_string(int(d.status))+" "+d.diagnostic);
            require(!d.float_interval_closed&&!d.float_polish_closed,name+": exact result is not a binary64 closure");
        }
    }
}
void binary64_stage() {
    // Disjoint boxes on a line: the construction's candidate closes by the
    // interval proof, without polish or exact arithmetic.
    {
        const Polygons p{box(0,-1,1,1),box(6,-1,7,1),box(3,-1,4,1)};
        tpp::ConvexCycleFloatOptions options;options.max_gap=1e-6;
        const auto r=tpp::tpp_convex_solve_cycle_float_certified(p,options);
        require(r.status==tpp::ConvexFloatOracleStatus::GapClosed&&r.construction_closed&&!r.polish_attempted,
                "collinear boxes close by the interval proof");
        require(r.lower_bound<=10&&r.upper_bound>=10&&r.upper_bound-r.lower_bound<1e-12,"collinear boxes enclose 2*5");
    }
    // Instance t_A of the report as a cycle: points s and t, and an optimum
    // visiting P1 and P2 at the same point j=(0,0). The zero link's dual has
    // norm sqrt(13/20) < 1: its turn splits between the box's edge x=0 and the
    // slanted edge of P2, out of reach of the neighbor-copy policies. The
    // split witness (cycle_dual_split) proves it from the construction's
    // candidate; without the construction, the smoothed directions of the
    // polish represent it.
    {
        const Polygons p{{{-3,-4}},box(0,-6,6,6),{{-8,-4},{8,4},{8,9},{-8,9}},{{4,-3}}};
        const double optimum=10+std::sqrt(50.0);
        for(bool construct:{true,false}) {
            tpp::ConvexCycleFloatOptions options;options.max_gap=1e-6*optimum;options.construct=construct;
            const auto r=tpp::tpp_convex_solve_cycle_float_certified(p,options);
            require(r.status==tpp::ConvexFloatOracleStatus::GapClosed&&
                    (construct?r.construction_closed&&!r.polish_attempted:r.polish_closed),
                    construct?"t_A cycle closes by the interval proof of the split witness":"t_A cycle closes by the polish");
            require(r.lower_bound<=optimum&&r.upper_bound>=optimum,"t_A cycle bounds enclose the optimum");
            require(r.contacts[0]==Vector2{-3,-4}&&r.contacts[3]==Vector2{4,-3},"t_A points are fixed contacts");
        }
        // No binary64 interval this tight: the exact path certifies it.
        tpp::ConvexCycleFloatOptions tight;tight.max_gap=1e-300;
        const auto open=tpp::tpp_convex_solve_cycle_float_certified(p,tight);
        require(open.status==tpp::ConvexFloatOracleStatus::Open&&open.lower_bound<=optimum&&open.upper_bound>=optimum,
                "t_A cycle stays open at a subnormal gap, with valid bounds");
        tpp::ConvexCycleDoubleOptions fallback;fallback.max_gap=1e-300;
        const auto exact_path=tpp::tpp_convex_solve_cycle_double(p,fallback);
        require(exact_path.status==ConvexCycleStatus::Optimal&&!exact_path.float_interval_closed&&!exact_path.float_polish_closed&&
                exact_path.certificate.lower_bound>=open.lower_bound,"t_A cycle falls back to the exact certificate");
        // A cutoff below the optimum is reached by the proved lower bound.
        tpp::ConvexCycleDoubleOptions cut;cut.max_gap=1e-300;cut.lower_bound_cutoff=0.999*optimum;
        const auto pruned=tpp::tpp_convex_solve_cycle_double(p,cut);
        require(pruned.status==ConvexCycleStatus::CertifiedBound&&pruned.float_interval_closed&&
                pruned.certificate.lower_bound>=cut.lower_bound_cutoff&&pruned.certificate.lower_bound<=optimum,
                "t_A cycle cutoff reached by the binary64 lower bound");
    }
    // Two pairs of houses sharing a wall, each visited at the wall's corner
    // facing the two points (as in OSM rows of terraced houses). The zero
    // link of the first pair needs the incoming direction as its dual and
    // the second the outgoing one, so no single short-link policy proves the
    // optimum; choosing per run of short links does, without the polish.
    {
        const Polygons p{{{2,3}},box(-1,0,0,1),box(-1,-1,0,0),{{2,-1}},box(4,-1,5,0),box(4,0,5,1)};
        const double optimum=2*(std::sqrt(13.0)+std::sqrt(5.0));
        tpp::ConvexCycleFloatOptions options;options.max_gap=1e-6*optimum;
        const auto r=tpp::tpp_convex_solve_cycle_float_certified(p,options);
        require(r.status==tpp::ConvexFloatOracleStatus::GapClosed&&r.construction_closed&&!r.polish_attempted,
                "shared-wall pairs close by the interval proof");
        require(r.lower_bound<=optimum&&r.upper_bound>=optimum,"shared-wall pairs enclose the optimum");
        check_float_stage(p,"shared-wall pairs");
    }
    // Two houses of kuala_lumpur_n060_seed3530 (normalized as in the B&B)
    // sharing a wall whose endpoints are the same binary64 vertices, between
    // the neighboring contacts of a captured call. Clipping one house by the
    // other in binary64 keeps only the wall's far corner; moving the
    // coincident pair there lengthened the cycle and pinned it.
    {
        const Polygons p{{{0.23846885401806939,-0.00016982541946882469}},
            {{0.07964812173086068,0.13636981183343524},{0.08107465525439844,0.0895659262278378},
             {0.19220840975477205,0.09275864411385096},{0.1907818762312343,0.1395625297194484}},
            {{0.07822158820732282,0.18317369743903258},{0.07964812173086068,0.13636981183343524},
             {0.1907818762312343,0.1395625297194484},{0.18935534270769644,0.1864343454928333}},
            {{0.2328306500917057,0.18337748794239514}}};
        const auto exact_result=tpp::tpp_convex_solve_cycle(p);
        require(solved(exact_result),"shared wall in binary64: rational reference");
        tpp::ConvexCycleFloatOptions options;options.max_gap=1e-6*exact_result.certificate.upper_bound;
        const auto r=tpp::tpp_convex_solve_cycle_float_certified(p,options);
        require(r.status==tpp::ConvexFloatOracleStatus::GapClosed&&r.construction_closed,
                "shared wall in binary64 closes by the construction");
        check_float_stage(p,"shared wall in binary64");
    }
    // A zero cycle: a common point of all regions.
    {
        tpp::ConvexCycleFloatOptions options;options.max_gap=1e-9;
        const auto r=tpp::tpp_convex_solve_cycle_float_certified({box(0,0,2,2),box(1,1,3,3),box(1,-1,4,1.5)},options);
        require(r.status==tpp::ConvexFloatOracleStatus::GapClosed&&r.upper_bound<=1e-9&&r.lower_bound==0,"zero cycle closes");
    }
    // An invalid region is never normalized in binary64.
    {
        tpp::ConvexCycleFloatOptions options;options.max_gap=1;
        require(tpp::tpp_convex_solve_cycle_float_certified({{{0,0},{2,0},{1,0.5},{2,2},{0,2}},box(3,0,4,1)},options).status==
                tpp::ConvexFloatOracleStatus::Unsupported,"nonconvex region unsupported");
        require(tpp::tpp_convex_solve_cycle_float_certified({{{0,0},{1,0},{2,0}},box(3,0,4,1)},options).status==
                tpp::ConvexFloatOracleStatus::Unsupported,"collinear polygon unsupported");
    }
    // Differential checks against the rational solver.
    const std::vector<std::pair<std::string,Polygons>> named{
        {"parallel segments",{{{0,0},{4,0}},{{0,3},{4,3}}}},
        {"segment and point",{{{0,0},{4,0}},{{2,5}}}},
        {"two points",{{{1,1}},{{4,5}}}},
        {"segment, box and point",{{{0,0},{4,1}},box(5,3,6,5),{{-2,4}}}},
        {"collinear segments and a point",{{{0,0},{2,0}},{{5,0},{7,0}},{{3,2}}}},
        {"oblique segments",{{{0.1,0.3},{2.7,1.9}},{{4.2,-1.3},{3.3,2.2}},{{1.7,4.1},{-0.6,3.3}},box(-2,-1,-1,0.5)}},
        {"touching tessellation",{box(0,0,1,1),box(1,0,2,1),box(2,0,3,1),box(1,1,2,2),box(0,3,1,4),box(2.5,3,3,3.5)}},
        {"shared edge block",{box(-2,-2,0,2),box(0,-2,2,2),box(-4,4,-3,5),box(-4,-6,-3,-5)}},
        {"nested",{box(-10,-10,10,10),box(-4,0,-3,1),box(3,0,4,1)}},
        {"overlapping chain",{box(-3,-1,-2,0),box(0,-2,2,2),box(-2,-2,2,0),box(-1,-3,3,0),box(0,2,1,3)}},
        {"crossing",{box(-4,-4,-3,-3),box(3,3,4,4),box(-4,3,-3,4),box(3,-4,4,-3)}},
    };
    for(const auto &[name,p]:named)check_float_stage(p,name);
    std::mt19937_64 random(20261008);
    std::uniform_real_distribution<double> unit(-1,1);
    auto polygon=[&](Vector2 c,double r,int sides,double turn) {
        Polygon q;for(int i=0;i<sides;++i){const double a=turn+i*2*M_PI/sides;q.push_back({c.x+r*std::cos(a),c.y+r*std::sin(a)});}
        return q;
    };
    for(int sample=0;sample<60;++sample) {
        const size_t k=2+sample%7;
        Polygons p;
        for(size_t i=0;i<k;++i) {
            // Mostly overlapping or touching neighbours, some points and segments.
            const Vector2 c{3*unit(random),3*unit(random)};
            const int kind=int(random()%8);
            if(kind==0)p.push_back({c});
            else if(kind==1)p.push_back({c,c+Vector2{2*unit(random),2*unit(random)}});
            else p.push_back(polygon(c,0.5+std::abs(unit(random)),3+int(random()%5),unit(random)));
        }
        check_float_stage(p,"random binary64 "+std::to_string(sample));
    }
    require(float_counts.interval>0&&float_counts.polish>0&&float_counts.open>0&&float_counts.double_closed>0&&float_counts.double_exact>0,
            "binary64 stage exercised interval proofs, polish, open calls and both double API outcomes");
    std::cout<<"Binary64 cycle stage: "<<float_counts.checks<<" calls, interval="<<float_counts.interval<<", polish="<<float_counts.polish
             <<", open="<<float_counts.open<<"; double API closed="<<float_counts.double_closed<<", exact="<<float_counts.double_exact<<'\n';
}

// Algorithm S4.2 with a tolerance (boundary_search_gap): no binary64 stage and
// no sweeps; a binary64 candidate of the boundary search whose interval-proved
// bounds close the gap returns GapClosed, and otherwise the exact path runs.
// Every answer is a feasible cycle whose bounds enclose the exact optimum.
void boundary_anchor_method_with_gap() {
    std::size_t closed=0,exact_fallbacks=0;
    for(const auto &[name,p]:anchor_method_cases) {
        const auto reference=tpp::tpp_convex_solve_cycle(p);
        require(solved(reference),name+": default rational path (gap)");
        double scale=0;
        for(const auto &region:p)for(const auto &v:region)scale=std::max({scale,std::abs(v.x),std::abs(v.y)});
        tpp::ConvexCycleDoubleOptions options;options.refine_contacts=false;options.float_polish=false;
        options.boundary_search_gap=true;options.interval_certificate=true;options.max_gap=1e-6*std::max(1.0,scale);
        const auto r=tpp::tpp_convex_solve_cycle_double(p,options);
        require(r.float_candidates==0&&!r.float_polish_attempted,name+": no binary64 stage (no sweeps) with boundary_search_gap");
        require(r.status==ConvexCycleStatus::GapClosed||r.status==ConvexCycleStatus::Optimal||
                r.status==ConvexCycleStatus::FloatingPointLimit,name+": gap status "+std::to_string(int(r.status))+": "+r.diagnostic);
        require(r.certificate.lower_bound<=reference.certificate.upper_bound&&reference.certificate.lower_bound<=r.certificate.upper_bound,
                name+": gap bounds enclose the optimum");
        const auto rounded=tpp::tpp_convex_verify_cycle_certificate(p,r.contacts);
        require(rounded.status==tpp::ConvexCycleCertificateStatus::Feasible||rounded.status==tpp::ConvexCycleCertificateStatus::Optimal,
                name+": gap contacts feasible");
        if(r.status==ConvexCycleStatus::GapClosed) {
            require(r.certificate.upper_bound-r.certificate.lower_bound<=options.max_gap&&r.exact_contacts.empty(),name+": gap closed");
            ++closed;
        } else ++exact_fallbacks;
    }
    require(closed>exact_fallbacks,"most suite cycles close the gap in binary64");
    std::cout<<"Boundary-anchor method with a gap: "<<closed<<" closed in binary64, "<<exact_fallbacks<<" by the exact path.\n";
}

// An out-and-back optimal cycle (istanbul_n030_seed3727, k=4, of the paper-1
// cycle corpus): a vertex of P0, then one point where three contacts coincide,
// the crossing of an edge of P3 with the edge that P1 and P2 share. The cycle
// anchored at that crossing must go to the proof, and the dual vectors of the
// block turn along both edge normals, which only the block duals by
// reachability propose; before both, the call went to the exact path with a
// lower bound 1% short.
void boundary_search_gap_coincident_block() {
    const Polygons p{
        {{69.84,104.33},{79.68,87.92},{88.85,91.95},{79.19,109.71}},
        {{42.49,36.95},{47.36,28.93},{67.45,36.48},{61.93,45.49}},
        {{61.93,45.49},{67.45,36.48},{90.57,45.92},{82.44,56.52}},
        {{44.95,28.02},{56.95,6.49},{80.88,16.03},{69.11,37.11},{47.36,28.93}}};
    const auto reference=tpp::tpp_convex_solve_cycle(p);
    require(solved(reference),"coincident block: rational path");
    tpp::ConvexCycleDoubleOptions options;options.refine_contacts=false;options.float_polish=false;
    // The gap of the paper's tolerant runs: 1e-6 times the perimeter of the
    // cycle through the polygons' vertex means.
    std::vector<Vector2> means;
    for(const auto &region:p){Vector2 c{0,0};for(auto v:region)c=c+v;means.push_back(c*(1.0/double(region.size())));}
    double perimeter=0;
    for(std::size_t i=0;i<means.size();++i)perimeter+=(means[(i+1)%means.size()]-means[i]).length();
    options.boundary_search_gap=true;options.interval_certificate=true;options.max_gap=1e-6*perimeter;
    const auto r=tpp::tpp_convex_solve_cycle_double(p,options);
    require(r.status==ConvexCycleStatus::GapClosed&&r.exact_contacts.empty(),
            "coincident block: closed in binary64, status "+std::to_string(int(r.status))+": "+r.diagnostic);
    require(r.certificate.upper_bound-r.certificate.lower_bound<=options.max_gap,"coincident block: gap closed");
    require(r.certificate.lower_bound<=reference.certificate.upper_bound&&reference.certificate.lower_bound<=r.certificate.upper_bound,
            "coincident block: bounds enclose the optimum");
    const auto rounded=tpp::tpp_convex_verify_cycle_certificate(p,r.contacts);
    require(rounded.status==tpp::ConvexCycleCertificateStatus::Feasible||rounded.status==tpp::ConvexCycleCertificateStatus::Optimal,
            "coincident block: contacts feasible");
    std::cout<<"Coincident block with a gap: closed in binary64 after "<<r.anchored_solves<<" anchored TPPs.\n";
}

// refine_contacts=false: the boundary-anchor method of paper 1 (Algorithm
// 4.1), without feature sweeps in either arithmetic. On every instance of the
// suites above it must return an exact cycle that passes the independent exact
// certificate, with the optimal length of the default paths (the rational
// solver and the binary64 one, both with sweeps).
void boundary_anchor_method() {
    tpp::ConvexCycleDoubleOptions options;options.refine_contacts=false;options.float_polish=false;
    std::size_t steps[4]{},rebuilds=0,anchored=0,probes=0,rational_anchored=0;
    for(const auto &[name,p]:anchor_method_cases) {
        const auto reference=tpp::tpp_convex_solve_cycle(p);
        require(solved(reference),name+": default rational path");
        const auto r=tpp::tpp_convex_solve_cycle_double(p,options);
        require(r.method_step>=1&&r.method_step<=3&&!r.exact_contacts.empty(),
                name+": boundary-anchor method returned no exact cycle, status "+std::to_string(int(r.status))+": "+r.diagnostic);
        require(r.status==ConvexCycleStatus::Optimal||r.status==ConvexCycleStatus::FloatingPointLimit,name+": method status");
        const auto independent=tpp::tpp_convex_verify_cycle_certificate(exact(p),r.exact_contacts);
        require(independent.status==tpp::ConvexCycleCertificateStatus::Optimal,name+": exact cycle passes the exact certificate");
        require(r.exact_certificate.status==tpp::ConvexCycleCertificateStatus::Optimal&&
                r.exact_certificate.lower_bound==independent.lower_bound&&r.exact_certificate.upper_bound==independent.upper_bound,
                name+": reported exact certificate");
        // Both exact cycles are certified optimal: their bounds enclose one value.
        require(independent.lower_bound<=reference.certificate.upper_bound&&reference.certificate.lower_bound<=independent.upper_bound,
                name+": same optimal length as the default rational path");
        const auto floating=tpp::tpp_convex_solve_cycle_double(p);
        require(independent.lower_bound<=floating.certificate.upper_bound&&floating.certificate.lower_bound<=independent.upper_bound,
                name+": same optimal length as the default binary64 path");
        // The binary64 output: the rounded contacts are feasible and bound the optimum.
        const auto rounded=tpp::tpp_convex_verify_cycle_certificate(p,r.contacts);
        require((rounded.status==tpp::ConvexCycleCertificateStatus::Feasible||rounded.status==tpp::ConvexCycleCertificateStatus::Optimal)&&
                r.certificate.upper_bound==rounded.upper_bound&&r.certificate.lower_bound>=independent.lower_bound&&
                r.certificate.lower_bound<=independent.upper_bound,name+": binary64 bounds");
        if(r.status==ConvexCycleStatus::Optimal)require(rounded.status==tpp::ConvexCycleCertificateStatus::Optimal,name+": no rounded optimality claim");
        if(r.method_step==2)require(r.rational_anchored_solves==0,name+": Step 2 runs no rational search");
        if(r.method_step==3)require(r.rational_anchored_solves>0||p.size()==2,name+": Step 3 runs the rational search");
        ++steps[r.method_step];rebuilds+=r.descriptor_rebuilds;anchored+=r.anchored_solves;probes+=r.bisection_probes;
        rational_anchored+=r.rational_anchored_solves;
    }
    // The paper's four diamonds: no vertex anchor is optimal, and Step 2 must
    // rebuild the optimum inside an edge exactly, from a binary64 descriptor.
    {
        using R=tpp::ConvexRational;using P=tpp::ConvexRationalPoint;
        const Polygons p{diamond(4,-3,4),diamond(0,2,2),diamond(-6,-3,4),diamond(-4,6,3)};
        const auto r=tpp::tpp_convex_solve_cycle_double(p,options);
        const std::vector<P> expected{{R(18)/13,R(-21)/13},{0,0},{R(-40)/9,R(-5)/9},{-4,3}};
        require(r.method_step==2&&r.exact_contacts==tpp::ConvexRationalPolygon(expected.begin(),expected.end()),
                "asymmetric diamonds: exact optimum rebuilt at Step 2");
        require(r.descriptor_rebuilds>0&&r.rational_cycle_recoveries==0,"asymmetric diamonds: by a descriptor rebuild");
    }
    require(steps[2]>steps[3],"most suite cycles return at Step 2");
    std::cout<<"Boundary-anchor method: "<<anchor_method_cases.size()<<" suite cycles certified optimal, Step 1/2/3 = "
        <<steps[1]<<'/'<<steps[2]<<'/'<<steps[3]<<"; anchored TPPs "<<anchored<<" (rational "<<rational_anchored
        <<"), bisection probes "<<probes<<", descriptor rebuilds "<<rebuilds<<".\n";
}

// uniform-0000015-2-k8 of the paper 1 cycles (Fekete et al.'s uniform-0000015-2,
// regions drawn by benchmarks/tpp.py paper1-cycles): touching cells whose
// optimal cycle visits two shared vertices. Without pivots the binary64
// contacts next to those vertices carry an incident edge's feature, every
// closed-form step and rebuild fails, and the pieces are bisected to binary64
// resolution (Step 3 then found the optimum). Since the binary64 map keeps
// split vertices on their lines, the routes are right but contacts meeting at
// a crossing come out an ulp apart (the repair projects each into its own
// polygon). The rebuild reads these blocks off the binary64 trace, so every
// setting now closes from the binary64 routes, at Step 2 and without an exact
// anchored TPP (before, without pivots, the exact route had to decide).
void step2_pivots_and_endpoint_certificate() {
    const Polygons p{
        {{332.7117089575053, 632.6725771935188}, {494.3312883435583, 550.9938650306749}, {519.3629242819843, 558.0861618798956}, {618.0807174887892, 643.342437831227}, {627.521808228854, 683.3955500618047}, {490.8408994484514, 764.2490453966907}, {335.059029296021, 640.9217315260166}},
        {{75.56124352331607, 34.24}, {136.4077922077922, 34.24}, {562.609619123047, 239.34962920296638}, {456.44444444444446, 437.3333333333333}, {200.6879334257975, 389.378987517337}},
        {{473.1565, 825.76}, {490.8408994484514, 764.2490453966907}, {627.521808228854, 683.3955500618047}, {778.6024489795918, 825.76}},
        {{456.44444444444446, 437.3333333333333}, {562.609619123047, 239.34962920296638}, {576.4776252284336, 239.9127969635912}, {682.4466019417475, 344.0388349514563}, {519.3629242819843, 558.0861618798956}, {494.3312883435583, 550.9938650306749}},
        {{576.4776252284336, 239.9127969635912}, {737.0982857142857, 34.24}, {878.48, 34.24}, {878.48, 229.32545454545456}, {707.6025738077215, 356.1889982336614}, {682.4466019417475, 344.0388349514563}},
        {{13.52, 34.24}, {75.56124352331607, 34.24}, {200.6879334257975, 389.378987517337}, {204.38068579426172, 556.476032190343}, {122.64782867340868, 625.6853063652587}, {13.52, 667.0786206896552}},
        {{180.03925925925927, 825.76}, {189.74551569506727, 785.4417040358744}, {315.21353065539114, 770.6807610993658}, {329.49333333333334, 825.76}},
        {{122.64782867340868, 625.6853063652587}, {204.38068579426172, 556.476032190343}, {332.7117089575053, 632.6725771935188}, {335.059029296021, 640.9217315260166}, {315.21353065539114, 770.6807610993658}, {189.74551569506727, 785.4417040358744}},
    };
    const auto reference=tpp::tpp_convex_solve_cycle(p);
    require(solved(reference),"uniform-0000015-2-k8: default rational path");
    int step[2][2]{};std::size_t probes[2][2]{},skips[2][2]{},anchored[2][2]{},recoveries[2][2]{};
    for(const bool endpoint:{false,true})for(const bool pivots:{false,true}) {
        tpp::ConvexCycleDoubleOptions options;options.refine_contacts=false;options.float_polish=false;
        options.endpoint_certificate=endpoint;options.descriptor_pivots=pivots;
        const auto r=tpp::tpp_convex_solve_cycle_double(p,options);
        const auto independent=tpp::tpp_convex_verify_cycle_certificate(exact(p),r.exact_contacts);
        require(independent.status==tpp::ConvexCycleCertificateStatus::Optimal&&
                independent.lower_bound<=reference.certificate.upper_bound&&reference.certificate.lower_bound<=independent.upper_bound,
                "uniform-0000015-2-k8: exact optimum in every setting");
        step[endpoint][pivots]=r.method_step;probes[endpoint][pivots]=r.bisection_probes;skips[endpoint][pivots]=r.endpoint_skips;
        anchored[endpoint][pivots]=r.anchored_solves;recoveries[endpoint][pivots]=r.rational_anchor_recoveries;
        if(!endpoint)require(r.endpoint_certificates==0,"uniform-0000015-2-k8: no endpoint certificate when off");
    }
    for(const bool endpoint:{false,true})for(const bool pivots:{false,true})
        require(step[endpoint][pivots]==2&&probes[endpoint][pivots]==0,"uniform-0000015-2-k8: every setting returns at Step 2 without bisection");
    for(const bool endpoint:{false,true})for(const bool pivots:{false,true})
        require(recoveries[endpoint][pivots]==0&&anchored[0][1]<=anchored[0][0],
                "uniform-0000015-2-k8: trace blocks close from binary64 routes, without exact recoveries");
    std::cout<<"Step 2 on uniform-0000015-2-k8: anchored/exact recoveries "<<anchored[0][0]<<'/'<<recoveries[0][0]<<" without pivots, "
        <<anchored[0][1]<<'/'<<recoveries[0][1]<<" with pivots, "<<anchored[1][0]<<'/'<<recoveries[1][0]<<" with the endpoint certificate ("
        <<skips[1][0]<<" pieces skipped).\n";
}


// Algorithm S4.2 with one eligible boundary (ConvexCycleAnchorChoice): every
// suite cycle, in every choice, returns a cycle that passes the exact
// certificate with the optimal length of the default search, in the exact
// mode, in the tolerant mode and in the rational search alone.
void anchor_choices() {
    using Choice=tpp::ConvexCycleAnchorChoice;
    // {choice, straight anchor, ends first}: the default and the earlier
    // closed-form step and order, with one boundary and with every boundary.
    const std::tuple<Choice,bool,bool> rules[]{{Choice::FewestVertices,true,true},{Choice::FewestVertices,false,false},
        {Choice::EveryBoundary,true,true},{Choice::EveryBoundary,false,false}};
    // P_1 contains both segments, which do not meet: every optimal cycle
    // visits P_1 inside it, so P_1, whose neighbors meet int(P_1), is not
    // eligible, though it meets the interior of neither. The segments are.
    const Polygons inside{box(0,0,10,10),{{2,5},{8,5}},{{5,6},{5,9}}};
    // Fekete's berlin_n010_seed3033 hulls (k=4): consecutive hulls overlap in
    // slivers, so no polygon is eligible and every boundary is searched.
    const Polygons berlin{
        {{40.75,98.37},{43.33,98.06},{58.91,107.0},{60.99,118.6},{65.88,146.65},{49.29,149.68}},
        {{58.79,106.28},{68.41,96.39},{74.03,95.29},{76.54,109.91},{80.13,131.08},{82.2,143.74},{65.88,146.65},{63.57,133.95},{58.91,107.0}},
        {{60.75,6.59},{97.32,0.0},{98.89,8.59},{100.29,17.2},{69.18,22.78},{63.71,23.76}},
        {{34.58,28.95},{35.24,28.83},{86.31,19.68},{100.29,17.2},{101.92,26.39},{103.36,34.62},{37.58,45.96}}};
    auto cases=anchor_method_cases;
    cases.push_back({"segments inside a square",inside});
    cases.push_back({"berlin_n010_seed3033-k4",berlin});
    std::size_t checked=0;
    const int mine=std::atoi(std::getenv("PARTE"));int turn=0;std::cerr<<"casos "<<cases.size()<<"\n";
    for(const auto &[name,p]:cases) {
        if(turn++%6!=mine)continue;
        const auto began=std::chrono::steady_clock::now();
        struct Tell{const std::string &n;std::size_t k;std::chrono::steady_clock::time_point b;~Tell(){std::cerr<<n<<" k="<<k<<" "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-b).count()<<" s\n";}} tell{name,p.size(),began};
        const auto reference=tpp::tpp_convex_solve_cycle(p);
        require(solved(reference),name+": default rational path");
        auto same=[&](const tpp::ConvexCycleCertificateResult &c,const std::string &what) {
            require(c.lower_bound<=reference.certificate.upper_bound&&reference.certificate.lower_bound<=c.upper_bound,name+": "+what+" length");
        };
        for(const auto &[choice,straight,ends_first]:rules)for(const bool bends_first:{true,false}) {
            if(!straight&&!bends_first)continue; // slow, and no longer the method
            const std::string rule=std::string(choice==Choice::FewestVertices?"eligible":"every")+(ends_first?"":"-peredge")+
                (straight?"":"-reflect")+(bends_first?"":"-inorder");
            tpp::ConvexCycleDoubleOptions options;options.bends_first=bends_first;options.refine_contacts=false;options.float_polish=false;
            options.anchor_choice=choice;options.straight_anchor=straight;options.anchor_ends_first=ends_first;
            struct T2{std::string w;std::chrono::steady_clock::time_point b=std::chrono::steady_clock::now();~T2(){const double t=std::chrono::duration<double>(std::chrono::steady_clock::now()-b).count();if(t>0.3)std::cerr<<"  LENTO "<<w<<" "<<t<<"\n";}} t2{name+" "+rule};
            const auto r=tpp::tpp_convex_solve_cycle_double(p,options);
            require(r.method_step>=1&&!r.exact_contacts.empty(),name+" ("+rule+"): no exact cycle: "+r.diagnostic);
            const auto independent=tpp::tpp_convex_verify_cycle_certificate(exact(p),r.exact_contacts);
            require(independent.status==tpp::ConvexCycleCertificateStatus::Optimal,name+" ("+rule+"): exact certificate");
            same(independent,rule);
            auto tolerant=options;tolerant.max_gap=1e-6;tolerant.boundary_search_gap=true;tolerant.interval_certificate=true;
            const auto g=tpp::tpp_convex_solve_cycle_double(p,tolerant);
            require(g.certificate.lower_bound<=reference.certificate.upper_bound&&
                    reference.certificate.lower_bound<=g.certificate.upper_bound&&
                    g.certificate.upper_bound-g.certificate.lower_bound<=1e-6+1e-9*std::abs(g.certificate.upper_bound),
                    name+" ("+rule+", tolerant): bounds enclose the optimum");
            tpp::ConvexCycleOptions rational;rational.refine_contacts=false;rational.anchor_choice=choice;rational.bends_first=bends_first;
            rational.straight_anchor=straight;rational.anchor_ends_first=ends_first;
            const auto q=tpp::tpp_convex_solve_cycle(p,rational);
            require(solved(q),name+" ("+rule+", rational): "+q.diagnostic);
            same(q.certificate,rule+", rational");
            if(name=="segments inside a square") {
                const auto c=q.contacts[0];
                require(std::abs(q.certificate.upper_bound-2)<1e-12&&c.x==5&&c.y>=5&&c.y<=6,
                        "segments inside a square: optimum of length 2, visiting P_1 inside it");
                if(choice==Choice::FewestVertices)require(q.anchor_polygon!=0&&r.anchor_polygon!=0,"segments inside a square: a segment is searched, not P_1");
            }
            ++checked;
        }
    }
    std::cout<<"Anchor choices: "<<cases.size()<<" cycles in "<<checked<<" configurations, same optimal length\n";
}

int main() {
    // Before any GMP allocation (solvers/gmp_pool.h).
    tpp::detail::install_gmp_pool();
    try {
        binary64_stage();
        degenerate_regions();
        common_region_corners();
        cooperative_interruption();
        bound_first_contacts();
        prepared_geometry_and_features();known_cycles();invalid_inputs();references();random_cycles();intersecting_cycles();rotated_squares();logarithmic_queries();boundary_memberships();support_near_ties();convex_intersections();active_contact_regressions();boundary_recovery_regressions();
        anchor_choices();
        std::cout<<"Double comparisons: "<<compared_double_cases<<", maximum objective difference="<<largest_double_difference<<", maximum certified gap="<<largest_double_gap<<", local recoveries="<<total_anchor_recoveries<<'\n';
        std::cout<<"Cycle solver tests passed.\n";
        return 0;
    } catch(const std::exception &error) {
        std::cerr<<error.what()<<'\n';return 1;
    }
}
