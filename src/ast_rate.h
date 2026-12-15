#pragma once
#include <algorithm>
#include <cstdint>
#include <cmath>

#if defined(KIMI_AST_RIDES_OCC) && KIMI_AST_RIDES_OCC!=4
#error "Short verify builds use the qualified RIDES occupancy"
#endif
#if defined(KIMI_AST_SLAB_REGS) && KIMI_AST_SLAB_REGS!=64
#error "Short verify builds use the qualified SLAB register limit"
#endif
namespace kimi::ast_rate {
// Rank handshake, intentionally outside the NVMe fingerprint. No wire format
// or target arithmetic changes. Reserve bits 12..24 for the optional RAM fix.
constexpr uint32_t kernels=(4u<<25) | (2u<<28);  // RIDES 4, SLAB 2
constexpr uint32_t kernel_tag=kernels ? kernels | (1u<<31) : 0u;
constexpr unsigned variant=2;
static_assert(variant<=4);
constexpr bool exact=variant>=3;
// Measured (PRC) median microseconds for 1..12 active rows under the standard
// static buckets. 1 uses the tree path, not the in-place one. Conservative
// estimates for additional graph shapes at 2,3,5,7. No future information.
constexpr unsigned cost(unsigned n) {
    constexpr unsigned us[]={62921,66520,68480,72120,77380,79810,
                              84750,89030,97280,101240,106570,108520};
    return us[n-1]-(exact ? ((n==2?2u:n==3 || n==5 || n==7?1u:0u)*2100u) : 0u);
}
template<class T>
inline unsigned width(const T& t,unsigned cap,unsigned orig,bool* applied=nullptr) {
    if (applied) *applied=false;
    if constexpr (variant==0) return orig;
    const auto n=std::min({cap,t.num_nodes,12u});
    if (n<2 || t.num_nodes>12u || t.parents[0]!=-1 || orig>t.num_nodes ||
        t.beam_passes_used!=1u) return orig;
    // Maximize expected committed tokens minus the throughput cost. Static
    // greedy proposals only. The target still verifies every committed row.
    constexpr float rate=variant==1 ? .034f : variant==4 ? .043f : .037f;
    constexpr float side=variant==2 || variant==3 ? 1.25f : 1.f;
    float expected=1.f;
    unsigned best=1,used=0;
    float net=expected-1.e-3f*float(cost(1))*rate;
    for(unsigned i=1;i<n;i++) {
        const auto parent=unsigned(t.parents[i]);
        const float p=t.path_prob[i];
        if(parent>=i || !(p>=0.f && p<=1.f) || !(p<=t.path_prob[parent])) return orig;
        const unsigned bit=1u<<parent;
        expected+=p*((used&bit)?side:1.f);
        used|=bit;
        const float v=expected-1.e-3f*float(cost(i+1))*rate;
        if(v>net) { net=v; best=i+1; }
    }
    if (applied) *applied=true;
    return best;
}
template<class T>
inline float trace_rate(const T& t,unsigned n) {
    if (!n || n>t.num_nodes || n>12u) return 0.f;
    float p=1.f; unsigned seen=0;
    for (unsigned i=1;i<n;++i) {
        const unsigned parent=unsigned(t.parents[i]);
        if (parent>=i || !(t.path_prob[i]>=0.f && t.path_prob[i]<=1.f)) return 0.f;
        const unsigned bit=1u<<parent;
        p+=t.path_prob[i]*(((variant==2 || variant==3) && (seen&bit)) ? 1.25f : 1.f);
        seen|=bit;
    }
    return p/(1.e-3f*float(cost(n)));
}
}
