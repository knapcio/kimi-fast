"""Exercise the actual startup replica vote and per-layer dispatch on six host threads."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
def section(filename, begin, end):
    source = (ROOT / 'src' / filename).read_text()
    i = source.index(begin)
    return source[i:source.index(end, i)]

layout = section("kimi_prefill_v7_bridge.h", "inline constexpr size_t   REP_SH_CODES_BYTES",
                 "KimiFastStatus agree_prefill_replica_layout")
sizes = section("kimi_prefill_v7_replica.cu", "uint64_t PrefillReplicaLayout::peer_bytes",
                "KimiFastStatus build_prefill_replicas")
agree = section("kimi_prefill_v7_replica.cu", "KimiFastStatus agree_prefill_replica_layout",
                "uint64_t PrefillReplicaLayout::peer_bytes")
vote = section("engine_api.cu", "#if KIMI_P18_SHARED && defined(KIMI_HAS_PREFILL_V7)",
               "    KimiFastStatus open_nvme_cache()")
dispatch = section("kimi_prefill_v7_bridge.cu", "    const PrefillReplicaLayer* sh_rep(",
                   "    // Full shared FFN on")
driver = r"""
#include "kimi_fast.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#define KIMI_HAS_PREFILL_V7 1
#define COMM_V5_MAX_RANKS 6
using __nv_bfloat16 = uint16_t;
using cudaError_t = int;
constexpr int cudaSuccess = 0;
constexpr uint64_t page = KIMI_HUGEPAGE_ALIGN, lazy = 3ull<<30, floor_bytes = 2ull<<30;
uint64_t rounded(uint64_t n) { return ((n + page-1) / page) * page; }
thread_local uint64_t available;
thread_local int query_rc;
namespace kimi {
struct HostNumaBuf { uint64_t alloc_bytes = 0; };
struct LoadedLayer { bool is_dense_ffn = false; const uint8_t* shared_gate_k2 = nullptr; };
int host_mem_available_bytes(uint64_t& a) { a = available; return query_rc; }
}
struct DSparkTreeCtx;
namespace kimi::dspark {
// No drafter head is resident here, so the vote keeps the whole lazy plan.
uint64_t resident_head_bytes(const DSparkTreeCtx*, uint32_t) { return 0; }
uint64_t remaining_at_vote(uint64_t lazy, uint64_t, uint64_t resident) { assert(!resident); return lazy; }
}
struct CommV5Handle {
    struct Round { unsigned arrived=0; std::vector<uint8_t> result; };
    std::mutex mutex;
    std::condition_variable cv;
    Round rounds[4];
    unsigned current=0;
    bool oom=false;
};
int kimi_comm_v5_ctrl_allreduce_and_bytes(CommV5Handle* c, const uint8_t* src, uint8_t* dst, size_t n) {
    std::unique_lock<std::mutex> lock(c->mutex);
    assert(c->current < 4);
    auto& r=c->rounds[c->current];
    if (!r.arrived) r.result.assign(n,255u);
    assert(r.result.size()==n);
    for(size_t i=0;i<n;++i) r.result[i] &= src[i];
    if(++r.arrived==6) { ++c->current; c->cv.notify_all(); }
    else c->cv.wait(lock,[&] { return r.arrived==6; });
    std::memcpy(dst,r.result.data(),n);
    return 1;
}
struct Mem { unsigned ranks=6,loopback_mode=0; };
namespace kimi_prefill_v7 {
bool layer_has_shared(const kimi::LoadedLayer& l) { return l.shared_gate_k2 && !l.is_dense_ffn; }
size_t rep_blob_bytes(bool rt);
""" + layout + agree + sizes + r"""
bool PrefillReplicaSet::free() { *this={}; return true; }
size_t rep_blob_bytes(bool rt) { return REP_SH_BLOB_BYTES + (rt?REP_RT_BLOB_BYTES:0); }
constexpr uint64_t sh=REP_SH_BLOB_BYTES*5, rt=REP_RT_BLOB_BYTES*5;
const uint64_t stage=rounded(REP_SH_BLOB_BYTES)+rounded(6*REP_SH_BLOB_BYTES);
KimiFastStatus build_prefill_replicas(CommV5Handle* comm,Mem*,const kimi::LoadedLayer*,
        const PrefillReplicaLayout& p,bool router,int,PrefillReplicaSet& out) {
    assert(p.count && p.count <= 92 && !out.shared);
    if(p.count<92) {
        assert(!router && !p.router_prefix && p.max_retained+stage<=available-lazy-floor_bytes);
    }
    const auto bytes=rounded(p.peer_bytes(6,router));
    assert(bytes<=p.max_retained);
    if(comm->oom) return KIMI_FAST_ERR_OOM;
    out.buf.alloc_bytes=bytes; out.shared=true; out.router=router; out.ranks=6;
    static const uint8_t b=0;
    static const float f=0;
    static const uint16_t w=0;
    for(unsigned i=0;i<p.count;++i) for(unsigned r=0;r<6;++r) {
        auto& R=out.layers[p.indices[i]];
        R.shared_k2[r]=&b;
        if(router && i<p.router_prefix) {
            R.router_w[r]=&w; R.router_bias[r]=&f; R.router_cnt[r]=1;
        }
    }
    return KIMI_FAST_OK;
}
struct Bridge {
    const PrefillReplicaSet* rep;
    bool use_shared_replica,use_router_replica;
""" + dispatch + r"""
};
}
using namespace kimi_prefill_v7;
enum class Charge { replicas };
struct Engine {
    bool use_prefill_v7=true,rdma_enabled=true,has_ctrl=true,tp6_sharded_moe_dense=true,turbo=true;
    CommV5Handle* comm;
    unsigned num_layers=93;
    std::array<kimi::LoadedLayer,93> layers{};
    Mem comm_mem;
    PrefillReplicaSet pf_replicas;
    DSparkTreeCtx* dspark_ctx=nullptr;
    uint32_t vocab_count=0;
    int stream_main=0;
    struct Plan {
        uint64_t ceiling=0,charge=0;
        uint64_t total() const { return 64ull<<30; }
        void set(Charge,uint64_t n) { charge=n; }
    } ram_plan;
};
struct Config { unsigned rank,world_size=6; };
struct Init {
    Engine* eng;
    Config* cfg;
    uint64_t ram_plan_lazy=lazy;
    uint64_t planned_head=0;
    bool ram_plan_ok=true;
""" + vote + r"""
};

void run(uint64_t room,unsigned expected,unsigned routers=0,bool turbo=true,bool oom=false,int error=0) {
    std::array<std::thread,6> threads;
    CommV5Handle comm;
    comm.oom=oom;
    for (unsigned r=0;r<6;++r) threads[r]=std::thread([&,r]() {
        static const uint8_t blob=1;
        auto* e=new Engine;
        e->comm=&comm;
        e->turbo=turbo;
        for(auto& L:e->layers)L.shared_gate_k2=&blob;
        e->layers[11].is_dense_ffn=true; // non-contiguous MoE indices
        const uint64_t high=5ull<<30;
        available=lazy+floor_bytes+(r==4 && error!=3 ? room : high);
        query_rc=(error==1 && r==3);
        e->ram_plan.ceiling=e->ram_plan.total()+(r==2 && error!=4 ? room : high);
        Config cfg{r};
        Init init{e,&cfg};
        init.ram_plan_ok=!(error==2 && r==5);
        auto rc=init.init_prefill_replicas();
        if(error==1) { assert(rc==KIMI_FAST_ERR_CUDA); return; } // init deletes on this error
        assert(rc==KIMI_FAST_OK);
        auto& s=e->pf_replicas;
        assert(e->ram_plan.charge==rounded(expected*sh+routers*rt));
        assert(s.shared==bool(expected) && s.router==bool(routers));
        Bridge bridge{&s,s.shared,s.router};
        for(unsigned l=0,i=0;l<93;++l) {
            const auto& L=e->layers[l];
            assert(bool(bridge.sh_rep(L,l))==(l!=11 && i<expected));
            assert(bool(bridge.rt_rep(L,l))==(l!=11 && i<routers));
            i+=l!=11;
        }
        if(expected) {
            s.layers[0].shared_k2[5]=nullptr;
            assert(!bridge.sh_rep(e->layers[0],0) && !bridge.rt_rep(e->layers[0],0));
        }
        delete e;
    });
    for(auto& t:threads)t.join();
}
int main() {
    constexpr unsigned cap=KIMI_P18_SHARED?KIMI_P18_SHARED_CAP:0;
    const auto full=rounded(92*sh), all=rounded(92*(sh+rt));
    run(0,0);
    run(all,0,0,true,false,1);
    run(all,0,0,true,false,2);
    run(all,0,0,true,true);
    run(all,92,92,false);
    run(full-1,0,0,false);
    run(rounded(92*sh+13*rt),92,13,false);
    if(cap>=92 || !KIMI_P18_SHARED) {
        run(all,92,92);
        run(full,92);
        run(rounded(92*sh+13*rt),92,KIMI_P18_ROUTER ? 13 : 0);
    } else run(all,cap);
    run(rounded(48*sh)+stage,0,0,true,true);
    run(rounded(48*sh)+stage,std::min(48u,cap),0,true,false,3); // plan only
    run(rounded(48*sh)+stage,std::min(48u,cap),0,true,false,4); // physical only
    run(full-1,std::min(90u,cap));
    for(unsigned k=1;k<=90;k++) {
        const auto boundary=stage+rounded(k*sh);
        assert(boundary<full);
        run(boundary,std::min(k,cap));
        run(boundary-1,std::min(k-1,cap));
    }
    std::printf("PASS P18_SHARED=%u cap=%u router=%u, 6 ranks, 180 memory boundaries\n",
                  KIMI_P18_SHARED,cap,KIMI_P18_ROUTER);
}
"""
with tempfile.TemporaryDirectory() as d:
    src = Path(d)/'prefix.cpp'
    src.write_text(driver)
    exe = Path(d)/'test'
    for mode,cap,router in [(0,93,1),(1,93,0),(1,93,1),(1,48,1),(1,0,1)]:
        subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-pthread','-O1','-Wall','-Wextra','-Werror',
                        '-fsanitize=address,undefined','-fno-sanitize-recover=all','-I',str(ROOT/'include'),
                        f'-DKIMI_P18_SHARED={mode}',f'-DKIMI_P18_SHARED_CAP={cap}',f'-DKIMI_P18_ROUTER={router}',
                        str(src),'-o',str(exe)],check=True)
        run=subprocess.run([str(exe)],stderr=subprocess.PIPE,timeout=40)
        if run.returncode:
            print(run.stderr.decode()[-1800:])
            run.check_returncode()
