"""Compile the actual batch selector and FINCH operand loads for a host-only check.
No CUDA execution here. The test stops at the MMA operands, before the hardware op.
"""
from pathlib import Path
import os
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / 'src/b18_finch.cuh').read_text()
fragment = src[src.index("struct B18FinchMma"):src.index("template<unsigned K>")]
pack = src[src.index("static bool b18_finch_pack("):]
code = r'''
#include "b18_batch.h"
#include "startup_digest.h"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <vector>
#include <random>
#define __forceinline__
#define __device__
struct uint2 { unsigned x,y; };
uint2 make_uint2(unsigned x,unsigned y) { return {x,y}; }
template<class T> T __ldg(const T* p) {
    assert(reinterpret_cast<uintptr_t>(p)%sizeof(T)==0);
    T v;
    memcpy(&v,p,sizeof(T));
    return v;
}
struct Z2bWords4 {unsigned x,y,z,w;};
unsigned calls;
unsigned seen[4][8];
void mma_mxfp8_m16n8k32(float(&)[4],unsigned a,unsigned b,unsigned c,unsigned d,
                       unsigned e,unsigned f,unsigned g,unsigned h) {
    unsigned args[] = {a,b,c,d,e,f,g,h};
    assert(calls<4);
    memcpy(seen[calls++],args,sizeof(args));
}
''' + fragment + r'''
constexpr unsigned Z2B_GEMV_MAX_SEGS=8;
struct View {
    unsigned N, max_slice_words=640;
    bool weft=true;
    uintptr_t panels=16,scale=4,esc=16;
};
bool z2b_mis(uintptr_t x,unsigned mask) {return (x&mask)!=0;}
struct Z2bSeg {View w; float* out=nullptr;};
using Z2bSegDev=Z2bSeg;
struct Z2bSegPack { Z2bSeg s[8]; unsigned row0[9]; unsigned num; };
struct Plan {unsigned wn,ks;bool reg;};
Plan plan{2,4,false};
Plan z2b_gemv_plan(const Z2bSeg*,unsigned,unsigned){return plan;}
''' + pack + r'''
int main(){
    using namespace kimi::b18;
    static_assert(vote==((KIMI_B18_ALTO<<16)|(KIMI_B18_FINCH<<17)));
    kimi::StartupDigest root{},peer{};
    peer.sam_ready=vote;
    assert(kimi::startup_records_match(root,peer)==(vote==0));
    auto fp=kimi::startup_digest_fingerprint_input(peer,{});
    assert(fp.sam_ready==(vote&(1u<<17)));
    int s,d;
    {
        Scope a({&s,&d,12});
        { Scope temp({}); assert(!current().matches(&s,&d,12)); }
        assert(current().matches(&s,&d,12) && !current().matches(&d,&s,12));
        assert(!current().matches(&s,nullptr,12) && !current().matches(&s,&d,16));
    }
    assert(!current().matches(&s,&d,12));
    for(unsigned n=0;n<19;++n)for(unsigned b=0;b<=64;++b)for(int f=0;f<128;++f){
        Shape shape{n,b,bool(f&1),bool(f&2),bool(f&4),bool(f&8),
                        bool(f&16),bool(f&32),bool(f&64)};
        bool base=n>=2 && n<=16 && b>=n;
        bool graph=base && f==79 && (b==8 || b==10 || b==12 || b==16);
        bool eager=base && f==76 && b>16 && b<=48;
        assert(shape.finch()==graph && shape.alto()==(graph||eager));
    }
    Z2bSeg segs[] = {{{8192}},{{16}}};
    Z2bSegPack p{};
    auto good=[&](){return b18_finch_pack(p,segs,2,7168);};
    assert(good() && p.num==2 && p.row0[2]==8208 && p.row0[1]==8192);
    assert(!b18_finch_pack(p,segs,9,7168) && !b18_finch_pack(p,segs,2,2048));
    plan.reg=true;assert(!good());plan.reg=false;plan.ks=8;assert(!good());plan.ks=4;
    auto& w=segs[1].w;
    w.weft=false;assert(!good());w.weft=true;
    w.esc=4;assert(!good());w.esc=16;
    w.max_slice_words=641;assert(!good());w.max_slice_words=640;
    w.N=24;assert(!good());w.N=16;assert(good());

    std::mt19937 rng(170);
    unsigned total=0;
    for(unsigned k:{2048u,3584u,7168u}) for(unsigned m=1;m<=16;++m) for(bool delta:{false,true}){
        unsigned kb=k/32;
        std::vector<uint8_t> x(m*k),xs(m*kb),ws(16*kb/(1+delta)),base(16);
        for(auto* a:{&x,&xs,&ws,&base})for(auto& byte:*a)byte=rng()%224;
        for(unsigned lane=0;lane<32;++lane){
            B18FinchMma mm;
            mm.setup(x.data(),xs.data(),ws.data(),base.data(),8,k,m,lane,delta);
            unsigned row=lane/4, col=row+8, sr=(lane%2)?col:row;
            assert(mm.lo==(row<m) && mm.hi==(col<m));
            for(unsigned panel=0;panel<k/64;panel+=2){
                Z2bWords4 bw[2]={{0,1,2,3},{4,5,6,7}};
                float c[4]={};calls=0;
                mm.pair(c,bw,panel);
                assert(calls==4);
                for(unsigned j=0;j<4;++j){
                    unsigned b=2*panel+j;
                    auto act=[&](unsigned r,unsigned half){
                        unsigned val=0;
                        if(r<m)memcpy(&val,&x[r*k+b*32+16*(lane%2)+8*((lane/2)%2)+half*4],4);
                        return val;
                    };
                    unsigned idx=col*kb+b;
                    unsigned sb=delta?base[col]+((ws[idx/2]>>((idx%2)*4))&15):ws[idx];
                    unsigned args[]={act(row,0),act(col,0),act(row,1),act(col,1),2*j,2*j+1,
                                     sr<m?unsigned(xs[sr*kb+b]):127u,sb};
                    assert(!memcmp(args,seen[j],sizeof(args)));
                    ++total;
                }
            }
        }
    }
    printf("vote=%u, %u MMA operand checks OK\n",vote,total);
}
'''
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'b18'
    for mode in range(4):
        flags = []
        for bit, name in enumerate(('ALTO', 'FINCH')):
            if mode & (1 << bit):
                flags.append(f'-DKIMI_B18_{name}=1')
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1', '-I', str(ROOT/'src'),
                        '-fsanitize=address,undefined', '-fno-sanitize-recover=all', *flags, '-x', 'c++',
                        '-', '-o', str(exe)], input=code, text=True, check=True)
        subprocess.run([str(exe)], check=True)
