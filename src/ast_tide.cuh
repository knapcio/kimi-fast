// One complete 128 x C tile of Wuk. Keep K traversal identical for each
// output. Different warps can own different rows, with no second weight read.
template<unsigned C,unsigned T>
__global__ __launch_bounds__(T,2)
void ast_tide_q(const __nv_bfloat16* __restrict__ qb,const __nv_bfloat16* __restrict__ wuk,
                __nv_bfloat16* __restrict__ nope,__nv_bfloat16* __restrict__ pe,
                const KimiStepState* __restrict__ state,unsigned cap,unsigned stride) {
    constexpr unsigned R=T/C,NR=8u/R,V=128u*C/(8u*T);
    static_assert(T%C==0 && R>=1u && R<=8u && 8u%R==0 && C%32u==0 && 512u%C==0);
    static_assert(V>0 && V<=16 && 128u*C==8u*T*V);
    static_assert(KIMI_HEADS_TP6==16u && KIMI_NOPE_DIM==128u && KIMI_ROPE_DIM==64u && KIMI_KV_LATENT==512u);
    const unsigned h=blockIdx.x,tile=blockIdx.y,t=threadIdx.x;
    __shared__ alignas(16) __nv_bfloat16 sw[128][C];
    __shared__ alignas(16) float sx[8][128];
#pragma unroll
    for(unsigned i=0;i<V;++i) {
        const unsigned p=(t+i*T)*8u,k=p/C,c=p%C;
        cp_async16(&sw[k][c],wuk+(uint64_t(h)*stride+k)*512u+tile*C+c);
        if((i&7u)==7u || i==V-1u) cp_async_commit();
    }
    pdl_wait();
    pdl_launch_dependents();
    const unsigned m=min(cap,state->active_rows);
#pragma unroll
    for(unsigned i=0;i<8u*128u/T;++i) {
        const unsigned p=t+i*T;
        const unsigned row=p/128u,k=p%128u;
        const auto* x=qb+((row<m ? row : 0u)*16u+h)*192u;
        sx[row][k]=row<m?__bfloat162float(x[k]):0.0f;
        if(!tile && row<m && k<64u) pe[(row*16u+h)*64u+k]=x[k+128u];
    }
    cp_async_wait<0>();
    __syncthreads();
    const unsigned r0=t/C,c=t%C;
    if(r0>=m) return;
    float sum[NR]={};
#pragma unroll 16
    for(unsigned k=0;k<128u;++k) {
        const float w=__bfloat162float(sw[k][c]);
#pragma unroll
        for(unsigned j=0;j<NR;++j)
            sum[j]=fmaf(sx[r0+j*R][k],w,sum[j]);
    }
#pragma unroll
    for(unsigned j=0;j<NR;++j) {
        const unsigned row=r0+j*R;
        if(row<m) nope[(row*16u+h)*512u+tile*C+c]=__float2bfloat16_rn(sum[j]);
    }
}

// One complete 512 x 32 Wuv tile. The input is [head, K/2, channel] BF16
// pairs. Pair order is x then y as in the multirow baseline.
template<unsigned T,bool Packed>
__global__ __launch_bounds__(T,2)
void ast_tide_v(const __nv_bfloat16* __restrict__ lat,const __nv_bfloat162* __restrict__ wuv,
                const __nv_bfloat16* __restrict__ gate,__nv_bfloat16* __restrict__ out,
                uint8_t* __restrict__ out_q,uint8_t* __restrict__ out_s,
                const KimiStepState* __restrict__ state,unsigned cap) {
    static_assert(T==128u || T==256u);
    static_assert(KIMI_HEADS_TP6==16u && KIMI_KDA_OUT_TP6==2048u && KIMI_KV_LATENT==512u);
    constexpr unsigned R=T/32u,NR=8u/R,V=2048u/T;
    const unsigned h=blockIdx.x,tile=blockIdx.y,t=threadIdx.x;
    __shared__ alignas(16) __nv_bfloat162 sw[256][32];
    using X=typename std::conditional<Packed,__nv_bfloat162,float2>::type;
    __shared__ alignas(16) X sx[8][256];
#pragma unroll
    for(unsigned i=0u;i<V;++i) {
        const unsigned p=(t+i*T)*4u,k=p/32u,c=p%32u;
        cp_async16(&sw[k][c],wuv+(h*256u+k)*128u+tile*32u+c);
        if((i&7u)==7u) cp_async_commit();
    }
    pdl_wait();
    pdl_launch_dependents();
    const unsigned m=min(cap,state->active_rows);
#pragma unroll
    for(unsigned i=0;i<8u*256u/T;++i) {
        const unsigned p=t+i*T;
        const unsigned row=p/256u,k=p%256u;
        if(row<m) {
            const auto v=reinterpret_cast<const __nv_bfloat162*>(lat)[(row*16u+h)*256u+k];
            if constexpr(Packed) sx[row][k]=v;
            else sx[row][k]=make_float2(__bfloat162float(v.x),__bfloat162float(v.y));
        } else {
            if constexpr(Packed) sx[row][k]=__floats2bfloat162_rn(0.0f,0.0f);
            else sx[row][k]=make_float2(0.0f,0.0f);
        }
    }
    cp_async_wait<0>();
    __syncthreads();
    const unsigned r0=t/32u,lane=t%32u;
    if(r0>=m) return;
    float sum[NR]={};
#pragma unroll 8
    for(unsigned k=0u;k<256u;++k) {
        const auto w=sw[k][lane];
        const float wx=__bfloat162float(w.x),wy=__bfloat162float(w.y);
#pragma unroll
        for(unsigned j=0;j<NR;++j) {
            const auto lv=sx[r0+j*R][k];
            if constexpr(Packed) {
                sum[j]=fmaf(__bfloat162float(lv.x),wx,sum[j]);
                sum[j]=fmaf(__bfloat162float(lv.y),wy,sum[j]);
            } else {
                sum[j]=fmaf(lv.x,wx,sum[j]);
                sum[j]=fmaf(lv.y,wy,sum[j]);
            }
        }
    }
#pragma unroll
    for(unsigned j=0;j<NR;++j) {
        const unsigned row=r0+j*R;
        if(row<m) {
            const unsigned p=row*2048u+h*128u+tile*32u+lane;
            const float gs=1.0f/(1.0f+expf(-__bfloat162float(gate[p])));
            const float y=sum[j]*gs;
            if(out) out[p]=__float2bfloat16_rn(y);
            if(out_q && out_s) {
                const float amax=warp_max_f32(fabsf(y));
                const uint32_t sb=act_scale_ue8m0(amax);
                out_q[p]=quant_e4m3_byte(y,sb);
                if(lane==0u) out_s[p/32u]=static_cast<uint8_t>(sb);
            }
        }
    }
}

template <bool PadLatent, bool Tiled>
__global__ __launch_bounds__(256, 2)
void ast_tide_split(
    const __nv_bfloat16* __restrict__ q_nope,   // [M, 16, 512]
    const __nv_bfloat16* __restrict__ q_rope,   // [M, 16, 64]
    const __nv_bfloat16* __restrict__ kv_cache, // [kv_cap, 576] committed KV
    const uint32_t* __restrict__ topk_idx,      // [M, keep_k] or nullptr
    uint32_t explicit_kv_len,
    uint32_t keep_k,
    __nv_bfloat16* __restrict__ out_latent,     // [M, 16, 512] (used when splits == 1)
    float* __restrict__ partial_acc,            // [M, 8, 16, 512] (used when splits > 1)
    float* __restrict__ partial_ml,             // [M, 8, 16, 2]   (m, l)
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    const __nv_bfloat16* __restrict__ tree_kv)  // optional [16, 576] node-staged speculative KV!
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t sp  = blockIdx.x;  // 0..gridDim.x-1
    if (row >= M) return;

    // When tree_kv != nullptr, committed prefix is [0 .. d_state->kv_len) and tree ancestors come from tree_kv!
    uint32_t committed_len = d_state ? (tree_kv ? d_state->kv_len : (d_state->kv_len + row + 1u))
                                     : explicit_kv_len;
    if (!tree_kv && committed_len == 0u) committed_len = 1u;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;   // 0..7 (warp owns heads 2*warp and 2*warp+1!)
    uint32_t lane = tid & 31u;   // 0..31 (each lane owns 16 dims of 512 + 2 dims of 64!)

    constexpr float SCALE = 0.07216878364870323f;  // 1 / sqrt(128 + 64)

    using Lat = MlaLatSmem<PadLatent>;
    __shared__ float sm_k_lat[Lat::FLOATS];
    __shared__ float sm_k_rope[KIMI_ROPE_DIM];
    __shared__ uint8_t sm_anc[KIMI_MAX_DECODE_M];
    __shared__ uint32_t sm_n_anc;

    if (tid == 0u) {
        uint32_t na = 0u;
        if (tree_kv != nullptr) {
            uint32_t amask = d_state ? d_state->ancestor_mask[row] : ((1u << (row + 1u)) - 1u);
            uint32_t m_lim = (M < KIMI_MAX_DECODE_M) ? M : KIMI_MAX_DECODE_M;
            for (uint32_t j = 0u; j < m_lim; j++) {
                if ((amask >> j) & 1u) sm_anc[na++] = static_cast<uint8_t>(j);
            }
        }
        sm_n_anc = na;
    }
    __syncthreads();

    float q0_lat[16], q1_lat[16];
    float q0_rp[2],   q1_rp[2];
    uint32_t h0 = warp * 2u;
    uint32_t h1 = h0 + 1u;
    const __nv_bfloat16* qn0 = q_nope + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qn1 = q_nope + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qr0 = q_rope + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_ROPE_DIM  + lane * 2u;
    const __nv_bfloat16* qr1 = q_rope + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_ROPE_DIM  + lane * 2u;

#pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(qn0 + i * 2);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qn1 + i * 2);
        q0_lat[2 * i] = __bfloat162float(a.x); q0_lat[2 * i + 1] = __bfloat162float(a.y);
        q1_lat[2 * i] = __bfloat162float(b.x); q1_lat[2 * i + 1] = __bfloat162float(b.y);
    }
    __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(qr0);
    __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(qr1);
    q0_rp[0] = __bfloat162float(r0.x); q0_rp[1] = __bfloat162float(r0.y);
    q1_rp[0] = __bfloat162float(r1.x); q1_rp[1] = __bfloat162float(r1.y);

    float acc0[16] = {}, acc1[16] = {};
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    uint32_t n_comm     = topk_idx ? min(committed_len, keep_k) : committed_len;
    uint32_t n_anc      = sm_n_anc;
    uint32_t total_keys = n_comm + n_anc;
    uint32_t splits     = gridDim.x;
    uint32_t k_per      = (total_keys + splits - 1u) / splits;
    uint32_t k0         = sp * k_per;
    uint32_t k1         = min(total_keys, k0 + k_per);

    auto attend_one_kv = [&](const __nv_bfloat16* kv) {
        __nv_bfloat162 lv = *reinterpret_cast<const __nv_bfloat162*>(kv + tid * 2u);
        sm_k_lat[Lat::store_idx(tid)]      = __bfloat162float(lv.x);
        sm_k_lat[Lat::store_idx(tid) + 1u] = __bfloat162float(lv.y);
        if (tid < 32u) {
            __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(kv + KIMI_KV_LATENT + tid * 2u);
            sm_k_rope[tid * 2u]      = __bfloat162float(rv.x);
            sm_k_rope[tid * 2u + 1u] = __bfloat162float(rv.y);
        }
        __syncthreads();

        float kv_reg[16];
        float d0 = fmaf(q0_rp[0], sm_k_rope[lane * 2u], q0_rp[1] * sm_k_rope[lane * 2u + 1u]);
        float d1 = fmaf(q1_rp[0], sm_k_rope[lane * 2u], q1_rp[1] * sm_k_rope[lane * 2u + 1u]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float k = sm_k_lat[lane * Lat::PITCH + i];
            kv_reg[i] = k;
            d0 = fmaf(q0_lat[i], k, d0);
            d1 = fmaf(q1_lat[i], k, d1);
        }
        d0 = warp_sum_f32(d0) * SCALE;
        d1 = warp_sum_f32(d1) * SCALE;

        float nm0 = fmaxf(m0, d0), a0 = expf(m0 - nm0), p0 = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1), a1 = expf(m1 - nm1), p1 = expf(d1 - nm1);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            acc0[i] = fmaf(p0, kv_reg[i], acc0[i] * a0);
            acc1[i] = fmaf(p1, kv_reg[i], acc1[i] * a1);
        }
        l0 = fmaf(l0, a0, p0); m0 = nm0;
        l1 = fmaf(l1, a1, p1); m1 = nm1;
        __syncthreads();
    };

    // Exact depth-invariant split-K order: committed [0..n_comm) then tree ancestors [0..n_anc),
    // so every token at logical position P sees identical split boundaries across M=1 and any SpecTree!
    if constexpr (Tiled) {
        __shared__ mla_key_tiles::Smem sm_tiles;
        auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
            if (ki < n_comm) {
                uint32_t k_pos = topk_idx ? topk_idx[uint64_t(row) * keep_k + ki] : ki;
                return kv_cache + uint64_t(k_pos) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
            }
            return tree_kv + uint64_t(sm_anc[ki - n_comm]) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
        };
        mla_key_tiles::attend<false>(sm_tiles, k0, k1, resolve, SCALE, q0_lat, q1_lat, q0_rp, q1_rp,
                                     acc0, acc1, m0, l0, m1, l1);
    }
    // One key per barrier pair (the tiled build skips this loop).
    for (uint32_t ki = k0; !Tiled && ki < k1; ki++) {
        if (ki < n_comm) {
            uint32_t k_pos = topk_idx ? topk_idx[uint64_t(row) * keep_k + ki] : ki;
            attend_one_kv(kv_cache + uint64_t(k_pos) * (KIMI_KV_LATENT + KIMI_ROPE_DIM));
        } else {
            uint32_t j = uint32_t(sm_anc[ki - n_comm]);
            attend_one_kv(tree_kv + uint64_t(j) * (KIMI_KV_LATENT + KIMI_ROPE_DIM));
        }
    }
    pdl_launch_dependents();

    if (splits == 1u || !partial_acc || !partial_ml) {
        if (sp == 0u) {
            float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            __nv_bfloat16* dst0 = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
            __nv_bfloat16* dst1 = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                *reinterpret_cast<uint32_t*>(dst0 + i * 2) = f32x2_to_bf16x2(acc0[2 * i] * inv0, acc0[2 * i + 1] * inv0);
                *reinterpret_cast<uint32_t*>(dst1 + i * 2) = f32x2_to_bf16x2(acc1[2 * i] * inv1, acc1[2 * i + 1] * inv1);
            }
        }
    } else {
        float* pa0 = partial_acc + (((uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT) + lane * 16u;
        float* pa1 = partial_acc + (((uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT) + lane * 16u;
#pragma unroll
        for(int i=0;i<16;i+=4) {
            *reinterpret_cast<float4*>(pa0+i)=make_float4(acc0[i],acc0[i+1],acc0[i+2],acc0[i+3]);
            *reinterpret_cast<float4*>(pa1+i)=make_float4(acc1[i],acc1[i+1],acc1[i+2],acc1[i+3]);
        }
        if (lane == 0u) {
            uint64_t ml0 = ((uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 + h0) * 2u;
            uint64_t ml1 = ((uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 + h1) * 2u;
            partial_ml[ml0] = m0; partial_ml[ml0 + 1u] = l0;
            partial_ml[ml1] = m1; partial_ml[ml1 + 1u] = l1;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void ast_tide_merge(
    const float* __restrict__ partial_acc,  // [M, 8, 16, 512]
    const float* __restrict__ partial_ml,   // [M, 8, 16, 2]
    uint32_t,
    __nv_bfloat16* __restrict__ out_latent, // [M, 16, 512]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    if (row >= M || h >= KIMI_HEADS_TP6) return;
    constexpr uint32_t splits=8u;
    pdl_wait();
    pdl_launch_dependents();
    uint32_t tid = threadIdx.x;  // 256 threads x 2 dims = 512 latent!

    float g_m = -1e30f;
#pragma unroll
    for (uint32_t s = 0u; s < splits; s++) {
        float ms = partial_ml[((uint64_t(row) * splits + s) * KIMI_HEADS_TP6 + h) * 2u];
        g_m = fmaxf(g_m, ms);
    }
    float g_l = 0.0f, v0 = 0.0f, v1 = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < splits; s++) {
        uint64_t ml_i = ((uint64_t(row) * splits + s) * KIMI_HEADS_TP6 + h) * 2u;
        float ms = partial_ml[ml_i];
        float ls = partial_ml[ml_i + 1u];
        if (ls > 0.0f) {
            float w = expf(ms - g_m);
            g_l = fmaf(ls, w, g_l);
            const float* pa = partial_acc + (((uint64_t(row) * splits + s) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT);
            v0 = fmaf(pa[tid * 2u],      w, v0);
            v1 = fmaf(pa[tid * 2u + 1u], w, v1);
        }
    }
    float inv = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    __nv_bfloat16* dst = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT + tid * 2u;
    *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2(v0 * inv, v1 * inv);
}

bool launch_ast_tide(
    const __nv_bfloat16* qb, const __nv_bfloat16* wuk, unsigned stride,
    __nv_bfloat16* qnope, __nv_bfloat16* qrope, const __nv_bfloat16* kv,
    const __nv_bfloat16* tree, unsigned kvcap, float* pac, float* pml, __nv_bfloat16* lat,
    const __nv_bfloat162* wuv, const __nv_bfloat16* gate, __nv_bfloat16* out,
    uint8_t* xq, uint8_t* xs, const KimiStepState* state, unsigned m, cudaStream_t st)
{
    // Use only the geometries verified by the short-tree test. The complete
    // KDA/DSA state append still runs at the normal place before this call.
    static_assert(MLA_SPLITS == 8u && KIMI_HEADS_TP6 == 16u);
    if (!mla_multirow_enabled() || !st || !state || !tree || !kv || !qb || !wuk ||
        !qnope || !qrope || !pac || !pml || !lat || !wuv || !gate || !out || !xq || !xs ||
        (m != 4u && m != 6u && m != 8u) || kvcap <= 256u || (stride != 128u && stride != 256u) ||
        ((reinterpret_cast<uintptr_t>(pac) | reinterpret_cast<uintptr_t>(lat) |
          reinterpret_cast<uintptr_t>(wuk) | reinterpret_cast<uintptr_t>(wuv)) & 15u)) {
        return false;
    }
    // Never dispatch the fallback once any work for this layer has launched.
    auto record = [](cudaError_t rc) {
        if (rc != cudaSuccess) latch_launch_error(rc);
        return rc == cudaSuccess;
    };
    if (!record(launch_pdl(dim3(16u,4u), dim3(256u), 0u, st, ast_tide_q<128,256>,
                           qb, wuk, qnope, qrope, state, m, stride))) return true;
    const bool aligned = mla_key_tiles::aligned_rows(kv, 0u, tree);
    auto attn = KIMI_MLA_KEY_KERNEL(ast_tide_split, aligned);
    attn<<<dim3(8u,m),256u,0,st>>>(qnope, qrope, kv, nullptr, kvcap, KIMI_IDX_KEEP,
                                   lat, pac, pml, state, m, tree);
    if (!record(cudaPeekAtLastError())) return true;
    if (!record(launch_pdl(dim3(16u,m), dim3(256u), 0u, st, ast_tide_merge,
                           pac, pml, 8u, lat, state, m))) return true;
    record(launch_pdl(dim3(16u,4u), dim3(256u), 0u, st, ast_tide_v<256,false>,
                      lat, wuv, gate, out, xq, xs, state, m));
    return true;
}
