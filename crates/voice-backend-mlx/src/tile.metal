// Each SIMD group owns 32 columns. Fewer rows halve the live accumulators
// (two sets for SwiGLU) and leave space for four consecutive K fragments.
#if TILE16
#define ROW_FRAGS 2
#else
#define ROW_FRAGS 4
#endif
// The last row tile slides back into bounds. Only its new rows are stored.
// No padded tokens enter attention. M, K, N are the matrix dimensions.
uint col = thread_position_in_grid.x;
uint tile = thread_position_in_grid.y * (ROW_FRAGS * 8);
uint lane = col % 32;
col -= lane;
#if PACKED_RHS && XLS
// Issue all 16-row groups of a short XLS-R projection for the same weight
// strip together, before advancing to the next 32 output columns.
constexpr uint groups = (M + 15) / 16;
uint linear = (tile/16)*(N/32) + col/32;
tile = (linear%groups)*16;
col = (linear/groups)*32;
#endif
#if LAYOUT && GATE
// Reuse both RHS fragments across four nearby row tiles. Keep the
// incomplete final stripe in the original order.
uint base = (tile / 128) * 128;
if (base + 128 <= M) {
    uint linear = ((tile-base)/32)*(N/32) + col/32;
    tile = base + (linear%4)*32;
    col = (linear/4)*32;
}
#endif
uint row = min(tile, uint(M - ROW_FRAGS * 8));
#if LAST_QKV
// No later layer consumes the first 432 query rows. Keep K/V dense for
// both CFG branches. Slide Q's fourth tile back by one row in each batch.
if (col < 384) {
    uint group = thread_position_in_grid.y;
    if (group >= 8) return;
    uint start = (group / 4)*495 + 432;
    tile = start + (group%4)*16;
    row = min(tile, start + 47);
}
#endif
simdgroup_float8x8 c[ROW_FRAGS][4];
#if GATE
simdgroup_float8x8 d[ROW_FRAGS][4];
#endif
#pragma clang loop unroll(full)
for (uint i = 0; i < ROW_FRAGS; ++i) {
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
#if GATE
        d[i][j] = c[i][j];
#endif
    }
}
#if TILE16
#pragma clang loop unroll_count(4)
#else
#pragma clang loop unroll_count(2)
#endif
for (uint k = 0; k < K; k += 8) {
#if WIDE_SKIP
    simdgroup_float8x8 a[4];
#else
    simdgroup_half8x8 a[ROW_FRAGS];
#endif
    simdgroup_half8x8 b[4];
#if GATE
    simdgroup_half8x8 v[4];
#endif
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROW_FRAGS; ++i) {
#if SKIP
        // Concatenate the two halves logically, without materializing [2,495,768].
        simdgroup_load(a[i], (k < K/2 ? lhs : other) + (row+i*8)*(K/2) + k%(K/2), K/2);
#else
        simdgroup_load(a[i], lhs + (row+i*8)*K+k, K);
#endif
    }
#if PACKED_RHS
    // [N/32, K/8, 32 lanes, 8 halves]. Each lane feeds the same four
    // fragments as simdgroup_load, including the second SwiGLU projection.
    uint offset = col*K + k*32 + lane*8;
    auto rb = reinterpret_cast<device const half4*>(rhs + offset);
    half4 b0 = rb[0], b1 = rb[1];
#if GATE
    auto rv = reinterpret_cast<device const half4*>(other + offset);
    half4 v0 = rv[0], v1 = rv[1];
#endif
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        for (uint t = 0; t < 2; ++t) {
            b[i].thread_elements()[t] = (i<2 ? b0 : b1)[i%2*2+t];
#if GATE
            v[i].thread_elements()[t] = (i<2 ? v0 : v1)[i%2*2+t];
#endif
        }
    }
#else
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
#if GATE
        simdgroup_load(v[i], other + k*N+col+i*8, N);
#endif
        simdgroup_load(b[i], rhs + k*N+col+i*8, N);
    }
#endif
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROW_FRAGS; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
#if GATE
            simdgroup_multiply_accumulate(d[i][j], a[i], v[j], d[i][j]);
#endif
            simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
        }
    }
}
// Apple SIMD matrix layout. Each lane owns two adjacent columns in an 8x8 fragment.
uint y = row + (lane / 16)*4 + (lane / 2)%4;
uint x = col + ((lane / 8)%2)*4 + (lane % 2)*2;
#pragma clang loop unroll(full)
for (uint i = 0; i < ROW_FRAGS; ++i) {
    if (y+8*i >= tile) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            uint idx = (y+8*i)*N+x+8*j;
            float2 u = float2(c[i][j].thread_elements()[0], c[i][j].thread_elements()[1]);
#if GATE
            float2 v = float2(d[i][j].thread_elements()[0], d[i][j].thread_elements()[1]);
            u = u * (1.f/(1.f + exp(-u))) * v;
#elif ROTATE
#if LAST_QKV
            // [batch, Q(63) | K(495) | V(495), head, channel].
            uint token = y + 8*i, channel = x + 8*j;
            uint dst = (token/495)*1053 + token%495 + (channel/384)*495 - 432;
            idx = dst*384 + channel%384;
#elif LAYOUT
            // Store Q, K and V in head-major order for full SDPA.
            uint token = y + 8*i, channel = x + 8*j;
            idx = ((token/495)*18 + channel/64)*495*64 + (token%495)*64 + channel%64;
#endif
            // Traditional adjacent-pair RoPE. Restart at each CFG batch, leave V alone.
            if (col < 768) {
                float theta = float((y+8*i)%495) * exp2(-float(((x+8*j)%64)/2) * (log2(10000.f)/32.f));
                float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
                u = float2(u.x*cs-u.y*sn, u.y*cs+u.x*sn);
            }
#elif RESIDUAL
            u += float2(other[idx], other[idx+1]);
#else
            u += float2(bias[x+8*j], bias[x+8*j+1]);
#endif
            out[idx] = u.x;
            out[idx+1] = u.y;
        }
    }
}
