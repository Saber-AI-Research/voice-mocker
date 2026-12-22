// One SIMD group per row. Only the normalized projection input is half.
uint lane = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
device const float4* src = reinterpret_cast<device const float4*>(state) + row*96 + lane;
device const float4* scale = reinterpret_cast<device const float4*>(weight) + lane;
device half4* dst = reinterpret_cast<device half4*>(out) + row*96 + lane;
float4 a = src[0], b = src[32], c = src[64];
float sum = simd_sum(dot(a,a) + dot(b,b) + dot(c,c));
float inv = rsqrt(sum * (1.f / 384.f) + 1.e-5f);
dst[0] = half4(a * inv * scale[0]);
dst[32] = half4(b * inv * scale[32]);
dst[64] = half4(c * inv * scale[64]);
