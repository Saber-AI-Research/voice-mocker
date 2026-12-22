// Seed Tiny, 120/60 FP32: row-major activations [time, channel].
// Convolutions use im2col + cuBLASLt against native [out, in, kernel] weights.
constexpr int C = 384, T = 63;

extern "C" __global__ void interpolate(const float *projected, const float *bias, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < C*T) {
        int t = (i/C)*36/T, c = i%C;
        out[i] = projected[t*C+c] + bias[c];
    }
}

extern "C" __global__ void unfold(const float *x, float *columns) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < C*T*3) {
        int t = i/(C*3) + i%3 - 1;
        columns[i] = t < 0 || t >= T ? 0.f : x[t*C+(i/3)%C];
    }
}

// One group over all channels and frames, population variance, eps=1e-5.
// Use a single CTA on the correctness path. All 256 lanes enter each barrier.
__device__ float sum256(float x) {
    __shared__ float scratch[256];
    int lane = threadIdx.x;
    scratch[lane] = x;
    __syncthreads();
    for (int half_width = 128; half_width; half_width /= 2) {
        if (lane < half_width) scratch[lane] += scratch[lane + half_width];
        __syncthreads();
    }
    float result = scratch[0];
    __syncthreads();
    return result;
}

extern "C" __global__ void norm_mish(float *x, const float *bias, const float *gamma, const float *beta) {
    float total = 0.f;
    for (int i = threadIdx.x; i < T*C; i += 256) {
        x[i] += bias[i%C];
        total += x[i];
    }
    float mean = sum256(total)/(T*C), var = 0.f;
    for (int i = threadIdx.x; i < T*C; i += 256) {
        float d = x[i] - mean;
        var += d*d;
    }
    float scale = rsqrtf(sum256(var)/(T*C) + 1.e-5f);
    for (int i = threadIdx.x; i < T*C; i += 256) {
        float v = (x[i]-mean)*scale*gamma[i%C]+beta[i%C];
        x[i] = v*tanhf(v > 20.f ? v : log1pf(expf(v)));
    }
}

extern "C" __global__ void add_bias(float *x, const float *bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < C*T) x[i] += bias[i%C];
}
