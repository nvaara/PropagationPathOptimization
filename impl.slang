
[ForceInline]
float3 Stabilize(float3 src, float3 p, float3 step, float3 dst, float3 u, float3 v, float shift=0.0001)
{
    float3 srcD = src - p + step;
    float3 dstD = dst - p + step;

    bool samePointSrc = dot(srcD, srcD) < 1e-7f;
    bool samePointDst = dot(dstD, dstD) < 1e-7f;

    float samePts = float(samePointSrc | samePointDst);
    return step + samePts * (u + shift + v + shift);
}

[ForceInline]
float3 ReadFloat3(TensorView<float> tensor, uint2 index)
{
    return float3(tensor[uint3(index, 0)],
                  tensor[uint3(index, 1)],
                  tensor[uint3(index, 2)]);
}

[ForceInline]
void WriteFloat3(TensorView<float> tensor, uint2 index, float3 value)
{
    tensor[uint3(index, 0)] = value.x;
    tensor[uint3(index, 1)] = value.y;
    tensor[uint3(index, 2)] = value.z;
}

[ForceInline]
void Optimize(uint32_t pathIndex, uint32_t numInteractions, TensorView<float> ps, TensorView<float> us, TensorView<float> vs)
{
    float3 src = ReadFloat3(ps, uint2(0, pathIndex));
    float3 p = ReadFloat3(ps, uint2(1, pathIndex));

    for (uint32_t i = 0; i < numInteractions; ++i)
    {
        uint32_t iaIndex = i + 1;
        float3 u = ReadFloat3(us, uint2(iaIndex + 0, pathIndex));
        float3 v = ReadFloat3(vs, uint2(iaIndex + 0, pathIndex));
        float3 dst = ReadFloat3(ps, uint2(iaIndex + 1, pathIndex));
        
        float3 TP = dst - p;
        float3 SP = src - p;

        float su = dot(SP, u);
        float tu = dot(TP, u);
        float sv = dot(SP, v);
        float tv = dot(TP, v);

        float perpS = length(SP - u * su - v * sv);
        float perpT = length(TP - u * tu - v * tv);

        float Pu = (su * perpT + tu * perpS) / (perpS + perpT);
        float Pv = (sv * perpT + tv * perpS) / (perpS + perpT);

        float3 offset = Pu * u + Pv * v;
        float3 update = p + Stabilize(src, p, offset, dst, u, v);
        WriteFloat3(ps, uint2(iaIndex + 0, pathIndex), update);

        src = update;
        p = dst;
    }
}

[AutoPyBindCUDA]
[CudaKernel]
void OptimizePaths(TensorView<float> ps, TensorView<float> us, TensorView<float> vs, uint numIters)
{
    uint32_t pathIndex = cudaBlockIdx().x * cudaBlockDim().x + cudaThreadIdx().x;
    if (pathIndex >= ps.size(1))
        return;

    uint32_t numInteractions = ps.size(0) - 2u;
    for (uint32_t i = 0; i < numIters; ++i)
    {
        Optimize(pathIndex, numInteractions, ps, us, vs);
    }
}