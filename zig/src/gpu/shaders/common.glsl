#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer UVec2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer UVec4 { uvec4 v[]; };

const uint MAX_TOP = 16;
// その層で使う専門家。score は合計 1。
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Route {
    uint slot[MAX_TOP];
    float score[MAX_TOP];
};

const uint HD = 128; // 頭1つの幅
// 1回ごとに CPU が書く値。rope は前半が cos、後半が sin。
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Step {
    uint pos;
    float rope[HD];
};

// サブグループの幅は GPU ごとに違う。作業グループ全体の和は、サブグループごとの和を共有メモリに置いて足す。
const uint MIN_SUBGROUP = 4;

float silu(float x) { return x / (1.0 + exp(-x)); }
vec4 silu(vec4 x) { return x / (1.0 + exp(-x)); }

vec4 int8x4(uint word) {
    int c = int(word);
    return vec4(bitfieldExtract(c, 0, 8), bitfieldExtract(c, 8, 8), bitfieldExtract(c, 16, 8), c >> 24);
}

// NVFP4 の E2M1。8個の値を (i, i+4) の組で取り出す。16 bit の浮動小数点数に組み替えるので 2^-14 倍になる。
vec2 e2m1Pair(uint word, uint i) {
    uint c = word >> (4 * i);
    return unpackHalf2x16(((c & 0x00070007u) << 9) | ((c & 0x00080008u) << 12));
}
const float E2M1_UNIT = 16384.0;

// 1語(8要素)と、対応する入力の前半 lo・後半 hi との積
float e2m1Dot(uint word, vec4 lo, vec4 hi) {
    vec2 d = e2m1Pair(word, 0) * vec2(lo.x, hi.x);
    d += e2m1Pair(word, 1) * vec2(lo.y, hi.y);
    d += e2m1Pair(word, 2) * vec2(lo.z, hi.z);
    d += e2m1Pair(word, 3) * vec2(lo.w, hi.w);
    return d.x + d.y;
}

// 区画ごとの倍率 E4M3(正の数だけ)
float e4m3(uint b) {
    b &= 0x7fu;
    return b < 8 ? float(b) / 512.0 : uintBitsToFloat((b << 20) + (120u << 23));
}
