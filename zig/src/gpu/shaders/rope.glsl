shared float part_norm[HD / MIN_SUBGROUP];

// raw[at..at + HD] を RMSNorm して位置の回転をかけた値の、j 番目の要素。隣り合う2要素が組。
float unitRope(F32 raw, Step now, uint at, uint j, float eps) {
    float mine = raw.v[at + j];
    float square = subgroupAdd(mine * mine);
    if (subgroupElect()) part_norm[gl_SubgroupID] = square;
    barrier();
    square = 0.0;
    for (uint g = 0; g < gl_NumSubgroups; g++) square += part_norm[g];
    float c = now.rope[j / 2];
    float s = now.rope[HD / 2 + j / 2];
    float other = raw.v[at + (j ^ 1)];
    float turned = (j & 1) == 0 ? mine * c - other * s : other * s + mine * c;
    return turned * inversesqrt(square / float(HD) + eps);
}
