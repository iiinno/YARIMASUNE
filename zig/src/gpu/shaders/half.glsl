// 16 bit の浮動小数点数を使うシェーダだけが読む。
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer HVec4 { f16vec4 v[]; };

// 16 bit の表は、続いた8行を1束にし、束の中では4列ずつ交互に置く。行列積は8行ずつ読むので、続いた場所だけを読めば済む。
// words は1行の幅 / 4。
const uint BUNDLE = 8;
uint bundled4(uint row, uint word, uint words) { return (row / BUNDLE * words + word) * BUNDLE + row % BUNDLE; }
uint bundled(uint row, uint column, uint words) { return bundled4(row, column / 4, words) * 4 + column % 4; }
