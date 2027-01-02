// What is on screen with its brightness and colors changed by the difference of two small pictures of the photo (LiveLook.h, which has the same arithmetic).
#include "Move.hlsli"
cbuffer Look : register(b1) {
    float4 cells;    // of the small pictures = pixel * zw + xy
    float4 end_;     // their last column and row; whether the colors change
    float4 look_was; // how much of each
    float4 look_now;
};
Texture2D<float4> t_screen : register(t0);
Texture2D<float4> t_maps[3] : register(t6);
float3 Small(Texture2D<float4> t, int2 i, int2 j, float2 p) {
    return lerp(lerp(t.Load(int3(i, 0)).rgb, t.Load(int3(j.x, i.y, 0)).rgb, p.x), lerp(t.Load(int3(i.x, j.y, 0)).rgb, t.Load(int3(j, 0)).rgb, p.x), p.y);
}
float4 main(float4 at : SV_Position) : SV_Target {
    float4 px = t_screen.Load(int3(at.xy, 0));
    float2 held = clamp(at.xy * cells.zw + cells.xy, 0, end_.xy);
    int2 i = int2(held), j = min(i + 1, int2(end_.xy));
    float2 p = held - i;
    float3 first = Small(t_maps[0], i, j, p), second = Small(t_maps[1], i, j, p), third = Small(t_maps[2], i, j, p);
    float3 was_ = first * look_was.x + second * look_was.y + third * look_was.z, now_ = first * look_now.x + second * look_now.y + third * look_now.z;
    float3 c = float3(Lin(px.r), Lin(px.g), Lin(px.b));
    Lab lab = LabOf(c, Light(c));
    lab.f = (clamp(116 * lab.f - 16 + now_.x - was_.x, 0, 100) + 16) / 116;
    if (end_.z) lab.a += now_.y - was_.y, lab.b += now_.z - was_.z;
    c = RgbOf(lab, Finv(lab.f));
    return float4(saturate(float3(Srgb(c.r), Srgb(c.g), Srgb(c.b))), px.a);
}
