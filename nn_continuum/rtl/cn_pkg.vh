// ═══════════════════════════════════════════════════════════════════════
//  cn_pkg.vh — nn_continuum RTL 公共参数
//  Q1.7 定点: 8-bit 有符号, 0x7F ≈ +1.0, 0x80 ≈ −1.0 (与 qtm_gates.v 完全一致)
//  域编码: E=0 T=1 M=2 P=3 Th=4 Q=5 (对应 qtm_electronic/magnetic/photonic/thermal/electromagnetic)
// ═══════════════════════════════════════════════════════════════════════
`ifndef CN_PKG_VH
`define CN_PKG_VH

`define CN_Q17_SCALE      8'd128
`define CN_Q17_ONE        8'sh7F
`define CN_DOMAIN_E       2'd0
`define CN_DOMAIN_T       2'd1
`define CN_DOMAIN_M       2'd2
`define CN_DOMAIN_P       2'd3
`define CN_DOMAIN_TH      2'd4
`define CN_DOMAIN_Q       2'd5

// 连续微旋转步: δ = π/64 (旋转矩阵 Q1.7 取 c=127, s=6)
`define CN_DELTA_C        8'sh7F
`define CN_DELTA_S        8'sh06
`define CN_TICKS_PI       8'd64      // π 脉冲微步数 (每步 δ=π/64)
`define CN_TICKS_HALFPI   8'd32      // π/2 微步数

`endif