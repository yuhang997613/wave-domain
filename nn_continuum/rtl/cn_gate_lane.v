// ═══════════════════════════════════════════════════════════════════════
//  cn_gate_lane.v — 离散解释通道 (Discrete Gate Lane)
//  QIS 语义: gate token (gate_sel, 同 qtm_gates.v) → Q1.7 2×2 复矩阵乘定点态。
//  矩阵 ROM 直接实例化既有 qtm_gates.v (只读复用, 不改动)。
//  时序: start 拉高 → 输入/门选锁存; 下一拍 done 脉冲, 结果在输出。
// ═══════════════════════════════════════════════════════════════════════
`timescale 1ns/1ps
`include "cn_pkg.vh"

module cn_gate_lane (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,
    input  wire [3:0] gate_sel,
    input  wire [7:0] a_re_in,  a_im_in,
    input  wire [7:0] b_re_in,  b_im_in,
    output reg  [7:0] a_re_out, a_im_out,
    output reg  [7:0] b_re_out, b_im_out,
    output reg        done,
    output wire [31:0] debug
);

    reg busy;
    reg [7:0] ar_i, ai_i, br_i, bi_i;
    reg [3:0] sel_i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 0; done <= 0;
            ar_i <= 0; ai_i <= 0; br_i <= 0; bi_i <= 0; sel_i <= 0;
            a_re_out <= 0; a_im_out <= 0; b_re_out <= 0; b_im_out <= 0;
        end else begin
            done <= 0;
            if (start && !busy) begin
                busy <= 1;
                ar_i <= a_re_in; ai_i <= a_im_in; br_i <= b_re_in; bi_i <= b_im_in;
                sel_i <= gate_sel;
            end else if (busy) begin
                busy <= 0;
                done <= 1;
                a_re_out <= cn_round(acc_a_re);
                a_im_out <= cn_round(acc_a_im);
                b_re_out <= cn_round(acc_b_re);
                b_im_out <= cn_round(acc_b_im);
            end
        end
    end

    // ── 矩阵 ROM (从锁存门选取) — 复用既有 qtm_gates.v ──
    wire [7:0] m00_re, m00_im, m01_re, m01_im;
    wire [7:0] m10_re, m10_im, m11_re, m11_im;
    qtm_gates u_rom (
        .gate_sel(sel_i),
        .matrix_00_re(m00_re), .matrix_00_im(m00_im),
        .matrix_01_re(m01_re), .matrix_01_im(m01_im),
        .matrix_10_re(m10_re), .matrix_10_im(m10_im),
        .matrix_11_re(m11_re), .matrix_11_im(m11_im)
    );

    // ── 乘累加: 输入 8-bit 有符号, 乘积 16-bit, 累加 32-bit (无溢出) ──
    function signed [31:0] acc4;
        input [7:0] a0r, a0i, a1r, a1i;   // 矩阵行 (re,im) × 列 (re,im) 展开
        input [7:0] xr, xi, yr, yi;      // 态分量 (a 或 b)
        reg signed [15:0] sr0, si0, sx, sy;
        begin
            sr0 = $signed(a0r); si0 = $signed(a0i);
            sx = $signed(xr); sy = $signed(xi);
            // 行0: m00·x + m01·y 的实部公式由调用侧展开, 此函数计算单复乘: (a0r+i a0i)(xr+i xi) 实部
            acc4 = sr0*sx - si0*sy;
        end
    endfunction

    // 手写展开 (更直白): 每行两个复乘
    wire signed [31:0] t00r = $signed(m00_re)*$signed(ar_i) - $signed(m00_im)*$signed(ai_i);
    wire signed [31:0] t00i = $signed(m00_re)*$signed(ai_i) + $signed(m00_im)*$signed(ar_i);
    wire signed [31:0] t01r = $signed(m01_re)*$signed(br_i) - $signed(m01_im)*$signed(bi_i);
    wire signed [31:0] t01i = $signed(m01_re)*$signed(bi_i) + $signed(m01_im)*$signed(br_i);
    wire signed [31:0] t10r = $signed(m10_re)*$signed(ar_i) - $signed(m10_im)*$signed(ai_i);
    wire signed [31:0] t10i = $signed(m10_re)*$signed(ai_i) + $signed(m10_im)*$signed(ar_i);
    wire signed [31:0] t11r = $signed(m11_re)*$signed(br_i) - $signed(m11_im)*$signed(bi_i);
    wire signed [31:0] t11i = $signed(m11_re)*$signed(bi_i) + $signed(m11_im)*$signed(br_i);
    wire signed [31:0] acc_a_re = t00r + t01r;
    wire signed [31:0] acc_a_im = t00i + t01i;
    wire signed [31:0] acc_b_re = t10r + t11r;
    wire signed [31:0] acc_b_im = t10i + t11i;

    // Q2.14 (×1/16384) → Q1.7: (acc + 64) >> 7, 饱和 [-128,127]
    function [7:0] cn_round;
        input signed [31:0] x;
        reg signed [31:0] t;
        begin
            t = x + 32'sd64;
            if (t > 32'sd16256)      cn_round = 8'sh7F;
            else if (t < -32'sd16256) cn_round = 8'sh80;
            else cn_round = t[31] ? {8'hFF, t[14:7]} + 1 : t[14:7];
        end
    endfunction

    assign debug = {16'd0, busy, done, 6'd0, sel_i};
endmodule