// ═══════════════════════════════════════════════════════════════════════
//  cn_cont_lane.v — 连续解释通道 (Continuous String Lane)
//  弦语义: 每时钟一拍"微旋转" R(δ), 共 cfg_ticks 拍 —— 用微旋转流逼近连续演化。
//  δ 取 Q1.7 可表示的近 π/64: 矩阵 (c=127, s=3) → 实际每步 2·atan(3/127)≈0.0472 rad;
//  该量化差是 Q1.7 定点硬件的诚实误差 (与 python/rust 弦重放同族)。
//  末拍输出用"下一步组合"捕获 (无一拍滞后)。
// ═══════════════════════════════════════════════════════════════════════
`timescale 1ns/1ps
`include "cn_pkg.vh"

module cn_cont_lane (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,
    input  wire [1:0] axis_sel,       // 0=X 1=Y 2=Z
    input  wire [7:0] cfg_ticks,
    input  wire [7:0] a_re_in,  a_im_in,
    input  wire [7:0] b_re_in,  b_im_in,
    output reg  [7:0] a_re_out, a_im_out,
    output reg  [7:0] b_re_out, b_im_out,
    output reg        done,
    output reg  [15:0] ticks_done,
    output wire [31:0] debug
);

    reg running;
    reg [7:0] tick_cnt;
    reg [7:0] ar, ai, br, bi;
    reg [1:0] axis;
    reg [7:0] ticks;

    // 下一步状态 (组合)
    wire [31:0] nxt = cn_microstep(axis, {ar, ai, br, bi});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            running <= 0; done <= 0; tick_cnt <= 0;
            ar <= 0; ai <= 0; br <= 0; bi <= 0;
            axis <= 0; ticks <= 0;
            a_re_out <= 0; a_im_out <= 0; b_re_out <= 0; b_im_out <= 0;
            ticks_done <= 0;
        end else begin
            done <= 0;
            if (start && !running) begin
                running <= 1;
                tick_cnt <= 0;
                ar <= a_re_in; ai <= a_im_in; br <= b_re_in; bi <= b_im_in;
                axis <= axis_sel; ticks <= cfg_ticks;
            end else if (running) begin
                tick_cnt <= tick_cnt + 1;
                {ar, ai, br, bi} <= nxt;
                if (tick_cnt + 1 >= ticks) begin
                    running <= 0;
                    done <= 1;
                    {a_re_out, a_im_out, b_re_out, b_im_out} <= nxt;
                    ticks_done <= {8'd0, tick_cnt} + 1;
                end
            end
        end
    end

    // ── 微旋转: R(δ) 乘 Q1.7 态 (32-bit 乘累加, 无溢出) ──
    function [31:0] cn_microstep;
        input [1:0] ax;
        input [31:0] st;
        reg signed [31:0] m00r, m00i, m01r, m01i, m10r, m10i, m11r, m11i;
        reg signed [31:0] t0r, t0i, t1r, t1i;
        reg signed [7:0] v0r, v0i, v1r, v1i;
        begin
            v0r = st[31:24]; v0i = st[23:16]; v1r = st[15:8]; v1i = st[7:0];
            m00r = 32'sd127; m00i = 0; m01r = 0; m01i = 0; m10r = 0; m10i = 0; m11r = 32'sd127; m11i = 0;
            if (ax == 2'd0) begin       // 绕 X: [[c, -is], [-is, c]]
                m01i = -32'sd3; m10i = -32'sd3;
            end else if (ax == 2'd1) begin  // 绕 Y: [[c, -s], [s, c]]
                m01r = -32'sd3; m10r = 32'sd3;
            end
            // 复乘累加 (Q2.14)
            t0r = m00r*v0r - m00i*v0i + m01r*v1r - m01i*v1i;
            t0i = m00r*v0i + m00i*v0r + m01r*v1i + m01i*v1r;
            t1r = m10r*v0r - m10i*v0i + m11r*v1r - m11i*v1i;
            t1i = m10r*v0i + m10i*v0r + m11r*v1i + m11i*v1r;
            cn_microstep = {cn_round(t0r), cn_round(t0i), cn_round(t1r), cn_round(t1i)};
        end
    endfunction

    // Q2.14 → Q1.7: (x + 64) >>> 7, 饱和
    function [7:0] cn_round;
        input signed [31:0] x;
        reg signed [31:0] t, q;
        begin
            t = x + 32'sd64;
            q = t >>> 7;
            if (q > 32'sd127)      cn_round = 8'sh7F;
            else if (q < -32'sd128) cn_round = 8'sh80;
            else cn_round = q[7:0];
        end
    endfunction

    assign debug = {axis, 6'd0, running, done, tick_cnt, ticks};
endmodule