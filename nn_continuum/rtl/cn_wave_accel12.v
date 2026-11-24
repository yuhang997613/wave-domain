// cn_wave_accel12.v — 波算子加速器功能模型 12像/域版 (6×12=72 lane, 扁平 576-bit 总线)
// 语义复制 cn_wave_accel.v (8-lane) 并扩展 F=12:
//   mode0 WCONV 3抽头实核复卷积 (cfg_k0..2, Q1.7; 零填充; r17 舍入)
//   mode1 WPOOL 逐像幅度 |z| ≈ max + 3/8·min (amag)
//   mode2 WNORM 逐域除以域均幅 (fdiv: x·128/(mean+1), 饱和)
//   mode3 ACT_CU modReLU (Q1.7, 偏置 cfg_b): out = (|z|+b>0)? z·(|z|+b)/|z| : 0
//        |z| 用 amag(max+3/8min) 近似; 相位保持 (re/im 各乘同一正增益)
//        z=0 (m==0) 或 (m+b)<=0 → 输出 0; 增益计算为单次 32bit 乘除 + r17 饱和
`timescale 1ns/1ps
`include "cn_pkg.vh"
module cn_wave_accel12 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [1:0]   mode,
    input  wire [7:0]   cfg_k0, cfg_k1, cfg_k2,
    input  wire [7:0]   cfg_b,          // mode3 ACT_CU 偏置 (Q1.7, 新增端口)
    input  wire [575:0] x_re_p,         // 72 lanes × 8 bit: lane = d*12+f
    input  wire [575:0] x_im_p,
    output reg  [575:0] y_re_p,
    output reg  [575:0] y_im_p,
    output reg          done
);
    localparam F = 12;        // 每域像数
    localparam NL = 72;       // 总 lane
    localparam W = 576;       // 总线位宽 NL*8

    reg busy;
    reg [1:0] m;
    reg [W-1:0] xr, xi;
    integer dd, ff, f2, idx;
    integer accsum;
    reg signed [31:0] acc, p, nm, mag;

    // amag: |z| 近似 = max(|re|,|im|) + 3/8·min(|re|,|im|), 上限 127
    function [7:0] amag;
        input [7:0] a, b;
        reg signed [15:0] ma, mb, mx, mn;
        begin
            ma = $signed(a); if (ma < 0) ma = -ma;
            mb = $signed(b); if (mb < 0) mb = -mb;
            mx = (ma > mb) ? ma : mb;
            mn = (ma > mb) ? mb : ma;
            mx = mx + (mn * 3) / 8;
            if (mx > 127) mx = 127;
            amag = mx[7:0];
        end
    endfunction

    // r17: Q1.7 舍入+饱和 ((v+64)>>>7, 饱和 [-128,127])
    function [7:0] r17;
        input signed [31:0] v;
        reg signed [31:0] t, q;
        begin
            t = v + 32'sd64;
            q = t >>> 7;
            if (q > 127) r17 = 8'sh7F;
            else if (q < -128) r17 = 8'sh80;
            else r17 = q[7:0];
        end
    endfunction

    // fdiv: Q1.7 除法 a·128/b (向零截断), 饱和; b 除数放宽到 16bit (mean+1<=128)
    function [7:0] fdiv;
        input [7:0] a;
        input [15:0] b;
        reg signed [31:0] aa, r;
        reg [15:0] bb;
        begin
            aa = $signed(a); bb = b;
            if (bb == 0) fdiv = 8'sh7F;
            else begin
                r = (aa * 128) / $signed({1'b0, bb});
                if (r > 127) fdiv = 8'sh7F;
                else if (r < -128) fdiv = 8'sh80;
                else fdiv = r[7:0];
            end
        end
    endfunction

    // cu_r17div: mode3 ACT_CU 除法 (全符号): y = r17( q·128 / mag )
    //   q = z·(|z|+b) 可负; mag = |z| 计数 > 0; 内部 48-bit 防溢出; 截断→r17 舍入+饱和
    function [7:0] cu_r17div;
        input signed [31:0] q;
        input [7:0] md;
        reg signed [47:0] qs;
        reg signed [31:0] r, t;
        begin
            qs = q;
            qs = qs * 128;
            r = qs / $signed({1'b0, md});
            t = r + 32'sd64;
            t = t >>> 7;
            if (t > 127) cu_r17div = 8'sh7F;
            else if (t < -128) cu_r17div = 8'sh80;
            else cu_r17div = t[7:0];
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 0; done <= 0; m <= 0;
        end else begin
            done <= 0;
            if (start && !busy) begin
                busy <= 1; m <= mode;
                xr <= x_re_p;
                xi <= x_im_p;
            end else if (busy) begin
                busy <= 0; done <= 1;
                for (dd = 0; dd < 6; dd = dd + 1) begin
                    for (ff = 0; ff < F; ff = ff + 1) begin
                        idx = dd * F + ff;
                        if (m == 2'd0) begin
                            // WCONV: y[f] = k0·x[f-1] + k1·x[f] + k2·x[f+1] (零填充)
                            acc = 0;
                            if (ff > 0) acc = acc + $signed(cfg_k0) * $signed(xr[(idx-1)*8 +: 8]);
                            acc = acc + $signed(cfg_k1) * $signed(xr[idx*8 +: 8]);
                            if (ff < F-1) acc = acc + $signed(cfg_k2) * $signed(xr[(idx+1)*8 +: 8]);
                            y_re_p[idx*8 +: 8] <= r17(acc);
                            acc = 0;
                            if (ff > 0) acc = acc + $signed(cfg_k0) * $signed(xi[(idx-1)*8 +: 8]);
                            acc = acc + $signed(cfg_k1) * $signed(xi[idx*8 +: 8]);
                            if (ff < F-1) acc = acc + $signed(cfg_k2) * $signed(xi[(idx+1)*8 +: 8]);
                            y_im_p[idx*8 +: 8] <= r17(acc);
                        end else if (m == 2'd1) begin
                            // WPOOL: 逐像幅度
                            y_re_p[idx*8 +: 8] <= amag(xr[idx*8 +: 8], xi[idx*8 +: 8]);
                            y_im_p[idx*8 +: 8] <= 8'd0;
                        end else if (m == 2'd2) begin
                            // WNORM: 每域除以域均幅 (12 像), y = x·128/(mean+1)
                            accsum = 0;
                            for (f2 = 0; f2 < F; f2 = f2 + 1) begin
                                accsum = accsum + amag(xr[(dd*F+f2)*8 +: 8], xi[(dd*F+f2)*8 +: 8]);
                            end
                            y_re_p[idx*8 +: 8] <= fdiv(xr[idx*8 +: 8], (accsum / F + 1));
                            y_im_p[idx*8 +: 8] <= fdiv(xi[idx*8 +: 8], (accsum / F + 1));
                        end else begin
                            // mode3 ACT_CU (modReLU, b=cfg_b Q1.7):
                            //   out = (|z|+b>0 && |z|>0) ? z·(|z|+b)/|z| : 0
                            //   out = r17( z·(|z|+b)·128 / |z| )  单次 32bit, 无预截断
                            mag = 32'sd0;
                            mag = amag(xr[idx*8 +: 8], xi[idx*8 +: 8]);
                            nm = mag + $signed(cfg_b);
                            if ((nm > 0) && (mag > 0)) begin
                                p = $signed(xr[idx*8 +: 8]) * nm;
                                y_re_p[idx*8 +: 8] <= cu_r17div(p, mag[7:0]);
                            end else begin
                                y_re_p[idx*8 +: 8] <= 8'sd0;
                            end
                            if ((nm > 0) && (mag > 0)) begin
                                p = $signed(xi[idx*8 +: 8]) * nm;
                                y_im_p[idx*8 +: 8] <= cu_r17div(p, mag[7:0]);
                            end else begin
                                y_im_p[idx*8 +: 8] <= 8'sd0;
                            end
                        end
                    end
                end
            end
        end
    end
endmodule
