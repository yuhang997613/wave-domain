// cn_wave_accel.v — 波算子加速器功能模型 (扁平 384-bit 数据总线版, iverilog 12 兼容)
`timescale 1ns/1ps
`include "cn_pkg.vh"
module cn_wave_accel (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [1:0]   mode,
    input  wire [7:0]   cfg_k0, cfg_k1, cfg_k2,
    input  wire [383:0] x_re_p,     // 48 lanes × 8 bit: lane = d*8+f
    input  wire [383:0] x_im_p,
    output reg  [383:0] y_re_p,
    output reg  [383:0] y_im_p,
    output reg          done
);

    reg busy;
    reg [1:0] m;
    reg [383:0] xr, xi;
    integer dd, ff, f2, idx;
    integer accsum;
    reg signed [31:0] acc;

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

    function [7:0] fdiv;
        input [7:0] a, b;
        reg signed [31:0] aa, bb, r;
        begin
            aa = $signed(a); bb = $signed(b);
            if (bb == 0) fdiv = 8'sh7F;
            else begin
                r = (aa * 128) / bb;
                if (r > 127) fdiv = 8'sh7F;
                else if (r < -128) fdiv = 8'sh80;
                else fdiv = r[7:0];
            end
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
                    for (ff = 0; ff < 8; ff = ff + 1) begin
                        idx = dd * 8 + ff;
                        if (m == 2'd0) begin
                            // WCONV: y[f] = k0·x[f-1] + k1·x[f] + k2·x[f+1] (零填充)
                            acc = 0;
                            if (ff > 0) acc = acc + $signed(cfg_k0) * $signed(xr[(idx-1)*8 +: 8]);
                            acc = acc + $signed(cfg_k1) * $signed(xr[idx*8 +: 8]);
                            if (ff < 7) acc = acc + $signed(cfg_k2) * $signed(xr[(idx+1)*8 +: 8]);
                            y_re_p[idx*8 +: 8] <= r17(acc);
                            acc = 0;
                            if (ff > 0) acc = acc + $signed(cfg_k0) * $signed(xi[(idx-1)*8 +: 8]);
                            acc = acc + $signed(cfg_k1) * $signed(xi[idx*8 +: 8]);
                            if (ff < 7) acc = acc + $signed(cfg_k2) * $signed(xi[(idx+1)*8 +: 8]);
                            y_im_p[idx*8 +: 8] <= r17(acc);
                        end else if (m == 2'd1) begin
                            y_re_p[idx*8 +: 8] <= amag(xr[idx*8 +: 8], xi[idx*8 +: 8]);
                            y_im_p[idx*8 +: 8] <= 8'd0;
                        end else begin
                            accsum = 0;
                            for (f2 = 0; f2 < 8; f2 = f2 + 1) begin
                                accsum = accsum + amag(xr[(dd*8+f2)*8 +: 8], xi[(dd*8+f2)*8 +: 8]);
                            end
                            y_re_p[idx*8 +: 8] <= fdiv(xr[idx*8 +: 8], (accsum / 8 + 1));
                            y_im_p[idx*8 +: 8] <= fdiv(xi[idx*8 +: 8], (accsum / 8 + 1));
                        end
                    end
                end
            end
        end
    end
endmodule