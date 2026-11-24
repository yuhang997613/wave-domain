// tb_wave_accel12.v — cn_wave_accel12 单元验证: mode0 WCONV / mode1 WPOOL / mode2 WNORM / mode3 ACT_CU
// 判据 (F=12, k=(32,64,32)=Q1.7 (0.25,0.5,0.25), 帧 im=0):
//   WCONV: d0 直流 64 → r17(8192)=64 精确; d1 斜坡 f·8, f=3: 0.25·16+0.5·24+0.25·32=24 精确
//   WPOOL: d0[0]=64, d1[0]=0, d1[11]=88 (逐像 amag, im=0 时 |z|=|re| 精确)
//   WNORM: d1 均幅 (0..88 均 44) → 除数 45; f0=0, f11=88·128/45→饱和 127, f3=24·128/45=68
//   ACT_CU: b=16: z=64→80 (相位保持/增益 (64+16)/64), z=-64→-80, z=16→32 (放大 2×);
//           b=-24: z=16 (|z|+b<0)→0 门置零, z=64→40, z=-64→-40
`timescale 1ns/1ps
`include "cn_pkg.vh"
module tb_wave_accel12;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0;
    reg start;
    reg [1:0] mode;
    reg [7:0] k0, k1, k2, cb;
    reg [575:0] xr_p, xi_p;
    wire [575:0] yr_p, yi_p;
    wire done;

    cn_wave_accel12 u (
        .clk(clk), .rst_n(rst_n), .start(start), .mode(mode),
        .cfg_k0(k0), .cfg_k1(k1), .cfg_k2(k2), .cfg_b(cb),
        .x_re_p(xr_p), .x_im_p(xi_p), .y_re_p(yr_p), .y_im_p(yi_p), .done(done)
    );

    integer pass = 0, fail = 0;
    integer d, f, idx;

    // 设定测试帧: d0=全64, d1=斜坡 8·f (0..88), 其余 0 (xi 全 0)
    task set_frame;
        begin
            xr_p = 576'd0;
            for (d = 0; d < 6; d = d + 1)
                for (f = 0; f < 12; f = f + 1) begin
                    idx = d * 12 + f;
                    if (d == 0) xr_p[idx*8 +: 8] = 8'sd64;
                    if (d == 1) xr_p[idx*8 +: 8] = f * 8;
                end
            xi_p = 576'd0;
        end
    endtask

    task run_once;
        input [1:0] m;
        integer cyc;
        begin
            @(negedge clk);
            mode <= m; start <= 1;
            @(negedge clk);
            start <= 0;
            cyc = 0;
            while (!done && cyc < 60) begin
                @(posedge clk);
                cyc = cyc + 1;
            end
            @(negedge clk);
        end
    endtask

    // 8-bit lane 读辅助 (符号化数值显示用)
    function [7:0] lane;
        input integer li;
        begin lane = yr_p[li*8 +: 8]; end
    endfunction

    initial begin
        k0 = 8'sh20; k1 = 8'sh40; k2 = 8'sh20; cb = 8'sd0;
        #20 rst_n = 1;
        #10;

        // ---- P1 mode0 WCONV: 直流精确 + 斜坡精确 ----
        set_frame;
        run_once(2'd0);
        if (yr_p[3*8 +: 8] == 8'sd64 && yr_p[(12+3)*8 +: 8] == 8'sd24) begin
            $display("PASS mode0 WCONV dc[3]=%0d slope[15]=%0d", $signed(yr_p[3*8 +: 8]), $signed(yr_p[(12+3)*8 +: 8]));
            pass = pass + 1;
        end else begin
            $display("FAIL mode0 WCONV dc[3]=%0d slope[15]=%0d", $signed(yr_p[3*8 +: 8]), $signed(yr_p[(12+3)*8 +: 8]));
            fail = fail + 1;
        end

        // ---- P2 mode1 WPOOL: 幅度像 d0[0]=64 d1[0]=0 d1[11]=88 ----
        run_once(2'd1);
        if (yr_p[0*8 +: 8] == 8'sd64 && yr_p[12*8 +: 8] == 8'sd0 && yr_p[(12+11)*8 +: 8] == 8'sd88) begin
            $display("PASS mode1 WPOOL d0[0]=%0d d1[0]=%0d d1[11]=%0d",
                $signed(yr_p[0*8 +: 8]), $signed(yr_p[12*8 +: 8]), $signed(yr_p[(12+11)*8 +: 8]));
            pass = pass + 1;
        end else begin
            $display("FAIL mode1 WPOOL d0[0]=%0d d1[0]=%0d d1[11]=%0d",
                $signed(yr_p[0*8 +: 8]), $signed(yr_p[12*8 +: 8]), $signed(yr_p[(12+11)*8 +: 8]));
            fail = fail + 1;
        end

        // ---- P3 mode2 WNORM: d1 除均幅(45); f0→0, f11→饱和127, f3→68 ----
        run_once(2'd2);
        if (yr_p[12*8 +: 8] == 8'sd0 && yr_p[(12+11)*8 +: 8] == 8'sd127 && yr_p[(12+3)*8 +: 8] == 8'sd68) begin
            $display("PASS mode2 WNORM d1[0]=%0d d1[3]=%0d d1[11]=%0d",
                $signed(yr_p[12*8 +: 8]), $signed(yr_p[(12+3)*8 +: 8]), $signed(yr_p[(12+11)*8 +: 8]));
            pass = pass + 1;
        end else begin
            $display("FAIL mode2 WNORM d1[0]=%0d d1[3]=%0d d1[11]=%0d",
                $signed(yr_p[12*8 +: 8]), $signed(yr_p[(12+3)*8 +: 8]), $signed(yr_p[(12+11)*8 +: 8]));
            fail = fail + 1;
        end

        // ---- P4 mode3 ACT_CU: 相位保持+增益 / 幅度<b 门置零 ----
        // 专用帧: d2: f0=64 f1=-64 f2=16 (其余域 0; xi=0)
        xr_p = 576'd0;
        xr_p[(2*12+0)*8 +: 8] = 8'sd64;
        xr_p[(2*12+1)*8 +: 8] = -8'sd64;
        xr_p[(2*12+2)*8 +: 8] = 8'sd16;
        xi_p = 576'd0;
        cb = 8'sd16;
        run_once(2'd3);
        if (yr_p[(2*12+0)*8 +: 8] == 8'sd80 && yr_p[(2*12+1)*8 +: 8] == -8'sd80 && yr_p[(2*12+2)*8 +: 8] == 8'sd32) begin
            $display("PASS mode3 ACT_CU b=16: z64→%0d z-64→%0d z16→%0d",
                $signed(yr_p[(2*12+0)*8 +: 8]), $signed(yr_p[(2*12+1)*8 +: 8]), $signed(yr_p[(2*12+2)*8 +: 8]));
        end else begin
            $display("FAIL mode3 ACT_CU b=16: z64→%0d z-64→%0d z16→%0d",
                $signed(yr_p[(2*12+0)*8 +: 8]), $signed(yr_p[(2*12+1)*8 +: 8]), $signed(yr_p[(2*12+2)*8 +: 8]));
            fail = fail + 1;
        end
        cb = -8'sd24;
        run_once(2'd3);
        if (yr_p[(2*12+0)*8 +: 8] == 8'sd40 && yr_p[(2*12+1)*8 +: 8] == -8'sd40 && yr_p[(2*12+2)*8 +: 8] == 8'sd0) begin
            $display("PASS mode3 ACT_CU b=-24: z64→%0d z-64→%0d z16(|z|<b)→%0d",
                $signed(yr_p[(2*12+0)*8 +: 8]), $signed(yr_p[(2*12+1)*8 +: 8]), $signed(yr_p[(2*12+2)*8 +: 8]));
            pass = pass + 1;
        end else begin
            $display("FAIL mode3 ACT_CU b=-24: z64→%0d z-64→%0d z16(|z|<b)→%0d",
                $signed(yr_p[(2*12+0)*8 +: 8]), $signed(yr_p[(2*12+1)*8 +: 8]), $signed(yr_p[(2*12+2)*8 +: 8]));
            fail = fail + 1;
        end

        $display("==== cn_wave_accel12 (F=12): modes 0/1/2/3 -> %0d PASS / %0d FAIL ====", pass, fail);
        if (fail == 0) $display("WAVE ACCEL12 4-MODE VERIFICATION PASSED");
        else $display("WAVE ACCEL12 4-MODE VERIFICATION FAILED");
        $finish(fail == 0 ? 0 : 1);
    end
endmodule
