// tb_wave_accel.v — 扁平总线版测试: WCONV/WPOOL/WNORM
`timescale 1ns/1ps
`include "cn_pkg.vh"
module tb_wave_accel;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0;
    reg start;
    reg [1:0] mode;
    reg [7:0] k0, k1, k2;
    reg [383:0] xr_p, xi_p;
    wire [383:0] yr_p, yi_p;
    wire done;

    cn_wave_accel u (
        .clk(clk), .rst_n(rst_n), .start(start), .mode(mode),
        .cfg_k0(k0), .cfg_k1(k1), .cfg_k2(k2),
        .x_re_p(xr_p), .x_im_p(xi_p), .y_re_p(yr_p), .y_im_p(yi_p), .done(done)
    );

    integer pass = 0, fail = 0;
    integer d, f, idx;
    reg [7:0] val;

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

    initial begin
        // 域0: 全 64; 域1: 斜坡 0,16,32,...,112; 其余 0
        xr_p = 384'd0;
        xi_p = 384'd0;
        for (d = 0; d < 6; d = d + 1) begin
            for (f = 0; f < 8; f = f + 1) begin
                idx = d * 8 + f;
                if (d == 0) xr_p[idx*8 +: 8] = 8'sd64;
                if (d == 1) xr_p[idx*8 +: 8] = f * 16;
            end
        end
        k0 = 8'sh20; k1 = 8'sh40; k2 = 8'sh20;
        #20 rst_n = 1;
        #10;

        // T1 WCONV: 域0 直流 → 64·(0.25+0.5+0.25)=64; 域1 斜坡 f=3: 0.25·32+0.5·48+0.25·64 = 48
        run_once(2'd0);
        if (yr_p[3*8 +: 8] >= 60 && yr_p[3*8 +: 8] <= 68) begin
            $display("PASS WCONV dc[3]=%0d", $signed(yr_p[3*8 +: 8]));
            pass = pass + 1;
        end else begin
            $display("FAIL WCONV dc[3]=%0d", $signed(yr_p[3*8 +: 8]));
            fail = fail + 1;
        end
        if (yr_p[(8+3)*8 +: 8] == 48) begin
            $display("PASS WCONV slope[11]=%0d", $signed(yr_p[(8+3)*8 +: 8]));
            pass = pass + 1;
        end else begin
            $display("FAIL WCONV slope[11]=%0d", $signed(yr_p[(8+3)*8 +: 8]));
            fail = fail + 1;
        end
        // T2 WPOOL(每像幅度): 域0 全 64; 域1 像0=0 像7=112
        run_once(2'd1);
        if (yr_p[0*8 +: 8] >= 60 && yr_p[0*8 +: 8] <= 68
            && yr_p[8*8 +: 8] == 0 && $signed(yr_p[(8+7)*8 +: 8]) >= 104 && $signed(yr_p[(8+7)*8 +: 8]) <= 120) begin
            $display("PASS WPOOL d0[0]=%0d d1[0]=%0d d1[7]=%0d", $signed(yr_p[0*8 +: 8]), $signed(yr_p[8*8 +: 8]), $signed(yr_p[(8+7)*8 +: 8]));
            pass = pass + 1;
        end else begin
            $display("FAIL WPOOL d0[0]=%0d d1[0]=%0d d1[7]=%0d", $signed(yr_p[0*8 +: 8]), $signed(yr_p[8*8 +: 8]), $signed(yr_p[(8+7)*8 +: 8]));
            fail = fail + 1;
        end
        // T3 WNORM: 域1 像0 ≈ 0, 像7 = 112/56·128 饱和 ≈ 127? 112/56=2.0 → 2·128=256 → 饱和 127
        run_once(2'd2);
        if ($signed(yr_p[8*8 +: 8]) >= -8 && $signed(yr_p[8*8 +: 8]) <= 8 && $signed(yr_p[(8+7)*8 +: 8]) > 100) begin
            $display("PASS WNORM d1[0]=%0d d1[7]=%0d", $signed(yr_p[8*8 +: 8]), $signed(yr_p[(8+7)*8 +: 8]));
            pass = pass + 1;
        end else begin
            $display("FAIL WNORM d1[0]=%0d d1[7]=%0d", $signed(yr_p[8*8 +: 8]), $signed(yr_p[(8+7)*8 +: 8]));
            fail = fail + 1;
        end
        $display("==== cn_wave_accel: %0d PASS / %0d FAIL ====", pass, fail);
        if (fail == 0) $display("WAVE ACCEL VERIFICATION PASSED");
        else $display("WAVE ACCEL VERIFICATION FAILED");
        $finish(fail == 0 ? 0 : 1);
    end
endmodule