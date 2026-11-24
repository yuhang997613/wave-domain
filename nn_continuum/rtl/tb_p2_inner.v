// ======================================================================
//  tb_p2_inner.v - T4 cosim 内环: cn_wave_accel12 链式执行策略定点波层
//  python/t4_inner.py 生成 (python/t4_out/):
//    frames.mem   : 2 微批 × 72 lane 帧 (Q1.7 实部 counts; im=0), addr b*72+l
//    cfg.mem      : k0 k1 k2 cfg_b (Q1.7 signed bytes)
//    exp_s1..s4.mem : WCONV/ACT_CU/WPOOL/WNORM 每 stage 期望 (mirror, 2 微批 × 72)
//  链: 每微批 mode0(WCONV)->mode3(ACT_CU)->mode1(WPOOL)->mode2(WNORM), 后一级输入
//   = 前一级 RTL 输出 (真硬件闭环); 每 stage 与期望 ±2 LSB 比较, 打印逐微批 PASS/FAIL
// ======================================================================
`timescale 1ns/1ps
`include "cn_pkg.vh"
module tb_p2_inner;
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

    integer i, b, s;
    integer diff, mm;
    integer batch_pass = 0, batch_fail = 0;
    integer stage_mm [0:3];       // 每 stage 超差 lane 数 (当前微批)
    reg [7:0] cfg [0:3];
    reg [7:0] frames [0:143];
    reg [7:0] exp1 [0:143];       // s1 WCONV
    reg [7:0] exp2 [0:143];       // s2 ACT_CU
    reg [7:0] exp3 [0:143];       // s3 WPOOL
    reg [7:0] exp4 [0:143];       // s4 WNORM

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

    // 装载微批 b 帧到输入总线 (lane = d*12+f, 字节序低 lane 在低位)
    task load_frame;
        input integer b;
        begin
            xr_p = 576'd0;
            for (i = 0; i < 72; i = i + 1)
                xr_p[i*8 +: 8] = frames[b*72 + i];
            xi_p = 576'd0;
        end
    endtask

    // 比较当前 yr_p 与期望数组 (addr b*72+l), ±2 LSB; 返回超差 lane 数
    task chk;
        input integer b;
        input integer arr;
        output integer mmo;
        reg [7:0] ev;
        begin
            mmo = 0;
            for (i = 0; i < 72; i = i + 1) begin
                if (arr == 1) ev = exp1[b*72 + i];
                else if (arr == 2) ev = exp2[b*72 + i];
                else if (arr == 3) ev = exp3[b*72 + i];
                else ev = exp4[b*72 + i];
                diff = $signed(yr_p[i*8 +: 8]) - $signed(ev);
                if (diff > 2 || diff < -2) begin
                    mmo = mmo + 1;
                    if (mmo <= 3)
                        $display("    lane %0d got=%0d exp=%0d (diff=%0d)", i, $signed(yr_p[i*8 +: 8]), $signed(ev), diff);
                end
            end
        end
    endtask

    initial begin
        k0 = 0; k1 = 0; k2 = 0; cb = 0;
        #20 rst_n = 1;
        #10;
        $readmemh("../python/t4_out/frames.mem", frames);
        $readmemh("../python/t4_out/cfg.mem", cfg);
        $readmemh("../python/t4_out/exp_s1_wconv.mem", exp1);
        $readmemh("../python/t4_out/exp_s2_act.mem", exp2);
        $readmemh("../python/t4_out/exp_s3_pool.mem", exp3);
        $readmemh("../python/t4_out/exp_s4_norm.mem", exp4);
        k0 = cfg[0]; k1 = cfg[1]; k2 = cfg[2]; cb = cfg[3];
        $display("t4 inner: cfg k0=%0d k1=%0d k2=%0d b=%0d", $signed(k0), $signed(k1), $signed(k2), $signed(cb));

        for (b = 0; b < 2; b = b + 1) begin
            // stage1 WCONV (mode0)
            load_frame(b);
            run_once(2'd0);
            chk(b, 1, stage_mm[0]);
            // stage2 ACT_CU (mode3): 输入 = 前级 RTL 输出
            xr_p = yr_p; xi_p = yi_p;
            run_once(2'd3);
            chk(b, 2, stage_mm[1]);
            // stage3 WPOOL (mode1)
            xr_p = yr_p; xi_p = yi_p;
            run_once(2'd1);
            chk(b, 3, stage_mm[2]);
            // stage4 WNORM (mode2)
            xr_p = yr_p; xi_p = yi_p;
            run_once(2'd2);
            chk(b, 4, stage_mm[3]);

            mm = stage_mm[0] + stage_mm[1] + stage_mm[2] + stage_mm[3];
            if (mm == 0) begin
                $display("PASS micro-batch %0d: wconv/act/pool/norm all 72 lanes within ±2 LSB", b + 1);
                batch_pass = batch_pass + 1;
            end else begin
                $display("FAIL micro-batch %0d: wconv/act/pool/norm mismatches = %0d/%0d/%0d/%0d", b + 1, stage_mm[0], stage_mm[1], stage_mm[2], stage_mm[3]);
                batch_fail = batch_fail + 1;
            end
        end
        $display("==== tb_p2_inner: %0d/2 micro-batches PASS (per-stage tolerance ±2 LSB) ====", batch_pass);
        if (batch_pass == 2 && batch_fail == 0) begin
            $display("T4 INNER LOOP PASSED");
            $finish(0);
        end else begin
            $display("T4 INNER LOOP FAILED");
            $finish(1);
        end
    end
endmodule
