// ═══════════════════════════════════════════════════════════════════════
//  tb_cn.v — nn_continuum RTL 验证平台
//  真实集成: 顶层实例化 cn_qtm_sched (内含 cn_gate_lane + cn_cont_lane),
//  cn_gate_lane 又实例化既有 qtm_gates.v (Q1.7 复门 ROM, 只读复用)。
//  实验:  T1 离散 H |  T2 连续 π/2 (H 近似) |  T3 连续 π |  T4 调优 −16 步
//  判据:  归一化读出概率 p1 = (b_re²+b_im²)/(a_re²+a_im²+b_re²+b_im²)
//         T1: p1 ≈ 0.500 (Q1.7 H 矩阵 (90,90) 归一化后精确 0.5)
//         T2: p1 ∈ [0.42, 0.54] (微旋转 Q1.7 量化: 每步 0.0472 rad ×32 ≈ 0.4768)
//         T3: p1 ≥ 0.97   (64 步 × 0.0472 = 3.023 rad ≈ π)
//         T4: p1 < 0.92   (tune −16 → 48 步 = 2.267 rad → p1 ≈ 0.824: 调优旋钮生效)
// ═══════════════════════════════════════════════════════════════════════
`timescale 1ns/1ps
`include "cn_pkg.vh"

module tb_cn;
    reg clk = 0;
    reg rst_n = 0;
    always #5 clk = ~clk;

    reg        go;
    reg  [1:0] exp_sel;
    reg  [7:0] tune_delta;
    wire [7:0] res_a_re, res_a_im, res_b_re, res_b_im;
    wire       busy, done;
    wire [15:0] slots_served, cont_ticks_total;
    wire [31:0] debug;

    cn_qtm_sched u_sched (
        .clk(clk), .rst_n(rst_n),
        .go(go), .exp_sel(exp_sel), .tune_delta(tune_delta),
        .res_a_re(res_a_re), .res_a_im(res_a_im),
        .res_b_re(res_b_re), .res_b_im(res_b_im),
        .busy(busy), .done(done),
        .slots_served(slots_served), .cont_ticks_total(cont_ticks_total),
        .debug(debug)
    );

    integer pass_cnt = 0;
    integer fail_cnt = 0;
    real p1;

    // 归一化读出概率 (千分位整数, 规避 iverilog real 语义差异)
    function integer p1_permille;
        input [7:0] ar, ai, br, bi;
        reg signed [15:0] sar, sai, sbr, sbi;
        reg signed [31:0] n2, b2;
        begin
            sar = $signed(ar); sai = $signed(ai); sbr = $signed(br); sbi = $signed(bi);
            n2 = sar*sar + sai*sai + sbr*sbr + sbi*sbi;
            b2 = sbr*sbr + sbi*sbi;
            if (n2 <= 0) p1_permille = -1;
            else p1_permille = (b2 * 32'd1000) / n2;
        end
    endfunction

    task run_exp;
        input [1:0] sel;
        input [7:0] tune;
        input [31:0] timeout;
        begin
            @(negedge clk);
            exp_sel <= sel;
            tune_delta <= tune;
            go <= 1'b1;
            @(negedge clk);
            go <= 1'b0;
            // 等待完成 (限时防死锁)
            fork
                begin : wait_done
                    wait (done);
                end
                begin : watchdog
                    #timeout;
                    $display("TIMEOUT exp_sel=%0d", sel);
                    $finish;
                end
            join_any
            disable wait_done;
            disable watchdog;
            @(negedge clk);
        end
    endtask

    task report;
        input [7:0] ar, ai, br, bi;
        input [15:0] exp;
        input integer lo, hi;
        input [63:0] name;
        integer p;
        begin
            p = p1_permille(ar, ai, br, bi);
            if (p >= lo && p <= hi) begin
                $display("PASS %0s p1_permille=%0d (a=(%0d,%0d) b=(%0d,%0d))", name, p, $signed(ar), $signed(ai), $signed(br), $signed(bi));
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("FAIL %0s p1_permille=%0d (a=(%0d,%0d) b=(%0d,%0d)) expected [%0d,%0d]", name, p, $signed(ar), $signed(ai), $signed(br), $signed(bi), lo, hi);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    initial begin
        $dumpfile("cn_tb.vcd");
        $dumpvars(0, tb_cn);
        go = 0; exp_sel = 0; tune_delta = 0;
        #30 rst_n = 1;
        #10;

        // T1: 离散 H (槽位 A)
        run_exp(2'd0, 8'd0, 1000);
        report(res_a_re, res_a_im, res_b_re, res_b_im, 1, 430, 570, "T1 discrete-H");

        // T2: 连续 π/2 (32 微步, 槽位 B)
        run_exp(2'd1, 8'd0, 5000);
        report(res_a_re, res_a_im, res_b_re, res_b_im, 1, 420, 540, "T2 cont-halfpi");

        // T3: 连续 π (64 微步)
        run_exp(2'd2, 8'd0, 5000);
        report(res_a_re, res_a_im, res_b_re, res_b_im, 1, 970, 1001, "T3 cont-pi");

        // T4: 调优 −16 步 (48 步 → p1 应显著下降: 旋钮生效)
        run_exp(2'd3, -8'sd16, 5000);
        report(res_a_re, res_a_im, res_b_re, res_b_im, 1, 0, 920, "T4 cont-tuned-48");

        $display("---- slots_served=%0d cont_ticks_total=%0d ----", slots_served, cont_ticks_total);
        if (slots_served == 4) begin
            $display("PASS scheduler served 4 experiments, no deadlock");
            pass_cnt = pass_cnt + 1;
        end else begin
            $display("FAIL scheduler slots_served=%0d", slots_served);
            fail_cnt = fail_cnt + 1;
        end
        $display("==== nn_continuum RTL: %0d PASS / %0d FAIL ====", pass_cnt, fail_cnt);
        if (fail_cnt == 0) begin
            $display("RTL VERIFICATION PASSED");
            $finish;
        end else begin
            $display("RTL VERIFICATION FAILED");
            $finish(1);
        end
    end
endmodule