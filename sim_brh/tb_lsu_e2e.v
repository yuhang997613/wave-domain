// ═══════════════════════════════════════════════════════════════
//  tb_lsu_e2e.v — QIS v3.0 LD/ST 端到端测试 (RTL)
//
//  测试程序 (5 instructions, 指令索引 0-4):
//    [0] JAL r1, 1    → r1=PC+1=1, PC=2
//    [1] (skipped by JAL flush, this is the delay slot NOP in IMEM but flushed)
//    [2] ST r1, r0, 0 → mem[r0+0] = r1 = 1
//    [3] LD r2, r0, 0 → r2 = mem[0] = 1
//    [4] NOP
//    [5] HALT
//
//  但根据QSL编译器输出: 代码只有5条指令, JAL offset=1跳到PC=1? 不对.
//  编译器输出: JAL r1, @0008 (offset=1), NOP, ST, LD, NOP, HALT = 6 instructions
//  PC=0: JAL r1, imm=1 → r1=0+1=1, target=0+1+1=2, 跳转到PC=2
//  PC=1: NOP (被flush)
//  PC=2: ST r1, r0, 0
//  PC=3: LD r2, r0, 0
//  PC=4: NOP
//  PC=5: HALT
// ═══════════════════════════════════════════════════════════════

`timescale 1ns/1ps
`include "qis_pkg.vh"

module tb_lsu_e2e;

    reg clk;
    reg rst_n;

    reg                 sram_we;
    reg [`QIS_PC_W-1:0] sram_waddr;
    reg [`QIS_GPR_W-1:0]sram_wdata;
    wire [`QIS_GPR_W-1:0]sram_rdata;
    wire                out_barrier;
    wire                pcu_halted;
    wire [`QIS_GPR_W*16-1:0] gpr_dump;
    wire [`QIS_PSI_W*16-1:0] psi_dump;
    wire [`QIS_ACC_W-1:0]    acc_out;
    wire [`QIS_PC_W-1:0]     pc_out;

    integer cycle_cnt;
    integer pass_cnt, fail_cnt;

    // ── 时钟 ──
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // ── PCU DUT ──
    qis_pcu u_dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .pcu_active   (1'b1),
        .sram_we      (sram_we),
        .sram_waddr   (sram_waddr),
        .sram_wdata   (sram_wdata),
        .sram_rdata   (sram_rdata),
        .out_barrier  (out_barrier),
        .pcu_arrived_mask(4'b0),
        .stall_in     (1'b0),
        .pcu_halted   (pcu_halted),
        .irq_noc      (1'b0),
        .irq_timer    (1'b0),
        .trap_active  (),
        .gpr_dump     (gpr_dump),
        .psi_dump     (psi_dump),
        .acc_out      (acc_out),
        .pc_out       (pc_out)
    );

    function [31:0] mk_inst;
        input [7:0]  op;
        input [3:0]  rd;
        input [3:0]  rs1;
        input [3:0]  rs2;
        input [11:0] imm;
        begin
            mk_inst = {op, rd, rs1, rs2, imm};
        end
    endfunction

    task load_inst;
        input [15:0] idx;
        input [31:0] inst;
        begin
            @(negedge clk);
            sram_we = 1;
            sram_waddr = idx;
            sram_wdata = inst;
            @(negedge clk);
            sram_we = 0;
        end
    endtask

    function [31:0] gpr;
        input [3:0] idx;
        begin
            gpr = gpr_dump[idx*32 +: 32];
        end
    endfunction

    task check_eq32;
        input [255:0] name;
        input [31:0]  actual;
        input [31:0]  expected;
        begin
            if (actual === expected) begin
                $display("  [PASS] %s: 0x%08x", name, actual);
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("  [FAIL] %s: got 0x%08x, expected 0x%08x", name, actual, expected);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    // ── 周期计数 ──
    always @(posedge clk) begin
        if (!rst_n) cycle_cnt <= 0;
        else cycle_cnt <= cycle_cnt + 1;
    end

    // ── 主测试流程 ──
    initial begin
        $dumpfile("sim_brh/tb_lsu_e2e.vcd");
        $dumpvars(0, tb_lsu_e2e);

        rst_n = 0;
        sram_we = 0;
        sram_waddr = 0;
        sram_wdata = 0;
        pass_cnt = 0;
        fail_cnt = 0;
        cycle_cnt = 0;

        #20;

        $display("\n══════════════════════════════════════════════");
        $display("  QIS v3.0 LD/ST E2E Test (RTL)");
        $display("  PC width: 16-bit, DMEM: 4K×32-bit");
        $display("══════════════════════════════════════════════\n");

        // 先加载 IMEM (保持复位状态)
        $display("[Load] Loading 6 instructions into IMEM...");
        load_inst(16'd0, mk_inst(`OP_JAL, 4'h1, 4'h0, 4'h0, 12'h001));
        load_inst(16'd1, mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd2, mk_inst(`OP_ST,  4'h0, 4'h0, 4'h1, 12'h000));
        load_inst(16'd3, mk_inst(`OP_LD,  4'h2, 4'h0, 4'h0, 12'h000));
        load_inst(16'd4, mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd5, mk_inst(`OP_HLT, 4'h0, 4'h0, 4'h0, 12'h000));

        $display("\n[Run] De-asserting reset, starting execution...");
        @(posedge clk);
        rst_n = 1;

        // 等待 HLT 或超时
        fork
            begin: mon
                integer timeout;
                timeout = 0;
                while (!pcu_halted && timeout < 2000) begin
                    @(posedge clk);
                    timeout = timeout + 1;
                end
                if (pcu_halted)
                    $display("\n[HALT] Detected at cycle %0d, PC=0x%04h", cycle_cnt, pc_out);
                else
                    $display("\n[TIMEOUT] Did not halt within 2000ns");
            end
        join

        repeat(5) @(posedge clk);

        $display("\n══════════════════════════════════════════════");
        $display("  Verification");
        $display("══════════════════════════════════════════════");

        // r1 = JAL 返回地址 = PC+1 = 0+1 = 1 (指令索引)
        check_eq32("r1 (JAL link, expect inst index 1)", gpr(4'h1), 32'd1);

        // r2 = LD readback = mem[0] = r1 = 1
        check_eq32("r2 (LD readback from DMEM[0], expect 1)", gpr(4'h2), 32'd1);

        // r0 = 0 (zero register, should stay 0)
        check_eq32("r0 (zero register)", gpr(4'h0), 32'd0);

        check_eq32("Halted flag", {15'b0, pcu_halted}, 16'h0001);

        $display("\n══════════════════════════════════════════════");
        $display("  Result: %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
        $display("══════════════════════════════════════════════");

        if (fail_cnt == 0)
            $display("\n✓ RTL LD/ST E2E test PASSED\n");
        else
            $display("\n✗ RTL LD/ST E2E test FAILED\n");

        #100 $finish;
    end

endmodule
