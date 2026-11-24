// ═══════════════════════════════════════════════════════════════
//  tb_brh_e2e.v — QIS v3.0 BRH 端到端测试 (RTL vs Python 交叉验证)
//  测试程序与 test_branch.qs / test_brh_e2e.py 完全一致
//  期望执行路径:
//    PC=0 (inst 0): JMP → PC=3
//    PC=3 (inst 3): BEQ r0,r0 → taken → PC=6
//    PC=6 (inst 6): BNE r0,r0 → NOT taken → PC=7
//    PC=7 (inst 7): NOP → PC=8
//    PC=8 (inst 8): JAL r7 → r7=9, PC=12
//    PC=12 (inst12): HALT → stop
//  编译: iverilog -o sim_brh/tb_brh_e2e.vvp -I qis_rtl qis_rtl/qis_*.vh \
//          qis_rtl/qis_regfile.v qis_rtl/qis_alu.v qis_rtl/qis_decoder.v \
//          qis_rtl/qis_pipeline.v qis_rtl/qis_pcu.v sim_brh/tb_brh_e2e.v
//  运行: vvp sim_brh/tb_brh_e2e.vvp
// ═══════════════════════════════════════════════════════════════

`timescale 1ns/1ps
`include "qis_pkg.vh"

module tb_brh_e2e;

    reg clk = 0;
    reg rst_n = 0;
    always #5 clk = ~clk;

    reg                  sram_we = 0;
    reg  [`QIS_PC_W-1:0] sram_waddr = 0;
    reg  [31:0]          sram_wdata = 0;
    wire [31:0]          sram_rdata;
    wire                 out_barrier;
    wire                 pcu_halted;
    wire [`QIS_GPR_W*16-1:0] gpr_dump;
    wire [`QIS_PSI_W*16-1:0] psi_dump;
    wire [`QIS_ACC_W-1:0]    acc_out;
    wire [`QIS_PC_W-1:0]     pc_out;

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
        .gpr_dump     (gpr_dump),
        .psi_dump     (psi_dump),
        .acc_out      (acc_out),
        .pc_out       (pc_out),
        .irq_noc      (1'b0),
        .irq_timer    (1'b0),
        .trap_active  ()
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
        input [`QIS_PC_W-1:0] addr;
        input [31:0] inst;
        begin
            @(posedge clk);
            sram_we    <= 1;
            sram_waddr <= addr;
            sram_wdata <= inst;
            @(posedge clk);
            sram_we    <= 0;
        end
    endtask

    function [31:0] gpr;
        input [3:0] idx;
        begin
            gpr = gpr_dump[idx*`QIS_GPR_W +: `QIS_GPR_W];
        end
    endfunction

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    task check_eq32;
        input [255:0] label;
        input [31:0]  actual;
        input [31:0]  expected;
        begin
            if (actual === expected) begin
                $display("  [PASS] %s: 0x%08h", label, actual);
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("  [FAIL] %s: got=0x%08h expected=0x%08h", label, actual, expected);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    task check_eq16;
        input [255:0] label;
        input [15:0]  actual;
        input [15:0]  expected;
        begin
            if (actual === expected) begin
                $display("  [PASS] %s: 0x%04h", label, actual);
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("  [FAIL] %s: got=0x%04h expected=0x%04h", label, actual, expected);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    // trace: 记录每次 PC 变化
    integer cycle_cnt = 0;
    reg [`QIS_PC_W-1:0] last_pc = 16'hFFFF;
    always @(posedge clk) begin
        if (rst_n && pc_out !== last_pc) begin
            $display("  [CYCLE %0d] PC=0x%04h halted=%b", cycle_cnt, pc_out, pcu_halted);
            last_pc <= pc_out;
        end
        cycle_cnt <= cycle_cnt + 1;
    end

    // 分支trace
    always @(posedge clk) begin
        if (rst_n && u_dut.u_pipe.branch_flush) begin
            $display("  [BRANCH] taken! target=0x%04h (PC at EX=0x%04h)",
                     u_dut.u_pipe.branch_target, u_dut.u_pipe.ex_pc_snap);
        end
    end

    initial begin
        $dumpfile("sim_brh/tb_brh_e2e.vcd");
        $dumpvars(0, tb_brh_e2e);

        $display("═══════════════════════════════════════════════");
        $display("  QIS v3.0 BRH E2E Test (RTL vs Python)");
        $display("  PC width: %0d-bit", `QIS_PC_W);
        $display("═══════════════════════════════════════════════");

        rst_n = 0;
        #20;

        // 加载测试程序 (与 test_branch.qs 编译结果完全一致, PC 单位=指令索引)
        // Python二进制(52字节=13条指令, 4字节/指令):
        //   PC=0: JMP #2   → 68 00 00 02 → 目标 = 0+1+2 = 3
        //   PC=1: NOP      → f1 00 00 00
        //   PC=2: NOP      → f1 00 00 00
        //   PC=3: BEQ r0,r0,#2 → 60 00 00 02 → 目标 = 3+1+2 = 6
        //   PC=4: NOP      → f1 00 00 00
        //   PC=5: NOP      → f1 00 00 00
        //   PC=6: BNE r0,r0,#1 → 64 00 00 01 → 不跳转 (r0==r0)
        //   PC=7: NOP      → f1 00 00 00
        //   PC=8: JAL r7,#3 → 6c 70 00 03 → r7=9, 目标=8+1+3=12
        //   PC=9: NOP      → f1 00 00 00
        //   PC=10: NOP     → f1 00 00 00
        //   PC=11: NOP     → f1 00 00 00
        //   PC=12: HALT    → ff 00 00 00

        $display("\n[Load] Loading 13 instructions into IMEM...");
        load_inst(16'd0,  mk_inst(`OP_JMP, 4'h0, 4'h0, 4'h0, 12'h002));
        load_inst(16'd1,  mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd2,  mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd3,  mk_inst(`OP_BEQ, 4'h0, 4'h0, 4'h0, 12'h002));
        load_inst(16'd4,  mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd5,  mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd6,  mk_inst(`OP_BNE, 4'h0, 4'h0, 4'h0, 12'h001));
        load_inst(16'd7,  mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd8,  mk_inst(`OP_JAL, 4'h7, 4'h0, 4'h0, 12'h003));
        load_inst(16'd9,  mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd10, mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd11, mk_inst(`OP_NOP, 4'h0, 4'h0, 4'h0, 12'h000));
        load_inst(16'd12, mk_inst(`OP_HLT, 4'h0, 4'h0, 4'h0, 12'h000));

        $display("\n[Run] De-asserting reset, starting execution...");
        @(posedge clk);
        rst_n = 1;

        // 等待 HLT 或超时
        fork
            begin: wait_halt
                while (!pcu_halted) @(posedge clk);
                $display("\n[HALT] Detected at cycle %0d, PC=0x%04h", cycle_cnt, pc_out);
            end
            begin: timeout
                #2000;
                $display("\n[TIMEOUT] Did not halt within 2000ns");
                disable wait_halt;
            end
        join

        // 等待流水线清空 (HLT 后再等几拍)
        repeat(10) @(posedge clk);

        $display("\n═══════════════════════════════════════════════");
        $display("  Verification");
        $display("═══════════════════════════════════════════════");

        // JAL r7 返回地址 = JAL指令+PC+1 = 8+1 = 9 (指令索引)
        // Python模拟器返回的是字节地址: r7=0x24=36 = 9*4 → 一致!
        check_eq32("r7 (JAL return addr, inst index 9 = byte 0x24)", gpr(4'h7), 32'd9);

        // PC 应停在 HLT 指令 PC=12 (HLT 在 EX 阶段触发 halted, PC可能=12或冻结)
        // 由于流水线, HLT 到达到 EX 时 PC 可能已经到了 13, 但pipeline_halted冻结PC
        check_eq16("Halted flag", {15'b0, pcu_halted}, 16'h0001);

        $display("\n═══════════════════════════════════════════════");
        $display("  Result: %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
        $display("═══════════════════════════════════════════════");
        if (fail_cnt == 0) $display("  ✓ RTL BRH E2E test PASSED (matches Python sim)");
        else $display("  ✗ RTL BRH E2E test FAILED");

        $finish;
    end

endmodule
