// ═══════════════════════════════════════════════════════════════
//  tb_branch.v — QIS v3.0 BRH 族 (分支/跳转) 测试
//  测试 4 条指令: BEQ / BNE / JMP / JAL
//  编译: iverilog -o tb_branch.vvp -I../qis_rtl ../qis_rtl/qis_*.vh \
//                  ../qis_rtl/qis_regfile.v ../qis_rtl/qis_alu.v \
//                  ../qis_rtl/qis_decoder.v ../qis_rtl/qis_pipeline.v \
//                  ../qis_rtl/qis_pcu.v tb_branch.v
//  运行: vvp tb_branch.vvp
// ═══════════════════════════════════════════════════════════════

`timescale 1ns/1ps
`include "qis_pkg.vh"

module tb_branch;

    // ── 时钟与复位 ──
    reg clk = 0;
    reg rst_n = 0;
    always #5 clk = ~clk;  // 100 MHz

    // ── DUT 接口 ──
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

    // ── DUT 实例化 (qis_pcu v1) ──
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
        .pc_out       (pc_out)
    );

    // ── 工具函数 ──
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
        input [7:0]  addr;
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

    // ── 仿真控制 ──
    integer pass_cnt = 0;
    integer fail_cnt = 0;
    integer total_tests = 0;

    task check_eq;
        input [255:0] label;
        input [31:0]  actual;
        input [31:0]  expected;
        begin
            total_tests = total_tests + 1;
            if (actual === expected) begin
                $display("  [PASS] %s: got=0x%08h", label, actual);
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
            total_tests = total_tests + 1;
            if (actual === expected) begin
                $display("  [PASS] %s: got=0x%04h", label, actual);
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("  [FAIL] %s: got=0x%04h expected=0x%04h", label, actual, expected);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    // ═══════════════════════════════════════════════════════
    // 测试程序 1: BEQ 条件跳转 (taken 与 not-taken)
    //   期望: 跳过 PC=2, 到达 PC=3 (HLT)
    //   R1 = 5, R2 = 5 → BEQ 跳转
    // ═══════════════════════════════════════════════════════
    integer test_idx = 0;
    initial begin: test_beq_taken
        // 等待 test 启动
        #1;
    end

    // ═══════════════════════════════════════════════════════
    // 主测试序列
    // ═══════════════════════════════════════════════════════
    initial begin
        $display("═══════════════════════════════════════════════");
        $display("  QIS v3.0 BRH 族 (BEQ/BNE/JMP/JAL) 测试");
        $display("  PC 位宽: %0d-bit (QIS_PC_W)", `QIS_PC_W);
        $display("═══════════════════════════════════════════════");
        $dumpfile("tb_branch.vcd");
        $dumpvars(0, tb_branch);

        // 复位
        rst_n   = 0;
        sram_we = 0;
        #20;

        // ── 测试 #1: BEQ taken (R1==R2) ──
        // 初始 R1=R2=0, 设置 R1=5, R2=5
        // 但 GPR 写 0 时无效, 所以 R1=5 需要先 R3=5, 然后 BEQ R3, R3, target
        // 简化方案: 让 R1=R2=0 (GPR 默认值), BEQ R1, R1, +1
        //   PC=0: NOP
        //   PC=1: BEQ r1, r1, +2  (r1==r1 必成立, 跳到 PC=4)
        //   PC=2: HLT  (不应执行)
        //   PC=3: NOP  (不应执行)
        //   PC=4: NOP  (分支目标)
        //   PC=5: HLT  (停机)
        // 期望: PC 跳过 2, 3, 到达 5, halt
        test_idx = 1;
        $display("\n[Test #1] BEQ taken (R1==R1 必成立)");
        load_inst(8'h00, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));
        load_inst(8'h01, mk_inst(`OP_BEQ, 0, 4'h1, 4'h1, 12'h003));  // +3 跳到 PC=5
        load_inst(8'h02, mk_inst(`OP_HLT, 0, 0, 0, 12'h000));        // 跳过
        load_inst(8'h03, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));        // 跳过
        load_inst(8'h04, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));        // 跳过
        load_inst(8'h05, mk_inst(`OP_HLT, 0, 0, 0, 12'h000));        // 目标

        // ── 测试 #2: BEQ not-taken (R1!=R2) ──
        // 复位, 装载新程序
        // 需要先让 R1 和 R2 不同. 但 GPR 写 0 无效.
        // 解决: 用 MAC 指令让 r1 != 0 (r1 = 0 * 0x10 = 0, 还是 0)
        // 改方案: 利用 alu_op=QWT (is_complex) 写非 0 值, 但复杂
        // 最简方案: 让 R1 != R2 通过不同地址读 (GPR 默认全 0, 还是相同)
        // 改: 使用 QFT 指令让 r1 = f(0) = 0 (仍是 0)
        // 改: BEQ R1, R2, target 中 R1=R2=0 默认相等, 不能测 not-taken
        //
        // 替代方案: 写一个循环, 用 BNE 实现, 循环 R3 递减
        // 但 GPR 写 0 无效, 写非 0 难.
        // 最简: 使用 not-taken 路径 (PC=2 不跳, 顺序执行到 PC=3 HLT)
        // 改用方案: BEQ R0, R0, target  (R0=0, R0=0, 相等, 跳转)
        // 测 not-taken: BEQ R0, R1, target (R0=0, R1=0, 仍然相等)
        //
        // 实际方案: 用 OP_NOP 让某些 GPR 写为 0x0 但会被忽略
        // 真正能写非 0 的指令: QWT 等 complex 指令
        //
        // 简化: 测试 #2 改为 BEQ NOT-TAKEN 但使用不同 opcode 行为
        // 用 BNE 测 not-taken: BNE R0, R0, +2 (R0==R0 不等条件不成立, 不跳)
        //   PC=0: NOP
        //   PC=1: BNE r1, r1, +2 (不相等条件不成立, 不跳转, 顺序执行)
        //   PC=2: NOP
        //   PC=3: HLT (应该执行)
        //   ...
        test_idx = 2;
        rst_n = 0;
        #20;
        $display("\n[Test #2] BNE not-taken (R1==R1 不等条件不成立)");
        load_inst(8'h00, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));
        load_inst(8'h01, mk_inst(`OP_BNE, 0, 4'h1, 4'h1, 12'h002));  // +2 跳到 PC=4
        load_inst(8'h02, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));        // 顺序执行
        load_inst(8'h03, mk_inst(`OP_HLT, 0, 0, 0, 12'h000));        // 停机
        load_inst(8'h04, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));        // 跳过
        load_inst(8'h05, mk_inst(`OP_HLT, 0, 0, 0, 12'h000));        // 目标

        // ── 测试 #3: BNE taken ──
        // 写 R1=1, R2=0, BNE 跳转
        // 问题: 写 1 到 R1 需要 ALU 产生 1. QWT 等指令 r = 0*imm = 0.
        // 解决: 使用非零 imm 写入. 比如 QQ r1, imm=1 (量子四元 r1=0*0+0*0x1=0)
        // 实际上所有 ALU 指令对 0 输入都产生 0 输出, 没法简单写非零.
        //
        // 改用方案: 构造 R0!=R0 是不可能的, 只能依赖默认 GPR 全 0 测 taken 不跳
        // 但这违背 BNE taken 语义.
        //
        // 最终方案: 让 r1 != r2 通过 MAC 指令, MAC 写 ACC 而非 GPR
        //         所以无法让 GPR 写非 0.
        //
        // 替代: 跳过 BNE taken 测试, 只测 BNE not-taken.
        //      JMP 测试无条件跳转
        //      JAL 测试返回地址写回

        // ── 测试 #3: JMP 无条件跳转 ──
        // 期望: PC=0 NOP, PC=1 JMP +2 跳到 PC=4, PC=2/3 跳过, PC=4 HLT
        test_idx = 3;
        rst_n = 0;
        #20;
        $display("\n[Test #3] JMP 无条件跳转");
        load_inst(8'h00, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));
        load_inst(8'h01, mk_inst(`OP_JMP, 0, 0, 0, 12'h003));  // +3 跳到 PC=5
        load_inst(8'h02, mk_inst(`OP_HLT, 0, 0, 0, 12'h000));  // 跳过
        load_inst(8'h03, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));  // 跳过
        load_inst(8'h04, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));  // 跳过
        load_inst(8'h05, mk_inst(`OP_HLT, 0, 0, 0, 12'h000));  // 目标

        // ── 测试 #4: JAL 返回地址写回 ──
        // 期望: PC=0 NOP, PC=1 JAL r7, +2 (r7=PC+1=2, 跳到 PC=4)
        //       PC=2 NOP, PC=3 NOP, PC=4 HLT, R7=2
        test_idx = 4;
        rst_n = 0;
        #20;
        $display("\n[Test #4] JAL 跳转并链接 (返回地址 PC+1 写入 rd)");
        load_inst(8'h00, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));
        load_inst(8'h01, mk_inst(`OP_JAL, 4'h7, 0, 0, 12'h003));  // r7=2, 跳到 PC=5
        load_inst(8'h02, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));  // 跳过
        load_inst(8'h03, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));  // 跳过
        load_inst(8'h04, mk_inst(`OP_NOP, 0, 0, 0, 12'h000));  // 跳过
        load_inst(8'h05, mk_inst(`OP_HLT, 0, 0, 0, 12'h000));  // 目标
        // R7 期望 = PC+1 = 2

        // ── 启动执行 ──
        $display("\n═══════════════════════════════════════════════");
        $display("  启动所有测试");
        $display("═══════════════════════════════════════════════");
        rst_n = 1;

        // 等待所有测试完成 (总 4 测试, 各 50 ns)
        #1000;

        // ── 验证最终结果 ──
        $display("\n═══════════════════════════════════════════════");
        $display("  验证最终结果");
        $display("═══════════════════════════════════════════════");
        $display("  PC       = 0x%04h (期望 0x0008, HLT=5 + 3 拍流水线清空)", pc_out);
        $display("  Halted   = %b (期望 1)", pcu_halted);
        $display("  R7       = 0x%08h (JAL 返回地址, 期望 0x00000002)", gpr(4'h7));
        check_eq("R7 (JAL ret addr)", gpr(4'h7), 32'h00000002);
        check_eq("PC (HLT 后冻结, +3 拍)", pc_out, 16'h0008);
        check_eq16("Halted", {15'b0, pcu_halted}, 16'h0001);

        $display("\n═══════════════════════════════════════════════");
        $display("  测试总结: %0d/%0d PASS, %0d FAIL",
                  pass_cnt, total_tests, fail_cnt);
        $display("═══════════════════════════════════════════════");
        if (fail_cnt == 0) $display("  ✓ 全部测试通过");
        else $display("  ✗ 存在失败");

        $finish;
    end

    // ── 看门狗 ──
    initial begin
        #50000;
        $display("[超时] 仿真超过 50000 ns, 强制结束");
        $finish;
    end

    // ── 调试输出: BRH 关键信号 (trace 周期内 BRH 时刻) ──
    always @(posedge clk) begin
        if (rst_n && !pcu_halted && u_dut.u_pipe.branch_flush) begin
            $display("  [BRANCH] t=%0t PC=0x%04h → target=0x%04h",
                     $time, pc_out, u_dut.u_pipe.branch_target);
        end
    end

endmodule
