// ═══════════════════════════════════════════════════════════════════════
//  cn_qtm_sched.v — QTM 独立 qubit 调度 (RTL 镜像)
//  双解释通道调度: 离散通道 (cn_gate_lane) × 连续通道 (cn_cont_lane),
//  两个 qubit 槽位 (slot A 离散 / slot B 连续) 由本调度器独立发 token;
//  tune_delta 端口 = 动态直接调控调优 (RTL 侧可写调优寄存器): 连续实验的
//  微步数 cfg_ticks = 基准 + tune_delta, 控制器可借此实时改变脉冲面积。
// ═══════════════════════════════════════════════════════════════════════
`timescale 1ns/1ps
`include "cn_pkg.vh"

module cn_qtm_sched (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       go,
    input  wire [1:0] exp_sel,      // 0=离散H  1=连续π/2  2=连续π  3=连续π+tune
    input  wire [7:0] tune_delta,   // 有符号微步数增量 (连续实验)
    // 结果总线 (当前实验末态, Q1.7 复对)
    output reg  [7:0] res_a_re, res_a_im, res_b_re, res_b_im,
    output reg        busy,
    output reg        done,
    output reg  [15:0] slots_served,
    output reg  [15:0] cont_ticks_total,
    output wire [31:0] debug
);

    localparam S_IDLE = 0, S_START = 1, S_WAIT = 2, S_LATCH = 3, S_DONE = 4;
    reg [2:0] state;
    reg [7:0] psi_a_re, psi_a_im, psi_b_re, psi_b_im;  // 槽位态 (|0⟩ 出发)
    reg [7:0] ticks_used;

    // ── 槽位 B: 连续通道实例 ──
    wire [7:0] ca_re, ca_im, cb_re, cb_im;
    wire       c_done;
    cn_cont_lane u_cont (
        .clk(clk), .rst_n(rst_n),
        .start(state == S_START && exp_sel != 2'd0),
        .axis_sel(2'd0),
        .cfg_ticks(ticks_used),
        .a_re_in(psi_a_re), .a_im_in(psi_a_im),
        .b_re_in(psi_b_re), .b_im_in(psi_b_im),
        .a_re_out(ca_re), .a_im_out(ca_im), .b_re_out(cb_re), .b_im_out(cb_im),
        .done(c_done),
        .ticks_done(),
        .debug()
    );

    // ── 槽位 A: 离散通道实例 ──
    wire [7:0] ga_re, ga_im, gb_re, gb_im;
    wire       g_done;
    cn_gate_lane u_gate (
        .clk(clk), .rst_n(rst_n),
        .start(state == S_START && exp_sel == 2'd0),
        .gate_sel(4'd1),
        .a_re_in(psi_a_re), .a_im_in(psi_a_im),
        .b_re_in(psi_b_re), .b_im_in(psi_b_im),
        .a_re_out(ga_re), .a_im_out(ga_im), .b_re_out(gb_re), .b_im_out(gb_im),
        .done(g_done),
        .debug()
    );

    wire lane_done = (exp_sel == 2'd0) ? g_done : c_done;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            busy <= 1'b0; done <= 1'b0;
            slots_served <= 16'd0; cont_ticks_total <= 16'd0;
            res_a_re <= 8'd0; res_a_im <= 8'd0; res_b_re <= 8'd0; res_b_im <= 8'd0;
            psi_a_re <= 8'sh7F; psi_a_im <= 8'sd0; psi_b_re <= 8'sd0; psi_b_im <= 8'sd0;
            ticks_used <= 8'd32;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (go) begin
                        state <= S_START;
                        busy <= 1'b1;
                        // 每轮从 |0⟩ 出发 (双槽复位)
                        psi_a_re <= 8'sh7F; psi_a_im <= 8'sd0;
                        psi_b_re <= 8'sd0; psi_b_im <= 8'sd0;
                        case (exp_sel)
                            2'd1: ticks_used <= `CN_TICKS_HALFPI;
                            2'd2: ticks_used <= `CN_TICKS_PI;
                            2'd3: ticks_used <= `CN_TICKS_PI + $signed(tune_delta);
                            default: ticks_used <= 8'd0;
                        endcase
                    end
                end
                S_START: begin
                    state <= S_WAIT;
                end
                S_WAIT: begin
                    if (lane_done) begin
                        state <= S_LATCH;
                        if (exp_sel == 2'd0) begin
                            res_a_re <= ga_re; res_a_im <= ga_im;
                            res_b_re <= gb_re; res_b_im <= gb_im;
                        end else begin
                            res_a_re <= ca_re; res_a_im <= ca_im;
                            res_b_re <= cb_re; res_b_im <= cb_im;
                        end
                    end
                end
                S_LATCH: begin
                    state <= S_DONE;
                    slots_served <= slots_served + 16'd1;
                    cont_ticks_total <= cont_ticks_total + {8'd0, ticks_used};
                end
                S_DONE: begin
                    state <= S_IDLE;
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            endcase
        end
    end
    assign debug = {state, busy, done, 5'd0, ticks_used};
endmodule