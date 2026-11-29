// 4-lane INT8 Multiply-Accumulate (MAC) Processing Element with ready/valid handshake.
// Accumulates 4 signed int8 pairs into a signed 32-bit accumulator without overflow.
`timescale 1ns/1ps

module pe_mac_dot4 (
    input  logic               clk,
    input  logic               rst_n,

    // Upstream input handshake
    input  logic               in_valid,
    output logic               in_ready,
    input  logic signed [7:0]  a0, a1, a2, a3,
    input  logic signed [7:0]  b0, b1, b2, b3,

    // Downstream output handshake
    output logic               out_valid,
    input  logic               out_ready,
    output logic signed [31:0] acc_out
);

    // 2-stage pipeline:
    // Stage 1 (register inputs / partial products) -> Stage 2 (sum tree to out_valid)
    // For crystal-clear ready/valid backpressure, single-entry skid-free holding register:
    logic signed [15:0] p0, p1, p2, p3;
    logic signed [31:0] sum_comb;

    assign in_ready = (!out_valid) || out_ready;

    always_comb begin
        p0 = $signed(a0) * $signed(b0);
        p1 = $signed(a1) * $signed(b1);
        p2 = $signed(a2) * $signed(b2);
        p3 = $signed(a3) * $signed(b3);
        sum_comb = $signed(p0) + $signed(p1) + $signed(p2) + $signed(p3);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            acc_out   <= 32'sd0;
        end else begin
            if (in_valid && in_ready) begin
                out_valid <= 1'b1;
                acc_out   <= sum_comb;
            end else if (out_valid && out_ready) begin
                out_valid <= 1'b0;
            end
        end
    end

endmodule
