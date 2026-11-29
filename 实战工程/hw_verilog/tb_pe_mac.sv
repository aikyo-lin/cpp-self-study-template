`timescale 1ns/1ps

module tb_pe_mac;
    logic clk = 0;
    always #5 clk = ~clk;

    logic rst_n;
    logic in_valid, in_ready;
    logic signed [7:0] a0, a1, a2, a3;
    logic signed [7:0] b0, b1, b2, b3;
    logic out_valid, out_ready;
    logic signed [31:0] acc_out;

    pe_mac_dot4 dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_ready(in_ready),
        .a0(a0), .a1(a1), .a2(a2), .a3(a3),
        .b0(b0), .b1(b1), .b2(b2), .b3(b3),
        .out_valid(out_valid), .out_ready(out_ready),
        .acc_out(acc_out)
    );

    integer fd;
    integer scan_rc;
    reg [7:0] va0, va1, va2, va3, vb0, vb1, vb2, vb3;
    reg [31:0] vexp;
    integer idx;
    integer errs;

    initial begin
        rst_n = 0;
        in_valid = 0;
        out_ready = 1;
        a0 = 0; a1 = 0; a2 = 0; a3 = 0;
        b0 = 0; b1 = 0; b2 = 0; b3 = 0;
        errs = 0;
        idx = 0;

        repeat (3) @(posedge clk);
        rst_n = 1;

        fd = $fopen("dot4_vectors.hex", "r");
        if (fd == 0) begin
            $display("ERROR: cannot open dot4_vectors.hex");
            $finish(1);
        end

        while (!$feof(fd)) begin
            scan_rc = $fscanf(fd, "%h %h %h %h %h %h %h %h %h\n",
                              va0, va1, va2, va3, vb0, vb1, vb2, vb3, vexp);
            if (scan_rc == 9) begin
                // Exercise backpressure on every 3rd vector!
                out_ready = (idx % 3 != 0);
                @(negedge clk);
                a0 = $signed(va0); a1 = $signed(va1); a2 = $signed(va2); a3 = $signed(va3);
                b0 = $signed(vb0); b1 = $signed(vb1); b2 = $signed(vb2); b3 = $signed(vb3);
                in_valid = 1'b1;

                // Wait until accepted
                @(posedge clk);
                while (!(in_valid && in_ready)) begin
                    @(negedge clk);
                    out_ready = 1'b1; // release backpressure
                    @(posedge clk);
                end

                @(negedge clk);
                in_valid = 1'b0;
                out_ready = 1'b1;

                // Wait for out_valid
                while (!out_valid) begin
                    @(posedge clk);
                end

                if (acc_out !== $signed(vexp)) begin
                    $display("MISMATCH idx=%0d got=%0d expected=%0d",
                             idx, $signed(acc_out), $signed(vexp));
                    errs = errs + 1;
                end
                idx = idx + 1;
            end
        end

        $fclose(fd);
        if (errs != 0) begin
            $display("FAILED with %0d mismatches", errs);
            $fatal(1);
        end
        $display("Verilog co-verification PASSED: %0d dot4 vectors matched bit-exact!", idx);
        $finish;
    end
endmodule
