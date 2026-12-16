`timescale 1ns/1ps

module mac_tb;

    logic clk;
    logic rst_n;
    logic enable;
    logic clear;
    logic [7:0] activation;
    logic signed [7:0] weight;
    logic signed [31:0] accumulator;
    integer pass_count = 0;

    mac dut(
        .clk(clk),
        .rst_n(rst_n),
        .enable(enable),
        .clear(clear),
        .activation(activation),
        .weight(weight),
        .accumulator(accumulator)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    initial begin
        $dumpfile("dump.vcd");
        $dumpvars(0, mac_tb); // Dumps all signals in 'mac_tb' and everything inside it
    end

    task automatic check_accumulator(
            input logic test_rst_n,
            input logic test_enable,
            input logic test_clear,
            input logic [7:0] test_activation,
            input logic signed [7:0] test_weight,
            input logic signed [31:0] expected
    );


        @(negedge clk);
        rst_n = test_rst_n;
        enable = test_enable;
        clear = test_clear;
        activation = test_activation;
        weight = test_weight;

        @(posedge clk);
        #1;
        if(expected === accumulator)begin
            $display("Test passed: Accumulator = %0d",accumulator);
            pass_count = pass_count + 1;
        end else begin
            $fatal(1,"Test failed: Expected = %0d  Actual = %0d", expected, accumulator);
        end
    endtask
        

    initial begin
        rst_n = 0;
        enable = 0;
        clear = 0;
        activation = 8'd0;
        weight = 8'sd0;

        // Waiting intentionally so that reset is applied properly.
        repeat(2) @(posedge clk);
        check_accumulator(0, 0, 0, 8'd0, 8'd0, 0);

        check_accumulator(1, 1, 0, 8'd200, -8'sd5, -1000);
        check_accumulator(1, 1, 0, 8'd100, 8'sd3, -700);
        check_accumulator(1, 0, 0, 8'd50, -8'sd2, -700);

        // Checking for clear priority
        check_accumulator(1, 1, 1, 8'd10, 8'sd4, 0);
        check_accumulator(1, 1, 0, 8'd10, 8'sd4, 40);

        // Checking for reset priority
        check_accumulator(0, 1, 0, 8'd10, 8'sd4, 0);
        check_accumulator(0, 1, 1, 8'd10, 8'sd4, 0);
        
        check_accumulator(1, 1, 0, 8'd10, 8'sd4, 40);
        check_accumulator(1, 0, 1, 8'd0, 8'sd0, 0);

        // Checking for max positive product
        check_accumulator(1, 1, 0, 8'd255, 8'sd127, 32385);
        check_accumulator(1, 0, 1, 8'd0, 8'sd0, 0);

        // Checking for min product
        check_accumulator(1, 1, 0, 8'd255, -8'sd128, -32640);
        check_accumulator(1, 0, 1, 8'd0, 8'sd0, 0);
        check_accumulator(1, 0, 0, 8'd0, 8'sd0, 0);

        // Checking for accumulator overflow condition
        // Whitebox test
        @(negedge clk);
        dut.accumulator = 32'sh7FFFFFFF;
        check_accumulator(1, 1, 0, 8'd1, 8'sd1, -2147483648);

        $display("No. of tests passed: %0d", pass_count);
        $finish;

    end

endmodule