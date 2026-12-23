`timescale 1ns/1ps

module requantize_tb;

    // DUT signals
    logic clk;
    logic rst_n;
    logic requantize_enable;
    logic signed [31:0] accumulator;
    logic [31:0] multiplier;
    logic [5:0] shift;
    logic [7:0] zero_point;
    logic [7:0] result;

    // Test counters
    integer pass_count = 0;
    integer directed_pass_count = 0;
    integer golden_pass_count = 0;
    integer vector_count = 0;

    // File handling variables
    integer file_handle;
    integer scan_status;

    // Python Golden Reference Verification variables
    integer test_rst_n;
    integer test_requantize_enable;
    integer test_accumulator;
    integer test_multiplier;
    integer test_shift;
    integer test_zero_point;
    integer test_expected;

    requantize dut(
        .clk(clk),
        .rst_n(rst_n),
        .requantize_enable(requantize_enable),
        .accumulator(accumulator),
        .multiplier(multiplier),
        .shift(shift),
        .zero_point(zero_point),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    // Waveform generation
    initial begin
        $dumpfile("dump_requantize.vcd");
        $dumpvars(0, requantize_tb); // Dumps all signals in 'requantize_tb' and everything inside it
    end

    // Used for directed test cases
    task automatic check_requantize(
                input logic test_rst_n,
                input logic test_enable, 
                input logic signed [31:0] test_accumulator,
                input logic [31:0] test_multiplier,
                input logic [5:0] test_shift,
                input logic [7:0] test_zero_point,
                input logic [7:0] expected_result
    );
        @(negedge clk);
        rst_n = test_rst_n;
        requantize_enable = test_enable;
        accumulator = test_accumulator;
        multiplier = test_multiplier;
        shift = test_shift;
        zero_point = test_zero_point;

        @(posedge clk);
        #1;
        if(expected_result === result)begin
            $display("Test passed: Result = %0d",result);
            pass_count = pass_count + 1;
        end else begin
            $fatal(1,"Test failed: Expected = %0d  Actual = %0d", expected_result, result);
        end

    endtask

    initial begin 

        // Initialize counters
        pass_count = 0;
        directed_pass_count = 0;
        golden_pass_count = 0;
        vector_count = 0;

        // Directed testcases

        rst_n = 0;
        requantize_enable = 0;
        accumulator = 32'sd0;
        multiplier = 32'd0;
        shift = 6'd1;
        zero_point = 8'd0;

        repeat(2) @(posedge clk);
        // Verifying reset behaviour
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        // Verifying enable behaviour
        check_requantize(1, 1, 32'sd100, 32'd200, 6'd6, 8'd0, 8'd255);
        // Verifying hold behaviour
        check_requantize(1, 0, -32'sd100, 32'd200, 6'd6, 8'd127, 8'd255);
        // Verifying reset piority
        check_requantize(0, 1, 32'sd100, 32'd200, 6'd6, 8'd0, 8'd0);
        // Verifying zero-point clamping 
        check_requantize(1, 1, -32'sd100, 32'd200, 6'd1, 8'd127, 8'd127);

        // Verifying rounding behavior
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, 32'sd10, 32'd43, 6'd2, 8'd127, 8'd235);
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, 32'sd10, 32'd43, 6'd3, 8'd127, 8'd181);
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, -32'sd10, 32'd43, 6'd2, 8'd127, 8'd127);
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, -32'sd10, 32'd43, 6'd5, 8'd127, 8'd127);

        // Verifying overflow behaviour
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, 32'sd2147483647, 32'd4294967295, 6'd1, 8'd255, 8'd255);
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, -32'sd2147483647, 32'd4294967295, 6'd1, 8'd127, 8'd127);
        check_requantize(1, 1, 32'sd1, 32'd426, 6'd2, 8'd127, 8'd233);

        // Negative rounding intermediate
        check_requantize(1, 1, -32'sd10, 32'd43, 6'd2, 8'd127, 8'd127);
        $display("Negative rounding intermediate: %0d", dut.rounded_value);

        // Verifying multiplier's extreme cases
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, 32'sd2147483647, 32'd4294967295, 6'd1, 8'd255, 8'd255);
        $display("Product: %0d", dut.product);

        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, -32'sd2147483648, 32'd4294967295, 6'd1, 8'd127, 8'd127);
        $display("Product: %0d", dut.product);

        directed_pass_count = pass_count;


        // Python golden reference verification

        // Initialize inputs
        rst_n = 0;
        requantize_enable = 0;
        accumulator = 32'sd0;
        multiplier = 32'd0;
        shift = 6'd1;
        zero_point = 8'd0;

        // Waiting intentionally so that reset is applied properly.
        repeat(2) @(posedge clk);

        // Open Python-generated test vectors
        file_handle = $fopen(
            "verification/vectors/requantize_vectors.txt",
            "r"
        );

        if(file_handle == 0)
            $fatal(1, "ERROR: Could not open requantize_vectors.txt");

        $display("\nStarting Python Golden Reference Verification\n");

        // Read and apply each vector
        while(1) begin

            scan_status = $fscanf(
                file_handle,
                "%d %d %d %d %d %d %d\n",
                test_rst_n,
                test_requantize_enable,
                test_accumulator,
                test_multiplier,
                test_shift,
                test_zero_point,
                test_expected
            );

            // Stop when no complete vector is available
            if(scan_status != 7)
                break;

            vector_count = vector_count + 1;

            // Drive inputs on falling edge
            @(negedge clk);

            rst_n = test_rst_n;
            requantize_enable = test_requantize_enable;
            accumulator = test_accumulator;
            multiplier = test_multiplier;
            shift = test_shift;
            zero_point = test_zero_point;

            // Check result after rising edge
            @(posedge clk);
            #1;
            if(result === test_expected) begin

                $display(
                    "PASS | Vector %0d | Expected: %0d | Actual: %0d",
                    vector_count,
                    test_expected,
                    result
                );

                pass_count = pass_count + 1;
                golden_pass_count = golden_pass_count + 1;;

            end else begin

                $fatal(
                    1,
                    "FAIL | Vector %0d | Expected: %0d | Actual: %0d",
                    vector_count,
                    test_expected,
                    result
                );

            end

        end

        // Close vector file
        $fclose(file_handle);

        // Verification Summary
        $display("/n");
        $display("Directed tests  : %0d", directed_pass_count);
        $display("Golden vectors  : %0d", vector_count);

        $display("Directed passed : %0d", directed_pass_count);
        $display("Golden passed   : %0d", golden_pass_count);

        $display("Total passed    : %0d", pass_count);
        $display("Total failed    : %0d", directed_pass_count + vector_count - pass_count);



        $finish;
        
    end

endmodule
