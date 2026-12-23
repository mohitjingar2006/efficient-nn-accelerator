`timescale 1ns/1ps

module processing_element_tb;

    // DUT signals
    logic clk;
    logic rst_n;
    logic mac_init;
    logic mac_clear;
    logic mac_enable;
    logic signed [31:0] corrected_bias;
    logic [7:0] activation;
    logic signed [7:0] weight;
    logic requantize_enable;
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
    integer test_mac_init;
    integer test_mac_clear;
    integer test_mac_enable;
    integer test_corrected_bias;
    integer test_activation;
    integer test_weight;
    integer test_requantize_enable;
    integer test_multiplier;
    integer test_shift;
    integer test_zero_point;
    integer test_accumulator;
    integer test_expected;

    processing_element dut(
        .clk(clk),
        .rst_n(rst_n),
        .mac_init(mac_init),
        .mac_clear(mac_clear),
        .mac_enable(mac_enable),
        .corrected_bias(corrected_bias),
        .activation(activation),
        .weight(weight),
        .requantize_enable(requantize_enable),
        .multiplier(multiplier),
        .shift(shift),
        .zero_point(zero_point),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    // Waveform generation
    initial begin
        $dumpfile("dump_pe.vcd");
        $dumpvars(0, processing_element_tb); // Dumps all signals in 'pe_tb' and everything inside it
    end

    // Used for directed test cases
    task automatic check_pe(
        input logic test_rst_n,
        input logic test_mac_init,
        input logic test_mac_clear,
        input logic test_mac_enable,
        input logic signed [31:0] test_corrected_bias,
        input logic [7:0] test_activation,
        input logic signed [7:0] test_weight,
        input logic test_requantize_enable,
        input logic [31:0] test_multiplier,
        input logic [5:0] test_shift,
        input logic [7:0] test_zero_point,
        input logic [7:0] expected
    );

        @(negedge clk);
        rst_n = test_rst_n;
        mac_init = test_mac_init;
        mac_clear = test_mac_clear;
        mac_enable = test_mac_enable;
        corrected_bias = test_corrected_bias;
        activation = test_activation;
        weight = test_weight;
        requantize_enable = test_requantize_enable;
        multiplier = test_multiplier;
        shift = test_shift;
        zero_point = test_zero_point;
        
        @(posedge clk);
        #1;
        if(result === expected) begin
            $display("Test passed: Result = %0d",result);
            pass_count = pass_count + 1;
        end else begin
            $fatal(1, "Test failed: Actual = %0d, Expected = %0d", 
                    result, expected);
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
        mac_init = 0;
        mac_clear = 0;
        mac_enable = 0;
        corrected_bias = 32'sd0;
        activation = 8'd0;
        weight = 8'd0;
        requantize_enable = 0;
        multiplier = 32'd0;
        shift = 1;
        zero_point = 8'd0;

        repeat(2) @(posedge clk);

        // Verifying reset priority
        check_pe(0, 1, 0, 0, 32'sd100, 8'd0, 8'sd0, 1, 32'd0, 6'd1, 8'd0, 8'd0);

        // Verifying clear priority over MAC enable
        check_pe(1, 0, 1, 1, 32'sd100, 8'd0, 8'sd0, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        $display("Accumulator value: %0d", dut.accumulator);

        // Verifying mac_init priority over clear and MAC enable
        check_pe(1, 1, 1, 1, 32'sd100, 8'd0, 8'sd0, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        $display("Accumulator value: %0d", dut.accumulator);

        // Positve weight and zero output zero point
        check_pe(1, 0, 0, 1, 32'sd100, 8'd10, 8'sd5, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd100, 8'd10, 8'sd5, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 0, 32'sd100, 8'd0, 8'sd0, 1, 32'd1, 6'd1, 8'd0, 8'd100);

        // Negative weight and non-zero output zero point
        check_pe(0, 1, 0, 0, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 1, 0, 0, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 0, 0, 0, 32'sd500, 8'd20, -8'sd5, 1, 32'd1, 6'd1, 8'd100, 8'd250);

        // Boundary and Corner cases
        // Positive accumulator  overflow followed by negative output saturation
        check_pe(0, 1, 0, 0, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 1, 0, 0, 32'sd2147483647, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd2147483647, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        $display("Accumulator value: %0d", dut.accumulator);
        check_pe(1, 0, 0, 0, 32'sd2147483647, 8'd255, 8'sd127, 1, 32'd1, 6'd1, 8'd0, 8'd0);
        $display("Quantized value before saturation: %0d", dut.requantize_pe.quantized_value);

        // Upper saturation test
        check_pe(0, 1, 0, 0, 32'sd1000, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 1, 0, 0, 32'sd1000, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd1000, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 0, 32'sd1000, 8'd0, 8'sd0, 1, 32'd1, 6'd1, 8'd0, 8'd255);

        directed_pass_count = pass_count;

        // Python golden reference verification

        // Initialize inputs
        rst_n = 0;
        mac_init = 0;
        mac_clear = 0;
        mac_enable = 0;
        corrected_bias = 32'sd0;
        activation = 8'd0;
        weight = 8'd0;
        requantize_enable = 0;
        multiplier = 32'd0;
        shift = 1;
        zero_point = 8'd0;

        // Waiting intentionally so that reset is applied properly.
        repeat(2) @(posedge clk);

        // Open Python-generated test vectors
        file_handle = $fopen(
            "verification/vectors/pe_vectors.txt",
            "r"
        );

        if(file_handle == 0)
            $fatal(1, "ERROR: Could not open pe_vectors.txt");

        $display("\nStarting Python Golden Reference Verification\n");

        // Read and apply each vector
        while(1) begin

            scan_status = $fscanf(
                file_handle,
                "%d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                test_rst_n,
                test_mac_init,
                test_mac_clear,
                test_mac_enable,
                test_corrected_bias,
                test_activation,
                test_weight,
                test_requantize_enable,
                test_multiplier,
                test_shift,
                test_zero_point,
                test_accumulator,
                test_expected
            );

            // Stop when no complete vector is available
            if(scan_status != 13)
                break;

            vector_count = vector_count + 1;

            // Drive inputs on falling edge
            @(negedge clk);

            rst_n = test_rst_n;
            mac_init = test_mac_init;
            mac_clear = test_mac_clear;
            mac_enable = test_mac_enable;
            corrected_bias = test_corrected_bias;
            activation = test_activation;
            weight = test_weight;
            requantize_enable = test_requantize_enable;
            multiplier = test_multiplier;
            shift = test_shift;
            zero_point = test_zero_point;

            // Check result after rising edge
            @(posedge clk);
            #1;
            if(result === test_expected && dut.mac_pe.accumulator === test_accumulator) begin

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

