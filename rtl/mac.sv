module mac (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              enable,
    input  logic              clear,

    input  logic        [7:0] activation,
    input  logic signed [7:0] weight,

    output logic signed [31:0] accumulator
);

logic signed [8:0] ext_activation;
logic signed [16:0] product;

assign ext_activation = $signed({1'b0,activation});
assign product = ext_activation * weight;

always_ff @(posedge clk) begin
    if(!rst_n)
        accumulator <= 0;
    else if(clear)
        accumulator <= 0;
    else if(enable)
        accumulator <= accumulator + 
                                $signed({{15{product[16]}},product});
end


endmodule