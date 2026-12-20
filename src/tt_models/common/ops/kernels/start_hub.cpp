// Start of a decode step: hub of the norm round.
#include "api/dataflow/dataflow_api.h"
#include "tail.hpp"

void kernel_main() {
    serve_norm_rounds(
        get_compile_time_arg_val(0),
        {get_compile_time_arg_val(1),
         get_compile_time_arg_val(2),
         get_compile_time_arg_val(3),
         get_compile_time_arg_val(4),
         get_compile_time_arg_val(5)});
}
