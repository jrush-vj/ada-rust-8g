// ggml's CPU dequantisation behind a plain C interface (verification reference).
#include "ggml.h"

extern "C" {
void ada_to_float(int type, const void * src, float * dst, long n) {
    ggml_get_type_traits((enum ggml_type) type)->to_float(src, dst, n);
}
size_t ada_row_size(int type, long n) {
    return ggml_row_size((enum ggml_type) type, n);
}
}
