#pragma GCC optimize("O3")
#include "edge-impulse-sdk/classifier/ei_classifier_config.h"
#if EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
// Copyright 2020-2021 Espressif Systems (Shanghai) PTE LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdint.h>
#include <edge-impulse-sdk/porting/espressif/ESP-NN/src/common/common_functions.h>

#define FC_DRAM_IN_MAX 1536
static int16_t s_fc_in_buf[FC_DRAM_IN_MAX] __attribute__((aligned(16)));

__NN_FORCE_INLINE__ int8_t fc_quant_clamp(int32_t acc, int32_t out_mult, int32_t out_shift,
                                          int32_t out_offset, int32_t act_min, int32_t act_max)
{
    int32_t r = esp_nn_multiply_by_quantized_mult(acc, out_mult, out_shift) + out_offset;
    r = max(r, act_min);
    r = min(r, act_max);
    return (int8_t)r;
}

void esp_nn_fully_connected_s8_ansi(const int8_t *input_data,
                                    const int32_t input_offset,
                                    const uint16_t row_len,
                                    const int8_t *filter_data,
                                    const int32_t filter_offset,
                                    const int32_t *bias,
                                    int8_t *out_data,
                                    const uint16_t out_channels,
                                    const int32_t out_offset,
                                    const int32_t out_shift,
                                    const int32_t out_mult,
                                    const int32_t activation_min,
                                    const int32_t activation_max)
{
    if (row_len <= FC_DRAM_IN_MAX && filter_offset == 0) {
        for (uint16_t i = 0; i < row_len; i++) {
            s_fc_in_buf[i] = (int16_t)(input_data[i] + input_offset);
        }

        const bool len_mult4 = ((row_len & 3) == 0);
        const int32_t words = row_len >> 2;
        const int8_t *f_ptr = filter_data;
        uint16_t out_c = 0;

        for (; out_c + 3 < out_channels; out_c += 4) {
            const int8_t *f0 = f_ptr;
            const int8_t *f1 = f0 + row_len;
            const int8_t *f2 = f1 + row_len;
            const int8_t *f3 = f2 + row_len;
            f_ptr = f3 + row_len;

            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (len_mult4 && ((((uintptr_t)f0 | (uintptr_t)f1 | (uintptr_t)f2 | (uintptr_t)f3) & 3) == 0)) {
                const uint32_t *w0p = (const uint32_t *)f0;
                const uint32_t *w1p = (const uint32_t *)f1;
                const uint32_t *w2p = (const uint32_t *)f2;
                const uint32_t *w3p = (const uint32_t *)f3;
                const int16_t *xp = s_fc_in_buf;
                for (int32_t w = 0; w < words; w++, xp += 4) {
                    const int32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    const uint32_t w0 = w0p[w], w1 = w1p[w], w2 = w2p[w], w3 = w3p[w];
                    a0 += x0 * (int8_t)w0 + x1 * (int8_t)(w0 >> 8) + x2 * (int8_t)(w0 >> 16) + x3 * (int8_t)(w0 >> 24);
                    a1 += x0 * (int8_t)w1 + x1 * (int8_t)(w1 >> 8) + x2 * (int8_t)(w1 >> 16) + x3 * (int8_t)(w1 >> 24);
                    a2 += x0 * (int8_t)w2 + x1 * (int8_t)(w2 >> 8) + x2 * (int8_t)(w2 >> 16) + x3 * (int8_t)(w2 >> 24);
                    a3 += x0 * (int8_t)w3 + x1 * (int8_t)(w3 >> 8) + x2 * (int8_t)(w3 >> 16) + x3 * (int8_t)(w3 >> 24);
                }
            } else {
                for (uint16_t k = 0; k < row_len; k++) {
                    const int32_t x = s_fc_in_buf[k];
                    a0 += x * f0[k]; a1 += x * f1[k]; a2 += x * f2[k]; a3 += x * f3[k];
                }
            }
            if (bias) {
                a0 += bias[out_c + 0]; a1 += bias[out_c + 1];
                a2 += bias[out_c + 2]; a3 += bias[out_c + 3];
            }
            out_data[out_c + 0] = fc_quant_clamp(a0, out_mult, out_shift, out_offset, activation_min, activation_max);
            out_data[out_c + 1] = fc_quant_clamp(a1, out_mult, out_shift, out_offset, activation_min, activation_max);
            out_data[out_c + 2] = fc_quant_clamp(a2, out_mult, out_shift, out_offset, activation_min, activation_max);
            out_data[out_c + 3] = fc_quant_clamp(a3, out_mult, out_shift, out_offset, activation_min, activation_max);
        }

        for (; out_c < out_channels; ++out_c) {
            int32_t result = 0;
            for (uint16_t k = 0; k < row_len; k++) {
                result += s_fc_in_buf[k] * f_ptr[k];
            }
            f_ptr += row_len;
            if (bias) result += bias[out_c];
            out_data[out_c] = fc_quant_clamp(result, out_mult, out_shift, out_offset, activation_min, activation_max);
        }
        return;
    }

    for (int32_t out_c = 0; out_c < out_channels; ++out_c) {
        int32_t result = 0;
        const int8_t *f_row = filter_data + row_len * out_c;
        for (int32_t data_idx = 0; data_idx < row_len; data_idx++) {
            result += (f_row[data_idx] + filter_offset) * (input_data[data_idx] + input_offset);
        }
        if (bias) {
            result += bias[out_c];
        }
        out_data[out_c] = fc_quant_clamp(result, out_mult, out_shift, out_offset, activation_min, activation_max);
    }
}

#endif // EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
