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

void esp_nn_add_elementwise_u8_ansi(const uint8_t *input1_data,
                                    const uint8_t *input2_data,
                                    const int32_t input1_offset,
                                    const int32_t input2_offset,
                                    const int32_t input1_mult,
                                    const int32_t input2_mult,
                                    const int32_t input1_shift,
                                    const int32_t input2_shift,
                                    const int32_t left_shift,
                                    uint8_t *output,
                                    const int32_t out_offset,
                                    const int32_t out_mult,
                                    const int32_t out_shift,
                                    const int32_t activation_min,
                                    const int32_t activation_max,
                                    const int32_t size)
{
    for (int i = 0; i < size; i++) {
        int32_t tmp1 = input1_data[i] + input1_offset;
        int32_t tmp2 = input2_data[i] + input2_offset;

        tmp1 <<= left_shift;
        tmp2 <<= left_shift;

        tmp1 = esp_nn_sat_round_doubling_high_mul(tmp1, input1_mult);
        tmp2 = esp_nn_sat_round_doubling_high_mul(tmp2, input2_mult);

        tmp1 = esp_nn_div_by_power_of_two(tmp1, -input1_shift);
        tmp2 = esp_nn_div_by_power_of_two(tmp2, -input2_shift);

        int32_t out = tmp1 + tmp2;
        out = esp_nn_sat_round_doubling_high_mul(out, out_mult);
        out = esp_nn_div_by_power_of_two(out, -out_shift);
        out = out + out_offset;

        out = max(activation_min, min(out, activation_max));
        output[i] = (uint8_t) out;
    }
}

__NN_FORCE_INLINE__ int8_t add_elem_s8(int8_t v1, int8_t v2,
                                       int32_t input1_offset, int32_t input2_offset,
                                       int32_t input1_mult, int32_t input2_mult,
                                       int32_t input1_shift, int32_t input2_shift,
                                       int32_t left_shift,
                                       int32_t out_offset, int32_t out_mult, int32_t out_shift,
                                       int32_t activation_min, int32_t activation_max)
{
    int32_t tmp1 = (v1 + input1_offset) << left_shift;
    int32_t tmp2 = (v2 + input2_offset) << left_shift;
    tmp1 = esp_nn_div_by_power_of_two(esp_nn_sat_round_doubling_high_mul(tmp1, input1_mult), -input1_shift);
    tmp2 = esp_nn_div_by_power_of_two(esp_nn_sat_round_doubling_high_mul(tmp2, input2_mult), -input2_shift);
    int32_t out = esp_nn_div_by_power_of_two(esp_nn_sat_round_doubling_high_mul(tmp1 + tmp2, out_mult), -out_shift) + out_offset;
    return (int8_t)max(activation_min, min(out, activation_max));
}

void esp_nn_add_elementwise_s8_ansi(const int8_t *input1_data,
                                    const int8_t *input2_data,
                                    const int32_t input1_offset,
                                    const int32_t input2_offset,
                                    const int32_t input1_mult,
                                    const int32_t input2_mult,
                                    const int32_t input1_shift,
                                    const int32_t input2_shift,
                                    const int32_t left_shift,
                                    int8_t *output,
                                    const int32_t out_offset,
                                    const int32_t out_mult,
                                    const int32_t out_shift,
                                    const int32_t activation_min,
                                    const int32_t activation_max,
                                    const int32_t size)
{
    int i = 0;
    if (((size & 3) == 0) && ((((uintptr_t)input1_data | (uintptr_t)input2_data | (uintptr_t)output) & 3) == 0)) {
        const uint32_t *ip1 = (const uint32_t *)input1_data;
        const uint32_t *ip2 = (const uint32_t *)input2_data;
        uint32_t *op = (uint32_t *)output;
        const int words = size >> 2;
        for (int w = 0; w < words; w++) {
            uint32_t a = ip1[w], b = ip2[w];
            uint32_t r0 = (uint8_t)add_elem_s8((int8_t)a, (int8_t)b, input1_offset, input2_offset, input1_mult, input2_mult, input1_shift, input2_shift, left_shift, out_offset, out_mult, out_shift, activation_min, activation_max);
            uint32_t r1 = (uint8_t)add_elem_s8((int8_t)(a >> 8), (int8_t)(b >> 8), input1_offset, input2_offset, input1_mult, input2_mult, input1_shift, input2_shift, left_shift, out_offset, out_mult, out_shift, activation_min, activation_max);
            uint32_t r2 = (uint8_t)add_elem_s8((int8_t)(a >> 16), (int8_t)(b >> 16), input1_offset, input2_offset, input1_mult, input2_mult, input1_shift, input2_shift, left_shift, out_offset, out_mult, out_shift, activation_min, activation_max);
            uint32_t r3 = (uint8_t)add_elem_s8((int8_t)(a >> 24), (int8_t)(b >> 24), input1_offset, input2_offset, input1_mult, input2_mult, input1_shift, input2_shift, left_shift, out_offset, out_mult, out_shift, activation_min, activation_max);
            op[w] = r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
        }
        return;
    }
    for (; i < size; i++) {
        output[i] = add_elem_s8(input1_data[i], input2_data[i],
                                input1_offset, input2_offset, input1_mult, input2_mult,
                                input1_shift, input2_shift, left_shift,
                                out_offset, out_mult, out_shift, activation_min, activation_max);
    }
}

#endif // EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
