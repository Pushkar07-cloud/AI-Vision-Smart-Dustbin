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

#include <edge-impulse-sdk/porting/espressif/ESP-NN/include/esp_nn_defs.h>
#include <edge-impulse-sdk/porting/espressif/ESP-NN/src/common/common_functions.h>
#include <string.h>

#define DW_DRAM_CH_MAX   384
#define DW_DRAM_FILT_MAX 3584

static int32_t s_dw_acc[DW_DRAM_CH_MAX] __attribute__((aligned(16)));
static int8_t  s_dw_filt[DW_DRAM_FILT_MAX] __attribute__((aligned(16)));

int esp_nn_get_depthwise_conv_scratch_size_opt(const data_dims_t *input_dims,
                                               const data_dims_t *filter_dims,
                                               const data_dims_t *output_dims,
                                               const dw_conv_params_t *conv_params)
{
    (void)input_dims; (void)filter_dims; (void)output_dims; (void)conv_params;
    return 0;
}

void esp_nn_set_depthwise_conv_scratch_buf_opt(const void *buf)
{
    (void)buf;
}

/* common channel multiplier == 1 case */
__attribute__ ((noinline))
static void esp_nn_depthwise_conv_s8_ch_mult_1(const data_dims_t *input_dims,
                                               const int8_t *input_data,
                                               const data_dims_t *filter_dims,
                                               const int8_t *filter_data,
                                               const int32_t *bias,
                                               const data_dims_t *output_dims,
                                               int8_t *out_data,
                                               const dw_conv_params_t *conv_params,
                                               const quant_data_t *quant_data)
{
    const uint16_t input_wd = input_dims->width;
    const uint16_t input_ht = input_dims->height;
    const uint16_t channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t out_offset = conv_params->out_offset;
    const uint16_t pad_wd = conv_params->padding.width;
    const uint16_t pad_ht = conv_params->padding.height;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t filter_wd = filter_dims->width;
    const uint16_t filter_ht = filter_dims->height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;

    if (channels <= DW_DRAM_CH_MAX) {
        const size_t filt_bytes = (size_t)filter_ht * filter_wd * channels;
        const int8_t *filt_base = filter_data;
        if (filt_bytes <= DW_DRAM_FILT_MAX) {
            memcpy(s_dw_filt, filter_data, filt_bytes);
            filt_base = s_dw_filt;
        }

        const bool ch_mult4 = ((channels & 3) == 0);
        const bool filt_aligned = ch_mult4 && (((uintptr_t)filt_base & 3) == 0);
        const int32_t words = channels >> 2;
        const int32_t *out_shift = quant_data->shift;
        const int32_t *out_mult = quant_data->mult;
        const size_t ch_bytes = (size_t)channels * sizeof(int32_t);
        int out_idx = 0;

        for (int out_y = 0; out_y < out_ht; out_y++) {
            const int16_t base_y = (out_y * stride_ht) - pad_ht;
            const int filter_y_start = max(0, -base_y);
            const int filter_y_end = min(filter_ht, input_ht - base_y);

            for (int out_x = 0; out_x < out_wd; out_x++) {
                const int16_t base_x = (out_x * stride_wd) - pad_wd;
                const int filter_x_start = max(0, -base_x);
                const int filter_x_end = min(filter_wd, input_wd - base_x);

                if (bias) memcpy(s_dw_acc, bias, ch_bytes);
                else      memset(s_dw_acc, 0, ch_bytes);

                for (int fy = filter_y_start; fy < filter_y_end; fy++) {
                    const int8_t *in_row = input_data + ((base_y + fy) * input_wd) * channels;
                    const int8_t *f_row  = filt_base + (fy * filter_wd) * channels;
                    for (int fx = filter_x_start; fx < filter_x_end; fx++) {
                        const int8_t *ip = in_row + (base_x + fx) * channels;
                        const int8_t *fp = f_row + fx * channels;
                        if (filt_aligned && (((uintptr_t)ip & 3) == 0)) {
                            const uint32_t *ip32 = (const uint32_t *)ip;
                            const uint32_t *fp32 = (const uint32_t *)fp;
                            int32_t *ap = s_dw_acc;
                            for (int w = 0; w < words; w++, ap += 4) {
                                uint32_t iv = ip32[w];
                                uint32_t fv = fp32[w];
                                ap[0] += ((int8_t)iv + input_offset) * (int8_t)fv;
                                ap[1] += ((int8_t)(iv >> 8) + input_offset) * (int8_t)(fv >> 8);
                                ap[2] += ((int8_t)(iv >> 16) + input_offset) * (int8_t)(fv >> 16);
                                ap[3] += ((int8_t)(iv >> 24) + input_offset) * (int8_t)(fv >> 24);
                            }
                        } else {
                            int c = 0;
                            for (; c < channels - 3; c += 4) {
                                s_dw_acc[c + 0] += (ip[c + 0] + input_offset) * fp[c + 0];
                                s_dw_acc[c + 1] += (ip[c + 1] + input_offset) * fp[c + 1];
                                s_dw_acc[c + 2] += (ip[c + 2] + input_offset) * fp[c + 2];
                                s_dw_acc[c + 3] += (ip[c + 3] + input_offset) * fp[c + 3];
                            }
                            for (; c < channels; c++) {
                                s_dw_acc[c] += (ip[c] + input_offset) * fp[c];
                            }
                        }
                    }
                }

                for (int c = 0; c < channels; c++) {
                    int32_t r = esp_nn_multiply_by_quantized_mult_fast(s_dw_acc[c], out_mult[c], out_shift[c]) + out_offset;
                    r = max(r, activation_min);
                    r = min(r, activation_max);
                    out_data[out_idx++] = (int8_t)r;
                }
            }
        }
        return;
    }

    int out_idx = 0;
    for (int out_y = 0; out_y < out_ht; out_y++) {
        const int16_t base_y = (out_y * stride_ht) - pad_ht;
        for (int out_x = 0; out_x < out_wd; out_x++) {
            const int16_t base_x = (out_x * stride_wd) - pad_wd;
            const int32_t *out_shift = quant_data->shift;
            const int32_t *out_mult = quant_data->mult;
            int filter_y_start = max(0, -base_y);
            int filter_x_start = max(0, -base_x);
            int filter_y_end = min(filter_ht, input_ht - base_y);
            int filter_x_end = min(filter_wd, input_wd - base_x);

            int ch_idx = 0;
            for (; ch_idx < channels - 3; ch_idx += 4) {
                int32_t result0 = 0, result1 = 0, result2 = 0, result3 = 0;
                for (int filter_y_idx = filter_y_start; filter_y_idx < filter_y_end; filter_y_idx++) {
                    const int32_t idx_y = base_y + filter_y_idx;
                    for (int filter_x_idx = filter_x_start; filter_x_idx < filter_x_end; filter_x_idx++) {
                        const int32_t idx_x = base_x + filter_x_idx;
                        int32_t input_index = (idx_y * input_wd + idx_x) * channels + ch_idx;
                        int32_t filter_index = (filter_y_idx * filter_wd + filter_x_idx) * channels + ch_idx;
                        result0 += (input_data[input_index + 0] + input_offset) * filter_data[filter_index + 0];
                        result1 += (input_data[input_index + 1] + input_offset) * filter_data[filter_index + 1];
                        result2 += (input_data[input_index + 2] + input_offset) * filter_data[filter_index + 2];
                        result3 += (input_data[input_index + 3] + input_offset) * filter_data[filter_index + 3];
                    }
                }
                if (bias) {
                    result0 += bias[ch_idx + 0]; result1 += bias[ch_idx + 1];
                    result2 += bias[ch_idx + 2]; result3 += bias[ch_idx + 3];
                }
                result0 = max(esp_nn_multiply_by_quantized_mult_fast(result0, *out_mult++, *out_shift++) + out_offset, activation_min);
                result1 = max(esp_nn_multiply_by_quantized_mult_fast(result1, *out_mult++, *out_shift++) + out_offset, activation_min);
                result2 = max(esp_nn_multiply_by_quantized_mult_fast(result2, *out_mult++, *out_shift++) + out_offset, activation_min);
                result3 = max(esp_nn_multiply_by_quantized_mult_fast(result3, *out_mult++, *out_shift++) + out_offset, activation_min);
                out_data[out_idx++] = min(result0, activation_max);
                out_data[out_idx++] = min(result1, activation_max);
                out_data[out_idx++] = min(result2, activation_max);
                out_data[out_idx++] = min(result3, activation_max);
            }
            for (; ch_idx < channels; ch_idx++) {
                int32_t result = 0;
                for (int filter_y_idx = filter_y_start; filter_y_idx < filter_y_end; filter_y_idx++) {
                    const int32_t idx_y = base_y + filter_y_idx;
                    for (int filter_x_idx = filter_x_start; filter_x_idx < filter_x_end; filter_x_idx++) {
                        const int32_t idx_x = base_x + filter_x_idx;
                        result += (input_data[(idx_y * input_wd + idx_x) * channels + ch_idx] + input_offset) *
                                  filter_data[(filter_y_idx * filter_wd + filter_x_idx) * channels + ch_idx];
                    }
                }
                if (bias) result += bias[ch_idx];
                result = esp_nn_multiply_by_quantized_mult_fast(result, *out_mult++, *out_shift++) + out_offset;
                result = max(result, activation_min);
                out_data[out_idx++] = min(result, activation_max);
            }
        }
    }
}

void esp_nn_depthwise_conv_s8_opt(const data_dims_t *input_dims,
                                  const int8_t *input_data,
                                  const data_dims_t *filter_dims,
                                  const int8_t *filter_data,
                                  const int32_t *bias,
                                  const data_dims_t *output_dims,
                                  int8_t *out_data,
                                  const dw_conv_params_t *conv_params,
                                  const quant_data_t *quant_data)
{
    const uint16_t ch_mult = conv_params->ch_mult;
    if (ch_mult == 1) {
        esp_nn_depthwise_conv_s8_ch_mult_1(input_dims, input_data, filter_dims, filter_data,
                                           bias, output_dims, out_data, conv_params, quant_data);
        return;
    }
    const uint16_t input_wd = input_dims->width;
    const uint16_t input_ht = input_dims->height;
    const uint16_t channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t out_offset = conv_params->out_offset;
    const uint16_t pad_wd = conv_params->padding.width;
    const uint16_t pad_ht = conv_params->padding.height;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t filter_wd = filter_dims->width;
    const uint16_t filter_ht = filter_dims->height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;

    int out_idx = 0;
    for (int out_y = 0; out_y < out_ht; out_y++) {
        const int16_t base_y = (out_y * stride_ht) - pad_ht;
        for (int out_x = 0; out_x < out_wd; out_x++) {
            const int16_t base_x = (out_x * stride_wd) - pad_wd;
            const int32_t *out_shift = quant_data->shift;
            const int32_t *out_mult = quant_data->mult;
            int filter_y_start = max(0, -base_y);
            int filter_x_start = max(0, -base_x);
            int filter_y_end = min(filter_ht, input_ht - base_y);
            int filter_x_end = min(filter_wd, input_wd - base_x);

            for (int ch_idx = 0; ch_idx < channels; ch_idx++) {
                int ch_mult_idx = 0;
                for (; ch_mult_idx < ch_mult - 3; ch_mult_idx += 4) {
                    int32_t result0 = 0, result1 = 0, result2 = 0, result3 = 0;
                    const int out_ch_idx = ch_idx * ch_mult + ch_mult_idx;
                    for (int filter_y_idx = filter_y_start; filter_y_idx < filter_y_end; filter_y_idx++) {
                        const int32_t idx_y = base_y + filter_y_idx;
                        for (int filter_x_idx = filter_x_start; filter_x_idx < filter_x_end; filter_x_idx++) {
                            const int32_t idx_x = base_x + filter_x_idx;
                            int32_t input_val = input_data[(idx_y * input_wd + idx_x) * channels + ch_idx] + input_offset;
                            int32_t filter_index = (filter_y_idx * filter_wd + filter_x_idx) * (channels * ch_mult) + out_ch_idx;
                            result0 += input_val * filter_data[filter_index + 0];
                            result1 += input_val * filter_data[filter_index + 1];
                            result2 += input_val * filter_data[filter_index + 2];
                            result3 += input_val * filter_data[filter_index + 3];
                        }
                    }
                    if (bias) {
                        result0 += bias[out_ch_idx + 0]; result1 += bias[out_ch_idx + 1];
                        result2 += bias[out_ch_idx + 2]; result3 += bias[out_ch_idx + 3];
                    }
                    result0 = max(esp_nn_multiply_by_quantized_mult_fast(result0, *out_mult++, *out_shift++) + out_offset, activation_min);
                    result1 = max(esp_nn_multiply_by_quantized_mult_fast(result1, *out_mult++, *out_shift++) + out_offset, activation_min);
                    result2 = max(esp_nn_multiply_by_quantized_mult_fast(result2, *out_mult++, *out_shift++) + out_offset, activation_min);
                    result3 = max(esp_nn_multiply_by_quantized_mult_fast(result3, *out_mult++, *out_shift++) + out_offset, activation_min);
                    out_data[out_idx++] = min(result0, activation_max);
                    out_data[out_idx++] = min(result1, activation_max);
                    out_data[out_idx++] = min(result2, activation_max);
                    out_data[out_idx++] = min(result3, activation_max);
                }
                for (; ch_mult_idx < ch_mult; ch_mult_idx++) {
                    int32_t result = 0;
                    const int out_ch_idx = ch_idx * ch_mult + ch_mult_idx;
                    for (int filter_y_idx = filter_y_start; filter_y_idx < filter_y_end; filter_y_idx++) {
                        const int32_t idx_y = base_y + filter_y_idx;
                        for (int filter_x_idx = filter_x_start; filter_x_idx < filter_x_end; filter_x_idx++) {
                            const int32_t idx_x = base_x + filter_x_idx;
                            result += (input_data[(idx_y * input_wd + idx_x) * channels + ch_idx] + input_offset) *
                                      filter_data[(filter_y_idx * filter_wd + filter_x_idx) * (channels * ch_mult) + out_ch_idx];
                        }
                    }
                    if (bias) result += bias[out_ch_idx];
                    result = esp_nn_multiply_by_quantized_mult_fast(result, *out_mult++, *out_shift++) + out_offset;
                    result = max(result, activation_min);
                    out_data[out_idx++] = min(result, activation_max);
                }
            }
        }
    }
}

#endif // EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
