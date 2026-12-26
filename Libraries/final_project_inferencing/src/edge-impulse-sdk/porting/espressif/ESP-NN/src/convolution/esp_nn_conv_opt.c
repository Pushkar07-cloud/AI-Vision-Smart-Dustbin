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

#define CONV_DRAM_IN_MAX   1536
#define CONV_DRAM_FILT_MAX 4096

static int16_t s_conv_in_buf[CONV_DRAM_IN_MAX] __attribute__((aligned(16)));
static int8_t  s_conv_filt_buf[CONV_DRAM_FILT_MAX] __attribute__((aligned(16)));

int esp_nn_get_conv_scratch_size_opt(const data_dims_t *input_dims,
                                     const data_dims_t *filter_dims,
                                     const data_dims_t *output_dims,
                                     const conv_params_t *conv_params)
{
    (void)input_dims; (void)filter_dims; (void)output_dims; (void)conv_params;
    return 0;
}

void esp_nn_set_conv_scratch_buf_opt(const void *buf)
{
    (void)buf;
}

__NN_FORCE_INLINE__ int8_t quant_clamp_out(int32_t acc, int32_t mult, int32_t shift,
                                           int32_t out_offset, int32_t act_min, int32_t act_max)
{
    int32_t res = esp_nn_multiply_by_quantized_mult_fast(acc, mult, shift) + out_offset;
    res = max(res, act_min);
    res = min(res, act_max);
    return (int8_t)res;
}

__NN_FORCE_INLINE__ void load_pixel_to_dram(const int8_t *src, int16_t *dst,
                                            uint16_t in_channels, int32_t input_offset)
{
    if (((in_channels & 3) == 0) && (((uintptr_t)src & 3) == 0)) {
        const int32_t words = in_channels >> 2;
        const uint32_t *ip32 = (const uint32_t *)src;
        for (int32_t w = 0; w < words; w++, dst += 4) {
            uint32_t pv = ip32[w];
            dst[0] = (int16_t)((int8_t)pv + input_offset);
            dst[1] = (int16_t)((int8_t)(pv >> 8) + input_offset);
            dst[2] = (int16_t)((int8_t)(pv >> 16) + input_offset);
            dst[3] = (int16_t)((int8_t)(pv >> 24) + input_offset);
        }
    } else {
        int32_t k = 0;
        for (; k < (int32_t)in_channels - 3; k += 4) {
            dst[k + 0] = (int16_t)(src[k + 0] + input_offset);
            dst[k + 1] = (int16_t)(src[k + 1] + input_offset);
            dst[k + 2] = (int16_t)(src[k + 2] + input_offset);
            dst[k + 3] = (int16_t)(src[k + 3] + input_offset);
        }
        for (; k < in_channels; k++) {
            dst[k] = (int16_t)(src[k] + input_offset);
        }
    }
}

/* Batch 4 pixels per Flash filter pass when weights exceed 4 KB DRAM cache (cuts SPI Flash reads 4x!) */
__attribute__ ((noinline))
static void esp_nn_conv_s8_1x1_batch4(const int8_t *input_data,
                                      const int8_t *filter_data,
                                      const int32_t *bias,
                                      int8_t *out_data,
                                      uint16_t in_channels,
                                      uint16_t out_channels,
                                      size_t n_pixels,
                                      int32_t input_offset,
                                      int32_t out_offset,
                                      int32_t act_min,
                                      int32_t act_max,
                                      const quant_data_t *quant_data)
{
    const bool in_ch_mult4 = ((in_channels & 3) == 0);
    const bool filt_aligned_all = in_ch_mult4 && (((uintptr_t)filter_data & 3) == 0);
    const int32_t words = in_channels >> 2;
    const int32_t *out_mult = quant_data->mult;
    const int32_t *out_shift = quant_data->shift;

    size_t px = 0;
    for (; px + 3 < n_pixels; px += 4) {
        int16_t *p0 = s_conv_in_buf;
        int16_t *p1 = p0 + in_channels;
        int16_t *p2 = p1 + in_channels;
        int16_t *p3 = p2 + in_channels;

        const int8_t *in_base = input_data + px * in_channels;
        load_pixel_to_dram(in_base + 0 * in_channels, p0, in_channels, input_offset);
        load_pixel_to_dram(in_base + 1 * in_channels, p1, in_channels, input_offset);
        load_pixel_to_dram(in_base + 2 * in_channels, p2, in_channels, input_offset);
        load_pixel_to_dram(in_base + 3 * in_channels, p3, in_channels, input_offset);

        int8_t *o0 = out_data + px * out_channels;
        int8_t *o1 = o0 + out_channels;
        int8_t *o2 = o1 + out_channels;
        int8_t *o3 = o2 + out_channels;

        const int8_t *f_ptr = filter_data;
        for (int32_t oc = 0; oc < out_channels; oc++, f_ptr += in_channels) {
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (filt_aligned_all || (in_ch_mult4 && (((uintptr_t)f_ptr & 3) == 0))) {
                const uint32_t *wp = (const uint32_t *)f_ptr;
                const int16_t *xp0 = p0, *xp1 = p1, *xp2 = p2, *xp3 = p3;
                for (int32_t w = 0; w < words; w++, xp0 += 4, xp1 += 4, xp2 += 4, xp3 += 4) {
                    const uint32_t wt = wp[w];
                    const int32_t w0 = (int8_t)wt;
                    const int32_t w1 = (int8_t)(wt >> 8);
                    const int32_t w2 = (int8_t)(wt >> 16);
                    const int32_t w3 = (int8_t)(wt >> 24);
                    a0 += xp0[0]*w0 + xp0[1]*w1 + xp0[2]*w2 + xp0[3]*w3;
                    a1 += xp1[0]*w0 + xp1[1]*w1 + xp1[2]*w2 + xp1[3]*w3;
                    a2 += xp2[0]*w0 + xp2[1]*w1 + xp2[2]*w2 + xp2[3]*w3;
                    a3 += xp3[0]*w0 + xp3[1]*w1 + xp3[2]*w2 + xp3[3]*w3;
                }
            } else {
                for (uint16_t k = 0; k < in_channels; k++) {
                    const int32_t wt = f_ptr[k];
                    a0 += p0[k] * wt; a1 += p1[k] * wt;
                    a2 += p2[k] * wt; a3 += p3[k] * wt;
                }
            }
            if (bias) {
                const int32_t bv = bias[oc];
                a0 += bv; a1 += bv; a2 += bv; a3 += bv;
            }
            const int32_t m = out_mult[oc], sh = out_shift[oc];
            o0[oc] = quant_clamp_out(a0, m, sh, out_offset, act_min, act_max);
            o1[oc] = quant_clamp_out(a1, m, sh, out_offset, act_min, act_max);
            o2[oc] = quant_clamp_out(a2, m, sh, out_offset, act_min, act_max);
            o3[oc] = quant_clamp_out(a3, m, sh, out_offset, act_min, act_max);
        }
    }

    for (; px < n_pixels; px++) {
        load_pixel_to_dram(input_data + px * in_channels, s_conv_in_buf, in_channels, input_offset);
        int8_t *op = out_data + px * out_channels;
        const int8_t *f_ptr = filter_data;
        for (int32_t oc = 0; oc < out_channels; oc++, f_ptr += in_channels) {
            int32_t acc = 0;
            if (filt_aligned_all || (in_ch_mult4 && (((uintptr_t)f_ptr & 3) == 0))) {
                const uint32_t *wp = (const uint32_t *)f_ptr;
                const int16_t *xp = s_conv_in_buf;
                for (int32_t w = 0; w < words; w++, xp += 4) {
                    const uint32_t wt = wp[w];
                    acc += xp[0]*(int8_t)wt + xp[1]*(int8_t)(wt >> 8) +
                           xp[2]*(int8_t)(wt >> 16) + xp[3]*(int8_t)(wt >> 24);
                }
            } else {
                for (uint16_t k = 0; k < in_channels; k++) acc += s_conv_in_buf[k] * f_ptr[k];
            }
            if (bias) acc += bias[oc];
            op[oc] = quant_clamp_out(acc, out_mult[oc], out_shift[oc], out_offset, act_min, act_max);
        }
    }
}

__attribute__ ((noinline))
static void esp_nn_conv_s8_1x1(const data_dims_t *input_dims,
                               const int8_t *input_data,
                               const int8_t *filter_data,
                               const int32_t *bias,
                               const data_dims_t *output_dims,
                               int8_t *out_data,
                               const conv_params_t *conv_params,
                               const quant_data_t *quant_data)
{
    const uint16_t input_wd = input_dims->width;
    const uint16_t in_channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t out_offset = conv_params->out_offset;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const uint16_t out_channels = output_dims->channels;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;

    if (in_channels > CONV_DRAM_IN_MAX) {
        for (int32_t in_row = 0; in_row < out_ht * stride_ht; in_row += stride_ht) {
            for (int32_t in_col = 0; in_col < out_wd * stride_wd; in_col += stride_wd) {
                const int32_t *out_mult = quant_data->mult;
                const int32_t *out_shift = quant_data->shift;
                const int8_t *filter_ptr = filter_data;
                const int8_t *input_base_ptr = input_data + (in_row * input_wd + in_col) * in_channels;
                for (int32_t out_ch_idx = 0; out_ch_idx < out_channels; out_ch_idx++) {
                    int32_t conv_out = 0;
                    const int8_t *input_ptr = input_base_ptr;
                    int32_t in_ch_idx = 0;
                    for (; in_ch_idx < in_channels - 3; in_ch_idx += 4) {
                        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                    }
                    for (; in_ch_idx < in_channels; in_ch_idx++) {
                        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                    }
                    if (bias) conv_out += bias[out_ch_idx];
                    *out_data++ = quant_clamp_out(conv_out, *out_mult++, *out_shift++,
                                                  out_offset, activation_min, activation_max);
                }
            }
        }
        return;
    }

    const size_t filt_bytes = (size_t)out_channels * in_channels;
    const size_t n_pixels = (size_t)out_ht * out_wd;

    // Large filters (>4 KB): batch 4 spatial pixels per Flash pass to cut Flash SPI misses 4x
    if (filt_bytes > CONV_DRAM_FILT_MAX && stride_wd == 1 && stride_ht == 1 &&
        n_pixels >= 4 && ((size_t)in_channels * 4 <= CONV_DRAM_IN_MAX)) {
        esp_nn_conv_s8_1x1_batch4(input_data, filter_data, bias, out_data,
                                  in_channels, out_channels, n_pixels,
                                  input_offset, out_offset, activation_min, activation_max, quant_data);
        return;
    }

    // Small filters (<=4 KB): cache entire filter table in internal DRAM
    const int8_t *filt_base = filter_data;
    if (filt_bytes <= CONV_DRAM_FILT_MAX && n_pixels > 1) {
        memcpy(s_conv_filt_buf, filter_data, filt_bytes);
        filt_base = s_conv_filt_buf;
    }

    const int32_t words = in_channels >> 2;
    const bool in_ch_mult4 = ((in_channels & 3) == 0);
    const bool filt_aligned_all = in_ch_mult4 && (((uintptr_t)filt_base & 3) == 0);

    for (int32_t in_row = 0; in_row < out_ht * stride_ht; in_row += stride_ht) {
        for (int32_t in_col = 0; in_col < out_wd * stride_wd; in_col += stride_wd) {
            load_pixel_to_dram(input_data + (in_row * input_wd + in_col) * in_channels,
                               s_conv_in_buf, in_channels, input_offset);

            const int32_t *out_mult = quant_data->mult;
            const int32_t *out_shift = quant_data->shift;
            const int8_t *f_ptr = filt_base;
            int32_t out_ch_idx = 0;

            for (; out_ch_idx <= (int32_t)out_channels - 4; out_ch_idx += 4) {
                const int8_t *f0 = f_ptr;
                const int8_t *f1 = f0 + in_channels;
                const int8_t *f2 = f1 + in_channels;
                const int8_t *f3 = f2 + in_channels;
                f_ptr = f3 + in_channels;

                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                if (filt_aligned_all || (in_ch_mult4 && ((((uintptr_t)f0 | (uintptr_t)f1 | (uintptr_t)f2 | (uintptr_t)f3) & 3) == 0))) {
                    const uint32_t *w0p = (const uint32_t *)f0;
                    const uint32_t *w1p = (const uint32_t *)f1;
                    const uint32_t *w2p = (const uint32_t *)f2;
                    const uint32_t *w3p = (const uint32_t *)f3;
                    const int16_t *xp = s_conv_in_buf;
                    for (int32_t w = 0; w < words; w++, xp += 4) {
                        const int32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                        const uint32_t w0 = w0p[w], w1 = w1p[w], w2 = w2p[w], w3 = w3p[w];
                        a0 += x0 * (int8_t)w0 + x1 * (int8_t)(w0 >> 8) + x2 * (int8_t)(w0 >> 16) + x3 * (int8_t)(w0 >> 24);
                        a1 += x0 * (int8_t)w1 + x1 * (int8_t)(w1 >> 8) + x2 * (int8_t)(w1 >> 16) + x3 * (int8_t)(w1 >> 24);
                        a2 += x0 * (int8_t)w2 + x1 * (int8_t)(w2 >> 8) + x2 * (int8_t)(w2 >> 16) + x3 * (int8_t)(w2 >> 24);
                        a3 += x0 * (int8_t)w3 + x1 * (int8_t)(w3 >> 8) + x2 * (int8_t)(w3 >> 16) + x3 * (int8_t)(w3 >> 24);
                    }
                } else {
                    for (int32_t k = 0; k < in_channels; k++) {
                        const int32_t x = s_conv_in_buf[k];
                        a0 += x * f0[k]; a1 += x * f1[k]; a2 += x * f2[k]; a3 += x * f3[k];
                    }
                }

                if (bias) {
                    a0 += bias[out_ch_idx + 0]; a1 += bias[out_ch_idx + 1];
                    a2 += bias[out_ch_idx + 2]; a3 += bias[out_ch_idx + 3];
                }
                out_data[0] = quant_clamp_out(a0, out_mult[0], out_shift[0], out_offset, activation_min, activation_max);
                out_data[1] = quant_clamp_out(a1, out_mult[1], out_shift[1], out_offset, activation_min, activation_max);
                out_data[2] = quant_clamp_out(a2, out_mult[2], out_shift[2], out_offset, activation_min, activation_max);
                out_data[3] = quant_clamp_out(a3, out_mult[3], out_shift[3], out_offset, activation_min, activation_max);
                out_data += 4;
                out_mult += 4;
                out_shift += 4;
            }

            for (; out_ch_idx < out_channels; out_ch_idx++) {
                int32_t a0 = 0;
                for (int32_t k = 0; k < in_channels; k++) a0 += s_conv_in_buf[k] * f_ptr[k];
                f_ptr += in_channels;
                if (bias) a0 += bias[out_ch_idx];
                *out_data++ = quant_clamp_out(a0, *out_mult++, *out_shift++,
                                              out_offset, activation_min, activation_max);
            }
        }
    }
}

__attribute__ ((noinline))
static void esp_nn_conv_s8_3x3_ch3(const data_dims_t *input_dims,
                                   const int8_t *input_data,
                                   const int8_t *filter_data,
                                   const int32_t *bias,
                                   const data_dims_t *output_dims,
                                   int8_t *out_data,
                                   const conv_params_t *conv_params,
                                   const quant_data_t *quant_data)
{
    const int32_t input_wd = input_dims->width;
    const int32_t input_ht = input_dims->height;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t out_offset = conv_params->out_offset;
    const int32_t pad_wd = conv_params->padding.width;
    const int32_t pad_ht = conv_params->padding.height;
    const int32_t stride_wd = conv_params->stride.width;
    const int32_t stride_ht = conv_params->stride.height;
    const int32_t out_wd = output_dims->width;
    const int32_t out_ht = output_dims->height;
    const int32_t out_channels = output_dims->channels;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;
    const int32_t row_stride = input_wd * 3;

    // Pad each 27-byte filter to 28 bytes (7 aligned uint32_t words) in internal DRAM
    const bool packed28 = ((size_t)out_channels * 28 <= CONV_DRAM_FILT_MAX);
    const int32_t filt_stride = packed28 ? 28 : 27;
    const int8_t *filt_base = filter_data;
    if (packed28) {
        for (int32_t oc = 0; oc < out_channels; oc++) {
            memcpy(s_conv_filt_buf + oc * 28, filter_data + oc * 27, 27);
            s_conv_filt_buf[oc * 28 + 27] = 0;
        }
        filt_base = s_conv_filt_buf;
    }

    int16_t patch[28] __attribute__((aligned(4)));
    patch[27] = 0;
    uint8_t valid_idx[27];

    for (int32_t out_y = 0; out_y < out_ht; out_y++) {
        const int32_t base_y = stride_ht * out_y - pad_ht;
        const bool y_ok = (base_y >= 0 && base_y + 3 <= input_ht);
        const int32_t fy_start = max(0, -base_y);
        const int32_t fy_end = min(3, input_ht - base_y);

        for (int32_t out_x = 0; out_x < out_wd; out_x++) {
            const int32_t base_x = stride_wd * out_x - pad_wd;
            const int32_t *out_shift = quant_data->shift;
            const int32_t *out_mult = quant_data->mult;

            if (y_ok && base_x >= 0 && base_x + 3 <= input_wd) {
                const int8_t *r0 = input_data + base_y * row_stride + base_x * 3;
                const int8_t *r1 = r0 + row_stride;
                const int8_t *r2 = r1 + row_stride;
                for (int i = 0; i < 9; i++) {
                    patch[i]      = (int16_t)(r0[i] + input_offset);
                    patch[i + 9]  = (int16_t)(r1[i] + input_offset);
                    patch[i + 18] = (int16_t)(r2[i] + input_offset);
                }

                const int8_t *fp = filt_base;
                int32_t oc = 0;
                for (; oc <= out_channels - 4; oc += 4) {
                    const int8_t *f0 = fp;
                    const int8_t *f1 = f0 + filt_stride;
                    const int8_t *f2 = f1 + filt_stride;
                    const int8_t *f3 = f2 + filt_stride;
                    fp = f3 + filt_stride;
                    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    if (packed28) {
                        const uint32_t *w0p = (const uint32_t *)f0;
                        const uint32_t *w1p = (const uint32_t *)f1;
                        const uint32_t *w2p = (const uint32_t *)f2;
                        const uint32_t *w3p = (const uint32_t *)f3;
                        const int16_t *xp = patch;
                        for (int w = 0; w < 7; w++, xp += 4) {
                            const int32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                            const uint32_t w0 = w0p[w], w1 = w1p[w], w2 = w2p[w], w3 = w3p[w];
                            a0 += x0*(int8_t)w0 + x1*(int8_t)(w0>>8) + x2*(int8_t)(w0>>16) + x3*(int8_t)(w0>>24);
                            a1 += x0*(int8_t)w1 + x1*(int8_t)(w1>>8) + x2*(int8_t)(w1>>16) + x3*(int8_t)(w1>>24);
                            a2 += x0*(int8_t)w2 + x1*(int8_t)(w2>>8) + x2*(int8_t)(w2>>16) + x3*(int8_t)(w2>>24);
                            a3 += x0*(int8_t)w3 + x1*(int8_t)(w3>>8) + x2*(int8_t)(w3>>16) + x3*(int8_t)(w3>>24);
                        }
                    } else {
                        for (int k = 0; k < 27; k++) {
                            int32_t p = patch[k];
                            a0 += p * f0[k]; a1 += p * f1[k]; a2 += p * f2[k]; a3 += p * f3[k];
                        }
                    }
                    if (bias) {
                        a0 += bias[oc + 0]; a1 += bias[oc + 1];
                        a2 += bias[oc + 2]; a3 += bias[oc + 3];
                    }
                    out_data[0] = quant_clamp_out(a0, out_mult[0], out_shift[0], out_offset, activation_min, activation_max);
                    out_data[1] = quant_clamp_out(a1, out_mult[1], out_shift[1], out_offset, activation_min, activation_max);
                    out_data[2] = quant_clamp_out(a2, out_mult[2], out_shift[2], out_offset, activation_min, activation_max);
                    out_data[3] = quant_clamp_out(a3, out_mult[3], out_shift[3], out_offset, activation_min, activation_max);
                    out_data += 4; out_mult += 4; out_shift += 4;
                }
                for (; oc < out_channels; oc++) {
                    int32_t a0 = 0;
                    for (int k = 0; k < 27; k++) a0 += patch[k] * fp[k];
                    fp += filt_stride;
                    if (bias) a0 += bias[oc];
                    *out_data++ = quant_clamp_out(a0, *out_mult++, *out_shift++, out_offset, activation_min, activation_max);
                }
            } else {
                const int32_t fx_start = max(0, -base_x);
                const int32_t fx_end = min(3, input_wd - base_x);
                int32_t count = 0;
                for (int32_t fy = fy_start; fy < fy_end; fy++) {
                    const int8_t *row_p = input_data + (base_y + fy) * row_stride;
                    for (int32_t fx = fx_start; fx < fx_end; fx++) {
                        const int8_t *px = row_p + (base_x + fx) * 3;
                        const uint8_t f_off = (uint8_t)((fy * 3 + fx) * 3);
                        patch[count] = (int16_t)(px[0] + input_offset); valid_idx[count++] = f_off + 0;
                        patch[count] = (int16_t)(px[1] + input_offset); valid_idx[count++] = f_off + 1;
                        patch[count] = (int16_t)(px[2] + input_offset); valid_idx[count++] = f_off + 2;
                    }
                }
                const int8_t *fp = filt_base;
                for (int32_t oc = 0; oc < out_channels; oc++, fp += filt_stride) {
                    int32_t a0 = 0;
                    for (int32_t i = 0; i < count; i++) a0 += patch[i] * fp[valid_idx[i]];
                    if (bias) a0 += bias[oc];
                    *out_data++ = quant_clamp_out(a0, *out_mult++, *out_shift++, out_offset, activation_min, activation_max);
                }
            }
        }
    }
}

void esp_nn_conv_s8_opt(const data_dims_t *input_dims,
                        const int8_t *input_data,
                        const data_dims_t *filter_dims,
                        const int8_t *filter_data,
                        const int32_t *bias,
                        const data_dims_t *output_dims,
                        int8_t *out_data,
                        const conv_params_t *conv_params,
                        const quant_data_t *quant_data)
{
    const uint16_t filter_wd = filter_dims->width;
    const uint16_t filter_ht = filter_dims->height;

    if (filter_wd == 1 && filter_ht == 1) {
        esp_nn_conv_s8_1x1(input_dims, input_data, filter_data, bias,
                           output_dims, out_data, conv_params, quant_data);
        return;
    }

    if (input_dims->channels == 3 && filter_wd == 3 && filter_ht == 3) {
        esp_nn_conv_s8_3x3_ch3(input_dims, input_data, filter_data, bias,
                               output_dims, out_data, conv_params, quant_data);
        return;
    }

    const uint16_t input_wd = input_dims->width;
    const uint16_t input_ht = input_dims->height;
    const uint16_t in_channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t out_offset = conv_params->out_offset;
    const uint16_t pad_wd = conv_params->padding.width;
    const uint16_t pad_ht = conv_params->padding.height;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const uint16_t out_channels = output_dims->channels;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;

    for (int32_t out_y = 0; out_y < out_ht; out_y++) {
        const int32_t base_y = stride_ht * out_y - pad_ht;
        const int32_t filter_y_start = max(0, -base_y);
        const int32_t filter_y_end = min(filter_ht, input_ht - base_y);
        for (int32_t out_x = 0; out_x < out_wd; out_x++) {
            const int32_t base_x = stride_wd * out_x - pad_wd;
            const int32_t filter_x_start = max(0, -base_x);
            const int32_t filter_x_end = min(filter_wd, input_wd - base_x);
            const int32_t *out_shift = quant_data->shift;
            const int32_t *out_mult = quant_data->mult;

            for (int32_t out_ch_idx = 0; out_ch_idx < out_channels; out_ch_idx++) {
                int32_t conv_out = 0;
                for (int32_t fy = filter_y_start; fy < filter_y_end; fy++) {
                    const int32_t in_row = base_y + fy;
                    for (int32_t fx = filter_x_start; fx < filter_x_end; fx++) {
                        const int32_t in_col = base_x + fx;
                        const int8_t *input_ptr = input_data + (in_row * input_wd + in_col) * in_channels;
                        const int8_t *filter_ptr = filter_data +
                                        out_ch_idx * in_channels * filter_ht * filter_wd +
                                        (fy * filter_wd + fx) * in_channels;
                        int32_t in_ch_idx = 0;
                        for (; in_ch_idx < in_channels - 3; in_ch_idx += 4) {
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                        }
                        for (; in_ch_idx < in_channels; in_ch_idx++) {
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                        }
                    }
                }
                if (bias) conv_out += bias[out_ch_idx];
                *out_data++ = quant_clamp_out(conv_out, *out_mult++, *out_shift++,
                                              out_offset, activation_min, activation_max);
            }
        }
    }
}

#endif // EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
