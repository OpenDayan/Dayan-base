#include <dayan_kernel.h>
#include <stdint.h>

namespace {
enum : long {
    kTileRows = 128,
    kTileCols = 512,
    kColsPerVector = 8,
    kRowsPerVector = 8,
    kWorkers = 2,
    kVectorBytes = 256,
    kVectorLanes = kVectorBytes / sizeof(float),
    kColumnTileCols = 32,
    kColumnTileRows = (kTileRows / kRowsPerVector) * kVectorLanes,
    kDmaCols = 64 / sizeof(float),
    kDmaBytes = kTileCols * sizeof(float),
    // Stagger adjacent rows across URAM banks while preserving DMA alignment.
    kRowStride = kDmaBytes + 64,
    kTileBytes = kTileRows * kRowStride,
    kStateBytes = kTileRows * kVectorBytes / kRowsPerVector,
    kWorkerBytes = (kTileBytes + 3 * kStateBytes + 32 * 1024 - 1) /
                   (32 * 1024) * (32 * 1024),
    kUramAlignment = 32 * 1024,
    kUramBytes = (kWorkers * kWorkerBytes + kUramAlignment - 1) / kUramAlignment * kUramAlignment,
    kLog2eBits = 0x3fb8aa3b,
};
static_assert(kTileRows > 0 && kTileRows <= 128 && kTileRows % kRowsPerVector == 0);
static_assert(kTileCols > 0 && kTileCols % kDmaCols == 0);
}

#if defined(__DAYAN_DEVICE__)
#include <dayan_intrinsics.h>
#include <dayan_sys.h>

namespace {
struct Worker {
    const float *input;
    float *output;
    uint64_t rows;
    uint64_t worker_count;
    long dim;
    uint64_t id;
    long tile;
    long input_stride;
    int mode;
};

template <long Op>
static inline void vec_sfu()
{
    // VEC unary SFU, precision 0, source and destination queue 0.
    BaseNPUInstBuilder::detail::emit_void_32<
        BaseNPUInstBuilder::OPCODE_CUSTOM_32B | (Op << 12) |
        (2L << 20) | (0x20L << 26)>();
}

static inline void reserve_vec(long count)
{
    long free;
    do {
        __tx_vec_tcsr_read<VEC_CONTROL>(free);
        if (free < count) dayan_yield();
    } while (free < count);
}

static inline void launch_vec(long prologue, long loop_end, long end)
{
    __tx_vec_tcsr_write<VEC_CONTROL>(
        prologue * 0x0101L + (loop_end << 16) + end * 0x0101000000L);
}

template <bool OneRow>
static void reduce_pass(const float *input, long tile, long dim)
{
    constexpr long cols_per_vector = OneRow ? kVectorLanes : kColsPerVector;
    constexpr long stages = OneRow ? 6 : 3;
    constexpr long tile_cols = OneRow ? kVectorLanes : kTileCols;
    const long max_state = tile + kTileBytes;
    const long sum_state = max_state + kStateBytes;
    const long scan_max = sum_state + kStateBytes;
    for (long col = 0; col < dim; col += tile_cols) {
        const long cols = dim - col < tile_cols ? dim - col : tile_cols;
        __tx_lsu_tcsr_write<LSU_DIM0>(cols / kDmaCols - 1);
        __tx_lsu_dma_d2u<0>(tile, (long)(input + col));
        dayan_wait_lsu();
        const bool first = col == 0;
        const bool last = col + cols == dim;
        __tx_vec_tcsr_write<VEC_DIM0>(cols / cols_per_vector - 1);
        reserve_vec(4);
        __tx_vec_lsu_g2v_broadcast32<0, 0>(0xff7fffffU);
        __tx_vec_lsu_u2v<0, 0>(tile);
        __tx_vec_vv_fp32_max<0, 1, 0, 0>();
        // Carry the scan maximum across the two VEC submissions.
        __tx_vec_lsu_v2u<0, 1>(scan_max);
        launch_vec(1, 3, 4);
        dayan_wait_vec();

        constexpr long prologue = 5;
        constexpr long loop_end = prologue + 5;
        const long instructions = loop_end + 2 + (first ? 0 : 6) +
                                  (last ? 4 * stages + 5 : 0);
        reserve_vec(instructions);
        if (first) __tx_vec_lsu_g2v_broadcast32<1, 0>(0xff7fffffU);
        else __tx_vec_lsu_u2v<1, 1>(max_state);
        __tx_vec_lsu_u2v<0, 1>(scan_max);
        __tx_vec_vv_fp32_max<1, 0, 16, 0>();
        __tx_vec_lsu_g2v_broadcast32<1, 0>(kLog2eBits);
        __tx_vec_lsu_g2v_broadcast32<0, 0>(0);
        __tx_vec_lsu_u2v<0, 0>(tile);
        __tx_vec_vv_fp32_sub<0, 0, 17, 0>();
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        vec_sfu<1>(); // exp2
        __tx_vec_vv_fp32_add<0, 4, 0, 0>();
        // Each lane keeps its own maximum and sum until the final tile.
        if (!first) {
            __tx_vec_vv_fp32_sub<0, 18, 17, 0>();
            __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
            vec_sfu<1>();
            __tx_vec_lsu_u2v<0, 1>(sum_state);
            __tx_vec_vv_fp32_mul<0, 1, 0, 0>();
            __tx_vec_vv_fp32_add<0, 5, 0, 0>();
        }
        if (last) {
            // Keep the local maximum in Q1 while reducing the row maximum.
            __tx_vec_shuffle_xor<0, 17>(cols_per_vector / 2);
            __tx_vec_vv_fp32_max<1, 17, 0, 0>();
            for (long delta = cols_per_vector / 4; delta; delta /= 2) {
                __tx_vec_shuffle_xor<0, 16>(delta);
                __tx_vec_vv_fp32_max<1, 16, 0, 0>();
            }
            __tx_vec_lsu_v2u<16, 1>(max_state);
            // Rescale each local sum to the row maximum before adding lanes.
            __tx_vec_vv_fp32_sub<0, 17 + stages, 16, 0>();
            __tx_vec_vv_fp32_mul<0, 0, 16 + stages, 0>();
            vec_sfu<1>();
            __tx_vec_vv_fp32_mul<0, stages + 3, 0, 0>();
            for (long delta = cols_per_vector / 2; delta; delta /= 2) {
                __tx_vec_shuffle_xor<1, 0>(delta);
                __tx_vec_vv_fp32_add<0, 0, 16, 0>();
            }
            vec_sfu<5>(); // reciprocal
        } else {
            __tx_vec_lsu_v2u<17, 1>(max_state);
            if (last) vec_sfu<5>();
        }
        __tx_vec_lsu_v2u<0, 1>(sum_state);
        launch_vec(prologue, loop_end, instructions);
        dayan_wait_vec();
    }
}

template <bool OneRow>
static void output_pass(const float *input, float *output, long tile, long dim)
{
    constexpr long cols_per_vector = OneRow ? kVectorLanes : kColsPerVector;
    constexpr long tile_cols = OneRow ? kVectorLanes : kTileCols;
    const long max_state = tile + kTileBytes;
    const long inv_sum = max_state + kStateBytes;
    for (long col = 0; col < dim; col += tile_cols) {
        const long cols = dim - col < tile_cols ? dim - col : tile_cols;
        __tx_lsu_tcsr_write<LSU_DIM0>(cols / kDmaCols - 1);
        __tx_lsu_tcsr_write<LSU_GROUPSZ + LSU_DIM0>(cols / kDmaCols - 1);
        __tx_vec_tcsr_write<VEC_DIM0>(cols / cols_per_vector - 1);
        __tx_lsu_dma_d2u<0>(tile, (long)(input + col));
        dayan_wait_lsu();
        reserve_vec(9);
        __tx_vec_lsu_u2v<1, 1>(max_state);
        __tx_vec_lsu_u2v<1, 1>(inv_sum);
        __tx_vec_lsu_g2v_broadcast32<1, 0>(kLog2eBits);
        __tx_vec_lsu_u2v<0, 0>(tile);
        __tx_vec_vv_fp32_sub<0, 0, 18, 0>();
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        vec_sfu<1>();
        __tx_vec_vv_fp32_mul<0, 0, 17, 0>();
        __tx_vec_lsu_v2u<0, 0>(tile);
        launch_vec(3, 9, 9);
        dayan_wait_vec();
        __tx_lsu_dma_u2d<1>((long)(output + col), tile);
        dayan_wait_lsu();
    }
}

static void columnwise_group(const float *input, float *output, long tile,
                             long rows, long dim, long &checksum)
{
    (void)rows;
    const long max_state = tile + kTileBytes;
    const long inv_sum = max_state + kStateBytes;
    const long sum_state = inv_sum;
    const long scan_max = sum_state + kStateBytes;
    set_lsu_matrix<0>(checksum, kColumnTileCols, kVectorBytes, kVectorBytes, kVectorBytes);
    set_lsu_matrix<1>(checksum, kColumnTileCols, kVectorBytes, kVectorBytes, kVectorBytes);
    __tx_vec_tcsr_write<VEC_DIM2>(0);
    __tx_vec_tcsr_write<VEC_V0_DIM0_STRIDE>(kVectorBytes);
    __tx_vec_tcsr_write<VEC_V0_DIM2_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V0_URAM_CHANNEL_STRIDE>(32);

    for (long col = 0; col < dim; col += kColumnTileCols) {
        const long cols = dim - col < kColumnTileCols ? dim - col : kColumnTileCols;
        __tx_lsu_tcsr_write<LSU_DIM1>(cols - 1);
        __tx_lsu_dma_d2u<0>(tile, (long)(input + col * kVectorLanes));
        dayan_wait_lsu();
        const bool first = col == 0;
        const bool last = col + cols == dim;
        __tx_vec_tcsr_write<VEC_DIM0>(cols - 1);
        reserve_vec(4);
        __tx_vec_lsu_g2v_broadcast32<0, 0>(0xff7fffffU);
        __tx_vec_lsu_u2v<0, 0>(tile);
        __tx_vec_vv_fp32_max<0, 1, 0, 0>();
        // Carry the scan maximum across the two VEC submissions.
        __tx_vec_lsu_v2u<0, 1>(scan_max);
        launch_vec(1, 3, 4);
        dayan_wait_vec();

        constexpr long prologue = 5;
        constexpr long loop_end = prologue + 5;
        const long instructions = loop_end + 2 + (first ? 0 : 6) +
                                  (last ? 1 : 0);
        reserve_vec(instructions);
        if (first) __tx_vec_lsu_g2v_broadcast32<1, 0>(0xff7fffffU);
        else __tx_vec_lsu_u2v<1, 1>(max_state);
        __tx_vec_lsu_u2v<0, 1>(scan_max);
        __tx_vec_vv_fp32_max<1, 0, 16, 0>();
        __tx_vec_lsu_g2v_broadcast32<1, 0>(kLog2eBits);
        __tx_vec_lsu_g2v_broadcast32<0, 0>(0);
        __tx_vec_lsu_u2v<0, 0>(tile);
        __tx_vec_vv_fp32_sub<0, 0, 17, 0>();
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        vec_sfu<1>(); // exp2
        __tx_vec_vv_fp32_add<0, 4, 0, 0>();
        // Each lane keeps its own maximum and sum until the final tile.
        if (!first) {
            __tx_vec_vv_fp32_sub<0, 18, 17, 0>();
            __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
            vec_sfu<1>();
            __tx_vec_lsu_u2v<1, 1>(sum_state);
            __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
            __tx_vec_vv_fp32_add<0, 4, 0, 0>();
        }
        if (first) __tx_vec_lsu_v2u<17, 1>(max_state);
        else __tx_vec_lsu_v2u<18, 1>(max_state);
        if (last) vec_sfu<5>();
        __tx_vec_lsu_v2u<0, 1>(sum_state);
        launch_vec(prologue, loop_end, instructions);
        dayan_wait_vec();
    }

    for (long col = 0; col < dim; col += kColumnTileCols) {
        const long cols = dim - col < kColumnTileCols ? dim - col : kColumnTileCols;
        __tx_lsu_tcsr_write<LSU_DIM1>(cols - 1);
        __tx_lsu_tcsr_write<LSU_GROUPSZ + LSU_DIM1>(cols - 1);
        __tx_lsu_dma_d2u<0>(tile, (long)(input + col * kVectorLanes));
        dayan_wait_lsu();
        __tx_vec_tcsr_write<VEC_DIM0>(cols - 1);
        reserve_vec(9);
        __tx_vec_lsu_u2v<1, 1>(max_state);
        __tx_vec_lsu_u2v<1, 1>(inv_sum);
        __tx_vec_lsu_g2v_broadcast32<1, 0>(kLog2eBits);
        __tx_vec_lsu_u2v<0, 0>(tile);
        __tx_vec_vv_fp32_sub<0, 0, 18, 0>();
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        vec_sfu<1>();
        __tx_vec_vv_fp32_mul<0, 0, 17, 0>();
        __tx_vec_lsu_v2u<0, 0>(tile);
        launch_vec(3, 9, 9);
        dayan_wait_vec();
        __tx_lsu_dma_u2d<1>((long)(output + col * kVectorLanes), tile);
        dayan_wait_lsu();
    }
}

static void softmax_worker(void *arg)
{
    const auto &task = *static_cast<const Worker *>(arg);
    __tx_vec_tcsr_write<VEC_SYNC>(0);
    __tx_vec_tcsr_write<VEC_DIM1>(0);
    __tx_vec_tcsr_write<VEC_DIM3>(0);
    __tx_vec_tcsr_write<VEC_DIM4>(0);
    __tx_vec_tcsr_write<VEC_DIM5>(0);
    __tx_vec_tcsr_write<VEC_IMPL_DEF_HINT>(0);
    __tx_vec_tcsr_write<VEC_V0_BASE>(0);
    __tx_vec_tcsr_write<VEC_V0_DIM1_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V0_DIM3_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V0_DIM4_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V0_DIM5_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V1_BASE>(0);
    __tx_vec_tcsr_write<VEC_V1_DIM0_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V1_DIM1_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V1_DIM2_STRIDE>(kVectorBytes);
    __tx_vec_tcsr_write<VEC_V1_DIM3_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V1_DIM4_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V1_DIM5_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V1_URAM_CHANNEL_STRIDE>(32);

    long unused;
    const long tile = task.tile;
    const long dram_stride = task.input_stride * sizeof(float);
    for (uint64_t row = 0; row < task.rows;) {
        const uint64_t remaining = task.rows - row;
        const bool column_wise = task.mode == 1;
        const bool one_row = task.mode == 2;
        const long row_group = column_wise ? kVectorLanes : 1;
        const long capacity = column_wise ? kVectorLanes : one_row ? 16 : kTileRows;
        const uint64_t groups = remaining / row_group;
        const uint64_t max_groups = task.worker_count * capacity / row_group;
        const long round_groups = groups < max_groups
            ? groups : max_groups;
        const long first_groups = (round_groups + task.worker_count - 1) / task.worker_count;
        const long active = (task.id + 1 == task.worker_count
            ? round_groups - task.id * first_groups : first_groups) * row_group;
        const uint64_t worker_row = row + task.id * first_groups * row_group;
        row += round_groups * row_group;
        if (!active) continue;
        const float *input = column_wise
            ? task.input + (worker_row / kVectorLanes) * task.dim * kVectorLanes
            : task.input + worker_row * task.input_stride;
        float *output = column_wise
            ? task.output + (worker_row / kVectorLanes) * task.dim * kVectorLanes
            : task.output + worker_row * task.input_stride;

        if (column_wise) {
            __tx_vec_tcsr_write<VEC_DIM2>(0);
            columnwise_group(input, output, tile, active, task.dim, unused);
            continue;
        }
        set_lsu_matrix<0>(unused, active, kDmaBytes, dram_stride, kRowStride);
        set_lsu_matrix<1>(unused, active, kDmaBytes, kRowStride, dram_stride);
        if (one_row) {
            __tx_lsu_tcsr_write<LSU_DIM0>(kVectorBytes / 64 - 1);
            __tx_lsu_tcsr_write<LSU_GROUPSZ + LSU_DIM0>(kVectorBytes / 64 - 1);
            __tx_vec_tcsr_write<VEC_V0_DIM0_STRIDE>(0);
            __tx_vec_tcsr_write<VEC_V0_DIM2_STRIDE>(kRowStride);
            __tx_vec_tcsr_write<VEC_V0_URAM_CHANNEL_STRIDE>(32);
            __tx_vec_tcsr_write<VEC_DIM2>(active - 1);
            reduce_pass<true>(input, tile, task.dim);
            output_pass<true>(input, output, tile, task.dim);
        } else {
            __tx_lsu_tcsr_write<LSU_DIM0>(task.dim / kDmaCols - 1);
            __tx_lsu_tcsr_write<LSU_GROUPSZ + LSU_DIM0>(task.dim / kDmaCols - 1);
            __tx_vec_tcsr_write<VEC_V0_DIM0_STRIDE>(32);
            __tx_vec_tcsr_write<VEC_V0_DIM2_STRIDE>(kRowsPerVector * kRowStride);
            __tx_vec_tcsr_write<VEC_V0_URAM_CHANNEL_STRIDE>(kRowStride);
            __tx_vec_tcsr_write<VEC_DIM2>((active - 1) / kRowsPerVector);
            reduce_pass<false>(input, tile, task.dim);
            output_pass<false>(input, output, tile, task.dim);
        }
    }
}
}
#endif

__kernel__ void colwise_softmax(const float *input, float *output,
                                uint64_t rows, uint64_t dim, int mode,
                                uint64_t input_stride, uint64_t *elapsed_cycles)
{
    if (!rows) return;
    if (!dim || dim % kDmaCols || mode < 0 || mode > 2 ||
        input_stride < dim || input_stride > INT64_MAX / sizeof(float) ||
        rows > INT64_MAX / sizeof(float) / input_stride) dayan_thread_exit(-22);
    const long uram = (long)dayan_uram_base();
    Worker workers[kWorkers];
    dayan_thread_resources_t resources = {};
    resources.lsu_tcsr_count = 2;
    resources.vec_tcsr_count = 1;
    int status = 0;
    const uint64_t begin = dayan_get_time();
    const uint64_t worker_count = mode == 1 ? 1 : kWorkers;
    for (uint64_t id = 0; id < worker_count && status >= 0; ++id) {
        workers[id] = {input, output, rows, worker_count, (long)dim, id,
                       uram + (long)id * kWorkerBytes, (long)input_stride, mode};
        status = dayan_create_thread("online-softmax", softmax_worker, &workers[id], &resources);
    }
    const int joined = dayan_thread_join_all();
    if (status < 0) dayan_thread_exit(status);
    if (joined < 0) dayan_thread_exit(joined);
    *elapsed_cycles = dayan_get_time() - begin;
}

DAYAN_KERNEL_TASK_DESC(colwise_softmax, 1, 2, 0, kUramBytes, 4, 0, 2, 0);

#if !defined(__DAYAN_DEVICE__)
#include "uram_config.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

__host__ int main(int argc, char **argv)
{
    if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
        std::printf("usage: %s colwise|rowwise8|rowwise1 rows dim\n", argv[0]);
        return 0;
    }
    if (argc != 4) return 2;
    int mode;
    if (!std::strcmp(argv[1], "colwise")) mode = 1;
    else if (!std::strcmp(argv[1], "rowwise8")) mode = 0;
    else if (!std::strcmp(argv[1], "rowwise1")) mode = 2;
    else return 2;
    auto parse = [](const char *text, uint64_t *value) {
        char *end;
        errno = 0;
        *value = std::strtoull(text, &end, 10);
        return !errno && end != text && *end == '\0' && *value != 0;
    };
    uint64_t rows, dim;
    if (!parse(argv[2], &rows) || !parse(argv[3], &dim) ||
        rows > INT64_MAX / sizeof(float) / dim) return 2;

    const uint64_t padded_rows = (rows + kVectorLanes - 1) / kVectorLanes * kVectorLanes;
    const uint64_t padded_dim = mode == 2
        ? (dim + kVectorLanes - 1) / kVectorLanes * kVectorLanes
        : (dim + kDmaCols - 1) / kDmaCols * kDmaCols;
    const uint64_t input_stride = padded_dim;
    std::vector<float> reference(rows * dim);
    std::vector<float> packed(padded_rows * padded_dim, 0.0f);
    std::vector<float> packed_output(packed.size(), 0.0f);
    for (uint64_t row = 0; row < rows; ++row) {
        for (uint64_t col = 0; col < dim; ++col) {
            const int sample = (row * 71 + col * 53 + (col / 8) * 19) % 251;
            const float value = (sample - 125) * 0.125f;
            reference[row * dim + col] = value;
            const uint64_t index = mode == 1
                ? ((row / kVectorLanes * padded_dim + col) * kVectorLanes + row % kVectorLanes)
                : row * padded_dim + col;
            packed[index] = value;
        }
    }
    for (uint64_t row = 0; row < rows; ++row) {
        for (uint64_t col = dim; col < padded_dim; ++col) {
            const uint64_t index = mode == 1
                ? ((row / kVectorLanes * padded_dim + col) * kVectorLanes + row % kVectorLanes)
                : row * padded_dim + col;
            packed[index] = -INFINITY;
        }
    }

    npu_runtime_options_t options;
    npu_runtime_options_init(&options);
    if (const char *socket = std::getenv("DAYAN_SERVER_SOCKET")) options.server_socket = socket;
    npu_runtime_t *runtime = nullptr;
    npu_context_t *context = nullptr;
    npu_stream_t *stream = nullptr;
    npu_buffer_t *in = nullptr, *out = nullptr, *cycles_buffer = nullptr;
    constexpr uint32_t timeout = 300000;
    const size_t bytes = packed.size() * sizeof(float);
    uint64_t capacity = 0;
    int status = npu_runtime_open(&runtime, &options);
    if (!status) status = demo_uram_capacity(runtime, kUramBytes, &capacity);
    if (!status) status = npu_context_create(runtime, nullptr, &context);
    if (!status) status = npu_stream_create(context, nullptr, &stream);
    npu_buffer_desc_t desc;
    npu_buffer_desc_init(&desc, bytes);
    desc.alignment = 64;
    if (!status) status = npu_buffer_create(context, &desc, &in);
    if (!status) status = npu_buffer_create(context, &desc, &out);
    npu_buffer_desc_init(&desc, sizeof(uint64_t));
    desc.alignment = 64;
    if (!status) status = npu_buffer_create(context, &desc, &cycles_buffer);

    const auto wait = [](npu_event_t *event) {
        npu_event_info_t info = {};
        const int waited = npu_event_wait(event, timeout, &info);
        const int destroyed = npu_event_destroy(event);
        if (waited < 0) return waited;
        return info.status < 0 ? static_cast<int>(info.status) : destroyed;
    };
    npu_event_t *event = nullptr;
    if (!status) status = npu_memcpy_h2d_async(stream, in, 0, packed.data(), bytes, &event);
    if (!status) status = wait(event);
    uint64_t device_cycles = 0;
    if (!status) {
        npu_kernel_launch_attrs_t attrs;
        npu_kernel_launch_attrs_init(&attrs, context, stream, "colwise-softmax");
        attrs.config.task_mode = NPUTaskMode::kSingleCore;
        attrs.config.task_dim = NPUTaskDim3{1, 1, 1};
        attrs.timeout_ms = timeout;
        status = colwise_softmax(in, out, padded_rows, padded_dim, mode,
                                 input_stride, cycles_buffer, &attrs);
    }
    if (!status) status = npu_memcpy_d2h_async(stream, &device_cycles,
                                                cycles_buffer, 0, sizeof(device_cycles), &event);
    if (!status) status = wait(event);
    if (!status) status = npu_memcpy_d2h_async(stream, packed_output.data(), out, 0, bytes, &event);
    if (!status) status = wait(event);
    if (!status) {
        uint64_t mismatches = 0;
        double max_abs = 0;
        double max_row_error = 0;
        for (uint64_t row = 0; row < rows; ++row) {
            double sum = 0;
            for (uint64_t col = 0; col < dim; ++col) sum += std::exp(reference[row * dim + col]);
            double actual_sum = 0;
            for (uint64_t col = 0; col < dim; ++col) {
                const uint64_t index = mode == 1
                    ? ((row / kVectorLanes * padded_dim + col) * kVectorLanes + row % kVectorLanes)
                    : row * padded_dim + col;
                const double actual = packed_output[index];
                const double expected = std::exp(reference[row * dim + col]) / sum;
                const double error = std::abs(actual - expected);
                max_abs = std::max(max_abs, error);
                actual_sum += actual;
                if (!std::isfinite(actual) || error > 1e-7 + 1e-5 * expected) {
                    if (mismatches < 4)
                        std::printf("mismatch row=%llu col=%llu actual=%g expected=%g\n",
                                    (unsigned long long)row, (unsigned long long)col,
                                    actual, expected);
                    ++mismatches;
                }
            }
            max_row_error = std::max(max_row_error, std::abs(actual_sum - 1));
        }
        std::printf("[host] mode=%s shape=[%llu,%llu] padded=[%llu,%llu] device_cycles=%llu mismatches=%llu max_abs=%g max_row_error=%g\n",
                    mode == 1 ? "colwise64" : mode == 2 ? "rowwise1" : "rowwise8",
                    (unsigned long long)rows, (unsigned long long)dim,
                    (unsigned long long)padded_rows, (unsigned long long)padded_dim,
                    (unsigned long long)device_cycles, (unsigned long long)mismatches,
                    max_abs, max_row_error);
        if (mismatches || max_row_error > 1e-5) status = -1;
    }
    if (cycles_buffer) npu_buffer_destroy(cycles_buffer);
    if (out) npu_buffer_destroy(out);
    if (in) npu_buffer_destroy(in);
    if (stream) npu_stream_destroy(stream);
    if (context) npu_context_destroy(context);
    if (runtime) npu_runtime_close(runtime);
    return status ? 1 : 0;
}
#endif

