// Compile only with the test target. This exercises the actual private kernels
// without adding test entry points to the serving library.
#include "../src/kernels_nsa_mhc.cu"
#include "../src/kernels_mxfp4_moe.cu"
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace aldrise_dsv41;

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(e));
        exit(1);
    }
}

template<class T> static T* alloc(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

static void test_select(int n, int pattern, bool mask) {
    std::vector<float> scores(n);
    for (int i = 0; i < n; ++i) {
        // Uniform ties, ties across warps, and distinct values.
        scores[i] = pattern == 0 ? 0.f : pattern == 1 ? float((i * 71) % 19 - 9)
                                                       : float((i * 311) % 65537 - 32768);
    }
    const int bs = CANDIDATE_BLOCK_SIZE, nb = (n + bs - 1) / bs;
    std::vector<uint8_t> eligible(n, 1);
    const bool active = mask && nb > CANDIDATE_TOPK_BLOCKS;
    if (active) {
        std::vector<int> blocks(nb);
        std::iota(blocks.begin(), blocks.end(), 0);
        std::vector<float> maxima;
        for (int i = 0; i < n; i += bs)
            maxima.push_back(*std::max_element(scores.begin() + i, scores.begin() + std::min(i + bs, n)));
        maxima.back() = INFINITY;
        std::stable_sort(blocks.begin(), blocks.end(), [&](int a, int b){ return maxima[a] > maxima[b]; });
        for (int j = CANDIDATE_TOPK_BLOCKS; j < nb; ++j) {
            const int start = blocks[j] * bs;
            std::fill(eligible.begin() + start, eligible.begin() + std::min(n, start + bs), 0);
        }
    }
    std::vector<int> ref;
    for (int i = 0; i < n; ++i) if (eligible[i]) ref.push_back(i);
    if (n > INDEX_TOPK) {
        std::stable_sort(ref.begin(), ref.end(), [&](int a, int b){ return scores[a] > scores[b]; });
        ref.resize(INDEX_TOPK);
        const float cut = scores[ref.back()];
        auto ties = std::find_if(ref.begin(), ref.end(), [&](int i){ return scores[i] == cut; });
        std::sort(ref.begin(), ties);
    }
    ref.resize(INDEX_TOPK, -1);

    auto sc = alloc<float>(n);
    auto cm = alloc<uint8_t>(nb);
    auto ids = alloc<int>(INDEX_TOPK);
    check(cudaMemcpy(sc, scores.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    for (int rep = 0; rep < 5; ++rep) {
        check(cudaMemset(cm, 0x88 + rep, nb));
        check(cudaMemset(ids, 0x88 + rep, INDEX_TOPK * sizeof(int)));
        if (mask) k_candidate_mask<<<1, 128>>>(sc, cm, 1, 0, n, n - 1, 1, nullptr);
        k_topk_row<<<1, 128>>>(sc, cm, ids, 1, 0, n, n - 1, 1, nullptr, mask);
        check(cudaGetLastError());
        std::vector<int> got(INDEX_TOPK);
        check(cudaMemcpy(got.data(), ids, INDEX_TOPK * sizeof(int), cudaMemcpyDeviceToHost));
        if (active) {
            std::vector<uint8_t> blocks(nb), actual(n);
            check(cudaMemcpy(blocks.data(), cm, nb, cudaMemcpyDeviceToHost));
            for (int i=0; i<n; ++i) actual[i] = blocks[i/bs];
            if (actual != eligible) {
                fprintf(stderr, "candidate failure n=%d pattern=%d\n", n, pattern);
                exit(1);
            }
        }
        if (ref != got) {
            const int i = std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin();
            fprintf(stderr, "top-k failure n=%d pattern=%d masked=%d slot=%d want=%d got=%d\n",
                    n, pattern, mask, i, ref[i], got[i]);
            exit(1);
        }
    }
    check(cudaFree(sc)); check(cudaFree(cm)); check(cudaFree(ids));
}

static void test_sum(int rows, int k, int width) {
    const int size = rows * HIDDEN_DIM;
    std::vector<float> out(size), ref(size), data(rows * k * width);
    auto pairs = alloc<float>(data.size());
    auto dst = alloc<float>(size);
    auto wire = alloc<__nv_bfloat16>(size);
    const float values[] = {1e8f, -1e8f, 3.25f, -7.5f, 0.125f, 1e-6f};
    for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < size; ++i) ref[i] = float(i % 79 - 39 + rep) / 7.f;
        check(cudaMemcpy(dst, ref.data(), size * sizeof(float), cudaMemcpyHostToDevice));
        for (int base = 0; base < HIDDEN_DIM; base += width) {
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < k; ++j) {
                    for (int c = 0; c < width; ++c) {
                        float v = values[(r + c + base + j + rep) % 6];
                        data[(r * k + j) * width + c] = v;
                        ref[r * HIDDEN_DIM + base + c] += v;
                    }
                }
            }
            check(cudaMemcpy(pairs, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
            if (rows <= MAX_VERIFY_ROWS) {
                reduce_w2_slots<0, true><<<(rows * width / 4 + 255) / 256, 256>>>(
                    reinterpret_cast<float4*>(pairs), reinterpret_cast<float4*>(dst), rows, k, width, base,
                    reinterpret_cast<__nv_bfloat162*>(wire));
                check(cudaGetLastError());
                std::vector<__nv_bfloat16> got(size);
                check(cudaMemcpy(got.data(), wire, size * sizeof(got[0]), cudaMemcpyDeviceToHost));
                for (int i = 0; i < size; ++i) {
                    const auto rounded = __float2bfloat16_rn(ref[i]);
                    if (memcmp(&rounded, &got[i], sizeof(rounded))) {
                        fprintf(stderr, "direct W2 failure rows=%d k=%d i=%d\n", rows, k, i);
                        exit(1);
                    }
                }
            }
            reduce_w2_slots<<<(rows * width / 4 + 255) / 256, 256>>>(
                reinterpret_cast<float4*>(pairs), reinterpret_cast<float4*>(dst), rows, k, width, base);
            check(cudaGetLastError());
        }
        check(cudaMemcpy(out.data(), dst, size * sizeof(float), cudaMemcpyDeviceToHost));
        if (memcmp(out.data(), ref.data(), size * sizeof(float))) {
            fprintf(stderr, "sum failure M=%d K=%d\n", rows, k);
            exit(1);
        }
    }
    check(cudaFree(wire));
    check(cudaFree(pairs)); check(cudaFree(dst));
}

// Every possible pair of packed bytes, including signed zero.
__global__ void check_w13_table(unsigned* errors) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    if (expand_w13<true>(x) != cvt_e2m1x4_to_e4m3x4(x)) atomicAdd(errors, 1u);
}

// Check every routed (row, choice) after undoing the nondeterministic bucket
// insertion order. The separate prefill router is the ordered reference.
static void test_routing() {
    constexpr int k = 6, cap = MAX_VERIFY_ROWS * k;
    auto x = alloc<float>(MAX_VERIFY_ROWS * MAX_EXPERTS_CAP);
    auto b = alloc<float>(MAX_EXPERTS_CAP);
    auto ids = alloc<int>(cap);
    auto weights = alloc<float>(cap);
    auto tiles = alloc<TileDesc>(cap);
    auto count = alloc<int>(1);
    auto tasks = alloc<int>(2);
    auto pairs = alloc<int>(cap);
    auto rows = alloc<int>(cap);
    auto values = alloc<float>(cap);
    int cases = 0;
    for (int e : {128, 384}) for (int pattern = 0; pattern < 3; ++pattern) {
        std::vector<float> inputs(MAX_VERIFY_ROWS * e), bias(e);
        for (int i = 0; i < MAX_VERIFY_ROWS * e; ++i) {
            if (pattern == 1) inputs[i] = (i * 71 % 311 - 150) * 0.2f;
            if (pattern == 2) inputs[i] = (i * 43 % 59 - 29) * 0.000001f;
        }
        for (int i = 0; i < e; ++i) bias[i] = pattern == 1 ? float(i % 13 - 7) : -1.f;
        check(cudaMemcpy(x, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(b, bias.data(), e * sizeof(float), cudaMemcpyHostToDevice));
        router_topk_kernel<<<(MAX_VERIFY_ROWS + 3) / 4, 128>>>(
            x, b, ids, weights, nullptr, MAX_VERIFY_ROWS, e, k);
        check(cudaGetLastError());
        int ref[cap];
        float score[cap];
        check(cudaMemcpy(ref, ids, sizeof(ref), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(score, weights, sizeof(score), cudaMemcpyDeviceToHost));
        for (int m = 1; m <= MAX_VERIFY_ROWS; ++m) {
            if (m <= 16) {
                router_topk_bucket_small_kernel<16><<<1, 512>>>(
                    x, b, tiles, count, tasks, pairs, rows, values, m, e, k, 16);
            } else {
                router_topk_bucket_small_kernel<MAX_VERIFY_ROWS><<<1, 512>>>(
                    x, b, tiles, count, tasks, pairs, rows, values, m, e, k, 16);
            }
            check(cudaGetLastError());
            TileDesc list[cap];
            int n, pair[cap], row[cap];
            float val[cap];
            check(cudaMemcpy(&n, count, sizeof(int), cudaMemcpyDeviceToHost));
            if (n < 1 || n > m * k) std::exit(2);
            check(cudaMemcpy(list, tiles, n * sizeof(TileDesc), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(pair, pairs, m * k * sizeof(int), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(row, rows, m * k * sizeof(int), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(val, values, m * k * sizeof(float), cudaMemcpyDeviceToHost));
            bool seen[cap]{};
            int checked = 0;
            for (int j = 0; j < n; ++j) {
                auto t = list[j];
                if (t.count < 1 || t.count > 16 || t.pair_start < 0 ||
                    t.pair_start > m * k - t.count) std::exit(2);
                for (int i = t.pair_start; i < t.pair_start + t.count; ++i) {
                    int p = pair[i];
                    if (p < 0 || p >= m * k || seen[p] || ref[p] != t.e ||
                        row[i] != p / k || memcmp(&score[p], &val[i], sizeof(float))) {
                        fprintf(stderr, "router mismatch width=%d experts=%d pattern=%d pair=%d\n",
                                m, e, pattern, p);
                        std::exit(2);
                    }
                    seen[p] = true;
                    ++checked;
                }
            }
            if (checked != m * k) std::exit(2);
            ++cases;
        }
    }
    // A distinct high logit on each sibling beats a common expert only
    // before pooling. The ordinary router on the masked logits gives the
    // same six IDs and the correct unpooled weights in every row.
    {
        constexpr int m=DSPARK_BLOCK_SIZE, e=DSPARK_ROUTED_EXPERTS;
        std::vector<float> logits(m*e,-10.f);
        for (int r=0; r<m; ++r)
            for (int j=0; j<k; ++j) logits[r*e+j]=8.f+j+r*.01f*(j+1);
        check(cudaMemset(b,0,e*sizeof(float)));
        check(cudaMemcpy(x,logits.data(),m*e*sizeof(float),cudaMemcpyHostToDevice));
        router_topk_kernel<<<(m+3)/4,128>>>(x,b,ids,weights,nullptr,m,e,k);
        float score[m*k];
        int ref[m*k];
        check(cudaMemcpy(score,weights,sizeof(score),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(ref,ids,sizeof(ref),cudaMemcpyDeviceToHost));
        for (int r=0; r<m; ++r) logits[r*e+10+r]=30.f;
        check(cudaMemcpy(x,logits.data(),m*e*sizeof(float),cudaMemcpyHostToDevice));
        for (int rep=0; rep<3; ++rep) {
            router_topk_bucket_small_kernel<16,true><<<1,512>>>(
                x,b,tiles,count,tasks,pairs,rows,values,m,e,k,16);
            TileDesc list[k];
            int n,pair[m*k];
            float val[m*k];
            check(cudaMemcpy(&n,count,sizeof(n),cudaMemcpyDeviceToHost));
            if (n!=k) std::exit(2);
            check(cudaMemcpy(list,tiles,sizeof(list),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(pair,pairs,sizeof(pair),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(val,values,sizeof(val),cudaMemcpyDeviceToHost));
            for (auto tile : list) {
                if (tile.count!=m) std::exit(2);
                for (int i=tile.pair_start; i<tile.pair_start+m; ++i) {
                    int p=pair[i];
                    if (p<0 || p>=m*k || tile.e!=ref[p] || memcmp(&val[i],&score[p],sizeof(float)))
                        std::exit(2);
                }
            }
        }
        puts("PASS MTP shared top-6 for seven rows, per-row weights exact on three repeats");
    }
    check(cudaFree(x)); check(cudaFree(b)); check(cudaFree(ids)); check(cudaFree(weights));
    check(cudaFree(tiles)); check(cudaFree(count)); check(cudaFree(tasks));
    check(cudaFree(pairs)); check(cudaFree(rows)); check(cudaFree(values));
    printf("PASS %d routing cases, including tied logits and multi-tile experts\n", cases);
}

// Exercise every possible tail after one full expert tile. Compare the
// packed GB10 kernels with the generic packed path, before the W2 gather.
template <int width, int slab>
static void test_packed_tiles() {
    constexpr int rows = 320;
    unsigned seed = 4319;
    auto bytes = [&](size_t n, unsigned mask, unsigned base) {
        std::vector<uint8_t> host(n);
        for (auto& v : host) {
            seed = 1664525u * seed + 1013904223u;
            v = base + ((seed >> 24) & mask);
        }
        auto ptr = alloc<uint8_t>(n);
        check(cudaMemcpy(ptr, host.data(), n, cudaMemcpyHostToDevice));
        return ptr;
    };
    auto x = bytes(rows * HIDDEN_DIM, 0xbf, 0);
    auto xs = bytes(rows * HIDDEN_DIM / 32, 3, 125);
    // Packed TP4 W2 has three 4-byte scale words per row, even at width 576.
    auto w1 = bytes(width * HIDDEN_DIM / 2, 255, 0);
    auto w3 = bytes(width * HIDDEN_DIM / 2, 255, 0);
    auto ws1 = bytes(HIDDEN_DIM * 12, 0x33, 0x66);
    auto ws3 = bytes(width * HIDDEN_DIM / 64, 0x33, 0x66);
    auto intermediate = alloc<uint8_t>(rows * width);
    auto scales = alloc<uint8_t>(rows * width / 32);
    auto slots = alloc<float>(rows * slab);
    auto tiles = alloc<TileDesc>(5);
    auto indices = alloc<int>(rows);
    auto weights = alloc<float>(rows);
    auto info = alloc<int>(4);
    int ids[rows];
    float scores[rows];
    for (int i = 0; i < rows; ++i) {
        ids[i] = rows - i - 1;
        scores[i] = (i % 17 + 1) * .03125f;
    }
    check(cudaMemcpy(indices, ids, sizeof(ids), cudaMemcpyHostToDevice));
    check(cudaMemcpy(weights, scores, sizeof(scores), cudaMemcpyHostToDevice));
    for (int tail = 1; tail <= 64; ++tail) {
        const int n = 256 + tail;
        TileDesc list[] = {{0, 0, 64}, {0, 64, 64}, {0, 128, 64}, {0, 192, 64}, {0, 256, tail}};
        check(cudaMemcpy(tiles, list, sizeof(list), cudaMemcpyHostToDevice));
        auto run = [&](auto optimized) {
            constexpr bool fast = decltype(optimized)::value;
            const int meta[] = {0, n, 5, 0};  // offsets, tile count, task counter
            check(cudaMemcpy(info, meta, sizeof(meta), cudaMemcpyHostToDevice));
            // Different poisons detect unwritten active slots on either path.
            check(cudaMemset(intermediate, fast ? 0x37 : 0xb4, rows * width));
            check(cudaMemset(scales, fast ? 125 : 127, rows * width / 32));
            check(cudaMemset(slots, fast ? 0x17 : 0x85, rows * slab * sizeof(float)));
            moe_stage1_kernel<64, 1, width, true, true, fast><<<5, 256, smem_stage1(64)>>>(
                x, xs, tiles, info + 2, indices, weights, w1, ws1, w3, ws3,
                intermediate, scales, nullptr, nullptr, n, info + 3);
            check(cudaGetLastError());
            check(cudaMemset(info + 3, 0, sizeof(int)));
            const int col = (tail % (HIDDEN_DIM / slab)) * slab;
            const size_t sm = smem_stage2(64, width, fast);
            moe_stage2_prefill_expert_kernel<width, slab, true, false, fast><<<3, 256, sm>>>(
                intermediate, scales, info, indices, w1, ws1, slots,
                1, col, tiles, info + 2, info + 3);
            check(cudaGetLastError());
            std::vector<uint8_t> snapshot(n * (width + width / 32 + slab * sizeof(float)));
            auto dst = snapshot.data();
            check(cudaMemcpy(dst, intermediate, n * width, cudaMemcpyDeviceToHost));
            dst += n * width;
            check(cudaMemcpy(dst, scales, n * width / 32, cudaMemcpyDeviceToHost));
            dst += n * width / 32;
            check(cudaMemcpy(dst, slots + (rows - n) * slab, n * slab * sizeof(float),
                             cudaMemcpyDeviceToHost));
            return snapshot;
        };
        auto ref = run(std::false_type{});
        check(cudaMemcpy(tiles, list, sizeof(list), cudaMemcpyHostToDevice));
        if (run(std::true_type{}) != ref) {
            fprintf(stderr, "Packed expert mismatch at tail=%d\n", tail);
            std::exit(2);
        }
    }
    for (auto p : {x, xs, w1, w3, ws1, ws3, intermediate, scales}) check(cudaFree(p));
    check(cudaFree(tiles)); check(cudaFree(indices)); check(cudaFree(weights));
    check(cudaFree(slots)); check(cudaFree(info));
    printf("PASS all 64 packed expert tile tails, intermediate bytes, scales and FP32 slots\n");
}

// Sample both ordinary and YaRN frequencies, including the ramp. The
// checkpoint creates these tensors on CUDA. A one-bit phase error can
// change BF16 rounding, then survive activation quantization.
static void test_checkpoint_rope() {
    constexpr int index[]={64+4,64+5,7*64+36,8*64+41,15*64+61};
    constexpr unsigned expected[][5]={
        {0x3f58940e,0x3f087dba,0x3f7fcd3b,0x3ccf388f,0x3b2ecfd0},
        {0x3f63e860,0x3ee92ff2,0x3f7ffed7,0x3b1bb3a5,0x374fe33d}
    };
    float* table=alloc<float>(16*64);
    for(int r=0;r<=1;++r) {
        checkpoint_frequencies<<<2,256>>>(table,16,r!=0);
        check(cudaGetLastError());
        unsigned observed[16*64];
        check(cudaMemcpy(observed,table,sizeof(observed),cudaMemcpyDeviceToHost));
        for(int j=0;j<5;++j) {
            if(observed[index[j]]!=expected[r][j]) {
                fprintf(stderr,"Checkpoint phase mismatch in table %d at %d\n",r,index[j]);
                std::exit(2);
            }
        }
    }
    __nv_bfloat16 row[HEAD_DIM]={};
    row[HEAD_DIM-60]=__float2bfloat16(-0.78515625f);
    row[HEAD_DIM-59]=__float2bfloat16(-3.1875f);
    auto* x=alloc<__nv_bfloat16>(HEAD_DIM);
    check(cudaMemcpy(x,row,sizeof(row),cudaMemcpyHostToDevice));
    nsa_detail::launch_rope_tail64(x,table,1,1,HEAD_DIM,1,1,nullptr,false,nullptr,true);
    check(cudaMemcpy(row,x,sizeof(row),cudaMemcpyDeviceToHost));
    if(__bfloat162float(row[HEAD_DIM-59])!=-3.203125f) {
        fprintf(stderr,"Checkpoint rotation changed at a BF16 boundary\n");
        std::exit(2);
    }
    check(cudaFree(table));
    check(cudaFree(x));
    puts("PASS checkpoint frequencies and complex BF16 rotation");
}

int main() {
    test_checkpoint_rope();
    test_packed_tiles<768, W2_CACHE_SLAB>();
    test_packed_tiles<576, W2_CACHE_SLAB>();
    test_packed_tiles<576, HIDDEN_DIM / W2_MAX_SLICES>();
    test_routing();
    auto errors = alloc<unsigned>(1);
    check(cudaMemset(errors, 0, sizeof(unsigned)));
    check_w13_table<<<256, 256>>>(errors);
    check(cudaGetLastError());
    unsigned bad;
    check(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
    check(cudaFree(errors));
    if (bad) {
        fprintf(stderr, "W13 expansion failures: %u\n", bad);
        return 1;
    }
    printf("PASS 65536 W13 expansion inputs\n");
    int selections = 0, sums = 0;
    for (int n : {1, 511, 512, 513, 515, 1025, 3399, 16384, 16385, 17013, 32768})
        for (int pattern : {0, 1, 2})
            for (bool mask : {false, true}) { test_select(n, pattern, mask); ++selections; }
    for (int rows : {1, 4, 13, 16, 17, 24, 32, 33, 47, 48, 63, 64, 65, 515})
        for (int k : {3, 6}) { test_sum(rows, k, rows > MAX_VERIFY_ROWS ? W2_SLAB : HIDDEN_DIM); ++sums; }
    for (int width : {W2_CACHE_SLAB, HIDDEN_DIM / W2_MAX_SLICES}) {
        test_sum(97, 6, width);
        ++sums;
    }
    printf("PASS: %d selector cases x 5, %d FP32 sum cases x 3\n", selections, sums);
}
