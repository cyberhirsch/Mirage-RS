// The stroke cell search comes from Seb Hirsch's own earlier work; see THIRD_PARTY_NOTICES.md.
//
// Painted strokes' table at export (Mirage NPR-2): each sample finds its cell among mNPR's
// stretched 3D Voronoi cells, and equal cells sum their normals. A host version of the kernel's
// strokeCell, in float32 step by step: this file is built without contraction or fast-math (see
// CMakeLists.txt), and its answers are compared with a NumPy reference (scripts/strokes_native_test.py).
#include "strokes.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace tlx {
namespace {

constexpr size_t kBatch = size_t(1) << 20;  // samples; sums are taken per batch, then over batches
constexpr unsigned kMaxThreads = 8;

struct Key
{
    int32_t v[4];
};

bool operator<(const Key& a, const Key& b)
{
    for (int i = 0; i < 4; i++)
        if (a.v[i] != b.v[i])
            return a.v[i] < b.v[i];
    return false;
}

bool operator==(const Key& a, const Key& b)
{
    return std::memcmp(a.v, b.v, sizeof(a.v)) == 0;
}

// Out of range gives INT32_MIN, written out rather than left to the conversion: the table
// must not depend on the compiler, however far from the origin a scene is.
int32_t floorToInt(float f)
{
    const float low = std::floor(f);
    if (!(low >= -2147483648.0f && low < 2147483648.0f))
        return std::numeric_limits<int32_t>::min();
    return int32_t(low);
}

int32_t wrapped(int32_t a, int b)
{
    return int32_t(uint32_t(a) + uint32_t(b));
}

float dot3(const float a[3], const float b[3])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// mNPR's pcg_3d: the float bits hashed to three floats in [0, 1).
void pcg3(const float in[3], float out[3])
{
    uint32_t x, y, z;
    std::memcpy(&x, &in[0], 4);
    std::memcpy(&y, &in[1], 4);
    std::memcpy(&z, &in[2], 4);
    x = x * 1664525u + 1013904223u;
    y = y * 1664525u + 1013904223u;
    z = z * 1664525u + 1013904223u;
    x += y * z;
    y += z * x;
    z += x * y;
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x += y * z;
    y += z * x;
    z += x * y;
    const float scale = float(1.0 / 4294967296.0);
    out[0] = float(x) * scale;
    out[1] = float(y) * scale;
    out[2] = float(z) * scale;
}

struct Search
{
    float inv2;
    int reach;
};

// Cell base + offset against the point: keeps the nearer under the stretched distance.
void tryCell(const float q[3], const int32_t base[3], int ox, int oy, int oz, float inv2, const float* n, float& best,
             int32_t cell[3])
{
    const int32_t c[3] = {wrapped(base[0], ox), wrapped(base[1], oy), wrapped(base[2], oz)};
    const float cf[3] = {float(c[0]), float(c[1]), float(c[2])};
    float h[3], g[3];
    pcg3(cf, h);
    const float v[3] = {q[0] - (cf[0] + h[0]), q[1] - (cf[1] + h[1]), q[2] - (cf[2] + h[2])};
    const float shifted[3] = {cf[0] + 17.31f, cf[1] + 17.31f, cf[2] + 17.31f};
    pcg3(shifted, g);
    float d[3] = {g[0] * 2.0f - 1.0f, g[1] * 2.0f - 1.0f, g[2] * 2.0f - 1.0f + 1e-4f};
    const float len = std::sqrt(dot3(d, d));
    d[0] /= len;
    d[1] /= len;
    d[2] /= len;
    if (n) {  // Tangent shape: into the plane of the unit normal; a direction along it stays
        const float dn = dot3(d, n);
        const float t[3] = {d[0] - n[0] * dn, d[1] - n[1] * dn, d[2] - n[2] * dn};
        const float tt = dot3(t, t);
        if (tt > 1e-6f) {
            const float l = std::sqrt(tt);
            d[0] = t[0] / l;
            d[1] = t[1] / l;
            d[2] = t[2] / l;
        }
    }
    const float along = dot3(v, d);
    const float perp[3] = {v[0] - d[0] * along, v[1] - d[1] * along, v[2] - d[2] * along};
    const float dist = along * along * inv2 + dot3(perp, perp);
    if (dist < best) {
        best = dist;
        cell[0] = c[0];
        cell[1] = c[1];
        cell[2] = c[2];
    }
}

// The 27 cells around, then farther shells while one could still win.
void findCell(const float q[3], const Search& s, const float* n, int32_t cell[3])
{
    const int32_t base[3] = {floorToInt(q[0]), floorToInt(q[1]), floorToInt(q[2])};
    float best = std::numeric_limits<float>::infinity();
    cell[0] = base[0];
    cell[1] = base[1];
    cell[2] = base[2];
    for (int z = -1; z <= 1; z++)
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++)
                tryCell(q, base, x, y, z, s.inv2, n, best, cell);
    for (int m = 2; m <= s.reach; m++) {
        if (!(float((m - 1) * (m - 1)) * s.inv2 < best))
            break;
        for (int z = -m; z <= m; z++)
            for (int y = -m; y <= m; y++)
                for (int x = -m; x <= m; x++) {
                    if (std::max(std::max(std::abs(x), std::abs(y)), std::abs(z)) != m)
                        continue;
                    const int off[3] = {x, y, z};
                    float e[3];
                    for (int k = 0; k < 3; k++) {
                        const float lo = float(wrapped(base[k], off[k]));
                        e[k] = std::max(std::max(lo - q[k], q[k] - (lo + 1.0f)), 0.0f);
                    }
                    if (dot3(e, e) * s.inv2 < best)
                        tryCell(q, base, x, y, z, s.inv2, n, best, cell);
                }
    }
}

struct Row
{
    Key key;
    uint32_t at;
};

// Equal keys summed in input order; the result is sorted by key.
void reduce(const std::vector<Key>& keys, const double* normals, std::vector<Key>& outKeys, std::vector<double>& outNormals)
{
    std::vector<Row> rows(keys.size());
    for (size_t i = 0; i < keys.size(); i++)
        rows[i] = {keys[i], uint32_t(i)};
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        return a.key == b.key ? a.at < b.at : a.key < b.key;
    });
    outKeys.clear();
    outNormals.clear();
    for (size_t i = 0; i < rows.size(); i++) {
        if (i == 0 || !(rows[i].key == rows[i - 1].key)) {
            outKeys.push_back(rows[i].key);
            outNormals.insert(outNormals.end(), 3, 0.0);
        }
        for (int c = 0; c < 3; c++)
            outNormals[outNormals.size() - 3 + c] += normals[size_t(rows[i].at) * 3 + c];
    }
}

}  // namespace

size_t strokeTable(const float* points, const float* units, const double* normals, const int32_t* ids, size_t count,
                   float stretch, int32_t* outKeys, float* outNormals)
{
    Search search;
    search.inv2 = float(1.0 / (double(stretch) * double(stretch)));
    search.reach = std::min(int(std::ceil(double(stretch) * 1.7320508)) + 1, 8);
    const size_t batches = (count + kBatch - 1) / kBatch;
    std::vector<std::vector<Key>> batchKeys(batches);
    std::vector<std::vector<double>> batchNormals(batches);
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t b = next++; b < batches; b = next++) {
            const size_t start = b * kBatch, stop = std::min(count, start + kBatch);
            std::vector<Key> keys(stop - start);
            for (size_t i = start; i < stop; i++) {
                int32_t c[3];
                findCell(&points[i * 3], search, units ? &units[i * 3] : nullptr, c);
                keys[i - start] = {{c[0], c[1], c[2], ids[i]}};
            }
            reduce(keys, &normals[start * 3], batchKeys[b], batchNormals[b]);
        }
    };
    // Which thread takes a batch changes nothing: sums stay per batch and batches stay in order.
    const unsigned threads = std::max(1u, std::min(kMaxThreads, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; t++)
        pool.emplace_back(work);
    work();
    for (std::thread& t : pool)
        t.join();

    std::vector<Key> allKeys;
    std::vector<double> allNormals;
    for (size_t b = 0; b < batches; b++) {
        allKeys.insert(allKeys.end(), batchKeys[b].begin(), batchKeys[b].end());
        allNormals.insert(allNormals.end(), batchNormals[b].begin(), batchNormals[b].end());
        std::vector<Key>().swap(batchKeys[b]);
        std::vector<double>().swap(batchNormals[b]);
    }
    std::vector<Key> uniqueKeys;
    std::vector<double> sums;
    reduce(allKeys, allNormals.data(), uniqueKeys, sums);
    for (size_t i = 0; i < uniqueKeys.size(); i++)
        std::memcpy(&outKeys[i * 4], uniqueKeys[i].v, sizeof(Key));
    for (size_t i = 0; i < sums.size(); i++)
        outNormals[i] = float(sums[i]);
    return uniqueKeys.size();
}

}  // namespace tlx
