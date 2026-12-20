#pragma once

#include <cstddef>
#include <cstdint>

namespace tlx {

// Painted strokes' table: count grid-space samples (3 floats each), optional unit normals for the
// Tangent shape (3 floats, may be null), normals to sum (3 doubles), the fourth key column (one per
// sample). Writes up to count rows, sorted by key: keys (4 ints) and summed normals (3 floats).
// Returns the rows written.
size_t strokeTable(const float* points, const float* units, const double* normals, const int32_t* ids, size_t count,
                   float stretch, int32_t* outKeys, float* outNormals);

}  // namespace tlx
