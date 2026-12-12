#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace vision_parity {

struct RowMetrics {
    double ref_norm;
    double cosine;
};

struct Metrics {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double min_cos = 1.0;
    double med_cos = 1.0;
    bool all_finite = true;
    std::vector<RowMetrics> rows;
    std::vector<uint32_t> worst_first;

    bool in_worst_five(uint32_t row) const {
        const auto first = worst_first.begin();
        const auto last = first + std::min<std::size_t>(5, worst_first.size());
        return std::find(first, last, row) != last;
    }
};

inline Metrics compare_rows(const std::vector<float>& got, const std::vector<float>& ref,
                            uint32_t rows, uint32_t cols) {
    Metrics m;
    double diff_sq = 0.0, ref_sq = 0.0;
    m.rows.reserve(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double dot = 0.0, ng = 0.0, nr = 0.0;
        bool finite = true;
        for (uint32_t c = 0; c < cols; ++c) {
            const double g = got[std::size_t(r) * cols + c];
            const double v = ref[std::size_t(r) * cols + c];
            if (!std::isfinite(g) || !std::isfinite(v)) finite = false;
            const double d = g - v;
            diff_sq += d * d;
            ref_sq += v * v;
            m.max_abs = std::max(m.max_abs, std::fabs(d));
            dot += g * v;
            ng += g * g;
            nr += v * v;
        }
        m.all_finite &= finite;
        double cosine = (ng > 0.0 && nr > 0.0) ? dot / std::sqrt(ng * nr) : 0.0;
        if (!finite) cosine = std::numeric_limits<double>::quiet_NaN();
        m.rows.push_back({std::sqrt(nr), cosine});
    }
    m.worst_first.resize(rows);
    std::iota(m.worst_first.begin(), m.worst_first.end(), 0u);
    // Nonfinite rows sort first. Equal values retain ascending spatial index.
    std::stable_sort(m.worst_first.begin(), m.worst_first.end(), [&](uint32_t a, uint32_t b) {
        const double x = m.rows[a].cosine, y = m.rows[b].cosine;
        if (std::isnan(x)) return !std::isnan(y);
        return x < y;
    });
    m.min_cos = m.rows[m.worst_first.front()].cosine;
    m.med_cos = m.rows[m.worst_first[rows / 2u]].cosine;
    m.rel_l2 = diff_sq == 0.0 ? 0.0 : std::sqrt(diff_sq / ref_sq);
    return m;
}

struct Bf16Limits {
    double rel_l2 = 0.05;
    double min_cos = 0.98;
    std::size_t max_rows_below_098 = 0;
};

inline std::size_t rows_below_098(const Metrics& m) {
    return std::count_if(m.rows.begin(), m.rows.end(),
                         [](const RowMetrics& r) { return r.cosine < 0.98; });
}

inline bool passes_bf16(const Metrics& m, const Bf16Limits& limits = {}) {
    return m.all_finite && m.rel_l2 <= limits.rel_l2 && m.min_cos >= limits.min_cos &&
           m.med_cos >= 0.999 && rows_below_098(m) <= limits.max_rows_below_098;
}

}  // namespace vision_parity
