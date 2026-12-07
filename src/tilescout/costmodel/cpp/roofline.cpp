#include "roofline.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tilescout {

static double tiles(int length, int block) {
    return std::ceil(static_cast<double>(length) / block);
}

Terms features(bool attention, int m, int n, int k, int heads, int bytes,
               int bm, int bn, int bk, int warps, int stages, int sms,
               double layout_penalty, double reuse, bool causal) {
    if (std::min({m, n, k, heads, bytes, bm, bn, bk, warps, stages, sms}) <= 0 ||
        !std::isfinite(layout_penalty) || layout_penalty < 1 ||
        !std::isfinite(reuse) || reuse <= 0 || reuse > 1) {
        throw std::invalid_argument("invalid roofline inputs");
    }

    const auto mt = tiles(m, bm), nt = tiles(n, bn), kt = tiles(k, bk);
    const double blocks = mt * (attention ? heads : nt);
    const double active = std::min(blocks, static_cast<double>(sms));
    const double waves = std::ceil(blocks / sms);
    double loops = attention ? nt : kt;
    if (attention && causal) {
        // The first query tile can already see LK - LQ cached tokens.
        loops = (nt + tiles(std::min(n, n - m + bm), bn)) * 0.5;
    }

    const double flops = attention ? 4.0 * blocks * bm * bn * k * loops
                                   : 2.0 * blocks * bm * bn * bk * loops;
    const double loads = attention ? blocks * k * (bm + 2.0 * bn * loops)
                                  : blocks * bk * (bm + bn) * loops;
    const double stores = attention ? static_cast<double>(heads) * m * k
                                    : static_cast<double>(m) * n;
    const double parallelism = sms / active;
    const double pipeline = 1.0 + 0.25 / stages;
    // Scaling keeps the fitted coefficients in microseconds with similar magnitudes.
    return {flops * parallelism / 1e9, (loads * reuse * layout_penalty + stores) * bytes / 1e6,
            1.0, waves * (1.0 + loops / 16.0) * pipeline * (1.0 + (warps - 4.0) / 16.0)};
}

double predict(const Terms& work, const Terms& coefficients) {
    for (size_t i = 0; i < work.size(); ++i) {
        if (!std::isfinite(work[i]) || !std::isfinite(coefficients[i]) || work[i] < 0 || coefficients[i] < 0) {
            throw std::invalid_argument("roofline terms must be finite and nonnegative");
        }
    }
    return std::max(work[0] * coefficients[0], work[1] * coefficients[1]) +
           work[2] * coefficients[2] + work[3] * coefficients[3];
}

}  // namespace tilescout
