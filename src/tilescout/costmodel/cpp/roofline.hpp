#pragma once

#include <array>

namespace tilescout {

using Terms = std::array<double, 4>;

Terms features(bool attention, int m, int n, int k, int heads, int bytes,
               int bm, int bn, int bk, int warps, int stages, int sms,
               double layout_penalty, double reuse, bool causal);
double predict(const Terms& work, const Terms& coefficients);

}  // namespace tilescout
