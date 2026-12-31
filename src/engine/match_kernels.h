// The steps of match_math.h on the card: one thread for each value, over w x h of them.
#pragma once

#include <cuda_runtime.h>

#include "match_math.h"

#define MATCH_STEPS(X) \
    X(Change) X(Along) X(Count) X(Share) X(Filter) X(AcrossTo) X(DownTo) X(Went) X(Move) X(Lay) X(Lighten)

namespace srup::match {

#define MATCH_DECLARE(Step) void run(const Step& step, int w, int h, cudaStream_t stream);
MATCH_STEPS(MATCH_DECLARE)
#undef MATCH_DECLARE

}  // namespace srup::match
