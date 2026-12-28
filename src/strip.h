#pragma once
#include "sonogram.h"

// The sonogram as a rectangle: time from left to right, low frequencies on top. The cursor is the centre of the frame.
Analysis analyseStrip(const cv::Mat& bgr, const Settings& settings);

// Columns of `from` crossed by the cursor until `to`: finds what surrounds it in `to` again in `from`.
bool stripTravel(const Analysis& from, const Analysis& to, float& travel);
