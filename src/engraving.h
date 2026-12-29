#pragma once
#include "sonogram.h"

// The sonogram as an engraving: black lines from left to right on bare paper, one per range of notes, low ones on top.
// The louder, the thicker. The first and the last lines have a fixed thickness and tell where the engraving lies.
// Once found, it is read like a strip.

// Engraves a strip drawn without margin.
cv::Mat drawEngraving(const cv::Mat& strip);

// Tells a drawn engraving from the other shapes. The image has no margin.
bool isEngraving(const cv::Mat& image);

Analysis analyseEngraving(const cv::Mat& bgr, const Settings& settings);
