#pragma once
#include "sonogram.h"

// The sonogram as a ring, like a record: time runs clockwise from a white notch, low frequencies are near the hole.
// The cursor is a needle at the top of the disc, read as either the disc or the phone turns.

constexpr float kDiscSeconds = 32;    // longest sound that stays readable
constexpr float kHole = 0.28f;        // radius of the hole, the disc having a radius of 1
constexpr int   kTurnColumns = 2048;  // columns of `Analysis::sonogram`, for a whole turn, notch included

// Where a part of the sound, from 0 to 1, lies on the disc, in turns clockwise from the notch.
float discTurn(float part);

// Bends a strip drawn without margin. The image is a square that the disc touches, on white.
cv::Mat drawDisc(const cv::Mat& strip);

// Tell a drawn disc from a strip, and how many columns it was made of. The image has no margin.
bool isDisc(const cv::Mat& image);
int discColumns(const cv::Mat& image);

Analysis analyseDisc(const cv::Mat& bgr, const Settings& settings);

// Columns crossed by the needle, the shortest way round.
bool discTravel(const Analysis& from, const Analysis& to, float& travel);

// Phones flip their picture by quarters of a turn, which no hand does between two images.
// Returns the turns to add to the needle to stay at the same place on the disc: 0 for a normal motion.
float cameraFlip(float turnBefore, float turnNow);
