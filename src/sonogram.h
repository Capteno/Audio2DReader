#pragma once
#include <opencv2/core.hpp>
#include <vector>

constexpr int kMelBands = 256;
constexpr float kFocal = 0.8f;  // focal length of a phone filming, in longer sides of the frame: it sees 64 degrees

struct Settings {
    int   thresholdOffset = 0;    // added to the Otsu threshold
    int   closing         = 50;   // iterations; fills the bright parts of the sonogram
    bool  removeBackground = true; // glare and washed-out ink make black look grey
    float noiseFloor      = 10;   // grey levels up to this one are silent
    float minDb           = -5;   // level of black and white pixels
    float maxDb           = 70;
};

struct Analysis {
    cv::Mat threshold, closed;         // at most 960 pixels wide or high, unlike the coordinates below, which are the frame's
    std::vector<cv::Point> contour;
    std::vector<cv::Point2f> corners;  // top-left, top-right, bottom-right, bottom-left; empty if not found
    cv::Mat sonogram;                  // rectified, kMelBands rows, low frequencies on top
    float centre = 0;                  // sonogram column under the centre of the frame, even outside
    int cursor = -1;                   // the same, -1 if outside
    cv::Point2f cursorTop, cursorBottom;
    cv::Mat mel;                       // power per mel band at the cursor; empty if there is none
};

Analysis analyse(const cv::Mat& bgr, const Settings& settings);

// The columns the cursor crosses from one frame to the next, evenly spaced in time, as power per mel band.
// Only the column of `to` if the motion between them is not found. Otherwise `travel` receives it, in columns.
cv::Mat columnsBetween(const Analysis& from, const Analysis& to, const Settings& settings, float* travel = nullptr);
