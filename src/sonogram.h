#pragma once
#include <opencv2/core.hpp>
#include <vector>

constexpr int kMelBands = 256;

struct Settings {
    int   thresholdOffset = 0;    // added to the Otsu threshold
    int   closing         = 50;   // iterations; fills the bright parts of the sonogram
    bool  noiseGate       = true;
    float gateVariance    = 100;  // flat and dark areas below these two limits are silenced
    float gateMean        = 128;
    float minDb           = -5;   // level of black and white pixels
    float maxDb           = 70;
};

struct Analysis {
    cv::Mat threshold, closed;         // same size as the frame
    std::vector<cv::Point> contour;
    std::vector<cv::Point2f> corners;  // top-left, top-right, bottom-right, bottom-left; empty if not found
    cv::Mat sonogram;                  // rectified, kMelBands rows, low frequencies on top
    int cursor = -1;                   // sonogram column under the centre of the frame, -1 if outside
    cv::Point2f cursorTop, cursorBottom;
    cv::Mat mel;                       // power per mel band at the cursor; empty if there is none
};

Analysis analyse(const cv::Mat& bgr, const Settings& settings);
