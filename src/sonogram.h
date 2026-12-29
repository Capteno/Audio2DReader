#pragma once
#include <opencv2/core.hpp>
#include <chrono>
#include <utility>
#include <vector>

constexpr int kMelBands = 256;
constexpr float kFocal = 0.8f;  // focal length of a phone filming, in longer sides of the frame: it sees 64 degrees

// How the sonogram is laid out on the paper. Each has its file: strip.h, disc.h and engraving.h.
enum class Shape { Strip, Disc, Engraving };

struct Settings {
    Shape shape           = Shape::Strip;
    float needle          = 0;    // where the cursor reads a disc, in turns clockwise from its top
    int   thresholdOffset = 0;    // added to the Otsu threshold
    int   closing         = 50;   // iterations; fills the bright parts of the sonogram
    bool  removeBackground = true; // glare and washed-out ink make black look grey
    bool  paperWhite      = true; // white is the paper, or else the loudest point of the sonogram
    float noiseFloor      = 10;   // grey levels up to this one are silent
    float minDb           = -5;   // level of black and white pixels
    float maxDb           = 65;
};

// How long each step takes, in milliseconds.
struct Timing {
    using Clock = std::chrono::steady_clock;
    std::vector<std::pair<const char*, double>> steps;
    Clock::time_point last = Clock::now();

    void end(const char* step) {
        const auto now = Clock::now();
        steps.push_back({step, std::chrono::duration<double, std::milli>(now - last).count()});
        last = now;
    }
};

struct Analysis {
    Timing timing;
    cv::Mat threshold, closed;         // at most 960 pixels wide or high, unlike the coordinates below, which are the frame's
    std::vector<cv::Point> contour;
    std::vector<cv::Point2f> corners;  // of a strip or an engraving: top-left, top-right, bottom-right, bottom-left; empty if not found
    std::vector<cv::Point2f> rim, hole;  // outlines of a disc; empty if not found
    float turn = 0;                    // of a disc: what lies at its top, in turns clockwise from its notch
    cv::Mat sonogram;                  // rectified, kMelBands rows, low frequencies on top; empty if not found
    float centre = 0;                  // sonogram column under the cursor, even outside
    int cursor = -1;                   // the same, -1 if outside
    cv::Point2f cursorTop, cursorBottom;
    cv::Mat mel;                       // power per mel band at the cursor; empty if there is none
};

Analysis analyse(const cv::Mat& bgr, const Settings& settings);

// The columns the cursor crosses from one frame to the next, evenly spaced in time, as power per mel band.
// Only the column of `to` if the motion between them is not found. Otherwise `travel` receives it, in columns.
cv::Mat columnsBetween(const Analysis& from, const Analysis& to, const Settings& settings, float* travel = nullptr);

// Brightness of the paper everywhere, print included: the brightest point around, smoothed. From grey levels, as floats.
cv::Mat paperLight(const cv::Mat& image);

// From grey levels.
cv::Mat toPower(const cv::Mat& levels, const Settings& settings);
