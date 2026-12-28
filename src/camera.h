#pragma once
#include <opencv2/core.hpp>
#include <atomic>
#include <filesystem>
#include <stop_token>
#include <vector>

// A virtual phone over a sonogram lying on white paper.
struct CameraKey {
    double time = 0;                   // seconds
    float x = 0.5f, y = 0.5f;          // point under the centre of the frame, 0 to 1 across the sonogram
    float zoom = 0.6f;                 // height of the sonogram, in frame heights
    float rotation = 0;                // degrees
    float tiltX = 0, tiltY = 0;        // degrees, left-right and up-down; up to kMaxTilt
};

constexpr float kMaxTilt = 40;  // beyond, the horizon could enter the frame

// What makes a video look filmed by hand.
struct Flaws {
    float shake = 0;  // 0 to 1
    float blur = 0;   // radius in pixels of a 1080p frame
    float exposure = 0;  // seconds during which each frame gathers light, which smears what moves
    float noise = 0;     // spread of the grain, in grey levels
    float shadow = 0;    // 0 to 1, darkens towards the bottom right corner
};

// Smooth motion between keys sorted by time. It never overshoots a key, and is steady between two keys alone.
CameraKey cameraAt(const std::vector<CameraKey>& keys, double time);

// Homography from the pixels of the sonogram to those of the frame.
cv::Mat cameraView(const CameraKey& key, cv::Size sonogram, cv::Size frame);

// The same view held by a trembling hand. A given time always gives the same tremble.
CameraKey shaken(CameraKey key, double time, cv::Size sonogram, float shake);

// What the phone sees of a grey sonogram without its margin.
cv::Mat film(const cv::Mat& sonogram, const CameraKey& key, cv::Size frame);
cv::Mat film(const cv::Mat& sonogram, const std::vector<CameraKey>& keys, double time, cv::Size frame, const Flaws& flaws);

// Writes the whole motion as an MP4 file. Returns false when it fails or is stopped, and then leaves no file.
bool writeVideo(const std::filesystem::path& path, const cv::Mat& sonogram, const std::vector<CameraKey>& keys,
                const Flaws& flaws, cv::Size frame, int fps, std::atomic<int>& written, std::stop_token stop = {});
