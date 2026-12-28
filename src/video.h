#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Decodes a video in the background and keeps every frame, so that any of them can be shown at once.
class Video {
public:
    void open(const std::string& path);
    void make(int count, double fps, std::function<cv::Mat(int)> draw);  // without a file

    cv::Mat frame(int index);
    int loaded();                          // frames ready to be shown
    int total() { return finished_ ? loaded() : std::max(loaded(), expected_.load()); }
    double fps() const { return fps_; }
    bool finished() const { return finished_; }

private:
    void start(std::function<void(std::stop_token)> load);
    void add(cv::Mat image);

    std::mutex mutex_;
    // shortcut: about 100 KB per frame in memory, stream from disk for videos longer than a few minutes
    std::vector<std::vector<uchar>> frames_;
    std::atomic<int> expected_ = 0;
    std::atomic<double> fps_ = 30;
    std::atomic<bool> finished_ = true;
    std::jthread loader_;  // last member: joined before the others are destroyed
};

// Reads a camera in the background. Only its latest image is kept, so the delay never grows.
class Camera {
public:
    using Clock = std::chrono::steady_clock;

    static std::vector<std::string> names();  // in the order `open` expects

    void open(int index);
    void start(std::function<bool(cv::Mat&)> read);  // from any source; false when it has no image yet
    void stop() { reader_ = {}; }

    bool take(cv::Mat& image, Clock::time_point& when);  // false if there is no new image
    bool running() const { return running_; }

private:
    std::mutex mutex_;
    cv::Mat latest_;
    Clock::time_point when_;
    std::atomic<bool> running_ = false;
    std::jthread reader_;  // last member: joined before the others are destroyed
};
