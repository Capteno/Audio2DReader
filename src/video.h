#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <atomic>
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
