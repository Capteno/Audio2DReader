#pragma once
#include <opencv2/core.hpp>
#include <atomic>
#include <mutex>
#include <queue>
#include <tuple>
#include <vector>

constexpr int kSampleRate = 22050;

// Turns a stream of mel columns into sound. The phase, which a sonogram does not hold, is rebuilt with RT-PGHI:
// "Real-Time Spectrogram Inversion Using Phase Gradient Heap Integration", Prusa & Sondergaard, 2016.
class Synth {
public:
    static constexpr int kFft = 1024, kHop = kFft / 4, kBins = kFft / 2 + 1;

    Synth();

    // Glides through new columns over `seconds`, and stays on the last one. No column is silence.
    void setTarget(const cv::Mat& mel, double seconds);

    // Called from the audio thread.
    void render(float* out, int count);

    std::vector<float> magnitude();  // latest column, for display

private:
    void nextHop();
    void readPath(double glide, std::vector<float>& column) const;
    void integratePhase();

    cv::Mat melToStft_;
    std::vector<float> window_;

    std::mutex mutex_;  // guards the glide
    std::vector<std::vector<float>> path_;  // starts with the column heard when it was set
    double glide_ = 1, glideStep_ = 1;

    // Three consecutive columns: the time derivative is centred, which costs one hop of latency.
    std::vector<float> previous_, current_, next_;
    std::vector<float> fgradPrevious_, fgrad_, tgrad_, phasePrevious_, phase_;
    std::vector<char> done_;
    std::priority_queue<std::tuple<float, int, int>> heap_;

    cv::Mat spectrum_, frame_;
    std::vector<float> overlap_;
    std::atomic<int> read_ = kHop;  // samples played since the last hop
};

// Draws a sound sampled at kSampleRate as a sonogram that `analyse` reads with its default settings, on a white margin.
cv::Mat drawSonogram(const std::vector<float>& sound, int margin = 60);
