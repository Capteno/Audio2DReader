#include "synth.h"
#include "sonogram.h"
#include <algorithm>
#include <cmath>

namespace {

// Slaney mel scale, as in librosa: linear up to 1 kHz, then logarithmic.
double hzToMel(double hz) { return hz < 1000 ? hz * 3 / 200 : 15 + std::log(hz / 1000) * 27 / std::log(6.4); }
double melToHz(double mel) { return mel < 15 ? mel * 200 / 3 : 1000 * std::exp((mel - 15) * std::log(6.4) / 27); }

cv::Mat melFilters() {
    cv::Mat filters = cv::Mat::zeros(kMelBands, Synth::kBins, CV_64F);
    const double top = hzToMel(kSampleRate / 2.0);
    for (int band = 0; band < kMelBands; ++band) {
        const double low = melToHz(top * band / (kMelBands + 1));
        const double mid = melToHz(top * (band + 1) / (kMelBands + 1));
        const double high = melToHz(top * (band + 2) / (kMelBands + 1));
        for (int bin = 0; bin < Synth::kBins; ++bin) {
            const double hz = double(bin) * kSampleRate / Synth::kFft;
            const double weight = std::min((hz - low) / (mid - low), (high - hz) / (high - mid));
            filters.at<double>(band, bin) = std::max(0.0, weight) * 2 / (high - low);
        }
    }
    return filters;
}

} // namespace

Synth::Synth()
    : window_(kFft), path_(2, std::vector<float>(kBins)), previous_(kBins), current_(kBins), next_(kBins),
      fgradPrevious_(kBins), fgrad_(kBins), tgrad_(kBins), phasePrevious_(kBins), phase_(kBins), done_(kBins),
      spectrum_(1, kFft, CV_32F), overlap_(kFft) {
    cv::Mat inverse;
    // Same pseudo-inverse as inverting the filters directly, 50 times faster.
    const cv::Mat filters = melFilters();
    cv::invert(filters * filters.t(), inverse, cv::DECOMP_SVD);
    inverse = filters.t() * inverse;
    inverse.convertTo(melToStft_, CV_32F);
    for (int i = 0; i < kFft; ++i) window_[i] = float(0.5 - 0.5 * std::cos(2 * CV_PI * i / kFft));
}

void Synth::setTarget(const cv::Mat& mel, double seconds) {
    std::vector<std::vector<float>> path(std::max(1, mel.cols) + 1, std::vector<float>(kBins));
    if (!mel.empty()) {
        const cv::Mat power = melToStft_ * mel;
        for (int column = 0; column < mel.cols; ++column)
            for (int i = 0; i < kBins; ++i) path[column + 1][i] = std::sqrt(std::max(0.f, power.at<float>(i, column)));
    }
    std::lock_guard lock(mutex_);
    // The glide starts now, between two hops: a video frame does not last a whole number of them.
    const double sinceHop = double(read_) / kHop;
    readPath(std::min(1.0, glide_ + sinceHop * glideStep_), path[0]);
    path_.swap(path);
    glideStep_ = kHop / (seconds * kSampleRate);
    glide_ = -sinceHop * glideStep_;
}

std::vector<float> Synth::magnitude() {
    std::lock_guard lock(mutex_);
    return path_.back();
}

void Synth::render(float* out, int count) {
    for (int i = 0; i < count; ++i) {
        if (read_ == kHop) {
            nextHop();
            read_ = 0;
        }
        out[i] = overlap_[read_++];
    }
}

void Synth::readPath(double glide, std::vector<float>& column) const {
    const double at = glide * (path_.size() - 1);
    const size_t before = std::min(size_t(at), path_.size() - 2);
    const auto &a = path_[before], &b = path_[before + 1];
    for (int i = 0; i < kBins; ++i) column[i] = a[i] + float(at - before) * (b[i] - a[i]);
}

void Synth::nextHop() {
    std::swap(previous_, current_);
    std::swap(current_, next_);
    {
        std::lock_guard lock(mutex_);
        glide_ = std::min(1.0, glide_ + glideStep_);
        readPath(glide_, next_);
    }
    integratePhase();

    // OpenCV packs a real signal's spectrum as Re0, Re1, Im1, ..., Re(N/2).
    float* packed = spectrum_.ptr<float>();
    packed[0] = current_[0] * std::cos(phase_[0]);
    for (int i = 1; i < kBins - 1; ++i) {
        packed[2 * i - 1] = current_[i] * std::cos(phase_[i]);
        packed[2 * i] = current_[i] * std::sin(phase_[i]);
    }
    packed[kFft - 1] = current_[kBins - 1] * std::cos(phase_[kBins - 1]);
    cv::dft(spectrum_, frame_, cv::DFT_INVERSE | cv::DFT_SCALE);

    std::copy(overlap_.begin() + kHop, overlap_.end(), overlap_.begin());
    std::fill(overlap_.end() - kHop, overlap_.end(), 0.f);
    // 1.5 is the sum of the squared overlapping windows.
    for (int i = 0; i < kFft; ++i) overlap_[i] += frame_.at<float>(i) * window_[i] / 1.5f;
}

void Synth::integratePhase() {
    std::swap(phasePrevious_, phase_);
    std::swap(fgradPrevious_, fgrad_);

    constexpr double pi = CV_PI;
    static const double fmul = 2 * pi * -double(kFft) * kFft / (8 * std::log(0.01)) / (double(kHop) * kFft);
    const auto log = [](float x) { return std::log(x + 1e-6); };
    for (int i = 0; i < kBins; ++i) {
        const double overFrequency = (log(current_[std::min(i + 1, kBins - 1)]) - log(current_[std::max(i - 1, 0)])) / 2;
        const double overTime = (log(next_[i]) - log(previous_[i])) / 2;
        fgrad_[i] = float(overFrequency / fmul + 2 * pi * kHop / kFft * i);
        tgrad_[i] = float(-fmul * overTime + pi);
    }

    const float peak = std::max(*std::max_element(previous_.begin(), previous_.end()),
                                *std::max_element(current_.begin(), current_.end()));
    const float silence = peak * 1e-6f;
    std::fill(phase_.begin(), phase_.end(), 0.f);
    for (int i = 0; i < kBins; ++i) {
        done_[i] = current_[i] <= silence;
        if (previous_[i] > silence) heap_.emplace(previous_[i], i, 0);
    }

    const auto reach = [&](int bin, double phase) {
        phase_[bin] = float(std::remainder(phase, 2 * pi));
        done_[bin] = true;
        heap_.emplace(current_[bin], bin, 1);
    };
    for (;;) {
        // Spread from the loudest known bin: forward in time first, then along the frequencies.
        while (!heap_.empty()) {
            const auto [value, bin, column] = heap_.top();
            heap_.pop();
            if (column == 0) {
                if (!done_[bin]) reach(bin, phasePrevious_[bin] + (fgradPrevious_[bin] + fgrad_[bin]) / 2);
                continue;
            }
            if (bin + 1 < kBins && !done_[bin + 1]) reach(bin + 1, phase_[bin] + (tgrad_[bin] + tgrad_[bin + 1]) / 2);
            if (bin > 0 && !done_[bin - 1]) reach(bin - 1, phase_[bin] - (tgrad_[bin] + tgrad_[bin - 1]) / 2);
        }
        // A sound with no past starts at phase zero.
        int loudest = -1;
        for (int i = 0; i < kBins; ++i)
            if (!done_[i] && (loudest < 0 || current_[i] > current_[loudest])) loudest = i;
        if (loudest < 0) return;
        reach(loudest, 0);
    }
}

cv::Mat drawSonogram(const std::vector<float>& sound, int margin) {
    constexpr int fft = Synth::kFft, hop = Synth::kHop, bins = Synth::kBins;
    const cv::Mat filters = melFilters();
    const int columns = int(sound.size() / hop) + 1;
    cv::Mat mel(kMelBands, columns, CV_64F);
    cv::parallel_for_({0, columns}, [&](const cv::Range& range) {
        cv::Mat frame(1, fft, CV_64F), packed, power(bins, 1, CV_64F);
        for (int column = range.start; column < range.end; ++column) {
            for (int i = 0; i < fft; ++i) {
                const long long at = (long long)column * hop + i - fft / 2;
                const double sample = at >= 0 && at < (long long)sound.size() ? sound[at] : 0;
                frame.at<double>(i) = sample * (0.5 - 0.5 * std::cos(2 * CV_PI * i / fft));
            }
            cv::dft(frame, packed);
            const double* p = packed.ptr<double>();
            power.at<double>(0) = p[0] * p[0];
            for (int i = 1; i < bins - 1; ++i) power.at<double>(i) = p[2 * i - 1] * p[2 * i - 1] + p[2 * i] * p[2 * i];
            power.at<double>(bins - 1) = p[fft - 1] * p[fft - 1];
            mel.col(column) = filters * power;
        }
    });

    // The loudest point is white. In a dense sound, the median stays 20 dB under the reference:
    // a background any brighter would hide the edges of the sonogram.
    const Settings levels;
    double loudest;
    cv::minMaxLoc(mel, nullptr, &loudest);
    std::vector<double> sorted(mel.begin<double>(), mel.end<double>());
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
    const double reference = std::max({sorted[sorted.size() / 2] / 100, loudest / std::pow(10, levels.maxDb / 10), 1e-10});

    cv::Mat image(mel.size(), CV_8U);
    for (int y = 0; y < mel.rows; ++y)
        for (int x = 0; x < columns; ++x) {
            const double db = 10 * std::log10(std::max(mel.at<double>(y, x), 1e-10) / reference);
            image.at<uchar>(y, x) = cv::saturate_cast<uchar>((db - levels.minDb) / (levels.maxDb - levels.minDb) * 255);
        }
    cv::copyMakeBorder(image, image, margin, margin, margin, margin, cv::BORDER_CONSTANT, 255);
    return image;
}
