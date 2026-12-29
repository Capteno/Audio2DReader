#include "sonogram.h"
#include "disc.h"
#include "engraving.h"
#include "strip.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

Analysis analyse(const cv::Mat& bgr, const Settings& s) {
    Analysis a = s.shape == Shape::Disc ? analyseDisc(bgr, s) : s.shape == Shape::Engraving ? analyseEngraving(bgr, s) : analyseStrip(bgr, s);
    a.shape = s.shape;
    return a;
}

Analysis Recogniser::read(const cv::Mat& bgr, Settings& s) {
    Analysis now = analyse(bgr, s);
    const bool found = !now.sonogram.empty();
    // A disc or an engraving is only found as such, but anything can pass for a strip: look again now and then.
    const bool all = !found || !known_, again = s.shape == Shape::Strip && ++images_ % 8 == 0;
    known_ = found;
    if (!all && !again) return now;
    for (const Shape shape : {Shape::Disc, Shape::Engraving, Shape::Strip}) {
        if (shape == s.shape || (!all && (shape == Shape::Disc) != (images_ % 16 == 0))) continue;
        Settings other = s;
        other.shape = shape;
        other.needle = 0;
        Analysis next = analyse(bgr, other);
        const bool seen = !next.sonogram.empty();
        if (shape == Shape::Strip) {
            // A part of a disc or of an engraving also reads as a strip, with a wrong sound. A part of a disc is not straight;
            // after an engraving, some blank paper must come first.
            const bool blank = cv::countNonZero(next.threshold) < 0.001 * next.threshold.total();
            if (!blank && !(seen && next.straight && s.shape == Shape::Disc)) continue;
        } else if (!seen) continue;
        s = other;
        known_ = seen;
        return next;
    }
    return now;
}

cv::Mat columnsBetween(const Analysis& from, const Analysis& to, const Settings& s, float* found) {
    const bool disc = to.shape == Shape::Disc;
    float travel;
    if (from.shape != to.shape || from.sonogram.empty() || to.sonogram.empty() || !(disc ? discTravel : stripTravel)(from, to, travel)) return to.mel;
    if (found) *found = travel;
    const int count = std::max(16, int(std::ceil(std::abs(travel))));  // more than the synthesis reads, and no column is skipped
    const auto read = [&](const Analysis& a, float first, float step, int size) {
        cv::Mat levels;
        cv::warpAffine(a.sonogram, levels, cv::Matx23f(step, 0, first, 0, 1, 0), {size, kMelBands},
                       cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, disc ? cv::BORDER_WRAP : cv::BORDER_CONSTANT, 0);
        levels.convertTo(levels, CV_32F);
        return toPower(levels, s);
    };
    cv::Mat columns = read(from, from.centre + travel / count, travel / count, count);
    read(to, to.centre, 0, 1).copyTo(columns.col(count - 1));
    return columns;
}

cv::Mat paperLight(const cv::Mat& image) {
    cv::Mat paper;
    cv::resize(image, paper, {image.cols / 8, image.rows / 8}, 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(paper, paper, {}, 1);
    const int reach = std::max(paper.rows, paper.cols) * 5 / 16 | 1;
    cv::dilate(paper, paper, cv::Mat::ones(reach, reach, CV_8U));
    cv::blur(paper, paper, {reach, reach}, {-1, -1}, cv::BORDER_REPLICATE);
    cv::resize(paper, paper, image.size(), 0, 0, cv::INTER_LINEAR);
    cv::max(paper, 1, paper);
    return paper;
}

cv::Mat spreadLevels(const cv::Mat& levels, const Settings& s) {
    const float floor = std::min(s.noiseFloor, 254.f);
    double white = 255;
    if (!s.paperWhite) cv::minMaxLoc(levels, nullptr, &white);
    return cv::min(cv::max((levels - floor) * (255 / std::max(1.0, white - floor)), 0), 255);
}

// From grey levels to power.
cv::Mat toPower(const cv::Mat& levels, const Settings& s) {
    cv::Mat power(levels.size(), CV_32F);
    for (int y = 0; y < levels.rows; ++y)
        for (int x = 0; x < levels.cols; ++x) {
            const float level = levels.at<float>(y, x) / 255;
            power.at<float>(y, x) = level > 0 ? std::pow(10.f, (s.minDb + level * (s.maxDb - s.minDb)) / 10) : 0;
        }
    return power;
}
