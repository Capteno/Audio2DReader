#include "engraving.h"
#include "strip.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace {

// In line spacings, from the top of the engraving.
constexpr int kRows = 96;                       // the two end lines included
constexpr float kEnd = 0.6f;                    // thickness of the end lines, which touch the borders
constexpr float kThin = 0.04f, kThick = 0.94f;  // of a silent and of the loudest line
constexpr int kPixels = 4;                      // per column and band of the strip

struct Line {
    float slope = 0, start = 0;
    float at(float x) const { return slope * x + start; }
};

cv::Point2f meet(const Line& line, cv::Point2f from, cv::Point2f to) {
    const cv::Point2f along = to - from;
    return from + along * ((line.at(from.x) - from.y) / (along.y - line.slope * along.x));
}

float sample(const cv::Mat& image, float x, float y) {
    const int left = int(std::floor(x)), top = int(std::floor(y));
    if (left < 0 || top < 0 || left + 1 >= image.cols || top + 1 >= image.rows) return 0;
    const float a = x - left, b = y - top;
    const float *upper = image.ptr<float>(top) + left, *lower = image.ptr<float>(top + 1) + left;
    return (upper[0] * (1 - a) + upper[1] * a) * (1 - b) + (lower[0] * (1 - a) + lower[1] * a) * b;
}

// The first ink met on each column, coming from the top or from the bottom, after some paper: a table may surround the sheet.
std::vector<cv::Point2f> outermost(const cv::Mat& ink, bool fromBottom) {
    std::vector<cv::Point2f> points;
    const int step = fromBottom ? -1 : 1;
    for (int x = 0; x < ink.cols; x += 2) {
        int paper = 0, dark = 0;
        for (int y = fromBottom ? ink.rows - 1 : 0; y >= 0 && y < ink.rows; y += step) {
            const float here = ink.at<float>(y, x);
            if (paper < 4) paper = here < 0.1f ? paper + 1 : 0;
            else if (here < 0.14f) dark = 0;
            else if (++dark == 2) {
                points.push_back({float(x), float(y)});
                break;
            }
        }
    }
    return points;
}

// Tries pairs of points and keeps the line that most agree on. Leaves only these in `points`.
bool fitLine(std::vector<cv::Point2f>& points, float tolerance, Line& line) {
    if (points.size() < 30) return false;
    cv::RNG random(1);
    size_t most = 0;
    const auto off = [&](const Line& l, cv::Point2f p) { return std::abs(l.at(p.x) - p.y); };
    for (int i = 0; i < 300; ++i) {
        const cv::Point2f a = points[random.uniform(0, int(points.size()))], b = points[random.uniform(0, int(points.size()))];
        if (std::abs(a.x - b.x) < 30) continue;
        Line next;
        next.slope = (b.y - a.y) / (b.x - a.x);
        next.start = a.y - next.slope * a.x;
        if (std::abs(next.slope) > 1) continue;
        const size_t votes = std::count_if(points.begin(), points.end(), [&](cv::Point2f p) { return off(next, p) < tolerance; });
        if (votes > most) most = votes, line = next;
    }
    std::erase_if(points, [&](cv::Point2f p) { return off(line, p) >= tolerance; });
    return points.size() >= 30;
}

// Moves a line to the middle of the end line it runs along, looking no further than half a spacing.
void centre(const cv::Mat& ink, float left, float right, float spacing, Line& line) {
    constexpr int parts = 24;
    std::vector<cv::Point2f> middles;
    for (int i = 0; i < parts; ++i) {
        const float from = left + (right - left) * i / parts, to = left + (right - left) * (i + 1) / parts;
        std::vector<float> profile;
        for (float shift = -spacing / 2; shift <= spacing / 2; shift += 0.25f) {
            float sum = 0;
            for (float x = from; x < to; ++x) sum += sample(ink, x, line.at(x) + shift);
            profile.push_back(sum / (to - from));
        }
        const float lightest = *std::min_element(profile.begin(), profile.end());
        float weight = 0, offset = 0;
        for (size_t k = 0; k < profile.size(); ++k) {
            weight += profile[k] - lightest;
            offset += (profile[k] - lightest) * (k * 0.25f - spacing / 2);
        }
        const float x = (from + to) / 2;
        if (weight > 0.05f) middles.push_back({x, line.at(x) + offset / weight});
    }
    if (middles.size() < 8) return;
    cv::Vec4f fit;
    cv::fitLine(middles, fit, cv::DIST_HUBER, 0, 0.01, 0.01);
    line.slope = fit[1] / fit[0];
    line.start = fit[3] - line.slope * fit[2];
}

// The outer edges of the two end lines, and where they stop. An end out of the frame is far away.
struct Ends {
    Line top, bottom;
    float topLeft, topRight, bottomLeft, bottomRight;
};

bool findEnds(const cv::Mat& ink, Ends& ends) {
    cv::Mat smooth;
    cv::blur(ink, smooth, {11, 1});
    std::vector<cv::Point2f> points[2] = {outermost(smooth, false), outermost(smooth, true)};
    Line lines[2];
    for (int i : {0, 1})
        if (!fitLine(points[i], 1.5f, lines[i])) return false;
    const auto height = [&](float x) { return lines[1].at(x) - lines[0].at(x); };
    const float middle = ink.cols / 2.f;
    if (std::min({height(middle), height(points[0].front().x), height(points[0].back().x)}) < 60) return false;
    constexpr float between = kRows - kEnd;  // from the middle of an end line to the middle of the other
    for (int pass = 0; pass < 2; ++pass)
        for (int i : {0, 1}) centre(ink, points[i].front().x, points[i].back().x, height(middle) / between, lines[i]);

    float stops[2][2];
    for (int i : {0, 1}) {
        std::vector<float> along;
        for (const auto& p : points[i]) along.push_back(sample(ink, p.x, lines[i].at(p.x)));
        std::nth_element(along.begin(), along.begin() + along.size() / 2, along.end());
        const float half = along[along.size() / 2] / 2;
        for (int end : {0, 1}) {
            const int step = end ? -1 : 1;
            float x = (end ? points[i].back() : points[i].front()).x - 8 * step;
            while (x > 1 && x < ink.cols - 2 && sample(ink, x, lines[i].at(x)) < half) x += step;
            stops[i][end] = x;
        }
    }
    // When one of the two corners is out of the frame, the lean of that side is unknown: the paper beyond is read as silence.
    for (int end : {0, 1})
        if (std::min(stops[0][end], stops[1][end]) < 8 || std::max(stops[0][end], stops[1][end]) > ink.cols - 9)
            stops[0][end] = stops[1][end] = end ? 2.f * ink.cols : -1.f * ink.cols;

    const float slope = (lines[1].slope - lines[0].slope) * kEnd / 2 / between, start = (lines[1].start - lines[0].start) * kEnd / 2 / between;
    ends = {{lines[0].slope - slope, lines[0].start - start}, {lines[1].slope + slope, lines[1].start + start},
            stops[0][0], stops[0][1], stops[1][0], stops[1][1]};
    return true;
}

// The engraving as a strip on white, to find its sides, the lean of its columns and its cursor.
cv::Mat asStrip(const cv::Mat& ink, const Ends& e) {
    cv::Mat image(ink.size(), CV_8U, cv::Scalar(255));
    cv::parallel_for_({0, ink.rows}, [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y)
            for (int x = 0; x < ink.cols; ++x) {
                const float top = e.top.at(float(x)), down = (y - top) / (e.bottom.at(float(x)) - top);
                if (down < 0 || down > 1 || x < e.topLeft + (e.bottomLeft - e.topLeft) * down || x > e.topRight + (e.bottomRight - e.topRight) * down) continue;
                const bool rim = down < 0.02f || down > 0.98f;
                image.at<uchar>(y, x) = rim ? 20 : cv::saturate_cast<uchar>(20 + 200 * ink.at<float>(y, x));
            }
    });
    return image;
}

} // namespace

cv::Mat drawEngraving(const cv::Mat& strip) {
    cv::Mat levels, wide;
    cv::resize(strip, levels, {strip.cols, kRows - 2}, 0, 0, cv::INTER_AREA);
    cv::resize(levels, wide, {strip.cols * kPixels, kRows - 2}, 0, 0, cv::INTER_LINEAR);
    cv::Mat image(kMelBands * kPixels, wide.cols, CV_8U);
    const float pixel = float(kRows) / image.rows;
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x) {
            const float from = y * pixel, to = from + pixel;
            float covered = 0;
            for (int row = int(from); row < kRows && row < to; ++row) {
                const bool first = row == 0, last = row == kRows - 1;
                const float thickness = first || last ? kEnd : kThin + (kThick - kThin) * wide.at<uchar>(row - 1, x) / 255;
                const float top = first ? 0 : last ? kRows - kEnd : row + (1 - thickness) / 2;
                covered += std::max(0.f, std::min(to, top + thickness) - std::max(from, top));
            }
            image.at<uchar>(y, x) = cv::saturate_cast<uchar>(255 * (1 - covered / pixel));
        }
    return image;
}

bool isEngraving(const cv::Mat& image) {
    if (image.rows < 2 * kRows) return false;
    const auto brightness = [&](float row) { return cv::mean(image.row(int(row / kRows * image.rows)))[0]; };
    return brightness(kEnd / 2) < 80 && brightness(kRows - kEnd / 2) < 80 && brightness(0.8f) > 170 && brightness(kRows - 0.8f) > 170;
}

Analysis analyseEngraving(const cv::Mat& bgr, const Settings& s) {
    Analysis none;
    cv::Mat gray, ink, seen;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F);
    cv::divide(gray, paperLight(gray), ink);
    cv::subtract(1, ink, ink);
    none.timing.end("Paper");
    Ends ends;
    if (!findEnds(ink, ends)) return none;
    cv::cvtColor(asStrip(ink, ends), seen, cv::COLOR_GRAY2BGR);
    none.timing.end("First and last lines");
    Settings place = s;  // only the place matters: the levels are read below
    place.removeBackground = place.paperWhite = false;
    Analysis a = analyseStrip(seen, place);
    a.timing.steps.insert(a.timing.steps.begin(), none.timing.steps.begin(), none.timing.steps.end());
    if (a.corners.empty()) return none;
    const auto c = a.corners;
    a.corners = {meet(ends.top, c[0], c[3]), meet(ends.top, c[1], c[2]), meet(ends.bottom, c[1], c[2]), meet(ends.bottom, c[0], c[3])};

    // Ink per spacing, with one more spacing of paper above and below.
    constexpr int fine = 4, wide = 2;
    const int columns = a.sonogram.cols;
    const float right = columns * wide - 0.5f, top = fine - 0.5f, bottom = (kRows + 1) * fine - 0.5f;
    const std::vector<cv::Point2f> flat = {{-0.5f, top}, {right, top}, {right, bottom}, {-0.5f, bottom}};
    cv::Mat detail, rows;
    cv::warpPerspective(ink, detail, cv::getPerspectiveTransform(a.corners, flat), {columns * wide, (kRows + 2) * fine});
    cv::resize(detail, rows, {columns, kRows + 2}, 0, 0, cv::INTER_AREA);

    // Only what is in view counts. The end lines, of a known thickness, tell how black the ink is.
    cv::Mat shown;
    cv::reduce(detail, shown, 0, cv::REDUCE_MAX);
    shown = shown > 0.05f;
    const auto level = [&](float row) { return cv::mean(detail.row(int((row + 1) * fine)), shown)[0]; };
    const bool edged = level(kEnd / 2) > level(0.8f) + 0.12 && level(kRows - kEnd / 2) > level(kRows - 0.8f) + 0.12;
    if (!edged) return none;  // the edge of something else
    cv::Mat narrow;
    cv::resize(shown, narrow, {columns, 1}, 0, 0, cv::INTER_NEAREST);
    double black = 0;
    for (int row : {0, 1, kRows, kRows + 1}) black += cv::mean(rows.row(row), narrow)[0] / (2 * kEnd);
    black = s.removeBackground ? std::clamp(black, 0.3, 1.0) : 1;

    cv::Mat levels = (rows.rowRange(2, kRows) / black - kThin) * (255 / (kThick - kThin));
    cv::resize(levels, levels, {columns, kMelBands}, 0, 0, cv::INTER_LINEAR);
    const float floor = std::min(s.noiseFloor, 254.f);
    double white = 255;
    if (!s.paperWhite) cv::minMaxLoc(levels, nullptr, &white);
    levels = cv::min(cv::max((levels - floor) * (255 / std::max(1.0, white - floor)), 0), 255);
    levels.convertTo(a.sonogram, CV_8U);
    if (a.cursor >= 0) a.mel = toPower(levels.col(a.cursor), s);
    a.timing.end("Thickness of the lines");
    return a;
}
