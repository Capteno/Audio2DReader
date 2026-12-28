#include "disc.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace {

constexpr float kPi = float(CV_PI);
constexpr float kNotch = 0.02f;   // turns
constexpr float kEdge = 0.004f;   // black on both sides of the notch, in turns
constexpr float kRing = 0.025f;   // black circles along the rim and the hole, in widths of the ring
constexpr int kDetail = 1200;     // pixels added to the diameter, so that a short sound is still sharp

constexpr float kStart = kNotch / 2 + kEdge;

// Turns clockwise from the top, 0 to 1.
float turnOf(cv::Point2f p) {
    const float turn = std::atan2(p.x, -p.y) / (2 * kPi);
    return turn < 0 ? turn + 1 : turn;
}
cv::Point2f onDisc(float turn, float radius) { return {radius * std::sin(2 * kPi * turn), -radius * std::cos(2 * kPi * turn)}; }

cv::Point2f apply(const cv::Matx33f& m, cv::Point2f p) {
    const cv::Vec3f q = m * cv::Vec3f(p.x, p.y, 1);
    return {q[0] / q[2], q[1] / q[2]};
}

// Between pixels; -1 outside.
float sample(const cv::Mat& image, cv::Point2f p) {
    const int x = int(std::floor(p.x)), y = int(std::floor(p.y));
    if (x < 0 || y < 0 || x + 1 >= image.cols || y + 1 >= image.rows) return -1;
    const float a = p.x - x, b = p.y - y;
    const float *top = image.ptr<float>(y) + x, *bottom = image.ptr<float>(y + 1) + x;
    return (top[0] * (1 - a) + top[1] * a) * (1 - b) + (bottom[0] * (1 - a) + bottom[1] * a) * b;
}

// Brightness of the paper everywhere, disc included: the brightest point around, smoothed.
cv::Mat paperLight(const cv::Mat& image) {
    cv::Mat paper;
    cv::resize(image, paper, {image.cols / 8, image.rows / 8}, 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(paper, paper, {}, 1);
    const int reach = std::max(paper.rows, paper.cols) * 5 / 16 | 1;
    cv::dilate(paper, paper, cv::Mat::ones(reach, reach, CV_8U));
    cv::blur(paper, paper, {reach, reach}, {-1, -1}, cv::BORDER_REPLICATE);
    cv::resize(paper, paper, image.size(), 0, 0, cv::INTER_LINEAR);
    return cv::max(paper, 1);
}

// From the unit circle to an ellipse.
cv::Matx33f toEllipse(const cv::RotatedRect& e) {
    const float c = std::cos(e.angle * kPi / 180), s = std::sin(e.angle * kPi / 180);
    return {c * e.size.width / 2, -s * e.size.height / 2, e.center.x, s * e.size.width / 2, c * e.size.height / 2, e.center.y, 0, 0, 1};
}

// Perspectives that keep the unit circle in place but move its centre: Lorentz boosts.
cv::Matx33f boost(cv::Point2f v) {
    const float v2 = std::min(v.dot(v), 0.8f), g = 1 / std::sqrt(1 - v2), k = v2 > 1e-9f ? (g - 1) / v2 : 0.5f;
    return {1 + k * v.x * v.x, k * v.x * v.y, g * v.x, k * v.x * v.y, 1 + k * v.y * v.y, g * v.y, g * v.x, g * v.y, g};
}

constexpr int kRays = 720;

// First dark points met along rays, from one radius to another. A ray that leaves the image gives none.
std::vector<cv::Point2f> edgeAlong(const cv::Mat& light, const cv::Matx33f& view, float from, float to, float dark) {
    std::vector<cv::Point2f> points;
    const float step = from < to ? 0.002f : -0.002f;
    for (int i = 0; i < kRays; ++i) {
        const float turn = float(i) / kRays;
        float last = -1;
        for (float radius = from; (to - radius) * step > 0; radius += step) {
            const float now = sample(light, apply(view, onDisc(turn, radius)));
            if (now < 0) break;
            if (now < dark) {
                if (last >= dark) points.push_back(apply(view, onDisc(turn, radius - step * (dark - now) / (last - now))));
                break;
            }
            last = now;
        }
    }
    return points;
}

// The homography from the disc, of radius 1 and with its notch on top, to the image. `light` is 1 on the paper.
bool findDisc(const cv::Mat& light, float dark, const std::vector<cv::Point>& contour, cv::Matx33f& view) {
    std::vector<cv::Point> hull;
    cv::convexHull(contour, hull);
    if (hull.size() < 8 || cv::contourArea(hull) < 0.02 * light.total()) return false;
    cv::Matx33f circle = toEllipse(cv::fitEllipse(hull));

    // The rim gives the ellipse, without the points that lie off it.
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<cv::Point2f> rim = edgeAlong(light, circle, 1.05f, 0.9f, dark);
        if (rim.size() < kRays * 6 / 10) return false;
        circle = toEllipse(cv::fitEllipse(rim));
        const cv::Matx33f back = circle.inv();
        const size_t seen = rim.size();
        std::erase_if(rim, [&](cv::Point2f p) { return std::abs(cv::norm(apply(back, p)) - 1) > (pass ? 0.01 : 0.03); });
        if (rim.size() < seen * 8 / 10) return false;
        circle = toEllipse(cv::fitEllipse(rim));
    }

    // The hole gives the perspective: seen from above, it has the same centre.
    std::vector<cv::Point2f> inner = edgeAlong(light, circle, 0.05f, kHole + 0.2f, dark);
    if (inner.size() < kRays * 6 / 10) return false;
    const cv::Matx33f back = circle.inv();
    for (auto& point : inner) point = apply(back, point);
    const auto error = [&](cv::Point2f tilt) {
        const cv::Matx33f flat = boost(-tilt);
        float sum = 0;
        for (const auto& point : inner) {
            const float off = float(cv::norm(apply(flat, point))) - kHole;
            sum += std::min(off * off, 4e-4f);  // the notch and dust count little
        }
        return sum / inner.size();
    };
    cv::Point2f tilt;
    float best = error(tilt);
    for (float step = 0.1f; step > 2e-5f;) {
        const cv::Point2f from = tilt;
        for (int i = 0; i < 9; ++i) {
            const cv::Point2f next = from + step * cv::Point2f(float(i % 3 - 1), float(i / 3 - 1));
            if (const float e = error(next); e < best) best = e, tilt = next;
        }
        if (tilt == from) step /= 2;
    }
    if (best > 1.5e-4f) return false;
    view = circle * boost(tilt);

    // The notch is the only place where the two black circles stop. White strokes never cross them.
    constexpr int count = 1440, half = int(kNotch / 2 * count) - 4;
    std::vector<float> white(count);
    for (int i = 0; i < count; ++i) {
        const float turn = float(i) / count;
        float middle = 0;
        for (int k = 0; k < 20; ++k) middle += sample(light, apply(view, onDisc(turn, kHole + (1 - kHole) * (k + 0.5f) / 20))) / 20;
        const float ring = kRing * (1 - kHole) / 2;
        white[i] = std::min({middle, sample(light, apply(view, onDisc(turn, 1 - ring))), sample(light, apply(view, onDisc(turn, kHole + ring)))});
    }
    int notch = 0;
    float most = -1, all = 0;
    for (int i = 0; i < count; ++i) {
        float sum = 0;
        for (int k = -half; k <= half; ++k) sum += white[(i + k + count) % count] / (2 * half + 1);
        if (sum > most) most = sum, notch = i;
        all += white[i] / count;
    }
    if (most < all + 0.3f) return false;
    const float level = (most + all) / 2;
    float weight = 0, offset = 0;
    for (int k = -3 * half; k <= 3 * half; ++k) {
        const float w = std::max(0.f, white[(notch + k + count) % count] - level);
        weight += w;
        offset += w * k;
    }
    const float angle = 2 * kPi * (notch + offset / weight) / count, c = std::cos(angle), s = std::sin(angle);
    view = view * cv::Matx33f(c, -s, 0, s, c, 0, 0, 0, 1);
    return true;
}

// Unrolls the ring into a strip of a whole turn, in grey levels.
cv::Mat unroll(const cv::Mat& gray, const cv::Mat& paper, const cv::Matx33f& view, const Settings& s) {
    const auto read = [&](const cv::Mat& image, float scale, cv::Size size, int border) {
        cv::Mat strip(size, image.type());
        cv::parallel_for_({0, size.height}, [&](const cv::Range& range) {
            cv::Mat at(range.size(), size.width, CV_32FC2);
            for (int column = 0; column < size.width; ++column) {
                const cv::Point2f ray = onDisc((column + 0.5f) / size.width, 1);
                for (int row = 0; row < at.rows; ++row) {
                    const float across = kRing + (range.start + row + 0.5f) / size.height * (1 - 2 * kRing);
                    at.at<cv::Point2f>(row, column) = scale * apply(view, (kHole + (1 - kHole) * across) * ray);
                }
            }
            cv::Mat part = strip.rowRange(range);
            cv::remap(image, part, at, cv::noArray(), cv::INTER_LINEAR, border);
        });
        cv::resize(strip, strip, {kTurnColumns, kMelBands}, 0, 0, size.width == kTurnColumns ? cv::INTER_AREA : cv::INTER_LINEAR);
        return strip;
    };
    // Two rows per band, averaged. What the frame does not show is silent. The paper is a smaller, smooth image.
    const float shrink = float(paper.cols) / gray.cols;
    cv::Mat strip;
    read(gray, 1, {kTurnColumns, 2 * kMelBands}, cv::BORDER_CONSTANT).convertTo(strip, CV_32F);
    strip /= read(paper, shrink, {kTurnColumns / 16, kMelBands / 16}, cv::BORDER_REPLICATE);

    // The rim is black: what it reflects is glare or washed-out ink.
    float black = 0;
    constexpr int spots = 60;
    for (int i = 0; s.removeBackground && i < spots; ++i) {
        const cv::Point2f p = apply(view, onDisc(kStart + (i + 0.5f) / spots * (1 - 2 * kStart), 0.988f));
        const cv::Point at(std::clamp(cvRound(p.x), 0, gray.cols - 1), std::clamp(cvRound(p.y), 0, gray.rows - 1));
        const cv::Point small(std::min(int(at.x * shrink), paper.cols - 1), std::min(int(at.y * shrink), paper.rows - 1));
        black += gray.at<uchar>(at) / paper.at<float>(small) / spots;
    }
    black = std::min(black, 0.8f);
    strip = (strip - black) * (255 / (1 - black));
    const int silent = int(std::ceil(kStart * kTurnColumns));
    strip.colRange(0, silent) = 0;
    strip.colRange(kTurnColumns - silent, kTurnColumns) = 0;
    const float floor = std::min(s.noiseFloor, 254.f);
    double white = 255;
    if (!s.paperWhite) cv::minMaxLoc(strip, nullptr, &white);
    strip = (strip - floor) * (255 / std::max(1.0, white - floor));
    strip.convertTo(strip, CV_8U);
    return strip;
}

} // namespace

float discTurn(float part) { return kStart + part * (1 - 2 * kStart); }

cv::Mat drawDisc(const cv::Mat& strip) {
    const int size = strip.cols + kDetail;
    cv::Mat image(size, size, CV_8U);
    const auto level = [&](cv::Point2f p) -> float {
        const float radius = float(cv::norm(p)), turn = turnOf(p);
        if (radius > 1 || radius < kHole || std::min(turn, 1 - turn) < kNotch / 2) return 255;
        const float across = ((radius - kHole) / (1 - kHole) - kRing) / (1 - 2 * kRing), along = (turn - kStart) / (1 - 2 * kStart);
        if (across < 0 || across > 1 || along < 0 || along > 1) return 0;
        const float x = std::clamp(along * strip.cols - 0.5f, 0.f, strip.cols - 1.f), y = std::clamp(across * strip.rows - 0.5f, 0.f, strip.rows - 1.f);
        const int left = std::min(int(x), strip.cols - 2), top = std::min(int(y), strip.rows - 2);
        const float a = x - left, b = y - top;
        const uchar *upper = strip.ptr(top) + left, *lower = strip.ptr(top + 1) + left;
        return (upper[0] * (1 - a) + upper[1] * a) * (1 - b) + (lower[0] * (1 - a) + lower[1] * a) * b;
    };
    cv::parallel_for_({0, size}, [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y)
            for (int x = 0; x < size; ++x) {
                float sum = 0;
                for (int i = 0; i < 4; ++i) sum += level({(x + 0.25f + i % 2 * 0.5f) * 2 / size - 1, (y + 0.25f + i / 2 * 0.5f) * 2 / size - 1});
                image.at<uchar>(y, x) = cv::saturate_cast<uchar>(sum / 4);
            }
    });
    return image;
}

bool isDisc(const cv::Mat& image) {
    const int right = image.cols - 1, bottom = image.rows - 1;
    if (right < 100 || std::abs(right - bottom) > right / 50) return false;
    for (const cv::Point white : {cv::Point(0, 0), {right, 0}, {right, bottom}, {0, bottom}, {right / 2, bottom / 2}})
        if (image.at<uchar>(white) < 200) return false;
    return true;
}

// shortcut: a resized image gives a wrong length, only used for the first tempo. Store the length in the file if it matters.
int discColumns(const cv::Mat& image) { return std::max(100, image.cols - kDetail); }

Analysis analyseDisc(const cv::Mat& bgr, const Settings& s) {
    Analysis a;
    cv::Mat gray, small, brightest;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const float scale = std::max(1.f, std::max(bgr.cols, bgr.rows) / 960.f);
    cv::resize(bgr, small, {cvRound(bgr.cols / scale), cvRound(bgr.rows / scale)}, 0, 0, cv::INTER_AREA);
    // The brightest channel tells the black disc from a coloured table, which looks dark in grey levels.
    cv::Mat channels[3];
    cv::split(small, channels);
    brightest = cv::max(cv::max(channels[0], channels[1]), channels[2]);
    brightest.convertTo(brightest, CV_32F);
    a.timing.end("Shrink the image");
    cv::Mat light = brightest / paperLight(brightest);
    cv::GaussianBlur(light, light, {}, 1);

    const float dark = std::clamp(0.6f + s.thresholdOffset / 255.f, 0.1f, 0.95f);
    a.threshold = light < dark;
    cv::morphologyEx(a.threshold, a.closed, cv::MORPH_CLOSE, cv::Mat::ones(5, 5, CV_8U));
    a.timing.end("Threshold");
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(a.closed, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty()) return a;
    a.contour = *std::max_element(contours.begin(), contours.end(),
        [](auto& x, auto& y) { return cv::contourArea(x) < cv::contourArea(y); });
    a.timing.end("Contour");
    cv::Matx33f view;
    const bool found = findDisc(light, dark, a.contour, view);
    a.timing.end("Rim, hole and notch");
    for (auto& point : a.contour) point *= scale;
    if (!found) return a;
    // Pixel centres are whole numbers in both images.
    view = cv::Matx33f(scale, 0, (scale - 1) / 2, 0, scale, (scale - 1) / 2, 0, 0, 1) * view;

    for (int i = 0; i < 120; ++i) {
        a.rim.push_back(apply(view, onDisc(i / 120.f, 1)));
        a.hole.push_back(apply(view, onDisc(i / 120.f, kHole)));
    }
    // The disc is read in grey levels, so its paper is too: under a coloured lamp, the brightest channel is lighter.
    cv::resize(gray, small, small.size(), 0, 0, cv::INTER_AREA);
    small.convertTo(small, CV_32F);
    const cv::Mat paper = paperLight(small);
    a.timing.end("White level");
    a.sonogram = unroll(gray, paper, view, s);
    a.timing.end("Unroll");

    const cv::Matx33f back = view.inv();
    const cv::Point2f middle = apply(view, {0, 0});
    const auto under = [&](float needle) { return turnOf(apply(back, middle + 100 * onDisc(needle, 1))); };
    a.turn = under(0);
    const float turn = under(s.needle);
    a.centre = turn * kTurnColumns - 0.5f;
    a.cursor = std::clamp(cvRound(a.centre), 0, kTurnColumns - 1);
    a.cursorTop = apply(view, onDisc(turn, 1));
    a.cursorBottom = apply(view, onDisc(turn, kHole));
    cv::Mat column;
    a.sonogram.col(a.cursor).convertTo(column, CV_32F);
    a.mel = toPower(column, s);
    a.timing.end("Column");
    return a;
}

bool discTravel(const Analysis& from, const Analysis& to, float& travel) {
    travel = std::remainder(to.centre - from.centre, float(kTurnColumns));
    return true;
}

float cameraFlip(float turnBefore, float turnNow) {
    const float jump = std::remainder(turnNow - turnBefore, 1.f), quarters = std::round(jump * 4) / 4;
    return std::abs(jump - quarters) < 0.07f ? -quarters : 0;
}
