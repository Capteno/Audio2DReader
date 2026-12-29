#include "strip.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace {

constexpr int kPoints = 80;  // per side
constexpr float kPrint = 0.85f;  // of the light of the paper: what is darker may be printed

// Fits the line that most points agree on, trying every pair. Returns the number of points that agree.
// A top or a bottom runs `across`: the points that a neighbouring side adds at its end cannot win.
int fitSide(const std::vector<cv::Point2f>& points, bool across, float tolerance, cv::Vec4f& side) {
    const int count = int(points.size());
    std::vector<float> x(count), y(count);  // plain arrays, for the compiler to count several points at once
    for (int i = 0; i < count; ++i) x[i] = points[i].x, y[i] = points[i].y;
    int most = 0;
    cv::Point2f origin, direction;
    for (int i = 0; i < count; ++i)
        for (int j = i + 1; j < count; ++j) {
            const cv::Point2f from = points[i], along = points[j] - from;
            if (std::abs(along.x) > std::abs(along.y) != across) continue;
            const float reach = tolerance * float(cv::norm(along));
            int votes = 0;
            for (int k = 0; k < count; ++k) votes += std::abs(along.x * (y[k] - from.y) - along.y * (x[k] - from.x)) < reach;
            if (votes > most) most = votes, origin = from, direction = along;
        }
    std::vector<cv::Point2f> best;
    for (const auto& point : points)
        if (std::abs(direction.cross(point - origin)) < tolerance * float(cv::norm(direction))) best.push_back(point);
    if (best.size() >= 2) cv::fitLine(best, side, cv::DIST_L2, 0, 0.01, 0.01);
    return int(best.size());
}

// Corners where the top, right, bottom and left sides meet, empty when two of them do not.
std::vector<cv::Point2f> intersect(const cv::Vec4f (&sides)[4]) {
    std::vector<cv::Point2f> quad(4);
    for (int i = 0; i < 4; ++i) {
        const cv::Vec4f a = sides[(i + 3) % 4], b = sides[i];
        const float cross = a[0] * b[1] - a[1] * b[0];
        if (std::abs(cross) < 0.1f) return {};
        const float t = ((b[2] - a[2]) * b[1] - (b[3] - a[3]) * b[0]) / cross;
        quad[i] = {a[2] + t * a[0], a[3] + t * a[1]};
    }
    return quad;
}

// In units of the focal length, points of the frame are rays from the lens, and lines are planes through it.
struct Lens {
    cv::Point2f centre;
    float focal;

    explicit Lens(cv::Size frame)
        : centre((frame.width - 1) / 2.f, (frame.height - 1) / 2.f), focal(kFocal * float(std::max(frame.width, frame.height))) {}
    cv::Point3f ray(cv::Point2f point) const { return {(point.x - centre.x) / focal, (point.y - centre.y) / focal, 1}; }
    cv::Point3f plane(const cv::Vec4f& side) const { return ray({side[2], side[3]}).cross({side[0], side[1], 0}); }
    // From `point` towards the place where all columns meet, which may be at infinity.
    cv::Point2f towards(const cv::Point3f& columns, cv::Point2f point) const {
        const cv::Point3f along = columns - ray(point) * columns.z;
        return cv::Point2f(along.x, along.y) / std::max(1e-9f, std::hypot(along.x, along.y));
    }
};

void turnSide(cv::Vec4f& side, const Lens& lens, const cv::Point3f& columns) {
    const cv::Point2f along = lens.towards(columns, {side[2], side[3]});
    side = {along.x, along.y, side[2], side[3]};
}

// Turns the sides that are out of view, 1 or 3, along the columns. The top and the bottom leave one unknown: how far the
// phone leans up or down. A side in view tells it, unless it is close to the centre of the frame. So do the strokes of the
// sonogram: at the right lean they line up, and its columns differ most from each other.
void uprightSides(const cv::Mat& gray, cv::Vec4f (&sides)[4], const bool (&cut)[4]) {
    constexpr int kLean = 40, kStep = 2;  // degrees
    const Lens lens(gray.size());
    cv::Point3f rows = lens.plane(sides[0]).cross(lens.plane(sides[2]));
    rows /= float(cv::norm(rows));
    cv::Point3f level = rows.cross(cv::Point3f(0, 0, 1));
    level /= float(cv::norm(level));
    const cv::Point3f away = rows.cross(level);
    const auto columnsAt = [&](float lean) {
        const float angle = lean * float(CV_PI / 180);
        return level * std::cos(angle) + away * std::sin(angle);
    };

    const float scale = std::max(gray.cols, gray.rows) / 480.f;
    cv::Mat small;
    cv::resize(gray, small, {cvRound(gray.cols / scale), cvRound(gray.rows / scale)}, 0, 0, cv::INTER_AREA);
    const cv::Point2f left(sides[3][2], sides[3][3]), right(sides[1][2], sides[1][3]);
    // Paper beyond a side in view would pass for a stroke.
    const auto onPaper = [&](cv::Point2f point) {
        for (int i : {1, 3}) {
            const cv::Point2f along(sides[i][0], sides[i][1]), corner(sides[i][2], sides[i][3]);
            const cv::Point2f inward = i == 1 ? left - right : right - left;
            const double depth = along.cross(point * scale - corner) * (along.cross(inward) < 0 ? -1 : 1);
            if (!cut[i] && depth < 3 * scale) return true;
        }
        return false;
    };
    const auto contrast = [&](float lean) {
        const cv::Point3f columns = columnsAt(lean);
        double sum = 0, last = -1;
        int count = 0;
        for (int i = 0; i < small.cols; ++i) {
            const cv::Point2f middle = left + (right - left) * (i / (small.cols - 1.f)), along = lens.towards(columns, middle);
            const auto reach = [&](const cv::Vec4f& side) {
                const cv::Point2f direction(side[0], side[1]);
                return float(direction.cross(cv::Point2f(side[2], side[3]) - middle) / direction.cross(along));
            };
            const float top = reach(sides[0]), bottom = reach(sides[2]);
            const cv::Point2f from = (middle + along * (top + 0.05f * (bottom - top))) / scale;
            const cv::Point2f to = (middle + along * (top + 0.95f * (bottom - top))) / scale;
            // A column that leaves the frame loses its low notes, which would pass for a stroke.
            const cv::Rect2f inside(0, 0, small.cols - 1.f, small.rows - 1.f);
            double mean = -1;
            if (inside.contains(from) && inside.contains(to) && !onPaper(from) && !onPaper(to)) {
                // Every pixel counts: skipping some would turn held notes into strokes.
                const int length = std::max(1, int(cv::norm(to - from)));
                float total = 0;
                for (int j = 0; j < length; ++j) {
                    const cv::Point2f at = from + (to - from) * (float(j) / length);
                    const int x = int(at.x), y = int(at.y);
                    const float u = at.x - x, v = at.y - y;
                    const uchar *above = small.ptr(y) + x, *below = small.ptr(y + 1) + x;
                    total += (1 - v) * ((1 - u) * above[0] + u * above[1]) + v * ((1 - u) * below[0] + u * below[1]);
                }
                mean = total / length;
            }
            if (mean >= 0 && last >= 0) {
                sum += (mean - last) * (mean - last);
                ++count;
            }
            last = mean;
        }
        return count > small.cols / 4 ? sum / count : 0;
    };

    std::vector<double> scores(2 * kLean / kStep + 1);
    cv::parallel_for_({0, int(scores.size())}, [&](const cv::Range& range) {
        for (int i = range.start; i < range.end; ++i) scores[i] = contrast(float(i * kStep - kLean));
    });
    const int best = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    const double peak = scores[best];
    float strokes = 0;
    bool clear = false;
    if (best > 0 && best + 1 < int(scores.size())) {
        const double before = scores[best - 1], after = scores[best + 1];
        strokes = kStep * float(best + (before - after) / (2 * (before - 2 * peak + after) - 1e-9)) - kLean;
        std::nth_element(scores.begin(), scores.begin() + scores.size() / 2, scores.end());
        clear = peak > 1.6 * scores[scores.size() / 2];
    }

    float lean = clear ? strokes : 0;
    if (!cut[1] || !cut[3]) {
        const cv::Point3f side = lens.plane(sides[cut[1] ? 3 : 1]), columns = side.cross(rows);  // square to the rows on the paper
        const float seen = std::atan(columns.dot(away) / columns.dot(level)) * float(180 / CV_PI);
        const bool steady = cv::norm(columns) > 0.1 * cv::norm(side) && std::abs(seen) <= kLean;
        if (steady && (!clear || contrast(seen) > 0.8 * peak)) lean = seen;
    }
    for (int i : {1, 3})
        if (cut[i]) turnSide(sides[i], lens, columnsAt(lean));
}

std::vector<cv::Point2f> findQuad(const std::vector<cv::Point>& contour) {
    std::vector<cv::Point2f> quad;
    const double length = cv::arcLength(contour, true);
    for (double epsilon = 0.01; epsilon <= 0.1; epsilon += 0.01) {
        std::vector<cv::Point> approx;
        cv::approxPolyDP(contour, approx, epsilon * length, true);
        if (approx.size() == 4 && cv::isContourConvex(approx)) {
            quad.assign(approx.begin(), approx.end());
            break;
        }
    }
    if (quad.empty()) cv::minAreaRect(contour).points(quad);

    // Top pair then bottom pair, each from left to right.
    std::sort(quad.begin(), quad.end(), [](auto a, auto b) { return a.y < b.y; });
    if (quad[0].x > quad[1].x) std::swap(quad[0], quad[1]);
    if (quad[3].x > quad[2].x) std::swap(quad[2], quad[3]);
    return quad;
}

// Refits each side to the outermost points of a contour, so that a notch or a spur does not move the corners.
// The top and the bottom follow the second contour unless the first is clearly straighter, the other sides the first.
// `used` tells if the second one served.
std::vector<cv::Point2f> straightenQuad(const std::vector<cv::Point> (&contours)[2], cv::Size frame,
                                        const std::vector<cv::Point2f>& quad, bool (&cut)[4], bool& used) {
    cv::Vec4f sides[4];  // direction, point
    int most[4] = {};
    used = false;
    for (int c = 0; c < 2; ++c) {
        const cv::Rect box = cv::boundingRect(contours[c]);
        std::vector<int> top(box.width, frame.height), bottom(box.width, -1), left(box.height, frame.width), right(box.height, -1);
        for (const auto& point : contours[c]) {
            const int x = point.x - box.x, y = point.y - box.y;
            top[x] = std::min(top[x], point.y);
            bottom[x] = std::max(bottom[x], point.y);
            left[y] = std::min(left[y], point.x);
            right[y] = std::max(right[y], point.x);
        }
        for (int side = 0; side < 4; ++side) {
            const bool across = side % 2 == 0;
            if (c && !across) continue;  // the edge of a shadow would pass for a side
            const auto& outermost = side == 0 ? top : side == 1 ? right : side == 2 ? bottom : left;
            const int last = (across ? frame.height : frame.width) - 1;
            std::vector<int> visible;
            for (int at = 0; at < int(outermost.size()); ++at)
                if (outermost[at] > 3 && outermost[at] < last - 3) visible.push_back(at);  // or it is the edge of the frame
            // A tenth of the top or the bottom is enough to extend it. Where the frame cuts a column, a bright stroke can pass
            // for a short side.
            if (visible.size() < std::max<size_t>(1, outermost.size() / (across ? 10 : 2))) continue;
            std::vector<cv::Point2f> points;
            for (int i = 0; i < kPoints; ++i) {
                const int at = visible[size_t((i + 0.5f) * visible.size() / kPoints)], value = outermost[at];
                points.push_back(across ? cv::Point2f(float(box.x + at), float(value)) : cv::Point2f(float(value), float(box.y + at)));
            }
            cv::Vec4f line;
            const int votes = fitSide(points, across, 1.5f, line);
            if (votes < kPoints / 2 || votes < (c ? 0.9f : 1.f) * most[side]) continue;
            most[side] = votes;
            sides[side] = line;
            used |= c == 1;
        }
    }
    for (int side = 0; side < 4; ++side) {
        cut[side] = !most[side];
        if (!cut[side]) continue;
        const cv::Point2f from = quad[side], along = quad[(side + 1) % 4] - from;
        sides[side] = {along.x, along.y, from.x, from.y};
    }

    // The frame cuts the sonogram along a column, roughly square to the top and the bottom.
    const cv::Point2f a(sides[0][0], sides[0][1]), b(sides[2][0], sides[2][1]);
    const cv::Point2f row = a / (cv::norm(a) * (a.x < 0 ? -1 : 1)) + b / (cv::norm(b) * (b.x < 0 ? -1 : 1));
    const auto middle = [&](float x) {
        return (sides[0][3] + (x - sides[0][2]) * a.y / a.x + sides[2][3] + (x - sides[2][2]) * b.y / b.x) / 2;
    };
    if (cut[1]) sides[1] = {-row.y, row.x, frame.width - 1.f, middle(frame.width - 1.f)};
    if (cut[3]) sides[3] = {-row.y, row.x, 0, middle(0)};

    const auto straight = intersect(sides);
    return straight.empty() || !cv::isContourConvex(straight) ? quad : straight;
}

// Moves each side to the strongest dark-to-light step within `reach` pixels.
std::vector<cv::Point2f> refineQuad(const cv::Mat& gray, const std::vector<cv::Point2f>& quad, const bool (&cut)[4], float reach) {
    constexpr float kStep = 0.5f;
    const int depth = int(2 * reach / kStep) + 1;
    const cv::Point2f centre = (quad[0] + quad[1] + quad[2] + quad[3]) / 4;

    cv::Vec4f sides[4];  // direction, point
    bool found[4] = {};
    for (int side = 0; side < 4; ++side) {
        const cv::Point2f from = quad[side], along = quad[(side + 1) % 4] - from, middle = from + along / 2;
        const cv::Point2f direction = along / float(cv::norm(along));
        cv::Point2f outward(direction.y, -direction.x);
        if (outward.dot(middle - centre) < 0) outward = -outward;
        sides[side] = {direction.x, direction.y, middle.x, middle.y};

        if (cut[side]) continue;

        // Only the part in view has an edge to find.
        const cv::Rect2f inside(reach, reach, gray.cols - 2 * reach, gray.rows - 2 * reach);
        std::vector<cv::Point2f> places;
        for (int i = 0; i < 10 * kPoints; ++i)
            if (const cv::Point2f place = from + along * (0.05f + 0.9f * i / (10 * kPoints - 1)); inside.contains(place)) places.push_back(place);
        if (places.size() < kPoints / 2) continue;
        const auto place = [&](int i) { return places[i * (places.size() - 1) / (kPoints - 1)]; };

        cv::Mat map(kPoints, depth, CV_32FC2), profiles, steps;
        for (int i = 0; i < kPoints; ++i)
            for (int j = 0; j < depth; ++j)
                map.at<cv::Point2f>(i, j) = place(i) + outward * (j * kStep - reach);
        cv::remap(gray, profiles, map, {}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        profiles.convertTo(profiles, CV_32F);
        cv::GaussianBlur(profiles, profiles, {5, 1}, 0);
        cv::Sobel(profiles, steps, CV_32F, 1, 0, 1);

        std::vector<cv::Point2f> edge;
        for (int i = 0; i < kPoints; ++i) {
            double step;
            cv::Point at;
            cv::minMaxLoc(steps.row(i), nullptr, &step, nullptr, &at);
            if (step < 10 || at.x == 0 || at.x == depth - 1) continue;
            const float* s = steps.ptr<float>(i) + at.x;
            const float peak = (s[-1] - s[1]) / (2 * (s[-1] - 2 * s[0] + s[1]) - 1e-6f);
            edge.push_back(place(i) + outward * ((at.x + peak) * kStep - reach));
        }
        const cv::Vec4f rough = sides[side];
        found[side] = fitSide(edge, side % 2 == 0, reach / 4, sides[side]) >= kPoints / 3;
        if (!found[side]) sides[side] = rough;
    }

    const auto refined = intersect(sides);
    if (refined.empty()) return quad;
    for (int i = 0; i < 4; ++i)
        if (cv::norm(refined[i] - quad[i]) > 3 * reach) return quad;
    if (!found[0] || !found[2] || (!cut[1] && !cut[3]) || (!cut[1] && !found[1]) || (!cut[3] && !found[3])) return refined;
    uprightSides(gray, sides, cut);
    const auto upright = intersect(sides);
    return upright.empty() || !cv::isContourConvex(upright) ? refined : upright;
}

// Reads the quad as an image of one pixel per band and column.
cv::Mat flatten(const cv::Mat& gray, const cv::Mat& toFlat, int columns, float height) {
    // Warping skips pixels when it shrinks, so warp large and average.
    const int factor = std::max(1, int(std::ceil(height / kMelBands)));
    const double offset = (factor - 1) / 2.0;
    const cv::Mat enlarge = (cv::Mat_<double>(3, 3) << factor, 0, offset, 0, factor, offset, 0, 0, 1);
    cv::Mat image;
    cv::warpPerspective(gray, image, enlarge * toFlat, {columns * factor, kMelBands * factor}, cv::INTER_LINEAR,
                        cv::BORDER_REPLICATE);
    cv::resize(image, image, {columns, kMelBands}, 0, 0, cv::INTER_AREA);

    // The white paper bleeds over the border: extend what is just inside.
    const int bleed = std::min(columns / 4, int(std::ceil(2 * kMelBands / height)) + 1);
    const cv::Rect clean(bleed, bleed, columns - 2 * bleed, kMelBands - 2 * bleed);
    cv::copyMakeBorder(image(clean).clone(), image, bleed, bleed, bleed, bleed, cv::BORDER_REPLICATE);
    return image;
}

// Brightness of the paper around the flattened sonogram: what lies just above and below, blended in between.
// Gives `unknown` when the frame shows too little of it.
cv::Mat paperAround(const cv::Mat& gray, const cv::Mat& toFlat, int columns, float unknown) {
    constexpr int first = 8, rows = 14;  // bands away from the sonogram
    const int count = std::max(2, columns / 8);
    const cv::Mat toFrame = toFlat.inv();
    cv::Mat paper(2, count, CV_32F, cv::Scalar(-1));
    std::vector<float> all;
    for (int side = 0; side < 2; ++side)
        for (int i = 0; i < count; ++i) {
            std::vector<cv::Point2f> points;
            for (int k = first; k < first + rows; ++k) points.push_back({(i + 0.5f) * columns / count, float(side ? kMelBands + k : -k)});
            cv::perspectiveTransform(points, points, toFrame);
            std::vector<uchar> seen;
            for (const cv::Point at : points)
                if (cv::Rect({}, gray.size()).contains(at)) seen.push_back(gray.at<uchar>(at));
            if (seen.size() < rows / 2) continue;
            std::nth_element(seen.begin(), seen.begin() + seen.size() / 2, seen.end());
            all.push_back(paper.at<float>(side, i) = seen[seen.size() / 2]);
        }
    if (all.size() < 10) return cv::Mat(kMelBands, columns, CV_32F, cv::Scalar(unknown));
    std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
    const float middle = all[all.size() / 2];
    const auto good = [&](float level) { return level >= 0 && std::abs(level - middle) < 0.35f * middle; };  // not the table nor a finger
    for (int i = 0; i < count; ++i) {
        float &above = paper.at<float>(0, i), &below = paper.at<float>(1, i);
        if (!good(above)) above = good(below) ? below : middle;
        if (!good(below)) below = above;
    }
    cv::blur(paper, paper, {9, 1}, {-1, -1}, cv::BORDER_REPLICATE);
    cv::resize(paper, paper, {columns, kMelBands}, 0, 0, cv::INTER_LINEAR);
    return paper;
}

// Subtracts the local black level, then the noise floor. Strokes keep their shape.
cv::Mat denoise(const cv::Mat& image, const Settings& s) {
    cv::Mat clean = image;
    if (s.removeBackground) {
        // The darkest of each block is enough to look for black.
        constexpr int block = 4;
        cv::Mat black((image.rows + block - 1) / block, (image.cols + block - 1) / block, CV_32F, cv::Scalar(255));
        for (int y = 0; y < image.rows; ++y)
            for (int x = 0; x < image.cols; ++x) {
                float& darkest = black.at<float>(y / block, x / block);
                darkest = std::min(darkest, image.at<float>(y, x));
            }
        const cv::Size window(25, 25);  // in blocks: wider than any stroke
        cv::morphologyEx(black, black, cv::MORPH_OPEN, cv::Mat::ones(window, CV_8U));
        cv::blur(black, black, window);
        cv::resize(black, black, image.size(), 0, 0, cv::INTER_LINEAR);
        clean = image - black;
        if (s.paperWhite) clean = clean.mul(255 / cv::max(255 - black, 40));
    }
    const float floor = std::min(s.noiseFloor, 254.f);
    double white = 255;
    if (!s.paperWhite) cv::minMaxLoc(clean, nullptr, &white);
    return cv::min(cv::max((clean - floor) * (255 / std::max(1.0, white - floor)), 0), 255);
}

} // namespace

Analysis analyseStrip(const cv::Mat& bgr, const Settings& s) {
    Analysis a;
    cv::Mat gray, small, brightest, padded, blurred;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

    // The sonogram is found on a small image, then read from the full one.
    const float scale = std::max(bgr.cols, bgr.rows) / 960.f;
    cv::resize(bgr, small, {cvRound(bgr.cols / scale), cvRound(bgr.rows / scale)}, 0, 0, cv::INTER_AREA);

    // The brightest channel tells the black sonogram from a coloured table, which looks dark in grey levels.
    cv::Mat channels[3];
    cv::split(small, channels);
    brightest = cv::max(cv::max(channels[0], channels[1]), channels[2]);

    a.timing.end("Shrink the image");

    // A white margin closes the outline when the sonogram runs out of the frame.
    const int pad = 80;
    cv::copyMakeBorder(brightest, padded, pad, pad, pad, pad, cv::BORDER_CONSTANT, 255);
    cv::GaussianBlur(padded, blurred, {5, 5}, 0);
    cv::Mat threshold, closed;
    // Without a large sonogram in view, Otsu splits the table from the paper: the cap keeps only what is really dark.
    const double otsu = cv::threshold(blurred, threshold, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::threshold(blurred, threshold, std::min(otsu, 110.0) + s.thresholdOffset, 255, cv::THRESH_BINARY_INV);
    a.timing.end("Threshold");
    // Half the size is enough to fill the inside. The outline comes from the full threshold.
    cv::resize(threshold, closed, threshold.size() / 2, 0, 0, cv::INTER_AREA);
    closed = closed > 127;
    cv::morphologyEx(closed, closed, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U), {-1, -1}, (s.closing + 1) / 2);
    cv::resize(closed, closed, threshold.size(), 0, 0, cv::INTER_NEAREST);
    closed |= threshold;
    a.timing.end("Closing");
    const cv::Rect inside(pad, pad, small.cols, small.rows);
    a.threshold = threshold(inside);
    a.closed = closed(inside);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(closed, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE, {-pad, -pad});
    if (contours.empty()) return a;
    const auto largest = [&] {
        return *std::max_element(contours.begin(), contours.end(), [](auto& x, auto& y) { return cv::contourArea(x) < cv::contourArea(y); });
    };
    a.contour = largest();
    if (cv::contourArea(a.contour) < 0.02 * small.total()) return a;

    // Loud notes along a side are light grey, and look like paper. So here is a second outline, of all that touches the first
    // and is darker than the paper: right for them, but wrong where a shadow falls on the paper.
    cv::Mat light, whole;
    cv::resize(brightest, light, small.size() / 2, 0, 0, cv::INTER_AREA);
    light.convertTo(light, CV_32F);
    paperLight(light).convertTo(light, CV_8U, kPrint);
    cv::resize(light, light, small.size(), 0, 0, cv::INTER_LINEAR);
    whole = a.closed | (blurred(inside) < light);
    cv::morphologyEx(whole, whole, cv::MORPH_CLOSE, cv::Mat::ones(5, 5, CV_8U));
    cv::copyMakeBorder(whole, whole, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
    cv::floodFill(whole, cv::Point(std::clamp(a.contour[0].x, 0, small.cols - 1) + 1, std::clamp(a.contour[0].y, 0, small.rows - 1) + 1), 128);
    whole = whole == 128;
    cv::findContours(whole, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE, {-1, -1});
    a.timing.end("Contour");

    bool cut[4] = {};  // sides out of the frame
    bool used;
    const std::vector<cv::Point> outlines[] = {a.contour, largest()};
    auto quad = straightenQuad(outlines, small.size(), findQuad(a.contour), cut, used);
    if (used) {
        a.contour = outlines[1];
        a.closed = whole(cv::Rect({1, 1}, small.size())).clone();
    }
    for (auto& corner : quad) corner *= scale;
    for (auto& point : a.contour) point *= scale;
    a.timing.end("Sides");
    quad = refineQuad(gray, quad, cut, 6 * scale);
    a.timing.end("Refine the sides");
    const float width = (quad[1].x + quad[2].x - quad[0].x - quad[3].x) / 2;
    const float height = (quad[2].y + quad[3].y - quad[0].y - quad[1].y) / 2;
    if (width < 8 || height < 8) return a;

    const int columns = std::max(2, cvRound(width / height * kMelBands));
    const float right = columns - 0.5f, bottom = kMelBands - 0.5f;  // outer edges, pixel centres being whole numbers
    const std::vector<cv::Point2f> flat = {{-0.5f, -0.5f}, {right, -0.5f}, {right, bottom}, {-0.5f, bottom}};
    const cv::Mat toFlat = cv::getPerspectiveTransform(quad, flat);
    cv::Mat image = flatten(gray, toFlat, columns, height);
    double low, high;
    cv::minMaxLoc(image, &low, &high);
    if (high - low < 60) return a;  // blank paper
    a.corners = quad;
    a.timing.end("Flatten");

    image.convertTo(image, CV_32F);
    // Taking the loudest point for white changes every level.
    if (s.paperWhite) image = cv::min((image - low).mul(255 / (paperAround(gray, toFlat, columns, float(high)) - low)), 255);
    else image = (image - low) * (255 / (high - low));
    a.timing.end("White level");
    image = denoise(image, s);
    a.timing.end("Background and noise");
    // What the frame does not show is silent.
    cv::Mat hidden;
    cv::warpPerspective(cv::Mat::zeros(gray.size(), CV_8U), hidden, toFlat, image.size(), cv::INTER_NEAREST, cv::BORDER_CONSTANT, 255);
    image.setTo(0, hidden);
    image.convertTo(a.sonogram, CV_8U);

    const float centreY = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) / 4;
    std::vector<cv::Point2f> point = {{gray.cols / 2.f, centreY}};
    cv::perspectiveTransform(point, point, toFlat);
    a.centre = point[0].x;
    const int cursor = cvRound(a.centre);
    if (cursor < 0 || cursor >= columns) return a;
    a.cursor = cursor;

    std::vector<cv::Point2f> line = {{float(cursor), -0.5f}, {float(cursor), bottom}};
    cv::perspectiveTransform(line, line, toFlat.inv());
    a.cursorTop = line[0];
    a.cursorBottom = line[1];

    a.mel = toPower(image.col(cursor), s);
    a.timing.end("Column");
    return a;
}

bool stripTravel(const Analysis& from, const Analysis& to, float& travel) {
    constexpr int around = 80, farthest = 48, shrink = 4, slack = 2;  // shrink and slack: rows
    const int centre = cvRound(to.centre), left = std::max(0, centre - around);
    const int width = std::min(to.sonogram.cols, centre + around) - left;
    if (width < around / 2) return false;

    cv::Mat here, there, match;
    cv::resize(to.sonogram.colRange(left, left + width), here, {width, kMelBands / shrink}, 0, 0, cv::INTER_AREA);
    cv::resize(from.sonogram, there, {from.sonogram.cols, kMelBands / shrink}, 0, 0, cv::INTER_AREA);
    const int start = cvRound(from.centre) + left - centre;  // where `here` would be without motion
    const int border = std::max({0, farthest - start, start + width + farthest - there.cols});
    cv::copyMakeBorder(there, there, slack, slack, border, border, cv::BORDER_CONSTANT, 0);
    cv::matchTemplate(there.colRange(border + start - farthest, border + start + width + farthest), here, match, cv::TM_CCOEFF_NORMED);

    double best;
    cv::Point at;
    cv::minMaxLoc(match, nullptr, &best, nullptr, &at);
    if (best < 0.5 || at.x == 0 || at.x == match.cols - 1) return false;
    const float* m = match.ptr<float>(at.y) + at.x;
    const float peak = (m[-1] - m[1]) / (2 * (m[-1] - 2 * m[0] + m[1]) - 1e-6f);
    travel = start + at.x - farthest + peak + to.centre - left - from.centre;
    return true;
}
