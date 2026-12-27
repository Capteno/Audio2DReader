#include "sonogram.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace {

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

    // Stay clear of the blurred border.
    const cv::Point2f inset[] = {{2, 2}, {-2, 2}, {-2, -2}, {2, -2}};
    for (int i = 0; i < 4; ++i) quad[i] += inset[i];
    return quad;
}

// Subtracts the local black level, then the noise floor. Both keep the shape of the strokes.
cv::Mat denoise(const cv::Mat& image, const Settings& s) {
    cv::Mat clean = image;
    if (s.removeBackground) {
        const cv::Size window(101, 101);  // wider than any stroke
        cv::Mat black;
        cv::morphologyEx(image, black, cv::MORPH_OPEN, cv::Mat::ones(window, CV_8U));
        cv::blur(black, black, window);
        clean = image - black;
    }
    double high;
    cv::minMaxLoc(clean, nullptr, &high);
    clean = cv::max((clean - s.noiseFloor) * (255 / std::max(1.0, high - s.noiseFloor)), 0);
    return clean;
}

} // namespace

Analysis analyse(const cv::Mat& bgr, const Settings& s) {
    Analysis a;
    cv::Mat gray, brightest, padded, blurred;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

    // The brightest channel tells the black sonogram from a coloured table, which looks dark in grey levels.
    cv::Mat channels[3];
    cv::split(bgr, channels);
    brightest = cv::max(cv::max(channels[0], channels[1]), channels[2]);

    // A white margin closes the outline when the sonogram runs out of the frame.
    const int pad = 80;
    cv::copyMakeBorder(brightest, padded, pad, pad, pad, pad, cv::BORDER_CONSTANT, 255);
    cv::GaussianBlur(padded, blurred, {5, 5}, 0);
    cv::Mat threshold, closed;
    // Without a large sonogram in view, Otsu splits the table from the paper: the cap keeps only what is really dark.
    const double otsu = cv::threshold(blurred, threshold, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::threshold(blurred, threshold, std::min(otsu, 110.0) + s.thresholdOffset, 255, cv::THRESH_BINARY_INV);
    cv::morphologyEx(threshold, closed, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U), {-1, -1}, s.closing);
    const cv::Rect inside(pad, pad, gray.cols, gray.rows);
    a.threshold = threshold(inside);
    a.closed = closed(inside);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(closed, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, {-pad, -pad});
    if (contours.empty()) return a;
    a.contour = *std::max_element(contours.begin(), contours.end(),
        [](auto& x, auto& y) { return cv::contourArea(x) < cv::contourArea(y); });
    if (cv::contourArea(a.contour) < 0.02 * gray.total()) return a;

    const auto quad = findQuad(a.contour);
    const float width = (quad[1].x + quad[2].x - quad[0].x - quad[3].x) / 2;
    const float height = (quad[2].y + quad[3].y - quad[0].y - quad[1].y) / 2;
    if (width < 8 || height < 8) return a;

    const int columns = std::max(2, cvRound(width / height * kMelBands));
    const float right = columns - 1.f, bottom = kMelBands - 1.f;
    const std::vector<cv::Point2f> flat = {{0, 0}, {right, 0}, {right, bottom}, {0, bottom}};
    const cv::Mat toFlat = cv::getPerspectiveTransform(quad, flat);
    cv::Mat image;
    cv::warpPerspective(gray, image, toFlat, {columns, kMelBands});
    double low, high;
    cv::minMaxLoc(image, &low, &high);
    if (high - low < 60) return a;  // blank paper
    a.corners = quad;

    image.convertTo(image, CV_32F);
    cv::normalize(image, image, 0, 255, cv::NORM_MINMAX);
    image = denoise(image, s);
    image.convertTo(a.sonogram, CV_8U);

    const float centreY = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) / 4;
    std::vector<cv::Point2f> point = {{gray.cols / 2.f, centreY}};
    cv::perspectiveTransform(point, point, toFlat);
    const int cursor = cvRound(point[0].x);
    if (cursor < 0 || cursor >= columns) return a;
    a.cursor = cursor;

    std::vector<cv::Point2f> line = {{float(cursor), 0}, {float(cursor), bottom}};
    cv::perspectiveTransform(line, line, toFlat.inv());
    a.cursorTop = line[0];
    a.cursorBottom = line[1];

    a.mel.create(kMelBands, 1, CV_32F);
    for (int band = 0; band < kMelBands; ++band) {
        const float level = image.at<float>(band, cursor) / 255;
        a.mel.at<float>(band) = level > 0 ? std::pow(10.f, (s.minDb + level * (s.maxDb - s.minDb)) / 10) : 0;
    }
    return a;
}
