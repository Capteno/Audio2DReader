#include "camera.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>

CameraKey cameraAt(const std::vector<CameraKey>& keys, double time) {
    if (time <= keys.front().time) return keys.front();
    if (time >= keys.back().time) return keys.back();
    size_t i = 0;
    while (keys[i + 1].time <= time) ++i;

    // Monotone cubic interpolation (Fritsch-Butland slopes).
    const auto length = [&](size_t k) { return keys[k + 1].time - keys[k].time; };
    const auto blend = [&](float CameraKey::*value) {
        const auto secant = [&](size_t k) { return (keys[k + 1].*value - keys[k].*value) / length(k); };
        const auto slope = [&](size_t k) {
            if (k == 0) return secant(0);
            if (k + 1 == keys.size()) return secant(k - 1);
            const double before = secant(k - 1), after = secant(k);
            if (before * after <= 0) return 0.0;
            const double a = 2 * length(k) + length(k - 1), b = length(k) + 2 * length(k - 1);
            return (a + b) / (a / before + b / after);
        };
        const double h = length(i), t = (time - keys[i].time) / h, u = 1 - t;
        return float(u * u * (1 + 2 * t) * keys[i].*value + t * t * (3 - 2 * t) * keys[i + 1].*value +
                     h * t * u * (u * slope(i) - t * slope(i + 1)));
    };
    return {time, blend(&CameraKey::x), blend(&CameraKey::y), blend(&CameraKey::zoom), blend(&CameraKey::rotation),
            blend(&CameraKey::tiltX), blend(&CameraKey::tiltY)};
}

cv::Mat cameraView(const CameraKey& key, cv::Size sonogram, cv::Size frame) {
    const auto radians = [](float degrees) { return degrees * CV_PI / 180; };
    const double cr = std::cos(radians(key.rotation)), sr = std::sin(radians(key.rotation));
    const double cx = std::cos(radians(key.tiltX)), sx = std::sin(radians(key.tiltX));
    const double cy = std::cos(radians(key.tiltY)), sy = std::sin(radians(key.tiltY));
    const cv::Matx33d turn = cv::Matx33d(1, 0, 0, 0, cy, -sy, 0, sy, cy) * cv::Matx33d(cx, 0, sx, 0, 1, 0, -sx, 0, cx) *
                             cv::Matx33d(cr, -sr, 0, sr, cr, 0, 0, 0, 1);

    // Pixel centres are whole numbers, so the sonogram starts at -0.5.
    const double scale = key.zoom * frame.height / sonogram.height;
    const cv::Matx33d centre(scale, 0, -scale * (key.x * sonogram.width - 0.5), 0, scale, -scale * (key.y * sonogram.height - 0.5), 0, 0, 1);
    // The paper is at depth zero, `focal` away from the phone. The angle of view, 53 degrees, is close to a phone's.
    const double focal = frame.width;
    const cv::Matx33d flat(turn(0, 0), turn(0, 1), 0, turn(1, 0), turn(1, 1), 0, turn(2, 0), turn(2, 1), focal);
    const cv::Matx33d lens(focal, 0, (frame.width - 1) / 2.0, 0, focal, (frame.height - 1) / 2.0, 0, 0, 1);
    return cv::Mat(lens * flat * centre);
}

CameraKey shaken(CameraKey key, double time, cv::Size sonogram, float shake) {
    // A slow sway and a faster tremor, at rates that never line up.
    const auto wave = [&](double phase) {
        const double t = 2 * CV_PI * time;
        return float(0.5 * std::sin(0.9 * t + phase) + 0.3 * std::sin(2.3 * t + 2 * phase) + 0.2 * std::sin(5.1 * t + 3 * phase));
    };
    const float reach = 0.03f * shake / key.zoom;  // up to 3 % of the height of the frame
    key.x += reach * wave(1) * sonogram.height / sonogram.width;
    key.y += reach * wave(2);
    key.rotation += 2 * shake * wave(3);
    return key;
}

static cv::Mat greyView(const cv::Mat& sonogram, const cv::Mat& view, cv::Size frame) {
    cv::Mat image;
    cv::warpPerspective(sonogram, image, view, frame, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(255));
    return image;
}

cv::Mat film(const cv::Mat& sonogram, const CameraKey& key, cv::Size frame) {
    cv::Mat image;
    cv::cvtColor(greyView(sonogram, cameraView(key, sonogram.size(), frame), frame), image, cv::COLOR_GRAY2BGR);
    return image;
}

cv::Mat film(const cv::Mat& sonogram, const std::vector<CameraKey>& keys, double time, cv::Size frame, const Flaws& flaws) {
    const auto view = [&](double part) {  // from 0 to 1 while the frame gathers light
        const double when = time + (part - 0.5) * flaws.exposure;
        return cameraView(shaken(cameraAt(keys, when), when, sonogram.size(), flaws.shake), sonogram.size(), frame);
    };
    // Enough views for steps of two pixels where the frame moves most.
    const float right = float(frame.width), bottom = float(frame.height);
    const std::vector<cv::Point2f> corners = {{0, 0}, {right, 0}, {right, bottom}, {0, bottom}};
    std::vector<cv::Point2f> moved;
    cv::perspectiveTransform(corners, moved, view(1) * view(0).inv());
    const int count = std::clamp(int(std::ceil(cv::norm(corners, moved, cv::NORM_INF) / 2)), 1, 32);

    cv::Mat sum = cv::Mat::zeros(frame, CV_32F), image;
    for (int i = 0; i < count; ++i) cv::accumulate(greyView(sonogram, view((i + 0.5) / count), frame), sum);
    sum.convertTo(image, CV_8U, 1.0 / count);
    if (flaws.blur > 0) cv::GaussianBlur(image, image, {}, flaws.blur * frame.height / 1080);
    if (flaws.noise > 0 || flaws.shadow > 0) {
        cv::Mat grain = cv::Mat::zeros(frame, CV_32F);
        cv::RNG(uint64(std::llround(time * 1e6)) + 1).fill(grain, cv::RNG::NORMAL, 0, flaws.noise);
        for (int y = 0; y < frame.height; ++y)
            for (int x = 0; x < frame.width; ++x) {
                const float light = 1 - 0.7f * flaws.shadow * (x / right + y / bottom) / 2;
                uchar& pixel = image.at<uchar>(y, x);
                pixel = cv::saturate_cast<uchar>(pixel * light + grain.at<float>(y, x));
            }
    }
    cv::cvtColor(image, image, cv::COLOR_GRAY2BGR);
    return image;
}

bool writeVideo(const std::filesystem::path& path, const cv::Mat& sonogram, const std::vector<CameraKey>& keys,
                const Flaws& flaws, cv::Size frame, int fps, std::atomic<int>& written, std::stop_token stop) {
    namespace fs = std::filesystem;
    // The Windows encoder does not take accents in paths, so the file gets its name once complete.
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::error_code error;
    const fs::path draft = fs::temp_directory_path(error) / ("Audio2DReader" + std::to_string(stamp) + ".mp4");
    bool ok = false;
    try {
        cv::VideoWriter writer;
        writer.open(draft.string(), cv::CAP_MSMF, cv::VideoWriter::fourcc('H', '2', '6', '4'), fps, frame);
        if (!writer.isOpened()) writer.open(draft.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, frame);
        const int count = int(std::lround(keys.back().time * fps)) + 1;
        ok = writer.isOpened();
        for (written = 0; ok && written < count; ++written) {
            writer.write(film(sonogram, keys, double(written) / fps, frame, flaws));
            ok = !stop.stop_requested();
        }
    } catch (const std::exception&) {
        ok = false;
    }
    if (ok) ok = fs::copy_file(draft, path, error);
    fs::remove(draft, error);
    return ok;
}
