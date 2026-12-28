#include "video.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

void Video::start(std::function<void(std::stop_token)> load) {
    loader_ = {};  // stops and joins the previous one
    frames_.clear();
    expected_ = 0;
    fps_ = 30;
    finished_ = false;
    loader_ = std::jthread([this, load](std::stop_token stop) {
        try {
            load(stop);
        } catch (const std::exception&) {
            // Unreadable file or not enough memory: the frames read so far, if any, stay available.
        }
        finished_ = true;
    });
}

void Video::open(const std::string& path) {
    start([this, path](std::stop_token stop) {
        cv::VideoCapture capture(path);
        if (const double fps = capture.get(cv::CAP_PROP_FPS); fps > 0) fps_ = fps;
        expected_ = int(capture.get(cv::CAP_PROP_FRAME_COUNT));
        cv::Mat image;
        while (!stop.stop_requested() && capture.read(image)) add(image);
    });
}

void Video::make(int count, double fps, std::function<cv::Mat(int)> draw) {
    start([=, this](std::stop_token stop) {
        fps_ = fps;
        expected_ = count;
        for (int i = 0; i < count && !stop.stop_requested(); ++i) add(draw(i));
    });
}

void Video::add(cv::Mat image) {
    // Larger frames cost four times more to decode, for no measurable gain in the sound.
    const double scale = 960.0 / std::max(image.cols, image.rows);
    if (scale < 1) cv::resize(image, image, {}, scale, scale, cv::INTER_AREA);
    std::vector<uchar> jpeg;
    cv::imencode(".jpg", image, jpeg, {cv::IMWRITE_JPEG_QUALITY, 95});
    std::lock_guard lock(mutex_);
    frames_.push_back(std::move(jpeg));
}

int Video::loaded() {
    std::lock_guard lock(mutex_);
    return int(frames_.size());
}

cv::Mat Video::frame(int index) {
    std::vector<uchar> jpeg;
    {
        std::lock_guard lock(mutex_);
        jpeg = frames_.at(index);
    }
    return cv::imdecode(jpeg, cv::IMREAD_COLOR);
}
