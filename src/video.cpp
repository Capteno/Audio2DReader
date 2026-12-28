#include "video.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#define NOMINMAX
#include <windows.h>
#include <dshow.h>
#include <wrl/client.h>
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "oleaut32.lib")
#pragma comment(lib, "strmiids.lib")

#include <stdexcept>

// Larger frames cost four times more to decode, for no measurable gain in the sound.
static void shrink(cv::Mat& image) {
    const double scale = 960.0 / std::max(image.cols, image.rows);
    if (scale < 1) cv::resize(image, image, {}, scale, scale, cv::INTER_AREA);
}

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
    shrink(image);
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

// DirectShow also lists the virtual cameras of phone apps, and gives them in the order of cv::CAP_DSHOW.
std::vector<std::string> Camera::names() {
    using Microsoft::WRL::ComPtr;
    std::vector<std::string> names;
    const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    {
        ComPtr<ICreateDevEnum> devices;
        ComPtr<IEnumMoniker> cameras;
        ComPtr<IMoniker> camera;
        if (SUCCEEDED(CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&devices))) &&
            devices->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &cameras, 0) == S_OK)
            while (cameras->Next(1, camera.ReleaseAndGetAddressOf(), nullptr) == S_OK) {
                ComPtr<IPropertyBag> properties;
                VARIANT name;
                VariantInit(&name);
                std::string text = "Camera " + std::to_string(names.size() + 1);
                if (SUCCEEDED(camera->BindToStorage(nullptr, nullptr, IID_PPV_ARGS(&properties))) &&
                    SUCCEEDED(properties->Read(L"FriendlyName", &name, nullptr)) && name.vt == VT_BSTR) {
                    char utf8[256] = {};
                    if (WideCharToMultiByte(CP_UTF8, 0, name.bstrVal, -1, utf8, sizeof utf8, nullptr, nullptr)) text = utf8;
                }
                VariantClear(&name);
                names.push_back(text);
            }
    }
    if (SUCCEEDED(com)) CoUninitialize();
    return names;
}

void Camera::open(int index) {
    start([index, capture = std::make_shared<cv::VideoCapture>()](cv::Mat& image) {
        if (!capture->isOpened()) {
            if (!capture->open(index, cv::CAP_DSHOW)) throw std::runtime_error("no camera");
            // Without compression, USB cameras are slow at this size.
            capture->set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            capture->set(cv::CAP_PROP_FRAME_WIDTH, 1280);
            capture->set(cv::CAP_PROP_FRAME_HEIGHT, 720);
            capture->set(cv::CAP_PROP_FPS, 30);
        }
        return capture->read(image);
    });
}

void Camera::start(std::function<bool(cv::Mat&)> read) {
    stop();
    latest_ = {};
    running_ = true;
    reader_ = std::jthread([this, read = std::move(read)](std::stop_token stop) {
        try {
            for (auto last = Clock::now(); !stop.stop_requested() && Clock::now() - last < std::chrono::seconds(5);) {
                cv::Mat image;
                if (!read(image) || image.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    continue;
                }
                last = Clock::now();
                shrink(image);
                std::lock_guard lock(mutex_);
                latest_ = image;
                when_ = last;
            }
        } catch (const std::exception&) {
            // Missing, or used by another program.
        }
        running_ = false;
    });
}

bool Camera::take(cv::Mat& image, Clock::time_point& when) {
    std::lock_guard lock(mutex_);
    if (latest_.empty()) return false;
    image = std::move(latest_);
    latest_ = {};
    when = when_;
    return true;
}
