#pragma once

#include "camera.h"
#include "disc.h"
#include "engraving.h"
#include "sonogram.h"
#include "sound.h"
#include "video.h"

#include <GLFW/glfw3.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <vector>

struct Texture {
    GLuint id = 0;
    int width = 0, height = 0;

    void upload(const cv::Mat& image);
};

enum View { kOriginal, kThreshold, kClosed };
enum Tab { kDraw, kFilm, kListen };

// Step 1: draws a sound as a sonogram.
struct Drawing {
    std::filesystem::path source;
    std::vector<float> sound;     // what the sonogram is made of
    std::vector<float> original;  // only to listen, at the rate of the file
    ma_uint32 originalRate = 0;
    bool playOriginal = false;
    float from = 0, to = 0;  // part to draw, in seconds
    float anchor = 0;        // where the mouse was pressed
    bool dragged = false;
    int margin = 60;         // in pixels
    Shape shape = Shape::Strip;
    cv::Mat bare, image;     // without and with its margin
    float playhead = 0;      // in seconds
    bool playing = false;
    Texture preview, overview;
    bool refresh = false;
    std::string message;

    float duration() const { return float(sound.size()) / kSampleRate; }
    float shortest() const { return std::min(0.1f, duration()); }
    float longest() const { return shape == Shape::Disc ? std::min(kDiscSeconds, duration()) : duration(); }

    void open(const std::filesystem::path& path);
    void draw();
    void addMargin();
    int border() const { return shape == Shape::Engraving ? margin * bare.rows / kMelBands : margin; }  // an engraving has more pixels
    size_t sample(float time) const { return std::min(sound.size(), size_t(time * kSampleRate + 0.5f)); }
    void select(float start, float end);
    void reshape(Shape next);
    // Long sounds are wider than what graphics cards accept.
    static void show(Texture& texture, const cv::Mat& image);
    void save();
};

// Writes a file in the background.
struct Export {
    std::filesystem::path target;
    std::atomic<int> written = 0;
    int total = 1;
    std::atomic<int> outcome = 0;  // 0 none, 1 writing, 2 saved, 3 failed
    std::jthread writer;           // last member: joined before the others are destroyed

    bool writing() const { return outcome == 1; }
    float progress() const { return float(written) / total; }
    void start(const std::filesystem::path& path, int count, std::function<bool(std::stop_token)> write);
};

// Step 2: films a sonogram with a virtual phone.
struct Studio {
    std::filesystem::path source;
    cv::Mat sonogram;
    Shape shape = Shape::Strip;
    double length = 0;  // of the original sound, in seconds
    std::vector<CameraKey> keys;
    Flaws flaws;
    double time = 0;
    bool playing = false;
    int size = 1, rate = 0;
    int dragged = -1;  // key being moved on the timeline
    Texture preview;
    bool refresh = false;
    std::string message;
    Export output;

    cv::Size frame() const { return size ? cv::Size(1920, 1080) : cv::Size(1280, 720); }
    int fps() const { return rate ? 60 : 30; }
    double duration() const { return keys.back().time; }

    int keyAt(double when) const;
    int addKey();
    // Columns read per second, 1 being the tempo of the original sound.
    double tempo() const;

    void stretchTo(double wanted);

    void update(double elapsed);

    void open(const std::filesystem::path& path);

    // Another part of the same sound can keep the motion and its tempo.
    void film(const std::filesystem::path& path, const cv::Mat& image, bool keepMotion);

    int frames() const { return int(std::lround(duration() * fps())) + 1; }

    void write();
};

// A phone held still would hold its note for ever. Tells a real motion from the tremor of a hand.
struct Motion {
    float position = 0, anchor = 0;  // in columns
    double until = 0;                // when the sound stops

    void add(float travel, double now);
};

struct App {
    int tab = kDraw;
    Drawing drawing;
    Studio studio;

    // Step 3: plays the video of a sonogram.
    Video video;
    Speaker speaker;
    Settings settings;
    Recogniser recogniser;
    bool automatic = true;  // the shape follows what is in view
    std::filesystem::path source;
    std::string name, message;

    double position = 0;  // in frames
    int direction = 0;    // -1 backward, 0 paused, 1 forward
    float speed = 1;

    bool waiting = false;  // for more frames to be loaded
    int shown = -1;
    bool refresh = false;
    double soundUntil = 0;  // the sound also follows the frame while the user scrubs
    bool sounding = false;

    int view = kOriginal;
    bool showOutline = true, showContour = false, showCursor = true;
    std::vector<std::pair<const char*, double>> costs;  // of the steps for an image, averaged over the last ones

    // Or reads a camera, on top of the video, which waits.
    Camera camera;
    bool live = false;
    std::string cameraName;
    Motion motion;
    Camera::Clock::time_point taken;
    double interval = 1 / 30.0;  // between two images, in seconds
    float turn = 0;              // of the disc, when it was last seen
    double turnSeen = -1;
    double delayMs = 0;          // from the arrival of an image to its sound

    cv::Mat frame;
    Analysis analysis;
    Texture image, sonogram;
    Export output;  // last member: it reads the video

    // Also needed before anything that stops the updates, which would hold the last note.
    void pause();

    void playSound(float from, float to);
    void seekSound(float time);
    void toggleSound();
    void updateDrawing();

    // Every tab keeps its work, but only the one in view plays.
    void show(int next);

    // Sends a file to the step that takes it.
    void openAny(const std::filesystem::path& path);

    void open(const std::filesystem::path& path);

    // Plays what the virtual phone films, without writing a file.
    void listen();

    void watch(const std::string& title);  // what `camera` reads
    void closeCamera();
    void updateLive();
    // Shows and analyses an image. Returns the columns crossed since the last one.
    cv::Mat look(const cv::Mat& next, float* travel = nullptr);

    void recognise();  // looks for the shape from scratch
    void restart(const std::filesystem::path& path, const std::string& title);
    bool busy();  // the export still needs the video

    // Saves what the whole video sounds like, played forward at the current speed.
    void write();

    void seek(double target);
    void step(int frames);
    void play(int newDirection);

    void update(double elapsed);
};
