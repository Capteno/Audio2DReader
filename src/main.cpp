#include "camera.h"
#include "sonogram.h"
#include "synth.h"
#include "video.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "miniaudio.h"
#include <GLFW/glfw3.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#include <dwmapi.h>
#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "dwmapi.lib")
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>

#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <vector>

namespace {

ImFont* titleFont = nullptr;

// Flat greys and one accent, kept for what is selected or comes next.
void applyTheme() {
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowPadding = {14, 12};
    style.FramePadding = {9, 4};
    style.ItemSpacing = {8, 5};
    style.ChildRounding = 8;
    style.FrameRounding = style.GrabRounding = style.PopupRounding = 5;
    style.WindowBorderSize = style.ChildBorderSize = 0;
    style.ScrollbarSize = 10;

    const auto grey = [](int r, int g, int b) { return ImVec4(r / 255.f, g / 255.f, b / 255.f, 1); };
    const ImVec4 back = grey(22, 24, 28), panel = grey(30, 33, 38), control = grey(43, 47, 54), hovered = grey(56, 61, 70);
    const ImVec4 accent = grey(70, 130, 235);
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text] = grey(228, 231, 235);
    colors[ImGuiCol_TextDisabled] = grey(135, 142, 153);
    colors[ImGuiCol_WindowBg] = back;
    colors[ImGuiCol_PopupBg] = panel;
    colors[ImGuiCol_Border] = hovered;
    colors[ImGuiCol_Button] = colors[ImGuiCol_FrameBg] = control;
    colors[ImGuiCol_ButtonHovered] = colors[ImGuiCol_FrameBgHovered] = colors[ImGuiCol_FrameBgActive] = hovered;
    colors[ImGuiCol_HeaderHovered] = colors[ImGuiCol_Header] = hovered;
    colors[ImGuiCol_ButtonActive] = colors[ImGuiCol_HeaderActive] = accent;
    colors[ImGuiCol_SliderGrab] = colors[ImGuiCol_SliderGrabActive] = accent;
    colors[ImGuiCol_CheckMark] = colors[ImGuiCol_PlotLines] = colors[ImGuiCol_PlotHistogram] = accent;
    colors[ImGuiCol_ScrollbarBg] = panel;
}

// A button in the accent color: the selected one, or the next step.
bool accentButton(const char* label, ImVec2 size = {}) {
    const ImVec4 accent = ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive);
    ImGui::PushStyleColor(ImGuiCol_Button, accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, accent);
    const bool pressed = ImGui::Button(label, size);
    ImGui::PopStyleColor(2);
    return pressed;
}

void section(const char* title) {
    ImGui::Dummy({0, ImGui::GetStyle().ItemSpacing.y});
    ImGui::PushFont(titleFont, 0);
    ImGui::TextUnformatted(title);
    ImGui::PopFont();
}

std::string utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

struct Texture {
    GLuint id = 0;
    int width = 0, height = 0;

    void upload(const cv::Mat& image) {
        cv::Mat rgba;
        cv::cvtColor(image, rgba, image.channels() == 1 ? cv::COLOR_GRAY2RGBA : cv::COLOR_BGR2RGBA);
        if (!id) glGenTextures(1, &id);
        glBindTexture(GL_TEXTURE_2D, id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, rgba.cols, rgba.rows, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data);
        width = rgba.cols;
        height = rgba.rows;
    }
};

struct Speaker {
    Synth synth;
    std::atomic<float> volume = 0.7f;
    std::atomic<double> alive = 0;  // last turn of the main loop, which Windows blocks while the window is moved
    float fade = 1;

    // A sound played as it is, next to the synthesis. Its samples must outlive the playback.
    std::mutex mutex;
    const float* clip = nullptr;
    size_t clipAt = 0, clipEnd = 0;
    ma_device device{};
    bool ready = false;

    Speaker() { start(kSampleRate); }
    ~Speaker() { ma_device_uninit(&device); }

    void start(ma_uint32 rate) {
        ma_device_uninit(&device);
        ma_device_config config = ma_device_config_init(ma_device_type_playback);
        config.playback.format = ma_format_f32;
        config.playback.channels = 1;
        config.sampleRate = rate;
        config.pUserData = this;
        config.dataCallback = [](ma_device* device, void* out, const void*, ma_uint32 count) {
            auto* self = static_cast<Speaker*>(device->pUserData);
            auto* samples = static_cast<float*>(out);
            self->synth.render(samples, int(count));
            const float target = glfwGetTime() - self->alive < 0.2 ? 1.f : 0.f;
            std::lock_guard lock(self->mutex);
            for (ma_uint32 i = 0; i < count; ++i) {
                self->fade += (target - self->fade) * 0.005f;
                samples[i] = std::tanh(samples[i] * self->volume / 35);  // 35: usual level of a sonogram
                if (self->clip && target > 0 && self->clipAt < self->clipEnd) samples[i] += self->clip[self->clipAt++] * self->volume;
                samples[i] *= self->fade;
            }
        };
        ready = ma_device_init(nullptr, &config, &device) == MA_SUCCESS && ma_device_start(&device) == MA_SUCCESS;
    }

    // The device runs at the rate of the clip, so that every clip takes the same path. The synthesis needs kSampleRate.
    void play(const float* samples, size_t from, size_t to, ma_uint32 rate) {
        if (rate != device.sampleRate) start(rate);
        std::lock_guard lock(mutex);
        clip = samples;
        clipAt = from;
        clipEnd = to;
    }
    std::pair<float, float> progress() {  // where the clip is and where it ends, in seconds
        std::lock_guard lock(mutex);
        return {float(clipAt) / device.sampleRate, float(clipEnd) / device.sampleRate};
    }
};

enum View { kOriginal, kThreshold, kClosed };

std::filesystem::path pickFile(const wchar_t* filter) {
    wchar_t path[MAX_PATH] = {};
    OPENFILENAMEW dialog = {};
    dialog.lStructSize = sizeof dialog;
    dialog.lpstrFilter = filter;
    dialog.lpstrFile = path;
    dialog.nMaxFile = MAX_PATH;
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&dialog)) return {};
    return path;
}

// In mono. A rate of 0 keeps the rate of the file, and receives it.
std::vector<float> readSound(const std::filesystem::path& path, ma_uint32& rate) {
    const ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 1, rate);
    ma_decoder decoder;
    if (ma_decoder_init_file_w(path.c_str(), &config, &decoder) != MA_SUCCESS) return {};
    rate = decoder.outputSampleRate;
    std::vector<float> sound;
    ma_uint64 count = 0;
    do {
        const size_t size = sound.size();
        sound.resize(size + kSampleRate);
        ma_decoder_read_pcm_frames(&decoder, sound.data() + size, kSampleRate, &count);
        sound.resize(size + size_t(count));
    } while (count);
    ma_decoder_uninit(&decoder);
    return sound;
}
std::vector<float> readSound(const std::filesystem::path& path) {
    ma_uint32 rate = kSampleRate;
    return readSound(path, rate);
}

// Next to the source, without overwriting: name_video.mp4, then name_video2.mp4...
std::filesystem::path freeName(const std::filesystem::path& source, const std::string& suffix, const std::string& extension) {
    for (int n = 1;; ++n) {
        auto target = source;
        target.replace_filename(source.stem() += suffix + (n == 1 ? "" : std::to_string(n)) + extension);
        std::error_code error;
        if (!std::filesystem::exists(target, error)) return target;
    }
}

// The sonogram without its white margin.
cv::Mat withoutMargin(const cv::Mat& image) { return image(cv::boundingRect(image < 128)); }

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
    cv::Mat bare, image;     // without and with its margin
    float playhead = 0;      // in seconds
    bool playing = false;
    Texture preview, overview;
    bool refresh = false;
    std::string message;

    float duration() const { return float(sound.size()) / kSampleRate; }
    float shortest() const { return std::min(0.1f, duration()); }

    void open(const std::filesystem::path& path) {
        auto loaded = readSound(path);
        if (loaded.empty()) {
            message = "This sound cannot be read";
            return;
        }
        source = path;
        sound = std::move(loaded);
        originalRate = 0;
        original = readSound(path, originalRate);
        from = 0;
        to = duration();
        draw();
        show(overview, bare);
        playhead = 0;
    }
    void draw() {
        bare = drawSonogram({sound.begin() + sample(from), sound.begin() + sample(to)}, 0);
        refresh = false;
        addMargin();
    }
    void addMargin() {
        cv::copyMakeBorder(bare, image, margin, margin, margin, margin, cv::BORDER_CONSTANT, 255);
        show(preview, image);
        message.clear();
    }
    size_t sample(float time) const { return std::min(sound.size(), size_t(time * kSampleRate + 0.5f)); }
    void select(float start, float end) {
        from = std::clamp(start, 0.f, duration() - shortest());
        to = std::clamp(end, from + shortest(), duration());
        refresh = true;
    }
    // Long sounds are wider than what graphics cards accept.
    static void show(Texture& texture, const cv::Mat& image) {
        cv::Mat narrow = image;
        if (image.cols > 4096) cv::resize(image, narrow, {4096, image.rows}, 0, 0, cv::INTER_AREA);
        texture.upload(narrow);
    }
    void save() {
        const auto target = freeName(source, "_sonogram", ".png");
        std::vector<uchar> png;
        cv::imencode(".png", image, png);
        std::ofstream file(target, std::ios::binary);  // cv::imwrite does not take accents in paths
        file.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
        file.close();
        message = (file ? "Saved " : "Cannot write ") + utf8(target.filename());
    }
};

// Step 2: films a sonogram with a virtual phone.
struct Studio {
    std::filesystem::path source;
    cv::Mat sonogram;
    std::vector<CameraKey> keys;
    Flaws flaws;
    double time = 0;
    bool playing = false;
    int size = 1, rate = 0;
    int dragged = -1;  // key being moved on the timeline
    Texture preview;
    bool refresh = false;
    std::string message;

    std::filesystem::path target;
    std::atomic<int> written = 0;
    int total = 1;
    std::atomic<int> outcome = 0;  // 0 none, 1 writing, 2 saved, 3 failed
    std::jthread writer;           // last member: joined before the others are destroyed

    cv::Size frame() const { return size ? cv::Size(1920, 1080) : cv::Size(1280, 720); }
    int fps() const { return rate ? 60 : 30; }
    double duration() const { return keys.back().time; }

    int keyAt(double when) const {
        for (size_t i = 0; i < keys.size(); ++i)
            if (std::abs(keys[i].time - when) < 0.5 / 60) return int(i);
        return -1;
    }
    int addKey() {
        if (const int found = keyAt(time); found >= 0) return found;
        const auto next = std::find_if(keys.begin(), keys.end(), [&](auto& key) { return key.time > time; });
        return int(keys.insert(next, cameraAt(keys, time)) - keys.begin());
    }
    // Columns read per second, 1 being the tempo of the original sound.
    double tempo() const {
        const double from = std::max(0.0, time - 0.02), to = std::min(duration(), time + 0.02);
        return (cameraAt(keys, to).x - cameraAt(keys, from).x) / (to - from) * seconds();
    }
    double seconds() const { return double(sonogram.cols) / sonogram.rows * kMelBands * Synth::kHop / kSampleRate; }

    void stretchTo(double wanted) {
        const double stretch = wanted / duration();
        for (auto& key : keys) key.time *= stretch;
        time *= stretch;
        refresh = true;
    }

    void update(double elapsed) {
        if (playing) {
            time += elapsed;
            if (time >= duration()) time = duration(), playing = false;
            refresh = true;
        }
        if (!refresh || sonogram.empty()) return;
        preview.upload(::film(sonogram, keys, time, frame(), flaws));
        refresh = false;
    }

    bool writing() const { return outcome == 1; }
    float progress() const { return float(written) / total; }

    void open(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
        cv::Mat image = bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_GRAYSCALE);
        if (image.empty()) {
            const auto sound = readSound(path);
            if (sound.empty()) {
                message = "This file cannot be read";
                return;
            }
            image = drawSonogram(sound);
        }
        film(path, image, false);
    }

    // Another part of the same sound can keep the motion and its tempo.
    void film(const std::filesystem::path& path, const cv::Mat& image, bool keepMotion) {
        const cv::Mat trimmed = withoutMargin(image);
        message = writing() ? "Wait for the end of the export"
                : trimmed.cols < 8 || trimmed.rows < 8 ? "No sonogram in this image"
                : trimmed.cols > 32000 ? "This sonogram is too long"  // limit of cv::warpPerspective
                : "";
        if (!message.empty()) return;
        const double tempo = sonogram.empty() ? 1 : seconds() / duration();
        keepMotion &= path == source;
        source = path;
        sonogram = trimmed.clone();
        outcome = 0;
        if (!keepMotion) {
            keys = {{0, 0}, {std::max(0.1, seconds()), 1}};
            time = 0;
        } else {
            stretchTo(std::max(0.1 * keys.size(), seconds() / tempo));
        }
        playing = false;
        refresh = true;
    }

    int frames() const { return int(std::lround(duration() * fps())) + 1; }

    void write() {
        target = freeName(source, "_video", ".mp4");
        outcome = 1;
        written = 0;
        total = frames();
        writer = std::jthread([this, path = target, image = sonogram, motion = keys, flaws = flaws, area = frame(), rate = fps()](std::stop_token stop) {
            const bool ok = writeVideo(path, image, motion, flaws, area, rate, written, stop);
            outcome = ok ? 2 : stop.stop_requested() ? 0 : 3;
        });
    }
};

struct App {
    int tab = kDraw;
    Drawing drawing;
    Studio studio;

    // Step 3: plays the video of a sonogram.
    Video video;
    Speaker speaker;
    Settings settings;
    std::string name;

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
    double analysisMs = 0;

    cv::Mat frame;
    Analysis analysis;
    Texture image, sonogram;

    // Also needed before anything that stops the updates, which would hold the last note.
    void pause() {
        direction = 0;
        soundUntil = 0;
        sounding = false;
        speaker.synth.setTarget({}, 0.05);
        drawing.playing = false;
        speaker.play(nullptr, 0, 0, kSampleRate);
    }

    void playSound(float from, float to) {
        drawing.playing = true;
        drawing.playhead = from;
        const auto& sound = drawing.playOriginal ? drawing.original : drawing.sound;
        const ma_uint32 rate = drawing.playOriginal ? drawing.originalRate : kSampleRate;
        const auto at = [&](float time) { return std::min(sound.size(), size_t(double(time) * rate + 0.5)); };
        speaker.play(sound.data(), at(from), at(to), rate);
    }
    void seekSound(float time) {
        const float end = speaker.progress().second;
        if (drawing.playing) playSound(time, time < end ? end : drawing.duration());
        else drawing.playhead = time;
    }
    void toggleSound() {
        if (drawing.playing) pause();
        else playSound(drawing.playhead < drawing.duration() - 0.01f ? drawing.playhead : 0, drawing.duration());
    }
    void updateDrawing() {
        if (drawing.playing) {
            const auto [at, end] = speaker.progress();
            drawing.playhead = at;
            drawing.playing = at < end;
        }
        if (drawing.refresh && !ImGui::IsAnyMouseDown()) drawing.draw();
    }

    // Every tab keeps its work, but only the one in view plays.
    void show(int next) {
        if (next == tab) return;
        pause();
        studio.playing = false;
        tab = next;
    }

    // Sends a file to the step that takes it.
    void openAny(const std::filesystem::path& path) {
        pause();
        std::string extension = utf8(path.extension());
        for (char& c : extension) c = char(std::tolower(static_cast<unsigned char>(c)));
        const auto is = [&](auto... known) { return ((extension == known) || ...); };
        const bool sound = is(".wav", ".mp3", ".flac"), image = is(".png", ".jpg", ".jpeg", ".bmp");
        show(image || (sound && tab == kFilm) ? kFilm : sound ? kDraw : kListen);
        if (tab == kDraw) drawing.open(path);
        if (tab == kFilm) studio.open(path);
        if (tab == kListen) open(utf8(path));
    }

    void open(const std::string& path) {
        video.open(path);
        const auto* bytes = reinterpret_cast<const char8_t*>(path.c_str());
        restart(utf8(std::filesystem::path(bytes).filename()));
    }

    // Plays what the virtual phone films, without writing a file.
    void listen() {
        show(kListen);
        video.make(studio.frames(), studio.fps(), [image = studio.sonogram, keys = studio.keys, area = studio.frame(), fps = studio.fps(),
                                                   flaws = studio.flaws](int i) { return film(image, keys, double(i) / fps, area, flaws); });
        restart(utf8(studio.source.filename()) + ", filmed");
    }

    void restart(const std::string& title) {
        pause();
        name = title;
        waiting = false;
        position = 0;
        direction = 1;
        shown = -1;
        frame = {};
        analysis = {};
    }

    void seek(double target) {
        position = std::clamp(target, 0.0, std::max(0.0, video.loaded() - 1.0));
        soundUntil = glfwGetTime() + 0.1;
    }
    void step(int frames) {
        direction = 0;
        seek(std::floor(position) + frames);
    }
    void play(int newDirection) {
        const int last = video.loaded() - 1;
        if (newDirection > 0 && video.finished() && position >= last) position = 0;
        if (newDirection < 0 && position <= 0) position = last;
        direction = direction == newDirection ? 0 : newDirection;
    }

    void update(double elapsed) {
        const int loaded = video.loaded();
        if (!loaded) return;
        // Runs dry when frames come slower than they play: silent until one second is ready.
        if (video.finished() || direction <= 0 || loaded - 1 > position + video.fps()) waiting = false;
        else if (position >= loaded - 1) waiting = true;
        if (!waiting) position += elapsed * video.fps() * speed * direction;
        if (position < 0 || (position > loaded - 1 && video.finished())) direction = 0;
        position = std::clamp(position, 0.0, loaded - 1.0);

        const int index = int(position);
        const bool changed = index != shown || refresh;
        if (changed) {
            if (index != shown) frame = video.frame(index);
            shown = index;
            refresh = false;
            const auto start = std::chrono::steady_clock::now();
            analysis = analyse(frame, settings);
            analysisMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            image.upload(view == kThreshold ? analysis.threshold : view == kClosed ? analysis.closed : frame);
            if (!analysis.sonogram.empty()) sonogram.upload(analysis.sonogram);
        }

        const bool sound = (direction != 0 && !waiting) || glfwGetTime() < soundUntil;
        if (sound && (changed || !sounding))
            speaker.synth.setTarget(analysis.mel, 1 / (video.fps() * (direction ? speed : 1)));
        if (!sound && sounding) speaker.synth.setTarget({}, 0.05);
        sounding = sound;
    }
};

void drawHint(ImVec2 area, const char* text) {
    const ImVec2 origin = ImGui::GetCursorScreenPos(), size = ImGui::CalcTextSize(text);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddText(ImVec2(origin.x + (area.x - size.x) / 2, origin.y + (area.y - size.y) / 2), ImGui::GetColorU32(ImGuiCol_TextDisabled), text);
}

// The image as it will be exported.
void drawSheet(const Drawing& drawing, ImVec2 area) {
    const float scale = std::min({area.x / drawing.image.cols, area.y / drawing.image.rows, 2.f});
    const ImVec2 size(drawing.image.cols * scale, drawing.image.rows * scale), cursor = ImGui::GetCursorScreenPos();
    const ImVec2 origin(cursor.x + (area.x - size.x) / 2, cursor.y + (area.y - size.y) / 2);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddImage(ImTextureID(drawing.preview.id), origin, ImVec2(origin.x + size.x, origin.y + size.y));
    if (drawing.playhead < drawing.from || drawing.playhead > drawing.to) return;
    const float along = (drawing.playhead - drawing.from) / (drawing.to - drawing.from);
    const float x = origin.x + (drawing.margin + along * drawing.bare.cols) * scale, top = origin.y + drawing.margin * scale;
    draw->AddLine(ImVec2(x, top), ImVec2(x, top + drawing.bare.rows * scale), IM_COL32(255, 70, 70, 255), 2);
}

// The whole sound, where the mouse selects the part to draw.
void drawSelection(App& app, ImVec2 area) {
    Drawing& drawing = app.drawing;
    const ImVec2 origin = ImGui::GetCursorScreenPos(), end(origin.x + area.x, origin.y + area.y);
    ImGui::InvisibleButton("selection", area);
    ImGui::SetItemTooltip("Click to move the cursor, drag to choose the part to draw");
    const float when = std::clamp((ImGui::GetIO().MousePos.x - origin.x) / area.x, 0.f, 1.f) * drawing.duration();
    if (ImGui::IsItemActivated()) drawing.anchor = when;
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(0)) {
        drawing.select(std::min(when, drawing.anchor), std::max(when, drawing.anchor));
        drawing.dragged = true;
    }
    if (ImGui::IsItemDeactivated()) {
        if (!drawing.dragged) app.seekSound(drawing.anchor);
        drawing.dragged = false;
    }
    const float left = origin.x + drawing.from / drawing.duration() * area.x, right = origin.x + drawing.to / drawing.duration() * area.x;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddImage(ImTextureID(drawing.overview.id), origin, end);
    draw->AddRectFilled(origin, ImVec2(left, end.y), IM_COL32(0, 0, 0, 180));
    draw->AddRectFilled(ImVec2(right, origin.y), end, IM_COL32(0, 0, 0, 180));
    draw->AddRect(ImVec2(left, origin.y), ImVec2(right, end.y), IM_COL32(60, 220, 110, 255), 0.f, 2.f);
    const float cursor = origin.x + drawing.playhead / drawing.duration() * area.x;
    draw->AddLine(ImVec2(cursor, origin.y), ImVec2(cursor, end.y), IM_COL32(255, 70, 70, 255), 2);
}

void drawImage(App& app, ImVec2 area) {
    const float scale = std::min(area.x / app.frame.cols, area.y / app.frame.rows);
    const ImVec2 size(app.frame.cols * scale, app.frame.rows * scale);
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const ImVec2 origin(cursor.x + (area.x - size.x) / 2, cursor.y + (area.y - size.y) / 2);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddImage(ImTextureID(app.image.id), origin, ImVec2(origin.x + size.x, origin.y + size.y));
    const auto at = [&](auto point) { return ImVec2(origin.x + point.x * scale, origin.y + point.y * scale); };
    draw->PushClipRect(origin, ImVec2(origin.x + size.x, origin.y + size.y), true);
    const Analysis& a = app.analysis;
    if (app.showContour)
        for (size_t i = 0; i < a.contour.size(); ++i)
            draw->AddLine(at(a.contour[i]), at(a.contour[(i + 1) % a.contour.size()]), IM_COL32(255, 170, 40, 255), 2);
    if (app.showOutline)
        for (size_t i = 0; i < a.corners.size(); ++i) {
            draw->AddLine(at(a.corners[i]), at(a.corners[(i + 1) % 4]), IM_COL32(60, 220, 110, 255), 2);
            draw->AddCircleFilled(at(a.corners[i]), 5, IM_COL32(60, 220, 110, 255));
        }
    if (app.showCursor && a.cursor >= 0)
        draw->AddLine(at(a.cursorTop), at(a.cursorBottom), IM_COL32(255, 70, 70, 255), 3);
    draw->PopClipRect();
}

// The sonogram slides under a reading line that stays below the one of the video.
void drawTape(const App& app, ImVec2 area) {
    const ImVec2 origin = ImGui::GetCursorScreenPos(), end(origin.x + area.x, origin.y + area.y);
    const float middle = origin.x + area.x / 2;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    if (app.analysis.sonogram.empty()) return drawHint(area, "No sonogram in this frame");
    const float scale = area.y / app.sonogram.height;
    const float left = middle - (app.analysis.centre + 0.5f) * scale;
    draw->PushClipRect(origin, end, true);
    draw->AddImage(ImTextureID(app.sonogram.id), ImVec2(left, origin.y), ImVec2(left + app.sonogram.width * scale, end.y));
    if (app.showCursor) draw->AddLine(ImVec2(middle, origin.y), ImVec2(middle, end.y), IM_COL32(255, 70, 70, 255), 2);
    draw->PopClipRect();
}

struct Item {
    const char *label, *help;
    bool active = false, enabled = true;
};

// The row below every view: the time, buttons in the middle, a detail on the right. Returns the button pressed, or -1.
int drawRow(const char* left, const std::vector<Item>& items, const char* right) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(left);
    ImGui::SameLine();
    const ImGuiStyle& style = ImGui::GetStyle();
    float width = -style.ItemSpacing.x;
    for (const Item& item : items) width += ImGui::CalcTextSize(item.label).x + 2 * style.FramePadding.x + style.ItemSpacing.x;
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), (ImGui::GetWindowWidth() - width) / 2));
    int pressed = -1;
    for (int i = 0; i < int(items.size()); ++i) {
        ImGui::BeginDisabled(!items[i].enabled);
        if (items[i].active ? accentButton(items[i].label) : ImGui::Button(items[i].label)) pressed = i;
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("%s", items[i].help);
        ImGui::SameLine();
    }
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetWindowWidth() - ImGui::CalcTextSize(right).x));
    ImGui::TextUnformatted(right);
    return pressed;
}

void drawSoundTransport(App& app) {
    Drawing& d = app.drawing;
    float time = d.playhead;
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderFloat("##position", &time, 0, d.duration(), "", ImGuiSliderFlags_NoInput)) app.seekSound(time);
    char left[64], right[64];
    std::snprintf(left, sizeof left, "%.2f / %.2f s", d.playhead, d.duration());
    std::snprintf(right, sizeof right, "%d x %d px", d.image.cols, d.image.rows);
    switch (drawRow(left, {{"|<", "Start (Home)"}, {"Pause", "Pause (Space)", !d.playing}, {"Play", "Play from the cursor (Space)", d.playing},
                           {"Play the part", "Play what will be drawn"}, {"Start here", "The part starts at the cursor"},
                           {"End here", "The part ends at the cursor"}}, right)) {
        case 0: app.seekSound(0); break;
        case 1: app.pause(); break;
        case 2: if (!d.playing) app.toggleSound(); break;
        case 3: app.playSound(d.from, d.to); break;
        case 4: d.select(d.playhead, d.playhead < d.to ? d.to : d.duration()); break;
        case 5: d.select(d.playhead > d.from ? d.from : 0, d.playhead); break;
    }
}

void drawVolume(Speaker& speaker) {
    float volume = speaker.volume;
    if (ImGui::SliderFloat("Volume", &volume, 0, 2, "%.2f", ImGuiSliderFlags_AlwaysClamp)) speaker.volume = volume;
    if (!speaker.ready) ImGui::TextColored(ImVec4(1, 0.4f, 0.4f, 1), "No audio device");
}

void drawTransport(App& app) {
    const int last = std::max(0, app.video.total() - 1);
    int index = std::max(0, app.shown);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##position", &index, 0, last, "", ImGuiSliderFlags_NoInput)) app.seek(index);

    char left[64], right[64];
    std::snprintf(left, sizeof left, "%.2f / %.2f s", index / app.video.fps(), last / app.video.fps());
    if (app.video.finished()) std::snprintf(right, sizeof right, "frame %d / %d", index, last);
    else std::snprintf(right, sizeof right, "loading %d %%", 100 * app.video.loaded() / std::max(1, app.video.total()));
    switch (drawRow(left, {{"|<", "Start (Home)"}, {"<", "Previous frame (Left)"}, {"Backward", "Play backward (B)", app.direction < 0},
                           {"Pause", "Pause (Space)", app.direction == 0}, {"Forward", "Play forward (Space)", app.direction > 0},
                           {">", "Next frame (Right)"}, {">|", "End (End)"}}, right)) {
        case 0: app.seek(0); break;
        case 1: app.step(-1); break;
        case 2: app.play(-1); break;
        case 3: app.direction = 0; break;
        case 4: app.play(1); break;
        case 5: app.step(1); break;
        case 6: app.seek(last); break;
    }
}

// The top of every panel: what the step works on. Returns the file to open, if any.
std::filesystem::path drawSource(App& app, const char* button, const wchar_t* filter, const std::string& name) {
    std::filesystem::path path;
    if (ImGui::Button(button, ImVec2(-1, 0))) {
        app.pause();
        path = pickFile(filter);
    }
    ImGui::TextWrapped("%s", name.empty() ? "or drop a file on the window" : name.c_str());
    return path;
}

void drawDrawingPanel(App& app) {
    Drawing& d = app.drawing;
    const auto path = drawSource(app, "Open a sound...", L"Sounds\0*.wav;*.mp3;*.flac\0All files\0*.*\0", utf8(d.source.filename()));
    if (!path.empty()) d.open(path);
    if (d.image.empty()) return;

    ImGui::PushItemWidth(-ImGui::GetFontSize() * 7);
    section("Playback");
    drawVolume(app.speaker);
    int original = d.playOriginal;
    bool changed = ImGui::RadioButton((std::to_string(kSampleRate) + " Hz").c_str(), &original, 0);
    ImGui::SetItemTooltip("What the sonogram keeps");
    ImGui::SameLine();
    changed |= ImGui::RadioButton((std::to_string(d.originalRate) + " Hz##original").c_str(), &original, 1);
    ImGui::SetItemTooltip("The rate of the file, only to compare: the sonogram does not change");
    if (changed) {
        d.playOriginal = original;
        app.seekSound(d.playhead);
    }
    section("Part to draw");
    d.refresh |= ImGui::SliderFloat("Start", &d.from, 0, d.to - d.shortest(), "%.2f s", ImGuiSliderFlags_AlwaysClamp);
    d.refresh |= ImGui::SliderFloat("End", &d.to, d.from + d.shortest(), d.duration(), "%.2f s", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::Button("Whole sound")) d.select(0, d.duration());
    section("Image");
    if (ImGui::SliderInt("White border", &d.margin, 0, 200, "%d px", ImGuiSliderFlags_AlwaysClamp)) d.addMargin();
    ImGui::SetItemTooltip("The reader needs white around the sonogram: use 0 only on white paper");
    ImGui::PopItemWidth();
}

void drawPanel(App& app) {
    const auto path = drawSource(app, "Open a video...", L"Videos\0*.mp4;*.mov;*.avi;*.mkv;*.wmv;*.m4v\0All files\0*.*\0", app.name);
    if (!path.empty()) app.open(utf8(path));
    if (app.name.empty()) return;

    ImGui::PushItemWidth(-ImGui::GetFontSize() * 7);
    section("Playback");
    ImGui::SliderFloat("Speed", &app.speed, 0.1f, 2, "x %.2f", ImGuiSliderFlags_AlwaysClamp);
    drawVolume(app.speaker);

    section("View");
    app.refresh |= ImGui::Combo("Image", &app.view, "Original\0Threshold\0Closed\0");
    ImGui::Checkbox("Outline", &app.showOutline);
    ImGui::SameLine();
    ImGui::Checkbox("Contour", &app.showContour);
    ImGui::SameLine();
    ImGui::Checkbox("Cursor", &app.showCursor);

    Settings& s = app.settings;
    section("Detection");
    app.refresh |= ImGui::SliderInt("Threshold", &s.thresholdOffset, -100, 100, "%+d", ImGuiSliderFlags_AlwaysClamp);
    app.refresh |= ImGui::SliderInt("Closing", &s.closing, 1, 80, "%d", ImGuiSliderFlags_AlwaysClamp);

    section("Sonogram to sound");
    app.refresh |= ImGui::DragFloatRange2("Levels", &s.minDb, &s.maxDb, 0.5f, -60, 90, "%.0f dB", "%.0f dB",
                                          ImGuiSliderFlags_AlwaysClamp);
    app.refresh |= ImGui::SliderFloat("Noise floor", &s.noiseFloor, 0, 100, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    app.refresh |= ImGui::Checkbox("Remove the background", &s.removeBackground);
    if (ImGui::Button("Reset")) {
        s = {};
        app.refresh = true;
    }
    ImGui::PopItemWidth();

    section("Spectrum at the cursor");
    auto spectrum = app.speaker.synth.magnitude();
    for (float& value : spectrum) value = 20 * std::log10(value + 1e-3f);
    ImGui::PlotLines("##spectrum", spectrum.data(), int(spectrum.size()), 0, nullptr, -20, 80,
                     ImVec2(-1, ImGui::GetFontSize() * 5));
    ImGui::TextDisabled("Analysis: %.1f ms   Column: %d / %d", app.analysisMs, app.analysis.cursor,
                        app.analysis.sonogram.cols);
}

// Changes the view at the current time, which becomes a key.
void editKey(Studio& studio, const CameraKey& view) {
    CameraKey& key = studio.keys[studio.addKey()];
    const double time = key.time;
    key = view;
    key.time = time;
    key.x = std::clamp(key.x, -0.2f, 1.2f);
    key.y = std::clamp(key.y, -0.5f, 1.5f);
    key.zoom = std::clamp(key.zoom, 0.1f, 3.f);
    studio.playing = false;
    studio.refresh = true;
}

void drawPreview(Studio& studio, ImVec2 area) {
    const cv::Size frame = studio.frame();
    const float scale = std::min(area.x / frame.width, area.y / frame.height);
    const ImVec2 size(frame.width * scale, frame.height * scale);
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const ImVec2 origin(cursor.x + (area.x - size.x) / 2, cursor.y + (area.y - size.y) / 2);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    ImGui::SetCursorScreenPos(origin);
    ImGui::InvisibleButton("preview", size);
    const float centre = origin.x + size.x / 2;
    draw->AddImage(ImTextureID(studio.preview.id), origin, ImVec2(origin.x + size.x, origin.y + size.y));
    draw->AddLine(ImVec2(centre, origin.y), ImVec2(centre, origin.y + size.y), IM_COL32(255, 70, 70, 160), 2);

    const ImGuiIO& io = ImGui::GetIO();
    CameraKey view = cameraAt(studio.keys, studio.time);
    if (ImGui::IsItemActive() && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
        // The paper follows the mouse, whatever its angle.
        const float angle = float(view.rotation * CV_PI / 180), height = view.zoom * size.y;
        const float right = io.MouseDelta.x * std::cos(angle) + io.MouseDelta.y * std::sin(angle);
        const float down = io.MouseDelta.y * std::cos(angle) - io.MouseDelta.x * std::sin(angle);
        view.x -= right / (height * studio.sonogram.cols / studio.sonogram.rows);
        view.y -= down / height;
        editKey(studio, view);
    }
    if (ImGui::IsItemHovered() && io.MouseWheel != 0) {
        view.zoom *= std::pow(1.1f, io.MouseWheel);
        editKey(studio, view);
    }
}

void drawTimeline(Studio& studio) {
    const float height = ImGui::GetFrameHeight() * 1.5f, radius = height / 4;
    const float width = ImGui::GetContentRegionAvail().x - 2 * radius;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float left = origin.x + radius, middle = origin.y + height / 2;
    const auto at = [&](double time) { return left + float(time / studio.duration()) * width; };
    ImGui::InvisibleButton("timeline", ImVec2(width + 2 * radius, height));
    ImGui::SetItemTooltip("Click to move in time, drag a key to change when it happens");

    const float mouse = ImGui::GetIO().MousePos.x;
    const double when = std::clamp((mouse - left) / width, 0.f, 1.f) * studio.duration();
    if (ImGui::IsItemActivated()) {
        studio.playing = false;
        studio.dragged = -1;
        for (size_t i = 0; i < studio.keys.size(); ++i)
            if (std::abs(at(studio.keys[i].time) - mouse) <= radius) studio.dragged = int(i);
        if (studio.dragged >= 0) studio.time = studio.keys[studio.dragged].time;
        studio.refresh = true;
    }
    if (ImGui::IsItemActive() && studio.dragged < 0) {
        studio.time = when;
        studio.refresh = true;
    }
    // The first and last keys hold the ends of the video.
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(0) && studio.dragged > 0 && studio.dragged + 1 < int(studio.keys.size())) {
        const double before = studio.keys[studio.dragged - 1].time, after = studio.keys[studio.dragged + 1].time;
        const double gap = std::min(0.05, (after - before) / 4);
        studio.time = studio.keys[studio.dragged].time = std::clamp(when, before + gap, after - gap);
        studio.refresh = true;
    }

    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(ImVec2(left, middle - 2), ImVec2(left + width, middle + 2), ImGui::GetColorU32(ImGuiCol_FrameBgHovered));
    draw->AddLine(ImVec2(at(studio.time), origin.y), ImVec2(at(studio.time), origin.y + height), IM_COL32(255, 70, 70, 255), 2);
    const int current = studio.keyAt(studio.time);
    for (size_t i = 0; i < studio.keys.size(); ++i)
        draw->AddNgonFilled(ImVec2(at(studio.keys[i].time), middle), radius,
                            int(i) == current ? IM_COL32(255, 200, 60, 255) : IM_COL32(66, 150, 250, 255), 4);
}

void drawStudioTransport(Studio& studio) {
    drawTimeline(studio);
    const auto jump = [&](double time) {
        studio.time = time;
        studio.playing = false;
        studio.refresh = true;
    };
    const auto& keys = studio.keys;
    const int current = studio.keyAt(studio.time), last = int(keys.size()) - 1;
    char left[64], right[64];
    std::snprintf(left, sizeof left, "%.2f / %.2f s", studio.time, studio.duration());
    std::snprintf(right, sizeof right, "tempo x %.2f", studio.tempo());
    int pressed = drawRow(left, {{"Previous key", "Go to the key before"}, {"Pause", "Pause (Space)", !studio.playing},
                                 {"Play", "Play (Space)", studio.playing}, {"Next key", "Go to the key after"},
                                 {"Add key", "Keep the view at this time", false, current < 0},
                                 {"Delete key", "Forget the view at this time", false, current > 0 && current < last}}, right);
    if (ImGui::IsKeyPressed(ImGuiKey_Space, false) && !ImGui::GetIO().WantTextInput) pressed = studio.playing ? 1 : 2;
    if (pressed == 0)
        for (int i = last; i >= 0; --i)
            if (keys[i].time < studio.time - 0.01) {
                jump(keys[i].time);
                break;
            }
    if (pressed == 1) studio.playing = false;
    if (pressed == 2) {
        if (studio.time >= studio.duration()) studio.time = 0;
        studio.playing = true;
    }
    if (pressed == 3)
        for (const auto& key : keys)
            if (key.time > studio.time + 0.01) {
                jump(key.time);
                break;
            }
    if (pressed == 4) studio.addKey();
    if (pressed == 5) {
        studio.keys.erase(studio.keys.begin() + current);
        studio.refresh = true;
    }
}

void drawStudioPanel(App& app) {
    Studio& studio = app.studio;
    ImGui::BeginDisabled(studio.writing());
    const auto path = drawSource(app, "Open a sonogram or a sound...", L"Sonograms and sounds\0*.png;*.jpg;*.jpeg;*.bmp;*.wav;*.mp3;*.flac\0All files\0*.*\0",
                                 utf8(studio.source.filename()));
    ImGui::EndDisabled();
    if (!path.empty()) studio.open(path);
    if (studio.sonogram.empty()) return;

    ImGui::PushItemWidth(-ImGui::GetFontSize() * 7);
    section("Video");
    float duration = float(studio.duration());
    if (ImGui::DragFloat("Duration", &duration, 0.02f, 0.1f * studio.keys.size(), 600, "%.2f s", ImGuiSliderFlags_AlwaysClamp))
        studio.stretchTo(duration);
    if (ImGui::Button("Original tempo")) studio.stretchTo(std::max(0.1 * studio.keys.size(), studio.seconds()));
    ImGui::SetItemTooltip("Sets the duration to the one of the sound");
    studio.refresh |= ImGui::Combo("Size", &studio.size, "1280 x 720\0" "1920 x 1080\0");
    ImGui::Combo("Rate", &studio.rate, "30 fps\0" "60 fps\0");

    section(studio.keyAt(studio.time) >= 0 ? "View of this key" : "View (a change adds a key)");
    CameraKey view = cameraAt(studio.keys, studio.time);
    float x = view.x * 100, y = view.y * 100, zoom = view.zoom * 100;
    constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
    bool changed = ImGui::SliderFloat("Position X", &x, -20, 120, "%.1f %%", clamp);
    changed |= ImGui::SliderFloat("Position Y", &y, -50, 150, "%.1f %%", clamp);
    changed |= ImGui::SliderFloat("Zoom", &zoom, 10, 300, "%.0f %%", clamp | ImGuiSliderFlags_Logarithmic);
    ImGui::SetItemTooltip("Height of the sonogram in the frame");
    changed |= ImGui::SliderFloat("Rotation", &view.rotation, -90, 90, "%.1f deg", clamp);
    changed |= ImGui::SliderFloat("Tilt X", &view.tiltX, -kMaxTilt, kMaxTilt, "%.1f deg", clamp);
    changed |= ImGui::SliderFloat("Tilt Y", &view.tiltY, -kMaxTilt, kMaxTilt, "%.1f deg", clamp);
    if (changed) {
        view.x = x / 100;
        view.y = y / 100;
        view.zoom = zoom / 100;
        editKey(studio, view);
    }

    section("Whole video");
    float shake = studio.flaws.shake * 100;
    if (ImGui::SliderFloat("Shake", &shake, 0, 100, "%.0f %%", clamp)) studio.flaws.shake = shake / 100, studio.refresh = true;
    studio.refresh |= ImGui::SliderFloat("Blur", &studio.flaws.blur, 0, 10, "%.1f px", clamp);
    float exposure = studio.flaws.exposure * 1000;
    if (ImGui::SliderFloat("Motion blur", &exposure, 0, 33, "%.0f ms", clamp)) studio.flaws.exposure = exposure / 1000, studio.refresh = true;
    ImGui::SetItemTooltip("Exposure time of each frame: the faster the phone moves, the more it smears");
    studio.refresh |= ImGui::SliderFloat("Noise", &studio.flaws.noise, 0, 50, "%.0f", clamp);
    float shadow = studio.flaws.shadow * 100;
    if (ImGui::SliderFloat("Shadow", &shadow, 0, 100, "%.0f %%", clamp)) studio.flaws.shadow = shadow / 100, studio.refresh = true;
    ImGui::PopItemWidth();
}

// The bottom of a panel: export, go to the next step, and what happened.
void drawExport(App& app) {
    const ImVec2 wide(-1, 0);
    if (app.tab == kDraw) {
        ImGui::BeginDisabled(app.drawing.image.empty());
        if (ImGui::Button("Export the image", wide)) app.drawing.save();
        ImGui::BeginDisabled(app.studio.writing());
        if (accentButton("Film it  >", wide)) {
            app.studio.film(app.drawing.source, app.drawing.bare, true);
            if (app.studio.message.empty()) app.show(kFilm);
            else app.drawing.message = app.studio.message;
        }
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        ImGui::TextWrapped("%s", app.studio.writing() ? "A video is being exported" : app.drawing.message.c_str());
        return;
    }
    Studio& studio = app.studio;
    const int outcome = studio.outcome;
    ImGui::BeginDisabled(studio.sonogram.empty());
    if (outcome == 1) {
        ImGui::ProgressBar(studio.progress(), ImVec2(-ImGui::GetFontSize() * 5, 0));
        ImGui::SameLine();
        if (ImGui::Button("Cancel", wide)) studio.writer.request_stop();
    } else if (ImGui::Button("Export the video", wide)) {
        studio.write();
    }
    if (accentButton("Listen to it  >", wide)) app.listen();
    ImGui::EndDisabled();
    ImGui::TextWrapped("%s", (outcome == 2 ? "Saved " + utf8(studio.target.filename())
                              : outcome == 3 ? "The video could not be written" : studio.message).c_str());
}

// The three steps, in order.
void drawTabs(App& app) {
    const char* names[] = {"1   Draw", "2   Film", "3   Listen"};
    const char* help[] = {"Turn a sound into a sonogram", "Film a sonogram with a virtual phone", "Read the video of a sonogram as sound"};
    const ImVec2 size(ImGui::GetFontSize() * 8.5f, ImGui::GetFrameHeight() * 1.15f);
    ImGui::SetCursorPosX((ImGui::GetWindowWidth() - 3 * size.x) / 2);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddRectFilled(origin, ImVec2(origin.x + 3 * size.x, origin.y + size.y), ImGui::GetColorU32(ImGuiCol_FrameBg),
                                              ImGui::GetStyle().FrameRounding);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4());
    for (int i = 0; i < 3; ++i) {
        std::string label = names[i];
        if (i == kFilm && app.studio.writing()) label += "   " + std::to_string(int(app.studio.progress() * 100)) + " %";
        label += "###tab" + std::to_string(i);
        if (app.tab == i ? accentButton(label.c_str(), size) : ImGui::Button(label.c_str(), size)) app.show(i);
        ImGui::SetItemTooltip("%s", help[i]);
        if (i < 2) ImGui::SameLine(0, 0);
    }
    ImGui::PopStyleColor();
    ImGui::Dummy({0, 1});
}

void handleKeys(App& app) {
    if (ImGui::GetIO().WantTextInput) return;
    if (app.tab == kDraw && !app.drawing.sound.empty()) {
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) app.toggleSound();
        if (ImGui::IsKeyPressed(ImGuiKey_Home)) app.seekSound(0);
    }
    if (app.tab != kListen) return;
    if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) app.play(app.direction ? app.direction : 1);
    if (ImGui::IsKeyPressed(ImGuiKey_B, false)) app.play(-1);
    if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) app.step(-1);
    if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) app.step(1);
    if (ImGui::IsKeyPressed(ImGuiKey_Home)) app.seek(0);
    if (ImGui::IsKeyPressed(ImGuiKey_End)) app.seek(app.video.loaded() - 1);
}

void drawWindow(App& app) {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::Begin("main", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus);
    const float panel = ImGui::GetFontSize() * 21;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float width = ImGui::GetContentRegionAvail().x - panel - gap;
    const bool empty = app.tab == kDraw ? app.drawing.image.empty() : app.tab == kFilm ? app.studio.sonogram.empty() : app.frame.empty();

    // Left: the view, and what moves in it below.
    ImGui::BeginChild("work", ImVec2(width, 0));
    drawTabs(app);
    const float controls = (app.tab == kFilm ? 2.5f : 2) * ImGui::GetFrameHeightWithSpacing();
    const float strip = app.tab == kFilm ? 0 : ImGui::GetContentRegionAvail().y * 0.25f + gap;
    ImGui::BeginChild("view", ImVec2(0, empty ? 0 : -controls - strip), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    const ImVec2 area = ImGui::GetContentRegionAvail();
    if (empty)
        drawHint(area, app.tab == kDraw ? "Open a sound to draw its sonogram"
                       : app.tab == kFilm ? "Open a sonogram or a sound to film it"
                       : app.name.empty() ? "Open the video of a sonogram to hear it"
                       : app.video.finished() ? "This video cannot be read" : "Loading...");
    else if (app.tab == kDraw) drawSheet(app.drawing, area);
    else if (app.tab == kFilm) drawPreview(app.studio, area);
    else drawImage(app, area);
    ImGui::EndChild();
    if (!empty && strip > 0) {
        ImGui::BeginChild("strip", ImVec2(0, strip - gap), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
        app.tab == kDraw ? drawSelection(app, ImGui::GetContentRegionAvail()) : drawTape(app, ImGui::GetContentRegionAvail());
        ImGui::EndChild();
    }
    if (!empty && app.tab == kDraw) drawSoundTransport(app);
    if (!empty && app.tab == kFilm) drawStudioTransport(app.studio);
    if (!empty && app.tab == kListen) drawTransport(app);
    ImGui::EndChild();

    // Right: the file, the settings, then the export, at the same place in every tab.
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImGui::GetStyleColorVec4(ImGuiCol_PopupBg));
    ImGui::BeginChild("panel", {}, ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::BeginChild("settings", ImVec2(0, app.tab == kListen ? 0 : -4 * ImGui::GetFrameHeightWithSpacing()));
    if (app.tab == kDraw) drawDrawingPanel(app);
    if (app.tab == kFilm) drawStudioPanel(app);
    if (app.tab == kListen) drawPanel(app);
    ImGui::EndChild();
    if (app.tab != kListen) drawExport(app);
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::End();
}

} // namespace

int main(int argc, char** argv) {
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
    GLFWwindow* window = glfwCreateWindow(1280, 800, "Audio2DReader", nullptr, nullptr);
    if (!window) return 1;
    const BOOL dark = TRUE;
    DwmSetWindowAttribute(glfwGetWin32Window(window), DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof dark);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    float scale = 1;
    glfwGetWindowContentScale(window, &scale, nullptr);
    applyTheme();
    ImGui::GetStyle().ScaleAllSizes(scale);
    ImGui::GetStyle().FontScaleDpi = scale;
    ImFontAtlas& fonts = *ImGui::GetIO().Fonts;
    if (std::filesystem::exists("C:/Windows/Fonts/segoeui.ttf")) fonts.AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf", 17);
    if (std::filesystem::exists("C:/Windows/Fonts/seguisb.ttf")) titleFont = fonts.AddFontFromFileTTF("C:/Windows/Fonts/seguisb.ttf", 17);

    {
        App app;
        glfwSetWindowUserPointer(window, &app);
        glfwSetDropCallback(window, [](GLFWwindow* target, int, const char** paths) {
            App& app = *static_cast<App*>(glfwGetWindowUserPointer(target));
            app.openAny(reinterpret_cast<const char8_t*>(paths[0]));
        });
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init();
        if (argc > 1) app.openAny(argv[1]);

        double last = glfwGetTime();
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            const double now = glfwGetTime(), elapsed = std::min(now - last, 0.1);  // no jump after a blocked turn
            if (app.tab == kDraw) app.updateDrawing();
            if (app.tab == kFilm) app.studio.update(elapsed);
            if (app.tab == kListen) app.update(elapsed);
            app.speaker.alive = last = now;

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            handleKeys(app);
            // ImGui types into a slider on Ctrl+click: a double click does the same.
            bool& ctrl = ImGui::GetIO().KeyCtrl;
            const bool held = ctrl;
            ctrl |= ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
            drawWindow(app);
            ctrl = held;
            ImGui::Render();
            int width, height;
            glfwGetFramebufferSize(window, &width, &height);
            glViewport(0, 0, width, height);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window);
        }
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwTerminate();
}
