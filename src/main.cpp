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
#pragma comment(lib, "comdlg32.lib")

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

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
    ma_device device{};
    bool ready = false;

    Speaker() {
        ma_device_config config = ma_device_config_init(ma_device_type_playback);
        config.playback.format = ma_format_f32;
        config.playback.channels = 1;
        config.sampleRate = kSampleRate;
        config.pUserData = this;
        config.dataCallback = [](ma_device* device, void* out, const void*, ma_uint32 count) {
            auto* self = static_cast<Speaker*>(device->pUserData);
            auto* samples = static_cast<float*>(out);
            self->synth.render(samples, int(count));
            const float target = glfwGetTime() - self->alive < 0.2 ? 1.f : 0.f;
            for (ma_uint32 i = 0; i < count; ++i) {
                self->fade += (target - self->fade) * 0.005f;
                samples[i] = std::tanh(samples[i] * self->volume / 35) * self->fade;  // 35: usual level of a sonogram
            }
        };
        ready = ma_device_init(nullptr, &config, &device) == MA_SUCCESS && ma_device_start(&device) == MA_SUCCESS;
    }
    ~Speaker() { ma_device_uninit(&device); }
};

enum View { kOriginal, kThreshold, kClosed };

// Films a sonogram with a virtual phone.
struct Studio {
    bool open = false;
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

    std::filesystem::path target;
    std::atomic<int> written = 0;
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
        if (!refresh) return;
        preview.upload(film(sonogram, keys, time, frame(), flaws));
        refresh = false;
    }

    void write() {
        // Never overwrites: name_video.mp4, then name_video2.mp4...
        for (int n = 1; n == 1 || std::filesystem::exists(target); ++n) {
            target = source;
            target.replace_filename(source.stem() += n == 1 ? "_video.mp4" : "_video" + std::to_string(n) + ".mp4");
        }
        outcome = 1;
        written = 0;
        writer = std::jthread([this, path = target, image = sonogram, motion = keys, flaws = flaws, area = frame(), rate = fps()](std::stop_token stop) {
            const bool ok = writeVideo(path, image, motion, flaws, area, rate, written, stop);
            outcome = ok ? 2 : stop.stop_requested() ? 0 : 3;
        });
    }
};

struct App {
    Video video;
    Studio studio;
    Speaker speaker;
    Settings settings;
    std::string name;
    std::string message;  // outcome of the last button

    double position = 0;  // in frames
    int direction = 0;    // -1 backward, 0 paused, 1 forward
    float speed = 1;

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
    }

    void open(const std::string& path) {
        pause();
        video.open(path);
        const auto* bytes = reinterpret_cast<const char8_t*>(path.c_str());
        name = utf8(std::filesystem::path(bytes).filename());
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
        position += elapsed * video.fps() * speed * direction;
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

        const bool sound = direction != 0 || glfwGetTime() < soundUntil;
        if (sound && (changed || !sounding))
            speaker.synth.setTarget(analysis.mel, 1 / (video.fps() * (direction ? speed : 1)));
        if (!sound && sounding) speaker.synth.setTarget({}, 0.05);
        sounding = sound;
    }
};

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

std::vector<float> readSound(const std::filesystem::path& path) {
    const ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 1, kSampleRate);
    ma_decoder decoder;
    if (ma_decoder_init_file_w(path.c_str(), &config, &decoder) != MA_SUCCESS) return {};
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

// Writes the image next to the sound. Returns what to tell the user, nothing when they cancel.
std::string exportSonogram() {
    const auto source = pickFile(L"Sounds\0*.wav;*.mp3;*.flac\0All files\0*.*\0");
    if (source.empty()) return {};
    auto target = source;
    target.replace_filename(source.stem() += "_sonogram.png");
    if (std::filesystem::exists(target)) return utf8(target.filename()) + " already exists";
    const auto sound = readSound(source);
    if (sound.empty()) return "This sound cannot be read";
    std::vector<uchar> png;
    cv::imencode(".png", drawSonogram(sound), png);
    std::ofstream file(target, std::ios::binary);  // cv::imwrite does not take accents in paths
    file.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
    file.close();
    return (file ? "Saved " : "Cannot write ") + utf8(target.filename());
}

// Returns what to tell the user when the file cannot be filmed.
std::string openStudio(App& app) {
    Studio& studio = app.studio;
    if (studio.outcome == 1) {  // opening a file would cancel the video being written
        studio.open = true;
        return {};
    }
    const auto source = pickFile(L"Sonograms and sounds\0*.png;*.jpg;*.jpeg;*.bmp;*.wav;*.mp3;*.flac\0All files\0*.*\0");
    if (source.empty()) return {};
    std::ifstream file(source, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    cv::Mat image = bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        const auto sound = readSound(source);
        if (sound.empty()) return "This file cannot be read";
        image = drawSonogram(sound);
    }
    const cv::Rect box = cv::boundingRect(image < 128);  // without the white margin
    if (box.width < 8 || box.height < 8) return "No sonogram in this image";
    if (box.width > 32000) return "This sonogram is too long";  // limit of cv::warpPerspective

    studio.writer = {};
    studio.outcome = 0;
    studio.source = source;
    studio.sonogram = image(box).clone();
    studio.keys = {{0, 0}, {std::max(0.1, studio.seconds()), 1}};
    studio.time = 0;
    studio.playing = false;
    studio.refresh = studio.open = true;
    return {};
}

void drawImage(App& app, ImVec2 area) {
    const float scale = std::min(area.x / app.frame.cols, area.y / app.frame.rows);
    const ImVec2 size(app.frame.cols * scale, app.frame.rows * scale);
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const ImVec2 origin(cursor.x + (area.x - size.x) / 2, cursor.y + (area.y - size.y) / 2);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(cursor, ImVec2(cursor.x + area.x, cursor.y + area.y), IM_COL32_BLACK);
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
void drawSonogram(const App& app, ImVec2 area) {
    const ImVec2 origin = ImGui::GetCursorScreenPos(), end(origin.x + area.x, origin.y + area.y);
    const float middle = origin.x + area.x / 2;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, end, IM_COL32_BLACK);
    if (app.analysis.sonogram.empty()) {
        const char* text = "No sonogram in this frame";
        const ImVec2 size = ImGui::CalcTextSize(text);
        draw->AddText(ImVec2(middle - size.x / 2, origin.y + (area.y - size.y) / 2), ImGui::GetColorU32(ImGuiCol_TextDisabled), text);
        return;
    }
    const float scale = area.y / app.sonogram.height;
    const float left = middle - (app.analysis.centre + 0.5f) * scale;
    draw->PushClipRect(origin, end, true);
    draw->AddImage(ImTextureID(app.sonogram.id), ImVec2(left, origin.y), ImVec2(left + app.sonogram.width * scale, end.y));
    if (app.showCursor) draw->AddLine(ImVec2(middle, origin.y), ImVec2(middle, end.y), IM_COL32(255, 70, 70, 255), 2);
    draw->PopClipRect();
}

void drawTransport(App& app) {
    const int last = std::max(0, app.video.total() - 1);
    int index = std::max(0, app.shown);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##position", &index, 0, last, "", ImGuiSliderFlags_NoInput)) app.seek(index);

    ImGui::AlignTextToFramePadding();
    ImGui::Text("%.2f / %.2f s", index / app.video.fps(), last / app.video.fps());
    ImGui::SameLine();

    struct Item { const char *label, *help; bool active; };
    const Item items[] = {{"|<", "Start (Home)", false}, {"<", "Previous frame (Left)", false},
                          {"Backward", "Play backward (B)", app.direction < 0}, {"Pause", "Pause (Space)", app.direction == 0},
                          {"Forward", "Play forward (Space)", app.direction > 0}, {">", "Next frame (Right)", false},
                          {">|", "End (End)", false}};
    const ImGuiStyle& style = ImGui::GetStyle();
    float width = -style.ItemSpacing.x;
    for (const Item& item : items) width += ImGui::CalcTextSize(item.label).x + 2 * style.FramePadding.x + style.ItemSpacing.x;
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), (ImGui::GetWindowWidth() - width) / 2));
    int pressed = -1;
    for (int i = 0; i < int(std::size(items)); ++i) {
        if (items[i].active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        if (ImGui::Button(items[i].label)) pressed = i;
        if (items[i].active) ImGui::PopStyleColor();
        ImGui::SetItemTooltip("%s", items[i].help);
        ImGui::SameLine();
    }
    switch (pressed) {
        case 0: app.seek(0); break;
        case 1: app.step(-1); break;
        case 2: app.play(-1); break;
        case 3: app.direction = 0; break;
        case 4: app.play(1); break;
        case 5: app.step(1); break;
        case 6: app.seek(last); break;
    }

    char text[64];
    if (app.video.finished()) std::snprintf(text, sizeof text, "frame %d / %d", index, last);
    else std::snprintf(text, sizeof text, "loading %d %%", 100 * app.video.loaded() / std::max(1, app.video.total()));
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetWindowWidth() - ImGui::CalcTextSize(text).x));
    ImGui::TextUnformatted(text);
}

void drawPanel(App& app) {
    if (ImGui::Button("Open video...", ImVec2(-1, 0))) {
        app.pause();
        if (const auto path = pickFile(L"Videos\0*.mp4;*.mov;*.avi;*.mkv;*.wmv;*.m4v\0All files\0*.*\0"); !path.empty())
            app.open(utf8(path));
    }
    ImGui::TextWrapped("%s", app.name.empty() ? "or drop a file on the window" : app.name.c_str());
    if (ImGui::Button("Sound to sonogram...", ImVec2(-1, 0))) {
        app.pause();
        app.message = exportSonogram();
    }
    ImGui::SetItemTooltip("Draws a WAV, MP3 or FLAC file as a PNG image to print and film");
    if (ImGui::Button("Film a sonogram...", ImVec2(-1, 0))) {
        app.pause();
        app.message = openStudio(app);
    }
    ImGui::SetItemTooltip("Makes a video of a sonogram image, or of a sound, as if a phone moved over it");
    if (!app.message.empty()) ImGui::TextWrapped("%s", app.message.c_str());

    ImGui::PushItemWidth(-ImGui::GetFontSize() * 7);
    ImGui::SeparatorText("Playback");
    ImGui::SliderFloat("Speed", &app.speed, 0.1f, 2, "x %.2f", ImGuiSliderFlags_AlwaysClamp);
    float volume = app.speaker.volume;
    if (ImGui::SliderFloat("Volume", &volume, 0, 2, "%.2f", ImGuiSliderFlags_AlwaysClamp)) app.speaker.volume = volume;
    if (!app.speaker.ready) ImGui::TextColored(ImVec4(1, 0.4f, 0.4f, 1), "No audio device");

    ImGui::SeparatorText("View");
    app.refresh |= ImGui::Combo("Image", &app.view, "Original\0Threshold\0Closed\0");
    ImGui::Checkbox("Outline", &app.showOutline);
    ImGui::SameLine();
    ImGui::Checkbox("Contour", &app.showContour);
    ImGui::SameLine();
    ImGui::Checkbox("Cursor", &app.showCursor);

    Settings& s = app.settings;
    ImGui::SeparatorText("Detection");
    app.refresh |= ImGui::SliderInt("Threshold", &s.thresholdOffset, -100, 100, "%+d", ImGuiSliderFlags_AlwaysClamp);
    app.refresh |= ImGui::SliderInt("Closing", &s.closing, 1, 80, "%d", ImGuiSliderFlags_AlwaysClamp);

    ImGui::SeparatorText("Sonogram to sound");
    app.refresh |= ImGui::DragFloatRange2("Levels", &s.minDb, &s.maxDb, 0.5f, -60, 90, "%.0f dB", "%.0f dB",
                                          ImGuiSliderFlags_AlwaysClamp);
    app.refresh |= ImGui::SliderFloat("Noise floor", &s.noiseFloor, 0, 100, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    app.refresh |= ImGui::Checkbox("Remove the background", &s.removeBackground);
    if (ImGui::Button("Reset")) {
        s = {};
        app.refresh = true;
    }
    ImGui::PopItemWidth();

    ImGui::SeparatorText("Spectrum at the cursor");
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
    ImGui::SetCursorScreenPos(origin);
    ImGui::InvisibleButton("preview", size);
    ImDrawList* draw = ImGui::GetWindowDrawList();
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
    const int current = studio.keyAt(studio.time);
    if (ImGui::Button(studio.playing ? "Pause" : "Play", ImVec2(ImGui::GetFontSize() * 4, 0)) ||
        (ImGui::IsKeyPressed(ImGuiKey_Space, false) && !ImGui::GetIO().WantTextInput)) {
        if (!studio.playing && studio.time >= studio.duration()) studio.time = 0;
        studio.playing = !studio.playing;
    }
    ImGui::SameLine();
    if (ImGui::Button("Previous key"))
        for (size_t i = studio.keys.size(); i-- > 0;)
            if (studio.keys[i].time < studio.time - 0.01) {
                jump(studio.keys[i].time);
                break;
            }
    ImGui::SameLine();
    if (ImGui::Button("Next key"))
        for (const auto& key : studio.keys)
            if (key.time > studio.time + 0.01) {
                jump(key.time);
                break;
            }
    ImGui::SameLine();
    ImGui::BeginDisabled(current >= 0);
    if (ImGui::Button("Add key")) studio.addKey();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(current <= 0 || current + 1 == int(studio.keys.size()));
    if (ImGui::Button("Delete key")) {
        studio.keys.erase(studio.keys.begin() + current);
        studio.refresh = true;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Text("%.2f / %.2f s   tempo x %.2f", studio.time, studio.duration(), studio.tempo());
}

void drawStudioPanel(App& app) {
    Studio& studio = app.studio;
    if (ImGui::Button("Back to the player", ImVec2(-1, 0))) studio.open = studio.playing = false;
    ImGui::TextWrapped("%s", utf8(studio.source.filename()).c_str());

    ImGui::PushItemWidth(-ImGui::GetFontSize() * 7);
    ImGui::SeparatorText("Video");
    float duration = float(studio.duration());
    if (ImGui::DragFloat("Duration", &duration, 0.02f, 0.1f * studio.keys.size(), 600, "%.2f s", ImGuiSliderFlags_AlwaysClamp))
        studio.stretchTo(duration);
    if (ImGui::Button("Original tempo")) studio.stretchTo(std::max(0.1 * studio.keys.size(), studio.seconds()));
    ImGui::SetItemTooltip("Sets the duration to the one of the sound");
    studio.refresh |= ImGui::Combo("Size", &studio.size, "1280 x 720\0" "1920 x 1080\0");
    ImGui::Combo("Rate", &studio.rate, "30 fps\0" "60 fps\0");

    ImGui::SeparatorText(studio.keyAt(studio.time) >= 0 ? "View of this key" : "View (a change adds a key)");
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

    ImGui::SeparatorText("Whole video");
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

    ImGui::SeparatorText("Export");
    const int outcome = studio.outcome;
    if (outcome == 1) {
        ImGui::ProgressBar(float(studio.written / (std::lround(studio.duration() * studio.fps()) + 1.0)), ImVec2(-1, 0));
        if (ImGui::Button("Cancel", ImVec2(-1, 0))) studio.writer.request_stop();
    } else if (ImGui::Button("Write the video", ImVec2(-1, 0))) {
        studio.write();
    }
    if (outcome == 3) ImGui::TextWrapped("The video could not be written");
    if (outcome == 2) {
        ImGui::TextWrapped("Saved %s", utf8(studio.target.filename()).c_str());
        if (ImGui::Button("Open it in the player", ImVec2(-1, 0))) {
            studio.open = studio.playing = false;
            app.open(utf8(studio.target));
        }
    }
}

void handleKeys(App& app) {
    if (ImGui::GetIO().WantTextInput || app.studio.open) return;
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
    const float panel = ImGui::GetFontSize() * 20;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float width = ImGui::GetContentRegionAvail().x - panel - gap;

    ImGui::BeginChild("player", ImVec2(width, 0));
    const float transport = (app.studio.open ? 2.5f : 2) * ImGui::GetFrameHeightWithSpacing();
    const float strip = app.studio.open ? ImGui::GetFrameHeight() / 2 : ImGui::GetContentRegionAvail().y * 0.25f;
    ImGui::BeginChild("image", ImVec2(0, -transport - strip - gap), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    if (app.studio.open) drawPreview(app.studio, ImGui::GetContentRegionAvail());
    else if (!app.frame.empty()) drawImage(app, ImGui::GetContentRegionAvail());
    else if (app.name.empty()) ImGui::TextDisabled("Open a video of a sonogram to start");
    else if (app.video.finished()) ImGui::Text("This video cannot be read");
    ImGui::EndChild();
    ImGui::BeginChild("sonogram", ImVec2(0, strip), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    if (!app.studio.open && !app.frame.empty()) drawSonogram(app, ImGui::GetContentRegionAvail());
    ImGui::EndChild();
    if (app.studio.open) {
        drawStudioTransport(app.studio);
    } else {
        ImGui::BeginDisabled(app.frame.empty());
        drawTransport(app);
        ImGui::EndDisabled();
    }
    ImGui::EndChild();

    ImGui::SameLine();
    ImGui::BeginChild("panel");
    app.studio.open ? drawStudioPanel(app) : drawPanel(app);
    ImGui::EndChild();
    ImGui::End();
}

} // namespace

int main(int argc, char** argv) {
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
    GLFWwindow* window = glfwCreateWindow(1280, 760, "Audio2DReader", nullptr, nullptr);
    if (!window) return 1;
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    float scale = 1;
    glfwGetWindowContentScale(window, &scale, nullptr);
    ImGui::GetStyle().ScaleAllSizes(scale);
    ImGui::GetStyle().FontScaleDpi = scale;
    if (std::filesystem::exists("C:/Windows/Fonts/segoeui.ttf"))
        ImGui::GetIO().Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf", 17);

    {
        App app;
        glfwSetWindowUserPointer(window, &app);
        glfwSetDropCallback(window, [](GLFWwindow* target, int, const char** paths) {
            App& app = *static_cast<App*>(glfwGetWindowUserPointer(target));
            app.studio.open = false;
            app.open(paths[0]);
        });
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init();
        if (argc > 1) app.open(utf8(argv[1]));

        double last = glfwGetTime();
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            const double now = glfwGetTime(), elapsed = std::min(now - last, 0.1);  // no jump after a blocked turn
            app.studio.open ? app.studio.update(elapsed) : app.update(elapsed);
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
