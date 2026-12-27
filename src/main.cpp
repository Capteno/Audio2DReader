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

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#pragma comment(lib, "comdlg32.lib")
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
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
            for (ma_uint32 i = 0; i < count; ++i) samples[i] = std::tanh(samples[i] * self->volume / 35);  // 35: usual level of a sonogram
        };
        ready = ma_device_init(nullptr, &config, &device) == MA_SUCCESS && ma_device_start(&device) == MA_SUCCESS;
    }
    ~Speaker() { ma_device_uninit(&device); }
};

enum View { kOriginal, kThreshold, kClosed };

struct App {
    Video video;
    Speaker speaker;
    Settings settings;
    std::string name;
    std::string exported;  // outcome of the last export

    double position = 0;  // in frames
    int direction = 0;    // -1 backward, 0 paused, 1 forward
    float speed = 1;
    bool holdSound = false;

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

    void open(const std::string& path) {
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

        const bool sound = direction != 0 || holdSound || glfwGetTime() < soundUntil;
        if (sound && (changed || !sounding))
            speaker.synth.setTarget(analysis.mel, 1 / (video.fps() * (direction ? speed : 1)));
        if (!sound && sounding) speaker.synth.setTarget({}, 0.05);
        sounding = sound;
    }
};

std::filesystem::path pickFile([[maybe_unused]] const wchar_t* filter) {
#ifdef _WIN32
    wchar_t path[MAX_PATH] = {};
    OPENFILENAMEW dialog = {};
    dialog.lStructSize = sizeof dialog;
    dialog.lpstrFilter = filter;
    dialog.lpstrFile = path;
    dialog.nMaxFile = MAX_PATH;
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&dialog)) return {};
    return path;
#else
    return {};  // drop a file on the window instead
#endif
}

std::vector<float> readSound(const std::filesystem::path& path) {
    const ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 1, kSampleRate);
    ma_decoder decoder;
#ifdef _WIN32
    if (ma_decoder_init_file_w(path.c_str(), &config, &decoder) != MA_SUCCESS) return {};
#else
    if (ma_decoder_init_file(path.c_str(), &config, &decoder) != MA_SUCCESS) return {};
#endif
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

void drawImage(App& app, ImVec2 area) {
    const float scale = std::min(area.x / app.frame.cols, area.y / app.frame.rows);
    const ImVec2 size(app.frame.cols * scale, app.frame.rows * scale);
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const ImVec2 origin(cursor.x + (area.x - size.x) / 2, cursor.y + (area.y - size.y) / 2);
    ImGui::SetCursorScreenPos(origin);
    ImGui::Image(ImTextureID(app.image.id), size);

    ImDrawList* draw = ImGui::GetWindowDrawList();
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

void drawSonogram(const App& app, ImVec2 area) {
    if (app.analysis.sonogram.empty()) {
        ImGui::TextDisabled("No sonogram in this frame");
        return;
    }
    const float scale = std::min(area.x / app.sonogram.width, area.y / app.sonogram.height);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::Image(ImTextureID(app.sonogram.id), ImVec2(app.sonogram.width * scale, app.sonogram.height * scale));
    if (app.showCursor && app.analysis.cursor >= 0) {
        const float x = origin.x + (app.analysis.cursor + 0.5f) * scale;
        ImGui::GetWindowDrawList()->AddLine(ImVec2(x, origin.y), ImVec2(x, origin.y + app.sonogram.height * scale),
                                            IM_COL32(255, 70, 70, 255), 2);
    }
}

void drawTransport(App& app) {
    const int last = std::max(0, app.video.total() - 1);
    int index = std::max(0, app.shown);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##position", &index, 0, last, "")) app.seek(index);

    const auto button = [](const char* label, const char* help, bool active = false) {
        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        const bool pressed = ImGui::Button(label);
        if (active) ImGui::PopStyleColor();
        ImGui::SetItemTooltip("%s", help);
        ImGui::SameLine();
        return pressed;
    };
    if (button("|<", "Start (Home)")) app.seek(0);
    if (button("<", "Previous frame (Left)")) app.step(-1);
    if (button("Backward", "Play backward (B)", app.direction < 0)) app.play(-1);
    if (button("Pause", "Pause (Space)", app.direction == 0)) app.direction = 0;
    if (button("Forward", "Play forward (Space)", app.direction > 0)) app.play(1);
    if (button(">", "Next frame (Right)")) app.step(1);
    if (button(">|", "End (End)")) app.seek(last);
    ImGui::Text("%.2f / %.2f s   frame %d / %d", index / app.video.fps(), last / app.video.fps(), index, last);
    if (!app.video.finished()) {
        ImGui::SameLine();
        ImGui::TextDisabled("loading %d %%", 100 * app.video.loaded() / std::max(1, app.video.total()));
    }
}

void drawPanel(App& app) {
    if (ImGui::Button("Open video...", ImVec2(-1, 0)))
        if (const auto path = pickFile(L"Videos\0*.mp4;*.mov;*.avi;*.mkv;*.wmv;*.m4v\0All files\0*.*\0"); !path.empty())
            app.open(utf8(path));
    ImGui::TextWrapped("%s", app.name.empty() ? "or drop a file on the window" : app.name.c_str());
    if (ImGui::Button("Sound to sonogram...", ImVec2(-1, 0))) app.exported = exportSonogram();
    ImGui::SetItemTooltip("Draws a WAV, MP3 or FLAC file as a PNG image to print and film");
    if (!app.exported.empty()) ImGui::TextWrapped("%s", app.exported.c_str());

    ImGui::PushItemWidth(-ImGui::GetFontSize() * 7);
    ImGui::SeparatorText("Playback");
    ImGui::SliderFloat("Speed", &app.speed, 0.1f, 2, "x %.2f", ImGuiSliderFlags_AlwaysClamp);
    float volume = app.speaker.volume;
    if (ImGui::SliderFloat("Volume", &volume, 0, 2, "%.2f", ImGuiSliderFlags_AlwaysClamp)) app.speaker.volume = volume;
    ImGui::Checkbox("Hold the sound when paused", &app.holdSound);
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

void handleKeys(App& app) {
    if (ImGui::GetIO().WantTextInput) return;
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
    const float transport = 2 * ImGui::GetFrameHeightWithSpacing();
    const float strip = ImGui::GetContentRegionAvail().y * 0.25f;
    ImGui::BeginChild("image", ImVec2(0, -transport - strip - gap), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    if (!app.frame.empty()) drawImage(app, ImGui::GetContentRegionAvail());
    else if (app.name.empty()) ImGui::TextDisabled("Open a video of a sonogram to start");
    else if (app.video.finished()) ImGui::Text("This video cannot be read");
    ImGui::EndChild();
    ImGui::BeginChild("sonogram", ImVec2(0, strip), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    if (!app.frame.empty()) drawSonogram(app, ImGui::GetContentRegionAvail());
    ImGui::EndChild();
    ImGui::BeginDisabled(app.frame.empty());
    drawTransport(app);
    ImGui::EndDisabled();
    ImGui::EndChild();

    ImGui::SameLine();
    ImGui::BeginChild("panel");
    drawPanel(app);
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
#ifdef _WIN32
    if (std::filesystem::exists("C:/Windows/Fonts/segoeui.ttf"))
        ImGui::GetIO().Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf", 17);
#endif

    {
        App app;
        glfwSetWindowUserPointer(window, &app);
        glfwSetDropCallback(window, [](GLFWwindow* target, int, const char** paths) {
            static_cast<App*>(glfwGetWindowUserPointer(target))->open(paths[0]);
        });
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init();
        if (argc > 1) app.open(utf8(argv[1]));

        double last = glfwGetTime();
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            const double now = glfwGetTime();
            app.update(now - last);
            last = now;

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            handleKeys(app);
            drawWindow(app);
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
