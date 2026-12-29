#include "interface.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

ImFont* titleFont = nullptr;

// Over the images: blue for what is read, light blue for the shape found, amber for what stands apart.
constexpr ImU32 kAccent = IM_COL32(70, 130, 235, 255), kFound = IM_COL32(150, 195, 255, 255), kApart = IM_COL32(245, 185, 85, 255);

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
    const ImVec4 accent = ImGui::ColorConvertU32ToFloat4(kAccent);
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

namespace {

// A button in the accent color: the selected one, or the next step.
bool accentButton(const char* label, ImVec2 size = {}) {
    const ImVec4 accent = ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive);
    ImGui::PushStyleColor(ImGuiCol_Button, accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, accent);
    const bool pressed = ImGui::Button(label, size);
    ImGui::PopStyleColor(2);
    return pressed;
}

// A thin dark edge keeps the line visible on white paper as well as on the sonogram.
void drawLine(ImDrawList* draw, ImVec2 from, ImVec2 to, ImU32 color, float width) {
    draw->AddLine(from, to, IM_COL32(16, 22, 34, 150), width + 2);
    draw->AddLine(from, to, color, width);
}

void section(const char* title) {
    ImGui::Dummy({0, ImGui::GetStyle().ItemSpacing.y});
    ImGui::PushFont(titleFont, 0);
    ImGui::TextUnformatted(title);
    ImGui::PopFont();
}

void drawHint(ImVec2 area, const char* text) {
    const ImVec2 origin = ImGui::GetCursorScreenPos(), size = ImGui::CalcTextSize(text);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddText(ImVec2(origin.x + (area.x - size.x) / 2, origin.y + (area.y - size.y) / 2), ImGui::GetColorU32(ImGuiCol_TextDisabled), text);
}

// Returns true when another shape is picked.
bool drawShape(Shape& shape) {
    int picked = int(shape);
    ImGui::RadioButton("Strip", &picked, int(Shape::Strip));
    ImGui::SetItemTooltip("Time runs from left to right: slide the phone along");
    ImGui::SameLine();
    ImGui::RadioButton("Disc", &picked, int(Shape::Disc));
    ImGui::SetItemTooltip("Time runs clockwise from the white notch: turn the sheet or the phone, with the whole disc in view");
    ImGui::SameLine();
    ImGui::RadioButton("Engraving", &picked, int(Shape::Engraving));
    ImGui::SetItemTooltip("A strip made of black lines: the louder, the thicker");
    if (picked == int(shape)) return false;
    shape = Shape(picked);
    return true;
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
    if (drawing.shape == Shape::Disc) {
        const float angle = float(2 * CV_PI) * discTurn(along), radius = drawing.bare.cols * scale / 2;
        const auto at = [&](float r) { return ImVec2(origin.x + size.x / 2 + r * radius * std::sin(angle), origin.y + size.y / 2 - r * radius * std::cos(angle)); };
        drawLine(draw, at(kHole), at(1), kAccent, 2);
        return;
    }
    const float x = origin.x + (drawing.border() + along * drawing.bare.cols) * scale, top = origin.y + drawing.border() * scale;
    drawLine(draw, ImVec2(x, top), ImVec2(x, top + drawing.bare.rows * scale), kAccent, 2);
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
    draw->AddRect(ImVec2(left, origin.y), ImVec2(right, end.y), kFound, 0.f, 2.f);
    const float cursor = origin.x + drawing.playhead / drawing.duration() * area.x;
    drawLine(draw, ImVec2(cursor, origin.y), ImVec2(cursor, end.y), kAccent, 2);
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
    const auto polygon = [&](const auto& points, ImU32 color) {
        std::vector<ImVec2> line;
        for (const auto& point : points) line.push_back(at(point));
        draw->AddPolyline(line.data(), int(line.size()), IM_COL32(16, 22, 34, 150), 4.f, ImDrawFlags_Closed);
        draw->AddPolyline(line.data(), int(line.size()), color, 2.f, ImDrawFlags_Closed);
    };
    if (app.showContour) polygon(a.contour, kApart);
    if (app.showOutline) {
        for (const auto* points : {&a.corners, &a.rim, &a.hole}) polygon(*points, kFound);
        for (const auto& corner : a.corners) {
            draw->AddCircleFilled(at(corner), 6, kAccent);
            draw->AddCircleFilled(at(corner), 3.5f, IM_COL32_WHITE);
        }
    }
    if (app.showCursor && a.cursor >= 0)
        drawLine(draw, at(a.cursorTop), at(a.cursorBottom), kAccent, 3);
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
    if (app.showCursor) drawLine(draw, ImVec2(middle, origin.y), ImVec2(middle, end.y), kAccent, 2);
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
        case 5: d.select(std::max(d.playhead > d.from ? d.from : 0, d.playhead - d.longest()), d.playhead); break;
    }
}

void drawVolume(Speaker& speaker) {
    float volume = speaker.volume;
    if (ImGui::SliderFloat("Volume", &volume, 0, 2, "%.2f", ImGuiSliderFlags_AlwaysClamp)) speaker.volume = volume;
    if (!speaker.ready) ImGui::TextColored(ImVec4(1, 0.4f, 0.4f, 1), "No audio device");
}

void drawTransport(App& app) {
    if (app.live) {
        char right[64];
        std::snprintf(right, sizeof right, "%.0f images/s, sound after %.0f ms", 1 / app.interval, app.delayMs);
        const int pressed = drawRow("Live", {{"Pause", "Pause (Space)", app.direction == 0}, {"Listen", "Listen (Space)", app.direction > 0}}, right);
        if (pressed >= 0) app.direction = pressed;
        return;
    }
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
    if (!name.empty()) ImGui::TextWrapped("%s", name.c_str());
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
    section("Shape");
    Shape shape = d.shape;
    if (drawShape(shape)) d.reshape(shape);
    section("Part to draw");
    d.refresh |= ImGui::SliderFloat("Start", &d.from, std::max(0.f, d.to - d.longest()), d.to - d.shortest(), "%.2f s", ImGuiSliderFlags_AlwaysClamp);
    d.refresh |= ImGui::SliderFloat("End", &d.to, d.from + d.shortest(), std::min(d.duration(), d.from + d.longest()), "%.2f s", ImGuiSliderFlags_AlwaysClamp);
    ImGui::BeginDisabled(d.duration() > d.longest());
    if (ImGui::Button("Whole sound")) d.select(0, d.duration());
    ImGui::EndDisabled();
    if (d.duration() > d.longest()) ImGui::TextDisabled("A disc holds %.0f s at most", kDiscSeconds);
    section("Image");
    if (ImGui::SliderInt("White border", &d.margin, 0, 200, "%d px", ImGuiSliderFlags_AlwaysClamp)) d.addMargin();
    ImGui::SetItemTooltip("The reader needs white around the sonogram: use 0 only on white paper");
    ImGui::PopItemWidth();
}

void drawCameraChoice(App& app) {
    static std::vector<std::string> cameras;
    if (app.live) {
        if (ImGui::Button("Close the camera", ImVec2(-1, 0))) app.closeCamera();
        return;
    }
    if (ImGui::Button("Use a camera...", ImVec2(-1, 0))) {
        cameras = Camera::names();
        ImGui::OpenPopup("cameras");
    }
    if (!ImGui::BeginPopup("cameras")) return;
    if (cameras.empty()) ImGui::TextUnformatted("No camera found. Plug one in, or start the webcam app of your phone");
    for (int i = 0; i < int(cameras.size()); ++i)
        if (ImGui::Selectable((cameras[i] + "##" + std::to_string(i)).c_str())) {
            app.watch(cameras[i]);
            app.camera.open(i);
        }
    ImGui::EndPopup();
}

void drawPanel(App& app) {
    ImGui::BeginDisabled(app.output.writing());
    const auto path = drawSource(app, "Open a video...", L"Videos\0*.mp4;*.mov;*.avi;*.mkv;*.wmv;*.m4v\0All files\0*.*\0", app.live ? app.cameraName : app.name);
    ImGui::EndDisabled();
    if (!path.empty()) app.open(path);
    drawCameraChoice(app);
    if (app.name.empty() && !app.live) return;

    ImGui::PushItemWidth(-ImGui::GetFontSize() * 7);
    section("Playback");
    if (!app.live) ImGui::SliderFloat("Speed", &app.speed, 0.1f, 2, "x %.2f", ImGuiSliderFlags_AlwaysClamp);
    drawVolume(app.speaker);

    section("Shape");
    if (drawShape(app.settings.shape)) {
        app.automatic = false;
        app.settings.needle = 0;
        app.refresh = !app.frame.empty();
    }
    if (ImGui::Checkbox("Automatic", &app.automatic)) {
        if (app.automatic) app.recognise();
        app.refresh = !app.frame.empty();
    }
    ImGui::SetItemTooltip("Follows the shape in view. Picking one keeps it");
    section("View");
    ImGui::Checkbox("Outline", &app.showOutline);
    ImGui::SameLine();
    ImGui::Checkbox("Contour", &app.showContour);
    ImGui::SameLine();
    ImGui::Checkbox("Cursor", &app.showCursor);

    // Reading needs none of what follows.
    ImGui::Dummy({0, ImGui::GetStyle().ItemSpacing.y});
    ImGui::PushFont(titleFont, 0);
    const bool advanced = ImGui::CollapsingHeader("Advanced");
    ImGui::PopFont();
    if (!advanced) return ImGui::PopItemWidth();

    Settings& s = app.settings;
    section("Detection");
    app.refresh |= ImGui::Combo("Image", &app.view, "Original\0Threshold\0Closed\0");
    app.refresh |= ImGui::SliderInt("Threshold", &s.thresholdOffset, -100, 100, "%+d", ImGuiSliderFlags_AlwaysClamp);
    ImGui::BeginDisabled(s.shape == Shape::Disc);
    app.refresh |= ImGui::SliderInt("Closing", &s.closing, 1, 80, "%d", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();

    section("Sonogram to sound");
    app.refresh |= ImGui::DragFloatRange2("Levels", &s.minDb, &s.maxDb, 0.5f, -60, 90, "%.0f dB", "%.0f dB",
                                          ImGuiSliderFlags_AlwaysClamp);
    if (int white = !s.paperWhite; ImGui::Combo("White", &white, "Paper\0Loudest point\0")) {
        s.paperWhite = white == 0;
        app.refresh = true;
    }
    app.refresh |= ImGui::SliderFloat("Noise floor", &s.noiseFloor, 0, 100, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    app.refresh |= ImGui::Checkbox("Remove the background", &s.removeBackground);
    if (ImGui::Button("Reset")) {
        s = {.shape = s.shape, .needle = s.needle};
        app.refresh = true;
    }
    ImGui::PopItemWidth();

    section("Spectrum at the cursor");
    auto spectrum = app.speaker.synth.magnitude();
    for (float& value : spectrum) value = 20 * std::log10(value + 1e-3f);
    ImGui::PlotLines("##spectrum", spectrum.data(), int(spectrum.size()), 0, nullptr, -20, 80,
                     ImVec2(-1, ImGui::GetFontSize() * 5));
    ImGui::TextDisabled("Column: %d / %d", app.analysis.cursor, app.analysis.sonogram.cols);

    section("Time per image");
    double total = 0;
    for (const auto& [step, ms] : app.costs) total += ms;
    for (const auto& [step, ms] : app.costs) {
        char text[16];
        std::snprintf(text, sizeof text, "%.1f ms", ms);
        ImGui::ProgressBar(float(ms / total), ImVec2(ImGui::GetFontSize() * 9, 0), text);
        ImGui::SameLine();
        ImGui::TextUnformatted(step);
    }
    ImGui::Text("Total: %.1f ms", total);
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
    drawLine(draw, ImVec2(centre, origin.y), ImVec2(centre, origin.y + size.y), kAccent, 2);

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
    drawLine(draw, ImVec2(at(studio.time), origin.y), ImVec2(at(studio.time), origin.y + height), kAccent, 2);
    const int current = studio.keyAt(studio.time);
    for (size_t i = 0; i < studio.keys.size(); ++i)
        draw->AddNgonFilled(ImVec2(at(studio.keys[i].time), middle), radius,
                            int(i) == current ? kApart : kAccent, 4);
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
    ImGui::BeginDisabled(studio.output.writing());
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
    if (ImGui::Button("Original tempo")) studio.stretchTo(std::max(0.1 * studio.keys.size(), studio.length));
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
    const float most = studio.shape == Shape::Disc ? 360.f : 90.f;
    changed |= ImGui::SliderFloat("Rotation", &view.rotation, -most, most, "%.1f deg", clamp);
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

// What the last action of the tab gave.
std::string outcomeText(const App& app) {
    if (app.tab == kDraw) return app.studio.output.writing() ? "A video is being exported" : app.drawing.message;
    const Export& output = app.tab == kFilm ? app.studio.output : app.output;
    return output.outcome == 2 ? "Saved " + utf8(output.target.filename())
           : output.outcome == 3 ? "The file could not be written" : app.tab == kFilm ? app.studio.message : app.message;
}

// One row, the same in every tab: export, then go to the next step.
void drawActions(App& app) {
    const bool draw = app.tab == kDraw, film = app.tab == kFilm;
    Export& output = film ? app.studio.output : app.output;
    const float full = ImGui::GetContentRegionAvail().x, gap = ImGui::GetStyle().ItemSpacing.x;
    const float width = draw || film ? (full - gap) / 2 : full;  // nothing comes after Listen
    ImGui::BeginDisabled(draw ? app.drawing.image.empty() : film ? app.studio.sonogram.empty()
                         : app.live || !app.video.finished() || !app.video.loaded());
    if (!draw && output.writing()) {
        const float cancel = ImGui::GetFontSize() * 4;
        ImGui::ProgressBar(output.progress(), ImVec2(width - cancel - gap, 0));
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(cancel, 0))) output.writer.request_stop();
    } else if (ImGui::Button(draw ? "Export the image" : film ? "Export the video" : "Export the sound", ImVec2(width, 0))) {
        draw ? app.drawing.save() : film ? app.studio.write() : app.write();
    }
    if (!draw && !film) ImGui::SetItemTooltip("The whole video, forward, at the speed above");
    if (draw) {
        ImGui::SameLine();
        ImGui::BeginDisabled(app.studio.output.writing());
        if (accentButton("Film it  >", ImVec2(width, 0))) {
            app.studio.film(app.drawing.source, app.drawing.bare, true);
            if (app.studio.message.empty()) app.show(kFilm);
            else app.drawing.message = app.studio.message;
        }
        ImGui::EndDisabled();
    }
    if (film) {
        ImGui::SameLine();
        if (accentButton("Listen to it  >", ImVec2(width, 0))) app.listen();
    }
    ImGui::EndDisabled();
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
        const Export& output = i == kFilm ? app.studio.output : app.output;
        if (i != kDraw && output.writing()) label += "   " + std::to_string(int(output.progress() * 100)) + " %";
        label += "###tab" + std::to_string(i);
        if (app.tab == i ? accentButton(label.c_str(), size) : ImGui::Button(label.c_str(), size)) app.show(i);
        ImGui::SetItemTooltip("%s", help[i]);
        if (i < 2) ImGui::SameLine(0, 0);
    }
    ImGui::PopStyleColor();
    ImGui::Dummy({0, 1});
}

} // namespace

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

    // Left: the view, and what moves in it below.
    ImGui::BeginChild("work", ImVec2(width, 0));
    drawTabs(app);
    const bool empty = app.tab == kDraw ? app.drawing.image.empty() : app.tab == kFilm ? app.studio.sonogram.empty() : app.frame.empty();
    const float controls = (app.tab == kFilm ? 2.5f : 2) * ImGui::GetFrameHeightWithSpacing();
    const float strip = app.tab == kFilm ? 0 : ImGui::GetContentRegionAvail().y * 0.25f + gap;
    ImGui::BeginChild("view", ImVec2(0, empty ? 0 : -controls - strip), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    const ImVec2 area = ImGui::GetContentRegionAvail();
    if (empty)
        drawHint(area, app.tab == kDraw ? "Open or drop a sound to draw its sonogram"
                       : app.tab == kFilm ? "Open or drop a sonogram or a sound to film it"
                       : app.live ? "Starting the camera..."
                       : app.name.empty() ? "Open or drop the video of a sonogram to hear it"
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

    // Right: a block for the file and the settings, one for the actions. A message makes the second one taller, its buttons stay.
    ImGui::SameLine();
    ImGui::BeginChild("panel");
    const ImGuiStyle& style = ImGui::GetStyle();
    const std::string text = outcomeText(app);
    const float inner = ImGui::GetContentRegionAvail().x - 2 * style.WindowPadding.x;
    const float message = text.empty() ? 0 : ImGui::CalcTextSize(text.c_str(), nullptr, false, inner).y + style.ItemSpacing.y;
    const float actions = ImGui::GetFrameHeight() + 2 * style.WindowPadding.y + message;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImGui::GetStyleColorVec4(ImGuiCol_PopupBg));
    ImGui::BeginChild("settings", ImVec2(0, -actions - gap), ImGuiChildFlags_AlwaysUseWindowPadding);
    if (app.tab == kDraw) drawDrawingPanel(app);
    if (app.tab == kFilm) drawStudioPanel(app);
    if (app.tab == kListen) drawPanel(app);
    ImGui::EndChild();
    ImGui::SetCursorPosY(ImGui::GetWindowHeight() - actions);
    ImGui::BeginChild("actions", {}, ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
    if (!text.empty()) ImGui::TextWrapped("%s", text.c_str());
    drawActions(app);
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::EndChild();
    ImGui::End();
}
