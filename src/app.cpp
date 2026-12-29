#include "app.h"

#include "imgui.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cctype>
#include <chrono>
#include <fstream>
#include <iterator>

// The sonogram without its white margin.
static cv::Mat withoutMargin(const cv::Mat& image) { return image(cv::boundingRect(image < 128)); }

void Texture::upload(const cv::Mat& image) {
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

void Drawing::open(const std::filesystem::path& path) {
    auto loaded = readSound(path);
    if (loaded.empty()) {
        message = "This sound cannot be read";
        return;
    }
    source = path;
    sound = std::move(loaded);
    originalRate = 0;
    original = readSound(path, originalRate);
    show(overview, drawSonogram(sound, 0));
    from = 0;
    to = duration();
    reshape(shape);
    draw();
    playhead = 0;
}

void Drawing::draw() {
    bare = drawSonogram({sound.begin() + sample(from), sound.begin() + sample(to)}, 0);
    if (shape == Shape::Disc) bare = drawDisc(bare);
    if (shape == Shape::Engraving) bare = drawEngraving(bare);
    refresh = false;
    addMargin();
}

void Drawing::addMargin() {
    const int size = border();
    cv::copyMakeBorder(bare, image, size, size, size, size, cv::BORDER_CONSTANT, 255);
    // Shrunk by the graphics card, the lines of an engraving would make false patterns.
    cv::Mat shown = image;
    const double scale = std::min(1800.0 / image.cols, 800.0 / image.rows);
    if (shape == Shape::Engraving && scale < 1) cv::resize(image, shown, {}, scale, scale, cv::INTER_AREA);
    show(preview, shown);
    message.clear();
}

void Drawing::select(float start, float end) {
    from = std::clamp(start, 0.f, duration() - shortest());
    to = std::clamp(end, from + shortest(), std::min(duration(), from + longest()));
    refresh = true;
}

void Drawing::reshape(Shape next) {
    shape = next;
    refresh = true;
    if (to - from > longest()) select(from, from + kDiscSeconds / 2);  // half as long reads better
}

void Drawing::show(Texture& texture, const cv::Mat& image) {
    cv::Mat narrow = image;
    if (image.cols > 4096) cv::resize(image, narrow, {4096, std::min(image.rows, 4096)}, 0, 0, cv::INTER_AREA);
    texture.upload(narrow);
}

void Drawing::save() {
    const auto target = freeName(source, shape == Shape::Disc ? "_disc" : shape == Shape::Engraving ? "_engraving" : "_sonogram", ".png");
    std::vector<uchar> png;
    cv::imencode(".png", image, png);
    std::ofstream file(target, std::ios::binary);  // cv::imwrite does not take accents in paths
    file.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
    file.close();
    message = (file ? "Saved " : "Cannot write ") + utf8(target.filename());
}

void Export::start(const std::filesystem::path& path, int count, std::function<bool(std::stop_token)> write) {
    target = path;
    outcome = 1;
    written = 0;
    total = count;
    writer = std::jthread([this, write](std::stop_token stop) {
        bool ok = false;
        try {
            ok = write(stop);
        } catch (const std::exception&) {
            // Not enough memory.
        }
        outcome = ok ? 2 : stop.stop_requested() ? 0 : 3;
    });
}

int Studio::keyAt(double when) const {
    for (size_t i = 0; i < keys.size(); ++i)
        if (std::abs(keys[i].time - when) < 0.5 / 60) return int(i);
    return -1;
}

int Studio::addKey() {
    if (const int found = keyAt(time); found >= 0) return found;
    const auto next = std::find_if(keys.begin(), keys.end(), [&](auto& key) { return key.time > time; });
    return int(keys.insert(next, cameraAt(keys, time)) - keys.begin());
}

double Studio::tempo() const {
    const double from = std::max(0.0, time - 0.02), to = std::min(duration(), time + 0.02);
    const CameraKey a = cameraAt(keys, from), b = cameraAt(keys, to);
    const float part = shape == Shape::Disc ? (a.rotation - b.rotation) / 360 / (discTurn(1) - discTurn(0)) : b.x - a.x;
    return part / (to - from) * length;
}

void Studio::stretchTo(double wanted) {
    const double stretch = wanted / duration();
    for (auto& key : keys) key.time *= stretch;
    time *= stretch;
    refresh = true;
}

void Studio::update(double elapsed) {
    if (playing) {
        time += elapsed;
        if (time >= duration()) time = duration(), playing = false;
        refresh = true;
    }
    if (!refresh || sonogram.empty()) return;
    preview.upload(::film(sonogram, keys, time, frame(), flaws));
    refresh = false;
}

void Studio::open(const std::filesystem::path& path) {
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

void Studio::film(const std::filesystem::path& path, const cv::Mat& image, bool keepMotion) {
    cv::Mat trimmed = withoutMargin(image);
    const bool engraved = isEngraving(trimmed);
    // Finer than any frame shows, it would only film slower.
    if (engraved && trimmed.rows > 2 * kMelBands)
        cv::resize(trimmed, trimmed, {cvRound(trimmed.cols * 2.0 * kMelBands / trimmed.rows), 2 * kMelBands}, 0, 0, cv::INTER_AREA);
    message = output.writing() ? "Wait for the end of the export"
            : trimmed.cols < 8 || trimmed.rows < 8 ? "No sonogram in this image"
            : trimmed.cols > 32000 ? "This sonogram is too long"  // limit of cv::warpPerspective
            : "";
    if (!message.empty()) return;
    const double tempo = sonogram.empty() ? 1 : length / duration();
    const Shape next = engraved ? Shape::Engraving : isDisc(trimmed) ? Shape::Disc : Shape::Strip;
    keepMotion &= path == source && next == shape;
    source = path;
    shape = next;
    sonogram = trimmed.clone();
    double columns = double(trimmed.cols) / trimmed.rows * kMelBands;
    if (shape == Shape::Disc) {
        columns = discColumns(trimmed);
        // Finer than any frame shows, it would only film slower.
        if (trimmed.cols > 2000) cv::resize(trimmed, sonogram, {2000, 2000}, 0, 0, cv::INTER_AREA);
    }
    length = columns * Synth::kHop / kSampleRate;
    output.outcome = 0;
    if (!keepMotion) {
        const double end = std::max(0.1, length);
        if (shape == Shape::Disc) keys = {{0, 0.5f, 0.5f, 0.88f, -360 * discTurn(0)}, {end, 0.5f, 0.5f, 0.88f, -360 * discTurn(1)}};
        else keys = {{0, 0}, {end, 1}};
        time = 0;
    } else {
        stretchTo(std::max(0.1 * keys.size(), length / tempo));
    }
    playing = false;
    refresh = true;
}

void Studio::write() {
    const auto path = freeName(source, "_video", ".mp4");
    output.start(path, frames(), [this, path, image = sonogram, motion = keys, flaws = flaws, area = frame(), rate = fps()](std::stop_token stop) {
        return writeVideo(path, image, motion, flaws, area, rate, output.written, stop);
    });
}

void App::pause() {
    direction = 0;
    soundUntil = 0;
    sounding = false;
    speaker.synth.setTarget({}, 0.05);
    drawing.playing = false;
    speaker.play(nullptr, 0, 0, kSampleRate);
}

void App::playSound(float from, float to) {
    drawing.playing = true;
    drawing.playhead = from;
    const auto& sound = drawing.playOriginal ? drawing.original : drawing.sound;
    const ma_uint32 rate = drawing.playOriginal ? drawing.originalRate : kSampleRate;
    const auto at = [&](float time) { return std::min(sound.size(), size_t(double(time) * rate + 0.5)); };
    speaker.play(sound.data(), at(from), at(to), rate);
}

void App::seekSound(float time) {
    const float end = speaker.progress().second;
    if (drawing.playing) playSound(time, time < end ? end : drawing.duration());
    else drawing.playhead = time;
}

void App::toggleSound() {
    if (drawing.playing) pause();
    else playSound(drawing.playhead < drawing.duration() - 0.01f ? drawing.playhead : 0, drawing.duration());
}

void App::updateDrawing() {
    if (drawing.playing) {
        const auto [at, end] = speaker.progress();
        drawing.playhead = at;
        drawing.playing = at < end;
    }
    if (drawing.refresh && !ImGui::IsAnyMouseDown()) drawing.draw();
}

void App::show(int next) {
    if (next == tab) return;
    pause();
    closeCamera();
    studio.playing = false;
    tab = next;
}

void App::openAny(const std::filesystem::path& path) {
    pause();
    std::string extension = utf8(path.extension());
    for (char& c : extension) c = char(std::tolower(static_cast<unsigned char>(c)));
    const auto is = [&](auto... known) { return ((extension == known) || ...); };
    const bool sound = is(".wav", ".mp3", ".flac"), image = is(".png", ".jpg", ".jpeg", ".bmp");
    show(image || (sound && tab == kFilm) ? kFilm : sound ? kDraw : kListen);
    if (tab == kDraw) drawing.open(path);
    if (tab == kFilm) studio.open(path);
    if (tab == kListen) open(path);
}

void App::open(const std::filesystem::path& path) {
    if (busy()) return;
    video.open(utf8(path));
    restart(path, utf8(path.filename()));
}

void App::listen() {
    show(kListen);
    if (busy()) return;
    video.make(studio.frames(), studio.fps(), [image = studio.sonogram, keys = studio.keys, area = studio.frame(), fps = studio.fps(),
                                               flaws = studio.flaws](int i) { return film(image, keys, double(i) / fps, area, flaws); });
    restart(studio.source, utf8(studio.source.filename()) + ", filmed");
}

bool App::busy() {
    message = output.writing() ? "Wait for the end of the export" : "";
    return output.writing();
}

void App::write() {
    const auto path = freeName(source, "_sound", ".wav");
    const int count = video.loaded();
    output.start(path, count, [this, path, count, settings = settings, rate = video.fps() * speed](std::stop_token stop) {
        std::vector<cv::Mat> columns(count);
        cv::parallel_for_({0, count}, [&](const cv::Range& range) {
            Analysis before;
            if (range.start) before = analyse(video.frame(range.start - 1), settings);
            for (int i = range.start; i < range.end && !stop.stop_requested(); ++i, ++output.written) {
                Analysis now = analyse(video.frame(i), settings);
                columns[i] = columnsBetween(before, now, settings);
                before = std::move(now);
            }
        }, count / 16.0);  // each part reads one more frame, so not too many parts
        if (stop.stop_requested()) return false;
        Synth synth;
        std::vector<float> sound;
        const auto play = [&](const cv::Mat& column, double seconds, double until) {
            const size_t size = sound.size();
            sound.resize(size_t(until * kSampleRate));
            synth.setTarget(column, seconds);
            synth.render(sound.data() + size, int(sound.size() - size));
        };
        for (int i = 0; i < count; ++i) play(columns[i], 1 / rate, (i + 1) / rate);
        play({}, 0.05, count / rate + 0.2);  // the last note fades
        for (float& sample : sound) sample = Speaker::level(sample, 0.7f);
        return writeSound(path, sound);
    });
}

void Motion::add(float travel, double now) {
    position += travel;
    if (std::abs(position - anchor) < 4) return;
    anchor = position;
    until = now + 0.4;
}

void App::watch(const std::string& title) {
    pause();
    live = true;
    cameraName = title;
    message.clear();
    if (!output.writing()) output.outcome = 0;
    motion = {};
    settings.needle = 0;
    turnSeen = -1;
    direction = 1;
    frame = {};
    analysis = {};
}

void App::closeCamera() {
    if (!live) return;
    pause();
    camera.stop();
    live = false;
    shown = -1;  // back to the video
    frame = {};
    analysis = {};
}

void App::updateLive() {
    cv::Mat next, columns;
    const auto before = taken;
    const bool changed = camera.take(next, taken);
    const double now = glfwGetTime();
    if (changed) {
        interval += 0.2 * (std::clamp(std::chrono::duration<double>(taken - before).count(), 0.01, 0.1) - interval);
        float travel = 0;
        columns = look(next, &travel);
        motion.add(settings.shape == Shape::Disc ? travel / 2 : travel, now);  // a disc has finer columns
    } else if (!camera.running()) {
        closeCamera();
        message = "This camera gives no image. Another program may be using it";
        return;
    }
    const bool sound = direction && now < motion.until;
    if (sound && changed) {
        speaker.synth.setTarget(columns, interval);
        delayMs = std::chrono::duration<double, std::milli>(Camera::Clock::now() - taken).count();
    }
    if (!sound && sounding) speaker.synth.setTarget({}, 0.05);
    sounding = sound;
}

cv::Mat App::look(const cv::Mat& next, float* travel) {
    frame = next;
    refresh = false;
    Analysis now = analyse(frame, settings);
    if (live && !now.rim.empty()) {
        const double when = glfwGetTime();
        const float flip = when - turnSeen < 1 ? cameraFlip(turn, now.turn) : 0;
        turn = now.turn;
        turnSeen = when;
        if (flip != 0) {
            settings.needle += flip;
            now = analyse(frame, settings);
        }
    }
    const cv::Mat columns = columnsBetween(analysis, now, settings, travel);
    now.timing.end("Columns in between");
    analysis = std::move(now);
    image.upload(view == kThreshold ? analysis.threshold : view == kClosed ? analysis.closed : frame);
    if (!analysis.sonogram.empty()) sonogram.upload(analysis.sonogram);
    analysis.timing.end("Display");

    const auto& steps = analysis.timing.steps;
    const bool same = std::equal(steps.begin(), steps.end(), costs.begin(), costs.end(), [](auto& a, auto& b) { return a.first == b.first; });
    if (!same) costs = steps;
    for (size_t i = 0; i < steps.size(); ++i) costs[i].second += 0.1 * (steps[i].second - costs[i].second);
    return columns;
}

void App::restart(const std::filesystem::path& path, const std::string& title) {
    pause();
    closeCamera();
    source = path;
    name = title;
    output.outcome = 0;
    waiting = false;
    settings.needle = 0;
    position = 0;
    direction = 1;
    shown = -1;
    frame = {};
    analysis = {};
}

void App::seek(double target) {
    if (live) return;
    position = std::clamp(target, 0.0, std::max(0.0, video.loaded() - 1.0));
    soundUntil = glfwGetTime() + 0.1;
}

void App::step(int frames) {
    if (live) return;
    direction = 0;
    seek(std::floor(position) + frames);
}

void App::play(int newDirection) {
    if (live) {
        if (newDirection > 0) direction = !direction;
        return;
    }
    const int last = video.loaded() - 1;
    if (newDirection > 0 && video.finished() && position >= last) position = 0;
    if (newDirection < 0 && position <= 0) position = last;
    direction = direction == newDirection ? 0 : newDirection;
}

void App::update(double elapsed) {
    if (live) return updateLive();
    const int loaded = video.loaded();
    if (!loaded) return;
    // Runs dry when frames come slower than they play: silent until one second is ready.
    if (video.finished() || direction <= 0 || loaded - 1 > position + video.fps()) waiting = false;
    else if (position >= loaded - 1) waiting = true;
    if (!waiting) position += elapsed * video.fps() * speed * direction;
    if (position < 0 || (position > loaded - 1 && video.finished())) direction = 0;
    position = std::clamp(position, 0.0, loaded - 1.0);

    const int index = int(position);
    const bool moved = index != shown, changed = moved || refresh;
    const int steps = std::clamp(std::abs(index - shown), 1, 4);  // fast playback skips frames
    cv::Mat columns = analysis.mel;
    if (shown < 0) {  // a new video: only a disc or an engraving is found as one
        settings.shape = Shape::Strip;
        for (const Shape shape : {Shape::Disc, Shape::Engraving}) {
            Settings other = settings;
            other.shape = shape;
            if (analyse(video.frame(index), other).sonogram.empty()) continue;
            settings.shape = shape;
            break;
        }
    }
    if (changed) {
        columns = look(moved ? video.frame(index) : frame);
        shown = index;
    }

    const bool sound = (direction != 0 && !waiting) || glfwGetTime() < soundUntil;
    if (sound && (changed || !sounding))
        speaker.synth.setTarget(columns, direction ? steps / (video.fps() * speed) : 1 / video.fps());
    if (!sound && sounding) speaker.synth.setTarget({}, 0.05);
    sounding = sound;
}
