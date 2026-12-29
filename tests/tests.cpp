#include "app.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAILED", what);
    if (!ok) std::exit(1);
}

static const cv::Scalar kWood(40, 95, 185);  // darker than half grey, but not black

// A tilted black sonogram on white paper, with one bright line at `band`.
static cv::Mat paper(const std::vector<cv::Point2f>& corners, int band, bool onTable = false) {
    cv::Mat flat(kMelBands, 400, CV_8UC3, cv::Scalar::all(10)), photo;
    cv::line(flat, {0, band}, {399, band}, cv::Scalar::all(250), 3);
    const std::vector<cv::Point2f> from = {{0, 0}, {399, 0}, {399, 255}, {0, 255}};
    cv::warpPerspective(flat, photo, cv::getPerspectiveTransform(from, corners), {960, 540}, cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar::all(230));
    if (onTable) cv::rectangle(photo, {0, 0, 960, 540}, kWood, 120);
    return photo;
}

static double loudestHz(const std::vector<float>& sound) {
    cv::Mat packed, windowed(1, 8192, CV_32F);
    for (int i = 0; i < 8192; ++i)
        windowed.at<float>(i) = sound[sound.size() - 8192 + i] * float(0.5 - 0.5 * std::cos(2 * CV_PI * i / 8192));
    cv::dft(windowed, packed);
    int best = 1;
    double most = 0;
    for (int k = 1; k < 4096; ++k) {
        const double power = std::hypot(packed.at<float>(2 * k - 1), packed.at<float>(2 * k));
        if (power > most) most = power, best = k;
    }
    return best * double(kSampleRate) / 8192;
}

int main() {
    const std::vector<cv::Point2f> corners = {{210, 120}, {760, 150}, {740, 430}, {200, 400}};
    const int band = 90;
    const Analysis a = analyse(paper(corners, band), {});
    check(a.corners.size() == 4, "the sonogram is found");
    for (int i = 0; i < 4; ++i) check(cv::norm(a.corners[i] - corners[i]) < 1.5, "a corner is in place");
    check(a.cursor > 0 && a.cursor < a.sonogram.cols, "the cursor is on the sonogram");

    cv::Mat large;
    cv::resize(paper(corners, band), large, {}, 2, 2, cv::INTER_CUBIC);
    const Analysis b = analyse(large, {});
    check(b.corners.size() == 4 && cv::norm(b.corners[2] - corners[2] * 2) < 3, "a large frame gives the same corners");
    double brightest;
    cv::Point at;
    cv::minMaxLoc(b.sonogram.col(b.cursor), nullptr, &brightest, nullptr, &at);
    check(std::abs(at.y - band) <= 1, "the line is read at its band");

    const Analysis outside = analyse(paper({{20, 120}, {400, 120}, {400, 400}, {20, 400}}, band), {});
    check(outside.corners.size() == 4 && outside.cursor == -1 && outside.mel.empty(), "no sound beside the sonogram");
    check(outside.centre > outside.sonogram.cols, "the centre is known beside the sonogram");
    check(analyse(cv::Mat(540, 960, CV_8UC3, cv::Scalar::all(230)), {}).mel.empty(), "no sound on blank paper");

    const std::vector<cv::Point2f> small = {{300, 150}, {660, 160}, {650, 390}, {290, 380}};
    const Analysis table = analyse(paper(small, band, true), {});
    check(table.corners.size() == 4, "the sonogram is found on a wooden table");
    for (int i = 0; i < 4; ++i) check(cv::norm(table.corners[i] - small[i]) < 1.5, "a corner is in place");
    cv::Mat noSonogram(540, 960, CV_8UC3, kWood);
    noSonogram(cv::Rect(0, 100, 300, 300)) = cv::Scalar::all(230);
    check(analyse(noSonogram, {}).mel.empty(), "no sound on a table with blank paper");

    // Loud low notes are light grey: all along the top, then here and there with a shadow across the sheet or along the top.
    const std::vector<cv::Point> shadows[] = {{}, {{200, 0}, {600, 0}, {400, 540}, {0, 540}}, {{0, 70}, {960, 70}, {960, 300}, {0, 300}}};
    for (const auto& shadow : shadows) {
        cv::Mat loud = paper({{100, 120}, {860, 120}, {860, 420}, {100, 420}}, band);
        for (int x = 100; x < 860; x += 40) cv::rectangle(loud, {x, 120, shadow.empty() ? 40 : 25, 45}, cv::Scalar::all(170), cv::FILLED);
        if (!shadow.empty()) {
            cv::Mat light(loud.size(), CV_8UC3, cv::Scalar::all(255));
            cv::fillConvexPoly(light, shadow, cv::Scalar::all(180));
            cv::GaussianBlur(light, light, {}, 5);
            cv::multiply(loud, light, loud, 1 / 255.0);
        }
        const Analysis bass = analyse(loud, {});
        check(bass.corners.size() == 4 && std::abs(bass.corners[0].y - 120) < 2 && std::abs(bass.corners[1].y - 120) < 2, "loud low notes are not paper");
    }

    // The frame cuts a tilted sonogram on both sides, and white strokes open a notch in its top right corner.
    const cv::Point2f row(std::cos(0.07f), std::sin(0.07f)), column(-row.y, row.x), middle(480, 270);
    const auto place = [&](float x, float y) { return middle + row * x + column * y; };
    cv::Mat cutFrame = paper({place(-700, -120), place(700, -120), place(700, 120), place(-700, 120)}, band);
    const std::vector<cv::Point> notch = {place(420, -130), place(500, -130), place(500, -95), place(420, -95)};
    cv::fillConvexPoly(cutFrame, notch, cv::Scalar::all(230));
    const Analysis cut = analyse(cutFrame, {});
    check(cut.corners.size() == 4, "a sonogram cut by the frame is found");
    for (int i = 0; i < 4; ++i)
        check(std::abs((cut.corners[i] - middle).dot(column) - (i < 2 ? -120 : 120)) < 1.5, "a notch does not move the corners");
    for (int i = 0; i < 2; ++i) {
        const cv::Point2f side = cut.corners[3 - i] - cut.corners[i];
        check(std::abs(side.dot(row)) < 0.02 * cv::norm(side), "a cut side follows a column");
    }

    // A grey bar under the cursor must stay solid, not be reduced to its edges.
    cv::Mat bar(540, 960, CV_8UC3, cv::Scalar::all(230));
    bar(cv::Rect(280, 170, 400, 200)) = cv::Scalar::all(30);
    bar(cv::Rect(470, 170, 20, 200)) = cv::Scalar::all(100);
    cv::line(bar, {300, 200}, {400, 200}, cv::Scalar::all(220), 4);
    const Analysis solid = analyse(bar, {});
    check(solid.cursor > 0 && cv::countNonZero(solid.sonogram.col(solid.cursor)) == kMelBands, "a grey bar stays solid");
    check(solid.sonogram.at<uchar>(200, solid.cursor / 4) == 0, "the background is black");

    // The same column, read for one second, must be a steady tone at the pitch of its band.
    Synth synth;
    std::vector<float> sound(kSampleRate);
    synth.setTarget(a.mel, 0.03);
    synth.render(sound.data(), kSampleRate);
    const double topMel = 15 + std::log(kSampleRate / 2000.0) * 27 / std::log(6.4);
    const double mel = topMel * (band + 1) / (kMelBands + 1);
    const double expected = mel < 15 ? mel * 200 / 3 : 1000 * std::exp((mel - 15) * std::log(6.4) / 27);
    const double heard = loudestHz(sound);
    std::printf("expected %.0f Hz, heard %.0f Hz\n", expected, heard);
    check(std::abs(heard - expected) < 0.05 * expected, "the pitch is right");

    synth.setTarget({}, 0.03);
    synth.render(sound.data(), kSampleRate);
    check(std::abs(sound.back()) < 1e-6, "silence follows");

    // Sound to image to sound. The long silence must not wash the image out.
    std::vector<float> tone(6 * kSampleRate);
    for (int i = 2 * kSampleRate; i < 4 * kSampleRate; ++i) tone[i] = float(0.5 * std::sin(2 * CV_PI * 700 * i / kSampleRate));
    cv::Mat drawn;
    cv::cvtColor(drawSonogram(tone), drawn, cv::COLOR_GRAY2BGR);
    const Analysis read = analyse(drawn, {});
    check(drawSonogram(tone, 0).size() + cv::Size(120, 120) == drawn.size(), "the margin is a choice");
    check(std::abs(read.sonogram.cols - (6 * kSampleRate / Synth::kHop + 1)) <= 5, "an exported sonogram keeps its length");
    check(cv::countNonZero(read.sonogram.col(read.cursor)) < kMelBands / 4, "a tone stays thin");
    Synth second;
    second.setTarget(read.mel, 0.03);
    second.render(sound.data(), kSampleRate);
    std::printf("expected 700 Hz, heard %.0f Hz\n", loudestHz(sound));
    check(std::abs(loudestHz(sound) - 700) < 20, "an exported sound comes back at its pitch");

    double peak;
    cv::minMaxLoc(drawSonogram(tone, 0), nullptr, &peak);
    check(peak == 255, "the loudest point is white");
    std::vector<float> hiss(2 * kSampleRate);
    cv::theRNG().state = 1;
    for (float& sample : hiss) sample = float(cv::theRNG().gaussian(0.1));
    const cv::Mat dense = drawSonogram(hiss, 0);
    check(cv::mean(dense)[0] > 60 && cv::mean(dense)[0] < 110, "a dense sound is neither black nor white");

    // The virtual phone: a steady scan, no overshoot, and a view that the reader measures back.
    const std::vector<CameraKey> scan = {{0, 0}, {4, 1}};
    check(std::abs(cameraAt(scan, 1).x - 0.25) < 1e-6 && cameraAt(scan, 9).x == 1, "two keys make a steady scan");
    const std::vector<CameraKey> stops = {{0, 0}, {1, 0.8f}, {1.5, 0.8f}, {4, 1}};
    bool ordered = true;
    for (double t = 0; t < 4; t += 0.01) ordered &= cameraAt(stops, t + 0.01).x >= cameraAt(stops, t).x - 1e-6;
    check(ordered && std::abs(cameraAt(stops, 1.2).x - 0.8) < 1e-6, "a pause holds still, without going back");

    cv::Mat strokes(kMelBands, 400, CV_8U, cv::Scalar(10));
    cv::line(strokes, {0, band}, {399, band}, 250, 3);
    const cv::Size hd(1280, 720);
    for (const CameraKey& pose : {CameraKey{0, 0.5f, 0.5f, 0.6f}, CameraKey{0, 0.4f, 0.5f, 0.5f, 10, 20, -15}}) {
        const Analysis seen = analyse(film(strokes, {pose}, 0, hd, {}), {});
        std::vector<cv::Point2f> truth = {{-0.5f, -0.5f}, {399.5f, -0.5f}, {399.5f, 255.5f}, {-0.5f, 255.5f}};
        cv::perspectiveTransform(truth, truth, cameraView(pose, strokes.size(), hd));
        check(seen.corners.size() == 4, "a filmed sonogram is found");
        for (int i = 0; i < 4; ++i) check(cv::norm(seen.corners[i] - truth[i]) < 1.5, "a filmed corner is in place");
        std::printf("the phone points at %.3f, the reader reads %.3f\n", pose.x, (seen.cursor + 0.5) / seen.sonogram.cols);
        check(std::abs((seen.cursor + 0.5) / seen.sonogram.cols - pose.x) < 0.01, "the reader is where the phone points");
    }
    cv::Mat beats(kMelBands, 1200, CV_8U, cv::Scalar(10));
    for (int x = 20; x < beats.cols; x += 30 + x % 50) cv::line(beats, {x, 0}, {x, kMelBands - 1}, 200, 2);
    for (const float tilt : {-15.f, 15.f}) {
        const CameraKey pose{0, 0.5f, 0.5f, 0.75f, 3, tilt, 15};
        const Analysis seen = analyse(film(beats, {pose}, 0, hd, {}), {});
        check(seen.cursor >= 0, "a sonogram cut on both sides is read");
        std::vector<cv::Point2f> column = {seen.cursorTop, seen.cursorBottom};
        cv::perspectiveTransform(column, column, cameraView(pose, beats.size(), hd).inv());
        check(std::abs(column[0].x - column[1].x) < 2, "its strokes stand upright");
    }
    // A stroke that the cursor jumps over between two frames is still played, in both directions.
    cv::Mat click(kMelBands, 1200, CV_8U, cv::Scalar(10));
    for (int x = 7; x < click.cols; x += 23 + x % 41) cv::line(click, {x, 40 + x % 90}, {x, 120 + x % 130}, 160, 2);
    cv::line(click, {600, 0}, {600, kMelBands - 1}, 250, 2);
    const Analysis before = analyse(film(click, {{0, 591.f / 1200}}, 0, hd, {}), {}), after = analyse(film(click, {{0, 609.f / 1200}}, 0, hd, {}), {});
    for (const bool forward : {true, false}) {
        const cv::Mat crossed = columnsBetween(forward ? before : after, forward ? after : before, {});
        check(crossed.cols > 1 && before.mel.at<float>(20) < 1 && after.mel.at<float>(20) < 1, "the motion between two frames is found");
        cv::Point loudest;
        cv::minMaxLoc(crossed.row(20), nullptr, nullptr, nullptr, &loudest);
        check(std::abs(loudest.x - (crossed.cols / 2 - 1)) <= 1, "what lies between two frames is played on time");
        Synth passing;
        std::vector<float> heardIt(kSampleRate / 2);
        passing.setTarget(crossed, 0.2);
        passing.render(heardIt.data(), int(heardIt.size()));
        const auto energy = [&](double from, double to) { return cv::norm(cv::Mat(heardIt).rowRange(int(from * kSampleRate), int(to * kSampleRate))); };
        check(energy(0.08, 0.16) > 2 * energy(0.2, 0.28), "the synthesis goes through every column");
    }
    check(columnsBetween({}, after, {}).cols == 1 && columnsBetween(before, {}, {}).empty(), "without a motion, only the column seen is played");

    for (const float turn : {-7.f, 7.f}) {  // a corner of the frame hides more than half of the top, even over the cursor
        const CameraKey pose{0, turn < 0 ? 0.85f : 0.15f, 0.72f, 0.75f, turn};
        const Analysis seen = analyse(film(beats, {pose}, 0, hd, {}), {});
        check(seen.cursor >= 0 && seen.cursorTop.y < 0, "a sonogram over a corner of the frame is read");
        std::vector<cv::Point2f> column = {seen.cursorTop, seen.cursorBottom};
        cv::perspectiveTransform(column, column, cameraView(pose, beats.size(), hd).inv());
        check(std::abs(column[0].y) < 3 && std::abs(column[1].y - kMelBands) < 3, "its notes keep their pitch");
        check(std::abs(column[0].x - column[1].x) < 2, "its columns do not lean");
        check(seen.mel.at<float>(0) == 0, "what is out of the frame is silent");
    }
    for (const float x : {0.01f, 0.99f}) {
        const Analysis seen = analyse(film(beats, {{0, x, 0.5f, 0.75f, 1}}, 0, hd, {0, 3, 0, 15}), {});
        check(seen.cursor >= 0, "a sonogram with one side near the centre is read");
        const cv::Point2f missing = x < 0.5f ? seen.corners[2] - seen.corners[1] : seen.corners[3] - seen.corners[0];
        const cv::Point2f along = seen.corners[1] - seen.corners[0];
        check(std::abs(missing.dot(along)) < 0.03 * cv::norm(missing) * cv::norm(along), "the other side stays upright");
    }
    for (const auto& [sheet, x] : {std::pair(strokes, 0.2f), std::pair(beats, 0.1f), std::pair(beats, 0.9f)}) {
        const CameraKey pose{0, x, 0.5f, 0.9f, 3, 12, 12};
        const Analysis seen = analyse(film(sheet, {pose}, 0, hd, {}), {});
        check(seen.cursor >= 0, "a sonogram cut on one side is read");
        std::vector<cv::Point2f> column = {seen.cursorTop, seen.cursorBottom};
        cv::perspectiveTransform(column, column, cameraView(pose, sheet.size(), hd).inv());
        check(std::abs(column[0].x - column[1].x) < 2, "its columns do not lean");
    }

    // The paper tells what white is: a faint sound stays faint, even in the shade.
    cv::Mat faint(kMelBands, 900, CV_8U, cv::Scalar(0));
    faint.rowRange(100, 112) = 150;
    for (const float shade : {0.f, 0.5f}) {
        const Analysis seen = analyse(film(faint, {{0, 0.5f, 0.5f, 0.6f}}, 0, hd, {0, 0, 0, 0, shade}), {});
        const double level = cv::mean(seen.sonogram(cv::Rect(300, 104, 300, 4)))[0];
        check(std::abs(level - 146) < 12, "a faint sound stays faint");
    }
    for (const Shape shape : {Shape::Strip, Shape::Disc}) {
        const cv::Mat sheet = shape == Shape::Disc ? drawDisc(faint) : faint;
        const cv::Mat frame = film(sheet, {{0, 0.5f, 0.5f, 0.6f}}, 0, hd, {});
        double paper, loudest;
        cv::minMaxLoc(analyse(frame, {.shape = shape}).sonogram, nullptr, &paper);
        cv::minMaxLoc(analyse(frame, {.shape = shape, .paperWhite = false}).sonogram, nullptr, &loudest);
        check(paper < 175 && loudest > 250, "white is the paper or the loudest point");

        cv::Mat warm;
        cv::multiply(frame, cv::Scalar(0.5, 0.8, 1), warm);
        double tinted;
        cv::minMaxLoc(analyse(warm, {.shape = shape}).sonogram, nullptr, &tinted);
        std::printf("a level of %.0f reads %.0f under a yellow lamp\n", paper, tinted);
        check(std::abs(tinted - paper) < 6, "a yellow lamp does not change the levels");
    }

    // The disc: drawn, filmed at an angle in any position, and read where its needle is.
    cv::Mat scale(kMelBands, 700, CV_8U, cv::Scalar(20));  // one note after the other, going up
    for (int x = 0; x < scale.cols; ++x) cv::line(scale, {x, 40 + x / 100 * 25}, {x, 42 + x / 100 * 25}, 230);
    const cv::Mat record = drawDisc(scale);
    check(isDisc(record) && !isDisc(scale) && discColumns(record) == scale.cols, "a disc is told from a strip, with its length");
    Settings asDisc;
    asDisc.shape = Shape::Disc;
    const auto shoot = [&](float part, float tilt, cv::Size size) {
        return film(record, {{0, 0.5f, 0.52f, 0.85f, -360 * discTurn(part), tilt, -tilt}}, 0, size, {0, 1.5f, 0, 5, 0.2f});
    };
    for (const float part : {0.07f, 0.36f, 0.64f, 0.93f})
        for (const float tilt : {0.f, 14.f}) {
            const Analysis seen = analyse(shoot(part, tilt, tilt ? cv::Size(1920, 1080) : hd), asDisc);
            check(!seen.rim.empty() && std::abs(seen.turn - discTurn(part)) < 0.003, "the needle knows where it is");
            cv::Point note;
            cv::minMaxLoc(seen.sonogram.col(seen.cursor), nullptr, nullptr, nullptr, &note);
            check(std::abs(note.y - (41 + int(part * 7) * 25)) <= 2, "a disc is read at the right band");
        }
    const Analysis start = analyse(shoot(0.01f, 0, hd), asDisc), end = analyse(shoot(0.99f, 0, hd), asDisc);
    float round = 0;
    const cv::Mat around = columnsBetween(end, start, asDisc, &round);
    check(round > 0 && round < 0.06f * kTurnColumns, "a disc goes round through its notch");
    check(cv::countNonZero(around.col(around.cols / 2)) == 0 && cv::sum(around.col(0))[0] > 0, "the notch is silent");
    check(analyse(film(beats, scan, 1, hd, {}), asDisc).rim.empty() && analyse(paper(corners, band), asDisc).rim.empty(), "a strip is not a disc");

    Drawing minute;
    minute.sound.resize(60 * kSampleRate);
    minute.to = 60;
    minute.reshape(Shape::Disc);
    check(minute.to - minute.from == kDiscSeconds / 2, "a long sound is cut to fit on a disc");
    minute.select(10, 60);
    check(minute.from == 10 && minute.to == 10 + kDiscSeconds, "a disc holds no more");

    // The engraving: drawn, filmed at an angle, cut or on a table, and read at the right band.
    const cv::Mat print = drawEngraving(scale);
    check(isEngraving(print) && !isEngraving(scale) && !isEngraving(record) && !isDisc(print), "an engraving is told from the other shapes");
    const Settings asEngraving{.shape = Shape::Engraving};
    for (const float part : {0.07f, 0.36f, 0.64f, 0.93f})
        for (const float tilt : {0.f, 5.f}) {  // this drawing has no strokes to tell a stronger lean when a side is cut
            const cv::Mat frame = film(print, {{0, part, 0.5f, 0.75f, tilt / 3, tilt, -tilt}}, 0, hd, {0, 1.5f, 0, 5, 0.2f});
            const Analysis seen = analyse(frame, asEngraving);
            check(seen.cursor >= 0, "an engraving is found");
            cv::Point note;
            cv::minMaxLoc(seen.sonogram.col(seen.cursor), nullptr, nullptr, nullptr, &note);
            check(std::abs(note.y - (41 + int(part * 7) * 25)) <= 3, "an engraving is read at the right band");
            check(analyse(frame, asDisc).rim.empty(), "an engraving is not a disc");
        }
    cv::Mat desk = film(print, {{0, 0.36f, 0.5f, 0.6f}}, 0, hd, {});
    desk.rowRange(0, 60) = cv::Scalar(40, 70, 110);
    desk.rowRange(hd.height - 60, hd.height) = cv::Scalar(40, 70, 110);
    const Analysis onTable = analyse(desk, asEngraving);
    check(onTable.corners.size() == 4 && std::abs(onTable.corners[0].y - 0.2f * hd.height) < 3, "the table around the sheet is not a line");
    check(analyse(film(beats, scan, 1, hd, {}), asEngraving).sonogram.empty() && analyse(shoot(0.3f, 0, hd), asEngraving).sonogram.empty()
          && analyse(cv::Mat(hd, CV_8UC3, cv::Scalar::all(255)), asEngraving).sonogram.empty(), "nothing else is an engraving");

    // The shape may change in the middle of a video, and a part of a shape is not taken for another one.
    const cv::Mat blank(hd, CV_8UC3, cv::Scalar::all(255)), ring = shoot(0.3f, 0, hd);
    const cv::Mat band1 = film(beats, scan, 1, hd, {}), lines = film(print, {{0, 0.36f, 0.5f, 0.75f}}, 0, hd, {});
    Recogniser recogniser;
    Settings followed;
    const auto shapeAfter = [&](const cv::Mat& image, int times) {
        for (int i = 0; i < times; ++i) recogniser.read(image, followed);
        return followed.shape;
    };
    check(shapeAfter(blank, 5) == Shape::Strip && shapeAfter(ring, 1) == Shape::Disc, "a disc is recognised after blank paper");
    check(shapeAfter(film(record, {{0, 1.1f, 0.5f, 0.85f}}, 0, hd, {}), 20) == Shape::Disc, "half a disc is not a strip");
    check(shapeAfter(band1, 1) == Shape::Strip && shapeAfter(lines, 16) == Shape::Engraving, "a strip can follow, then an engraving");
    check(shapeAfter(film(print, {{0, 0.36f, 0.7f, 1.3f}}, 0, hd, {}), 20) == Shape::Engraving, "an engraving seen from too close is not a strip");
    check(shapeAfter(blank, 1) == Shape::Strip && shapeAfter(band1, 20) == Shape::Strip, "a strip can follow an engraving after blank paper");
    const Analysis asRing = analyse(ring, asDisc), asBand = analyse(band1, {});
    check(columnsBetween(asRing, asBand, {}).cols == 1, "no motion is looked for between two shapes");

    // A phone that flips its picture must not move the needle on the disc.
    const cv::Mat held = shoot(0.36f, 0, hd);
    cv::Mat flipped;
    cv::rotate(held, flipped, cv::ROTATE_90_CLOCKWISE);
    const Analysis straight = analyse(held, asDisc);
    asDisc.needle = cameraFlip(straight.turn, analyse(flipped, asDisc).turn);
    check(asDisc.needle != 0 && std::abs(analyse(flipped, asDisc).centre - straight.centre) < 6, "a flip of the camera is undone");
    check(cameraFlip(0.98f, 0.02f) == 0 && cameraFlip(0.4f, 0.3f) == 0, "turning the disc is not a flip");

    // The hand moves the view by a few pixels, never the same way twice. Blur keeps a line at its band.
    const CameraKey still{0, 0.5f, 0.5f, 0.6f};
    float furthest = 0;
    for (double t = 0; t < 4; t += 0.05) {
        const CameraKey moved = shaken(still, t, strokes.size(), 1);
        furthest = std::max(furthest, std::abs(moved.y - still.y) * still.zoom);
    }
    check(furthest > 0.01 && furthest <= 0.0301, "the shake is visible and bounded");
    check(shaken(still, 1, strokes.size(), 0).x == still.x, "no shake leaves the view alone");
    const Analysis flawed = analyse(film(strokes, {still}, 1.3, hd, {1, 4}), {});
    check(flawed.corners.size() == 4 && flawed.cursor > 0, "a shaken and blurred sonogram is found");
    cv::minMaxLoc(flawed.sonogram.col(flawed.cursor), nullptr, &brightest, nullptr, &at);
    check(std::abs(at.y - band) <= 2, "its line is read at its band");

    // During the exposure, an edge smears over the distance it travels, and only then.
    const std::vector<CameraKey> pan = {{0, 0.2f}, {1, 0.8f}}, rest = {{0, 0.5f}, {1, 0.5f}};
    const auto smear = [&](const std::vector<CameraKey>& keys) {
        cv::Mat row;
        cv::cvtColor(film(strokes, keys, 0.2, hd, {0, 0, 0.033f}).row(420), row, cv::COLOR_BGR2GRAY);
        return cv::countNonZero(row > 20 & row < 245) / 2;  // both edges are in view
    };
    const double travel = 0.6 * 400 * 0.6 * hd.height / kMelBands * 0.033;
    std::printf("the edge travels %.1f px and smears over %d px\n", travel, smear(pan));
    check(std::abs(smear(pan) - travel) <= 2, "a moving edge is smeared");
    check(smear(rest) <= 1, "a still edge stays sharp");

    const auto patch = [&](double time, float noise, float shadow, cv::Point corner) {
        cv::Mat grey;
        cv::cvtColor(film(strokes, rest, time, hd, {0, 0, 0, noise, shadow}), grey, cv::COLOR_BGR2GRAY);
        return grey(cv::Rect(corner, cv::Size(60, 60))).clone();
    };
    const cv::Point lit(0, 0), dark(hd.width - 60, hd.height - 60);
    check(cv::mean(patch(0, 0, 1, lit))[0] > 245 && std::abs(cv::mean(patch(0, 0, 1, dark))[0] - 0.3 * 255) < 8, "a corner is in the shadow");
    cv::Scalar mean, spread;
    cv::meanStdDev(patch(0, 10, 1, dark), mean, spread);
    check(std::abs(spread[0] - 10) < 1, "the grain has the right strength");
    check(cv::norm(patch(0, 10, 1, dark), patch(0, 10, 1, dark)) == 0 && cv::norm(patch(0, 10, 1, dark), patch(0.1, 10, 1, dark)) > 0,
          "the grain changes with time only");

    const auto file = std::filesystem::temp_directory_path() / std::filesystem::path(u8"sillon_\u00e9t\u00e9.mp4");
    std::filesystem::remove(file);
    std::atomic<int> written;
    check(writeVideo(file, strokes, {{0, 0.2f}, {0.5, 0.8f}}, {}, hd, 30, written), "a video is written");
    Video video;
    const auto name = file.u8string();
    video.open({name.begin(), name.end()});
    while (!video.finished()) std::this_thread::yield();
    check(video.loaded() == 16 && std::abs(video.fps() - 30) < 0.1, "it holds every frame");
    const Analysis last = analyse(video.frame(15), {});
    check(std::abs(last.cursor - 0.8 * last.sonogram.cols) < 4, "its last frame shows the last key");
    check(!writeVideo(file, strokes, scan, {}, hd, 30, written), "an existing file is not overwritten");
    std::filesystem::remove(file);

    video.make(16, 30, [&](int i) { return film(strokes, {{0, 0.2f}, {0.5, 0.8f}}, i / 30.0, hd, {}); });
    while (!video.finished()) std::this_thread::yield();
    check(video.loaded() == 16 && std::abs(analyse(video.frame(15), {}).cursor - last.cursor) <= 1, "a video reads the same without a file");

    // A camera faster than its reader: the old images are dropped, and a broken one stops by itself.
    Camera camera;
    std::atomic<int> sent = 0;
    camera.start([&](cv::Mat& image) {
        if (sent == 20) throw std::runtime_error("unplugged");
        image = cv::Mat(720, 1280, CV_8UC3, cv::Scalar::all(++sent));
        return true;
    });
    while (camera.running()) std::this_thread::yield();
    cv::Mat newest;
    Camera::Clock::time_point when;
    check(camera.take(newest, when) && newest.at<cv::Vec3b>(0, 0)[0] == 20 && newest.cols == 960, "only the latest image is read");
    check(!camera.take(newest, when), "and only once");
    for (const auto& name : Camera::names()) std::printf("camera: %s\n", name.c_str());

    Motion hand, slow;
    for (int i = 0; i < 300; ++i) hand.add(1.5f * float(std::sin(i * 0.9)), i / 30.0);
    check(hand.until == 0, "the tremor of a still hand is silent");
    bool steady = true;
    for (int i = 0; i < 300; ++i) {
        slow.add(0.45f, i / 30.0);  // 6 times slower than the sound
        steady &= i < 10 || i / 30.0 < slow.until;
    }
    check(steady && slow.until < 300 / 30.0 + 0.4, "a slow scan is heard without a break, then stops");

    // Low notes held all along are as light as paper, and must not be cut like a margin.
    std::vector<float> bass(3 * kSampleRate);
    for (size_t i = 0; i < bass.size(); ++i) bass[i] = float(0.5 * std::sin(2 * CV_PI * 55 * i / kSampleRate) + 0.3 * std::sin(2 * CV_PI * 440 * i / kSampleRate));

    // An export goes on while the other tabs are used, and filming something else waits for its end.
    glfwInit();
    {
        App app;
        app.tab = kFilm;
        app.studio.film("bass.wav", drawSonogram(bass, 0), false);
        check(app.studio.sonogram.rows == kMelBands, "a drawn sonogram is filmed whole");
        const auto saved = std::filesystem::temp_directory_path() / "sillon_bass.png";
        cv::imwrite(saved.string(), drawSonogram(bass));
        app.studio.open(saved);
        check(app.studio.sonogram.rows == kMelBands, "and so is an exported one, without its margin");
        std::filesystem::remove(saved);
        app.studio.film(file, strokes, false);
        app.studio.write();
        const auto target = app.studio.output.target;
        app.listen();
        check(app.tab == kListen && app.studio.output.writing(), "listening does not stop the export");
        app.show(kDraw);
        app.studio.film("other.png", beats, false);
        check(app.studio.output.writing() && !app.studio.message.empty() && app.studio.source == file, "filming again waits for the export");
        while (app.studio.output.writing()) std::this_thread::yield();
        check(app.studio.output.outcome == 2 && std::filesystem::exists(target), "the export is saved");
        app.studio.film("other.png", beats, false);
        check(app.studio.message.empty() && app.studio.sonogram.cols == beats.cols, "then something else can be filmed");
        std::filesystem::remove(target);

        while (!app.video.finished()) std::this_thread::yield();
        app.settings.shape = Shape::Engraving;
        app.restart(file, "again");
        app.update(0);
        check(app.settings.shape == Shape::Strip && app.analysis.cursor >= 0, "a new video does not keep the shape of the last one");
        app.pause();
        app.write();
        const auto wav = app.output.target;
        app.open("other.mp4");
        check(app.output.writing() && !app.message.empty() && app.source == file, "opening a video waits for the export of the sound");
        while (app.output.writing()) std::this_thread::yield();
        const auto heardSound = readSound(wav);
        check(app.output.outcome == 2 && std::abs(double(heardSound.size()) / kSampleRate - app.video.loaded() / app.video.fps() - 0.2) < 0.01,
              "the exported sound lasts as long as the video");
        const std::vector<float> steady(heardSound.begin(), heardSound.end() - kSampleRate / 2);
        check(std::abs(loudestHz(steady) - expected) < 0.05 * expected, "it has the right pitch");
        std::filesystem::remove(wav);
    }
    glfwTerminate();
}
