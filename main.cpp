#include <opencv2/opencv.hpp>
#include <windows.h>
#include <commdlg.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <array>
#include <string>

// ── View modes ────────────────────────────────────────────────────────────────

enum class ViewMode { Original = 0, Gray, Eroded1, Threshold, Eroded2, Edges, Warped, COUNT };

static const std::array<std::string, 8> kViewLabels = {
    "1 - Original",
    "2 - Gris (Gray)",
    "3 - Eroded 1",
    "4 - Threshold",
    "5 - Eroded 2",
    "6 - Edges",
    "7 - Warped"
};

// ── Feature overlays ──────────────────────────────────────────────────────────

struct FeatureFlags {
    bool corners  = false;
    bool approx   = true;
    bool contours = false;
};

static const std::array<std::string, 3> kFeatureLabels = {
    "Q - Corners",
    "S - Approx",
    "D - Contours",
};

// ── Player state ──────────────────────────────────────────────────────────────

struct VideoPlayer {
    cv::VideoCapture  cap;
    const std::string windowName = "Video Reader";
    int          sliderPos   = 0;
    int          totalFrames = 0;
    bool         seeking     = false;
    bool         paused      = false;
    ViewMode     view        = ViewMode::Original;
    FeatureFlags features;
};

// ── Processing pipeline ───────────────────────────────────────────────────────

struct Pipeline {
    cv::Mat orignal;
    cv::Mat gray;
    cv::Mat eroded1;
    cv::Mat thresh;
    cv::Mat eroded2;
    cv::Mat edges;
    cv::Mat warped;
    std::vector<cv::Point> approx;
    std::vector<cv::Point> corners;
    std::vector<cv::Point> polys;
    std::vector<std::vector<cv::Point>> contours;
};

std::vector<cv::Point> orderCorners(std::vector<cv::Point> pts) {
    if (pts.size() != 4) return pts;
    std::sort(pts.begin(), pts.end(), [](const cv::Point& a, const cv::Point& b) {
        return a.y < b.y;
    });
    if (pts[0].x > pts[1].x) std::swap(pts[0], pts[1]);
    if (pts[2].x > pts[3].x) std::swap(pts[2], pts[3]);
    return { pts[0], pts[1], pts[3], pts[2] }; // TL, TR, BR, BL
}

cv::Mat warpToRect(const cv::Mat& src, const std::vector<cv::Point>& corners) {
    if (corners.size() != 4) return {};
    std::vector<cv::Point2f> srcPts(corners.begin(), corners.end());
    double w1 = cv::norm(srcPts[1] - srcPts[0]); // haut
    double w2 = cv::norm(srcPts[2] - srcPts[3]); // bas
    double h1 = cv::norm(srcPts[3] - srcPts[0]); // gauche
    double h2 = cv::norm(srcPts[2] - srcPts[1]); // droite
    int outW = static_cast<int>(max(w1, w2));
    int outH = static_cast<int>(max(h1, h2));
    if (outW <= 0 || outH <= 0) return {};
    std::vector<cv::Point2f> dstPts = {
        {0.f, 0.f}, {(float)outW, 0.f}, {(float)outW, (float)outH}, {0.f, (float)outH}
    };
    cv::Mat H = cv::getPerspectiveTransform(srcPts, dstPts);
    cv::Mat warped;
    cv::warpPerspective(src, warped, H, {outW, outH});
    return warped;
}

Pipeline processFrame(const cv::Mat& frame) {
    Pipeline p;

    constexpr int padding = 40; // pixels à ajouter
    cv::copyMakeBorder(
        frame,
        p.orignal,
        padding, padding, padding, padding,
        cv::BORDER_CONSTANT,
        cv::Scalar(255, 255, 255)
    );

    cv::Mat kernel3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::Mat kernel5 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));

    cv::cvtColor(p.orignal, p.gray, cv::COLOR_BGR2GRAY);
    //cv::erode(p.gray, p.eroded1, kernel3, cv::Point(-1, -1), 20);
    cv::morphologyEx(p.gray, p.eroded1, cv::MORPH_OPEN, kernel3, cv::Point(-1, -1), 20);
    cv::threshold(p.eroded1, p.thresh, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    //cv::erode(p.thresh, p.eroded2, kernel3, cv::Point(-1, -1), 7);
    cv::morphologyEx(p.thresh, p.eroded2, cv::MORPH_OPEN, kernel3, cv::Point(-1, -1), 20);
    cv::Canny(p.eroded2, p.edges, 50, 150);

    cv::findContours(p.edges, p.contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::sort(p.contours.begin(), p.contours.end(), [](const auto& a, const auto& b) {
        return cv::contourArea(a) > cv::contourArea(b);
    });

    double minArea = frame.cols * frame.rows * 0.02;
    for (const auto& contour : p.contours) {
        cv::approxPolyDP(contour, p.approx, 0.02 * cv::arcLength(contour, true), true);
        if (p.approx.size() == 4 && cv::isContourConvex(p.approx) && cv::contourArea(p.approx) > minArea) {
            /*for (const auto& pt : p.approx)
                p.corners.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y));
            p.corners = orderCorners(p.corners);
            return p;*/
        }
    }

    cv::goodFeaturesToTrack(p.eroded2, p.corners, 4, 0.01, 30);
    if (p.corners.size() > 4) p.corners.resize(4);
    if (p.corners.size() == 4) {
        p.corners = orderCorners(p.corners);
        p.warped  = warpToRect(p.orignal, p.corners);
    }

    return p;
}

// ── Rendering ─────────────────────────────────────────────────────────────────

void drawQuad(cv::Mat& dst, const std::vector<cv::Point>& corners) {
    if (corners.size() != 4) return;
    for (int i = 0; i < 4; ++i)
        cv::line(dst, corners[i], corners[(i + 1) % 4],
                 cv::Scalar(0, 220, 0), 2, cv::LINE_AA);
    for (const auto& pt : corners) {
        cv::circle(dst, pt, 7, cv::Scalar(0, 60, 255), cv::FILLED);
        cv::circle(dst, pt, 7, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}

void drawContour(cv::Mat& dst, const std::vector<cv::Point>& contour, const cv::Scalar& color) {
    // size() - 1 underflowed on an empty contour (no quad found) → out-of-bounds crash
    for (size_t i = 0; i + 1 < contour.size(); ++i) {
        cv::line(dst, contour[i], contour[i + 1], color, 2, cv::LINE_AA);
    }
}

void drawContours(cv::Mat& dst, const std::vector<std::vector<cv::Point>>& contours) {
    for (int c = 0; c < static_cast<int>(contours.size()); ++c) {
        const cv::Scalar color((c * 47) % 256, (c * 113) % 256, (c * 199) % 256);
        const auto& contour = contours[c];
        drawContour(dst, contour, color);
    }
}

cv::Mat buildSidebar(int height, ViewMode current, const FeatureFlags& features) {
    constexpr int W     = 200;
    constexpr int padX  = 12;
    constexpr int lineH = 22;
    const cv::Scalar bg(30, 30, 30);

    cv::Mat panel(height, W, CV_8UC3, bg);

    // ── View modes ────────────────────────────────────────────────────────────
    const int nv = static_cast<int>(ViewMode::COUNT);
    cv::putText(panel, "VIEW", { padX, 20 },
                cv::FONT_HERSHEY_SIMPLEX, 0.40, cv::Scalar(90, 90, 90), 1, cv::LINE_AA);
    for (int i = 0; i < nv; ++i) {
        bool           active = (i == static_cast<int>(current));
        cv::Scalar     c      = active ? cv::Scalar(0, 230, 255) : cv::Scalar(160, 160, 160);
        if (active)
            cv::rectangle(panel, { 4, 26 + i * lineH }, { W - 4, 26 + i * lineH + lineH - 2 },
                          cv::Scalar(50, 50, 50), cv::FILLED);
        cv::putText(panel, kViewLabels[i], { padX, 26 + i * lineH + 14 },
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv::LINE_AA);
    }

    // ── Feature toggles ───────────────────────────────────────────────────────
    const int featY = 26 + nv * lineH + 16;
    cv::line(panel, { padX, featY - 8 }, { W - padX, featY - 8 },
             cv::Scalar(60, 60, 60), 1);
    cv::putText(panel, "FEATURES", { padX, featY },
                cv::FONT_HERSHEY_SIMPLEX, 0.40, cv::Scalar(90, 90, 90), 1, cv::LINE_AA);

    const std::array<bool, 3> states = { features.corners, features.approx, features.contours };
    const std::array<cv::Scalar, 3> onColors = {
        cv::Scalar(50, 200, 255),
        cv::Scalar(80,  80, 255),
        cv::Scalar(50, 220,  80),
    };
    const int nf = static_cast<int>(kFeatureLabels.size());
    for (int i = 0; i < nf; ++i) {
        bool on = states[i];
        cv::Scalar dot = on ? onColors[i] : cv::Scalar(60, 60, 60);
        cv::Scalar txt = on ? onColors[i] : cv::Scalar(100, 100, 100);
        int y = featY + 18 + i * lineH;
        cv::circle(panel, { padX + 4, y - 4 }, 4, dot, cv::FILLED);
        cv::putText(panel, kFeatureLabels[i], { padX + 14, y },
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, txt, 1, cv::LINE_AA);
    }

    // ── Controls hint ─────────────────────────────────────────────────────────
    cv::putText(panel, "Space  pause",     { padX, height - 46 },
                cv::FONT_HERSHEY_SIMPLEX, 0.36, cv::Scalar(80, 80, 80), 1, cv::LINE_AA);
    cv::putText(panel, "Esc    quit",      { padX, height - 30 },
                cv::FONT_HERSHEY_SIMPLEX, 0.36, cv::Scalar(80, 80, 80), 1, cv::LINE_AA);
    cv::putText(panel, "1-7    view mode", { padX, height - 14 },
                cv::FONT_HERSHEY_SIMPLEX, 0.36, cv::Scalar(80, 80, 80), 1, cv::LINE_AA);

    return panel;
}

cv::Mat buildDisplay(const Pipeline& p, ViewMode view, const FeatureFlags& features) {
    cv::Mat mono;
    switch (view) {
        case ViewMode::Original:    mono = p.orignal;   break;
        case ViewMode::Gray:        mono = p.gray;       break;
        case ViewMode::Eroded1:     mono = p.eroded1;    break;
        case ViewMode::Threshold:   mono = p.thresh;     break;
        case ViewMode::Eroded2:     mono = p.eroded2;    break;
        case ViewMode::Edges:       mono = p.edges;      break;
        case ViewMode::Warped:      mono = p.warped;     break;
        default: break;
    }

    cv::Mat display;
    if (view == ViewMode::Original || view == ViewMode::Warped) {
        if (mono.empty()) mono = p.orignal; // fallback si pas de coins détectés
        display = mono.clone();
    } else {
        cv::cvtColor(mono, display, cv::COLOR_GRAY2BGR);
    }

    if (features.contours) drawContours(display, p.contours);
    if (features.approx)   drawContour(display, p.approx, cv::Scalar(50, 50, 255));
    if (features.corners)  drawQuad(display, p.corners);

    cv::Mat sidebar = buildSidebar(display.rows, view, features);
    cv::Mat result;
    cv::hconcat(display, sidebar, result);
    return result;
}

// ── File dialog ───────────────────────────────────────────────────────────────

std::string pickVideoFile() {
    char path[MAX_PATH] = {};
    OPENFILENAMEA ofn   = {};
    ofn.lStructSize     = sizeof(ofn);
    ofn.lpstrFilter     = "Videos\0*.mp4;*.mov;*.avi;*.mkv;*.wmv;*.m4v\0Tous\0*.*\0";
    ofn.lpstrFile       = path;
    ofn.nMaxFile        = MAX_PATH;
    ofn.lpstrTitle      = "Selectionner une video";
    ofn.Flags           = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    return GetOpenFileNameA(&ofn) ? std::string(path) : "";
}

// ── Trackbar callback ─────────────────────────────────────────────────────────

void onTrackbar(int pos, void* data) {
    auto* player = static_cast<VideoPlayer*>(data);
    player->cap.set(cv::CAP_PROP_POS_FRAMES, pos);
    player->seeking = true;
}

// ── Entry point ───────────────────────────────────────────────────────────────

int main() {
    std::string videoPath = pickVideoFile();
    if (videoPath.empty()) return 0;

    VideoPlayer player;
    player.cap.open(videoPath);
    if (!player.cap.isOpened()) {
        MessageBoxA(nullptr, ("Impossible d'ouvrir :\n" + videoPath).c_str(),
                    "Erreur", MB_OK | MB_ICONERROR);
        return 1;
    }

    player.totalFrames = static_cast<int>(player.cap.get(cv::CAP_PROP_FRAME_COUNT));
    double fps = player.cap.get(cv::CAP_PROP_FPS);
    int delay  = (fps > 0) ? static_cast<int>(1000.0 / fps) : 33;

    cv::namedWindow(player.windowName, cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Frame", player.windowName, &player.sliderPos,
                       max(1, player.totalFrames - 1), onTrackbar, &player);

    cv::Mat  frame;
    Pipeline pipeline;

    while (true) {
        if (!player.paused || player.seeking) {
            player.seeking = false;

            if (!player.cap.read(frame)) {
                player.cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                player.sliderPos = 0;
                cv::setTrackbarPos("Frame", player.windowName, 0);
                continue;
            }

            int pos = static_cast<int>(player.cap.get(cv::CAP_PROP_POS_FRAMES)) - 1;
            player.sliderPos = pos;
            cv::setTrackbarPos("Frame", player.windowName, pos);

            pipeline = processFrame(frame);
        }

        if (!frame.empty()) {
            cv::Mat display = buildDisplay(pipeline, player.view, player.features);
            cv::imshow(player.windowName, display);
            cv::imshow("Test Reader", pipeline.eroded2);
        }

        int key    = cv::waitKey(player.paused ? 30 : delay);
        int keyLow = key & 0xFF;
        if (keyLow == 27)                           break;
        if (keyLow == ' ')                          player.paused = !player.paused;
        if (keyLow >= '1' && keyLow <= '7')         player.view = static_cast<ViewMode>(keyLow - '1');
        if (keyLow == 'q' || keyLow == 'Q')         player.features.corners  = !player.features.corners;
        if (keyLow == 's' || keyLow == 'S')         player.features.approx   = !player.features.approx;
        if (keyLow == 'd' || keyLow == 'D')         player.features.contours = !player.features.contours;

        using Clock = std::chrono::steady_clock;
        static bool  prevLeft   = false, prevRight = false;
        static auto  holdStart  = Clock::now();
        static auto  lastRepeat = Clock::now();

        bool leftDown  = (GetAsyncKeyState(VK_LEFT)  & 0x8000) != 0;
        bool rightDown = (GetAsyncKeyState(VK_RIGHT) & 0x8000) != 0;
        int  delta     = leftDown ? -1 : 1;
        auto now       = Clock::now();

        bool doStep = false;
        if ((leftDown && !prevLeft) || (rightDown && !prevRight)) {
            doStep     = true;           // front montant → step immédiat
            holdStart  = now;
            lastRepeat = now;
        } else if (leftDown || rightDown) {
            auto heldMs   = std::chrono::duration_cast<std::chrono::milliseconds>(now - holdStart).count();
            auto repeatMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastRepeat).count();
            if (heldMs > 400 && repeatMs > 80) {   // délai initial 400ms, répétition toutes les 80ms
                doStep     = true;
                lastRepeat = now;
            }
        }

        if (doStep) {
            player.paused  = true;
            int newPos     = std::clamp(player.sliderPos + delta, 0, player.totalFrames - 1);
            player.cap.set(cv::CAP_PROP_POS_FRAMES, newPos);
            cv::setTrackbarPos("Frame", player.windowName, newPos);
            player.seeking = true;
        }
        prevLeft  = leftDown;
        prevRight = rightDown;
    }

    player.cap.release();
    cv::destroyAllWindows();
    return 0;
}
