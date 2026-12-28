#pragma once

#include "synth.h"

#include "miniaudio.h"

#include <atomic>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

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

    void start(ma_uint32 rate);

    // The device runs at the rate of the clip, so that every clip takes the same path. The synthesis needs kSampleRate.
    void play(const float* samples, size_t from, size_t to, ma_uint32 rate);
    static float level(float sample, float volume);  // from the synthesis to the speaker
    std::pair<float, float> progress();  // where the clip is and where it ends, in seconds
};

std::string utf8(const std::filesystem::path& path);

// Asks for a file. Empty if the user cancels.
std::filesystem::path pickFile(const wchar_t* filter);

// In mono. A rate of 0 keeps the rate of the file, and receives it.
std::vector<float> readSound(const std::filesystem::path& path, ma_uint32& rate);
std::vector<float> readSound(const std::filesystem::path& path);

// Writes a WAV file. Returns false when it fails, and then leaves no file.
bool writeSound(const std::filesystem::path& path, const std::vector<float>& sound);

// Next to the source, without overwriting: name_video.mp4, then name_video2.mp4...
std::filesystem::path freeName(const std::filesystem::path& source, const std::string& suffix, const std::string& extension);
