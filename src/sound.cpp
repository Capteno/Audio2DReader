#include "sound.h"

#include <GLFW/glfw3.h>

#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#pragma comment(lib, "comdlg32.lib")

#include <cmath>

void Speaker::start(ma_uint32 rate) {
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
            samples[i] = level(samples[i], self->volume);
            if (self->clip && target > 0 && self->clipAt < self->clipEnd) samples[i] += self->clip[self->clipAt++] * self->volume;
            samples[i] *= self->fade;
        }
    };
    // Without a device, miniaudio falls back to one that plays nothing.
    ready = ma_device_init(nullptr, &config, &device) == MA_SUCCESS && ma_device_start(&device) == MA_SUCCESS &&
            device.pContext->backend != ma_backend_null;
}

void Speaker::play(const float* samples, size_t from, size_t to, ma_uint32 rate) {
    if (rate != device.sampleRate) start(rate);
    std::lock_guard lock(mutex);
    clip = samples;
    clipAt = from;
    clipEnd = to;
}

float Speaker::level(float sample, float volume) {
    return std::tanh(sample * volume / 35);  // 35: usual level of a sonogram
}

std::pair<float, float> Speaker::progress() {
    std::lock_guard lock(mutex);
    return {float(clipAt) / device.sampleRate, float(clipEnd) / device.sampleRate};
}

std::string utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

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

bool writeSound(const std::filesystem::path& path, const std::vector<float>& sound) {
    const ma_encoder_config config = ma_encoder_config_init(ma_encoding_format_wav, ma_format_f32, 1, kSampleRate);
    ma_encoder encoder;
    if (ma_encoder_init_file_w(path.c_str(), &config, &encoder) != MA_SUCCESS) return false;
    ma_uint64 written = 0;
    ma_encoder_write_pcm_frames(&encoder, sound.data(), sound.size(), &written);
    ma_encoder_uninit(&encoder);
    std::error_code error;
    if (written != sound.size()) std::filesystem::remove(path, error);
    return written == sound.size();
}

std::filesystem::path freeName(const std::filesystem::path& source, const std::string& suffix, const std::string& extension) {
    for (int n = 1;; ++n) {
        auto target = source;
        target.replace_filename(source.stem() += suffix + (n == 1 ? "" : std::to_string(n)) + extension);
        std::error_code error;
        if (!std::filesystem::exists(target, error)) return target;
    }
}
