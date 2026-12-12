#include "whisper.h"
#include <string>
#include <cstring>

extern "C" {

__declspec(dllexport)
whisper_context* bridge_init(const char* model_path) {
    whisper_context_params params = whisper_context_default_params();
    params.use_gpu = false;
    return whisper_init_from_file_with_params(model_path, params);
}

__declspec(dllexport)
int bridge_transcribe(
    whisper_context* ctx,
    const float* samples,
    int n_samples,
    char* output,
    int output_size,
    int n_threads
) {
    if (!ctx || !samples || n_samples <= 0 || !output || output_size <= 0 || n_threads <= 0)
        return -1;

    whisper_full_params params =
        whisper_full_default_params(WHISPER_SAMPLING_GREEDY);

    params.n_threads = n_threads;
    params.language = "ca";
    params.translate = false;
    params.audio_ctx = 0;
    params.no_context = true;
    params.print_realtime = false;
    params.print_progress = false;

    int result = whisper_full(ctx, params, samples, n_samples);

    if (result != 0)
        return -2;

    std::string text;
    int n_segments = whisper_full_n_segments(ctx);

    for (int i = 0; i < n_segments; ++i) {
        text += whisper_full_get_segment_text(ctx, i);
    }

    if (text.size() >= static_cast<size_t>(output_size))
        return -3;

    std::memcpy(output, text.c_str(), text.size() + 1);

    return 0;
}

__declspec(dllexport)
void bridge_free(whisper_context* ctx) {
    if (ctx != nullptr)
        whisper_free(ctx);
}

}


