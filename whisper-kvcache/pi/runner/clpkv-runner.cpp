// CLP-KV runner: single-window greedy decoding on the pinned whisper.cpp low-level API.
//
// The CLP-KV cross-attention cache is switched on by environment variables read in pi/src/graph.h:
//   CLPKV_PLAN=<file.kvp>  CLPKV_PLAN_SHA256=<sha256 of that file>  [CLPKV_READER=mac|tbl]
// Without CLPKV_PLAN the program runs unmodified whisper.cpp cross attention.
//
//   clpkv-runner --free MODEL PCM_LIST POLICY.i32 THREADS TRACE.jsonl
//                [--metrics FILE] [--single-steps FILE] [--logits FILE] [--numa-node N] [--audio-ctx N]
// PCM_LIST holds one path per line to raw little-endian float32, 16 kHz mono PCM (at most 30 s each).
// THREADS must equal the number of CPUs in the process affinity (use taskset) and be at most 4.
// With --single-steps FILE the per-node CLP-KV clocks are written to FILE.cross.
// --audio-ctx N encodes only the first N encoder positions (20 ms each; 0 = the model's 1500), like whisper.cpp's
// audio_ctx; the cross-attention cache then holds N frames. Audio beyond N x 20 ms is cut (with a warning).
//
// A second mode (MODEL INPUT.f32 ... OUT.f32) replays a fixed token prefix and writes the logits.
#include "whisper.h"
#include <array>
#include <algorithm>
#include <limits>
#include <utility>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __linux__
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifndef CLPKV_BUILD_HOST
#define CLPKV_BUILD_HOST "unknown"
#endif
#ifndef CLPKV_GGML_NATIVE
#define CLPKV_GGML_NATIVE "unknown"
#endif

static void log_startup_isa() {
    static constexpr const char * compiled =
#if defined(__x86_64__)
        " x86_64"
#elif defined(__aarch64__)
        " aarch64"
#endif
#if defined(__SSE2__)
        " sse2"
#endif
#if defined(__AVX__)
        " avx"
#endif
#if defined(__AVX2__)
        " avx2"
#endif
#if defined(__FMA__)
        " fma"
#endif
#if defined(__F16C__)
        " f16c"
#endif
#if defined(__AVX512F__)
        " avx512f"
#endif
#if defined(__AVX512BW__)
        " avx512bw"
#endif
#if defined(__AVX512VNNI__)
        " avx512_vnni"
#endif
#if defined(__ARM_NEON)
        " neon"
#endif
        "";
    std::clog << "compile ISA: build_host=" CLPKV_BUILD_HOST " GGML_NATIVE=" CLPKV_GGML_NATIVE
              << " runner_tu=" << (compiled[0] ? compiled + 1 : "unspecified") << '\n';
#ifdef __linux__
    const auto logical_cpu = std::to_string(sched_getcpu());
    std::ifstream info("/proc/cpuinfo");
    std::string line, processor, first;
    while (std::getline(info, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const auto value = line.find_first_not_of(" \t", colon + 1);
        if (value == std::string::npos) continue;
        auto key = line.substr(0, colon);
        key.erase(key.find_last_not_of(" \t") + 1);
        if (key == "processor") {
            processor = line.substr(value);
        } else if (key == "flags" || key == "Features") {
            if (first.empty()) first = line.substr(value);
            if (processor == logical_cpu) {
                std::clog << "runtime ISA: cpu=" << logical_cpu << " flags=" << line.substr(value) << '\n';
                return;
            }
        }
    }
    if (!first.empty()) {
        std::clog << "runtime ISA: first_cpu_flags=" << first << '\n';
        return;
    }
#endif
    std::clog << "runtime ISA: unavailable\n";
}

template <typename T>
std::vector<T> read_array(const char * path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error(std::string("cannot read ") + path);
    }
    const std::streamoff nbytes = file.tellg();
    if (nbytes <= 0 || nbytes % sizeof(T) != 0 || nbytes > 128 * 1024 * 1024) {
        throw std::runtime_error(std::string("invalid input size: ") + path);
    }
    std::vector<T> data(static_cast<size_t>(nbytes) / sizeof(T));
    file.seekg(0);
    file.read(reinterpret_cast<char *>(data.data()), nbytes);
    if (!file) {
        throw std::runtime_error(std::string("short read: ") + path);
    }
    return data;
}


static std::vector<int> cpu_affinity() {
#ifdef __linux__
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        throw std::runtime_error("could not read runner CPU affinity");
    }
    std::vector<int> result;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &mask)) result.push_back(cpu);
    }
    return result;
#else
    throw std::runtime_error("runner timing requires Linux CPU affinity reporting");
#endif
}

static size_t self_peak_rss_kib() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.compare(0, 6, "VmHWM:") == 0) {
            return std::stoull(line.substr(6));
        }
    }
    throw std::runtime_error("could not read runner VmHWM");
}

struct decode_step {
    int offset;
    int tokens;
    double seconds;
};

using whisper_model = std::unique_ptr<whisper_context, decltype(&whisper_free)>;
using clock_type = std::chrono::steady_clock;
static constexpr int pcm_limit = 30 * WHISPER_SAMPLE_RATE;

static double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

static whisper_context * open_model(const char *path, whisper_context_params params, bool no_state) {
    return no_state ? whisper_init_from_file_with_params_no_state(path,params) : whisper_init_from_file_with_params(path,params);
}

static whisper_model load_model(const char * path, int64_t positions = 0, int batch = 0) {
    auto params = whisper_context_default_params();
    params.use_gpu = false;
    params.flash_attn = true;
    whisper_model ctx(open_model(path,params,false), whisper_free);
    if (!ctx) throw std::runtime_error("model load failed");
    std::cout << "ggml system info: " << whisper_print_system_info() << '\n';
    return ctx;
}


static const float * decode_last(whisper_context * ctx, const whisper_token * input,
                                 int count, int offset, int threads, int vocab, int * rc = nullptr) {
    const int status = whisper_decode(ctx, input, count, offset, threads);
    if (rc) *rc = status;
    if (status != 0) return nullptr;
    return whisper_get_logits(ctx) + size_t(count - 1) * vocab;
}

static void write_logits(std::ofstream & out, const float * row, int vocab) {
    out.write(reinterpret_cast<const char *>(row), sizeof(float) * size_t(vocab));
    if (!out) throw std::runtime_error("logits write failed");
}

struct greedy_policy {
    int vocab, eot, cap;
    std::vector<whisper_token> prompt;
    std::vector<int32_t> mask;
};

static greedy_policy read_policy(const std::vector<int32_t> & data, whisper_context * ctx) {
    if (data.size() < 4) throw std::runtime_error("incomplete greedy policy header");
    const int vocab = data[0], eot = data[1], cap = data[2], prefix = data[3];
    if (vocab != whisper_n_vocab(ctx) || eot != whisper_token_eot(ctx) || cap < 1 || cap > 200
            || prefix < 1 || int64_t(prefix) + cap - 1 > whisper_n_text_ctx(ctx)
            || data.size() != 4 + size_t(prefix) + size_t(vocab)) {
        throw std::runtime_error("greedy policy does not match the model context");
    }
    greedy_policy policy{vocab, eot, cap, {data.begin() + 4, data.begin() + 4 + prefix},
                         {data.begin() + 4 + prefix, data.end()}};
    for (const auto id : policy.prompt) {
        if (id < 0 || id >= vocab) throw std::runtime_error("invalid prompt token");
    }
    for (const auto flags : policy.mask) {
        if (flags < 0 || flags > 3) throw std::runtime_error("invalid greedy mask flags");
    }
    return policy;
}

struct greedy_trace {
    const char * status = "ok";
    double frontend_s = 0.0, encode_s = 0.0, decode_s = 0.0;
    int calls = 0;
    bool hit_cap = false;
    std::vector<whisper_token> tokens;
};

extern "C" void pi_clock_begin(void);
extern "C" int64_t pi_clock_end(int*);
extern "C" int64_t pi_key_tail_ns(void);
extern int64_t pi_prepare_us;
extern int64_t pi_cross_frames, pi_cross_bytes;   // set by every encode: positions and resident cross cache bytes
struct pi_clock_row {int tokens,nodes;int64_t us,prepare,key_ns;};
static std::vector<pi_clock_row> pi_clock_rows;
static greedy_trace decode_utterance(whisper_context * ctx, const std::vector<float> & samples,
                                     const greedy_policy & policy, int threads, std::ofstream * logits,
                                     std::vector<double> * single_steps) {
    greedy_trace result;
    const auto frontend_start = clock_type::now();
    const int mel_rc = whisper_pcm_to_mel(ctx, samples.data(), int(samples.size()), threads);
    result.frontend_s = elapsed(frontend_start);
    if (mel_rc != 0) {
        result.status = "pcm_to_mel_failed";
        return result;
    }
    const auto encode_start = clock_type::now();
    pi_clock_begin();
    const int encode_rc = whisper_encode(ctx, 0, threads);
    result.encode_s = elapsed(encode_start);
    {int nodes=0;auto us=pi_clock_end(&nodes);pi_clock_rows.push_back({0,nodes,us,pi_prepare_us});}
    if (encode_rc != 0) {
        result.status = "encode_failed";
        return result;
    }

    const auto decode_start = clock_type::now();
    const auto * input = policy.prompt.data();
    int offset = 0, count = int(policy.prompt.size());
    for (int step = 0; step < policy.cap; ++step) {
        ++result.calls;
        const auto step_start = single_steps && step > 0 ? clock_type::now() : clock_type::time_point{};
        pi_clock_begin();
        const auto * row = decode_last(ctx, input, count, offset, threads, policy.vocab);
        if (!row) {
            result.status = "decode_failed";
            break;
        }
        if (single_steps && step > 0) single_steps->push_back(elapsed(step_start));
        {int nodes=0;auto us=pi_clock_end(&nodes);pi_clock_rows.push_back({count,nodes,us,0,pi_key_tail_ns()});}
        if (logits) write_logits(*logits, row, policy.vocab);
        int best = -1;
        bool finite = true;
        const int flag = step == 0 ? 3 : 1;
        for (int id = 0; id < policy.vocab; ++id) {
            if (!std::isfinite(row[id])) {
                finite = false;
                break;
            }
            if (!(policy.mask[id] & flag) && (best < 0 || row[id] > row[best])) best = id;
        }
        if (!finite || best < 0) {
            result.status = finite ? "no_candidate" : "non_finite_logits";
            break;
        }
        result.tokens.push_back(best);
        if (best == policy.eot) break;
        offset += count;
        count = 1;
        input = &result.tokens.back();
    }
    result.decode_s = elapsed(decode_start);
    result.hit_cap = int(result.tokens.size()) == policy.cap && result.tokens.back() != policy.eot;
    return result;
}

static void bind_free_memory(int node) {
#ifdef __linux__
    constexpr unsigned bits = 8 * sizeof(unsigned long);
    if (node < 0 || unsigned(node) >= bits) throw std::runtime_error("invalid NUMA node");
    unsigned long mask = 1UL << node;
    if (syscall(SYS_set_mempolicy, MPOL_BIND, &mask, bits) != 0) {
        throw std::runtime_error("runner could not bind NUMA memory: " + std::string(std::strerror(errno)));
    }
    int mode = 0;
    unsigned long actual = 0;
    if (syscall(SYS_get_mempolicy, &mode, &actual, bits, nullptr, 0) != 0 || mode != MPOL_BIND || actual != mask) {
        throw std::runtime_error("runner NUMA memory policy does not match the requested node");
    }
#else
    (void) node;
    throw std::runtime_error("NUMA memory binding requires Linux");
#endif
}

static int parse_audio_ctx(const std::string & text) {
    size_t used = 0;
    int n = -1;
    try {
        n = std::stoi(text, &used);
    } catch (const std::exception &) {
    }
    if (used != text.size() || n < 0) {
        throw std::runtime_error("--audio-ctx must be 0 (model default) or a positive number of encoder positions, got "
                                 + text);
    }
    return n;
}

static int run_free(int argc, char ** argv) {
    if (argc < 7 || argc % 2 == 0) {
        throw std::runtime_error("usage: clpkv-runner --free MODEL PCM_LIST POLICY.i32 THREADS TRACE.jsonl "
                                 "[--logits FILE] [--metrics FILE] [--single-steps FILE] [--numa-node N] [--audio-ctx N]");
    }
    const char * logits_path = nullptr;
    const char * metrics_path = nullptr;
    const char * steps_path = nullptr;
    int numa_node = -1;
    int audio_ctx = -1;
    for (int i = 7; i < argc; i += 2) {
        const std::string option = argv[i];
        if (option == "--logits" && !logits_path) logits_path = argv[i + 1];
        else if (option == "--metrics" && !metrics_path) metrics_path = argv[i + 1];
        else if (option == "--single-steps" && !steps_path) steps_path = argv[i + 1];
        else if (option == "--audio-ctx" && audio_ctx == -1) audio_ctx = parse_audio_ctx(argv[i + 1]);
        else if (option == "--numa-node" && numa_node == -1) {
            numa_node = std::stoi(argv[i + 1]);
            bind_free_memory(numa_node);
        } else throw std::runtime_error("unexpected free decode option " + option);
    }
    const bool dump = logits_path != nullptr;
    const int threads = std::stoi(argv[5]);
    const auto affinity = cpu_affinity();
    // The CLP-KV node clocks record ggml workers 0-3 only.
    if (threads < 1 || threads > 4) throw std::runtime_error("THREADS must be between 1 and 4");
    if (int(affinity.size()) != threads) {
        throw std::runtime_error("runner CPU affinity count differs from THREADS (run under taskset -c with THREADS CPUs)");
    }
    std::ifstream list(argv[3]);
    if (!list) throw std::runtime_error("could not open PCM list");
    std::ofstream trace(argv[6]);
    if (!trace) throw std::runtime_error("could not open greedy trace");
    trace << std::setprecision(12);
    std::ofstream logits;
    if (dump) {
        logits.open(logits_path, std::ios::binary);
        if (!logits) throw std::runtime_error("could not open greedy logits output");
    }
    const auto policy_data = read_array<int32_t>(argv[4]);
    if (policy_data.size() < 4) throw std::runtime_error("incomplete greedy policy header");
    const int64_t positions = int64_t(policy_data[3]) + policy_data[2] - 1;
    const auto ctx = load_model(argv[2], positions, policy_data[3]);
    const auto policy = read_policy(policy_data, ctx.get());
    // Called even for the default (0): it allocates the CLP-KV cache once, for the frames actually encoded.
    if (whisper_set_audio_ctx(ctx.get(), audio_ctx < 0 ? 0 : audio_ctx) != 0) {
        throw std::runtime_error("--audio-ctx " + std::to_string(audio_ctx) + " is out of range 1.."
                                 + std::to_string(whisper_n_audio_ctx(ctx.get())) + " (0 = model default)");
    }
    const int frames = audio_ctx > 0 ? audio_ctx : whisper_n_audio_ctx(ctx.get());
    const size_t covered = size_t(frames) * (WHISPER_SAMPLE_RATE / 50);   // one encoder position = 20 ms
    std::vector<double> single_steps;
    size_t index = 0;
    for (std::string path; std::getline(list, path); ++index) {
        if (dump && index > 0) throw std::runtime_error("greedy logits dump takes one PCM");
        const auto start = clock_type::now();
        const auto samples = read_array<float>(path.c_str());
        if (samples.size() > pcm_limit) throw std::runtime_error("PCM exceeds one Whisper window");
        if (samples.size() > covered) {
            std::cerr << "warning: " << path << " is " << double(samples.size()) / WHISPER_SAMPLE_RATE
                      << " s long; --audio-ctx " << frames << " encodes only the first "
                      << double(covered) / WHISPER_SAMPLE_RATE << " s, the rest is cut\n";
        }
        const auto row = decode_utterance(ctx.get(), samples, policy, threads, dump ? &logits : nullptr,
                                          steps_path ? &single_steps : nullptr);
        if (index == 0) {
            std::clog << "audio_ctx=" << pi_cross_frames << " cross_cache_bytes=" << pi_cross_bytes << '\n';
        }
        trace << "{\"index\":" << index << ",\"status\":\"" << row.status << "\",\"decoder_calls\":" << row.calls
              << ",\"hit_cap\":" << (row.hit_cap ? "true" : "false")
              << ",\"audio_ctx\":" << pi_cross_frames << ",\"cross_cache_bytes\":" << pi_cross_bytes
              << ",\"frontend_s\":" << row.frontend_s << ",\"encode_s\":" << row.encode_s
              << ",\"decode_s\":" << row.decode_s << ",\"wall_s\":" << elapsed(start) << ",\"tokens\":[";
        for (size_t i = 0; i < row.tokens.size(); ++i) trace << (i ? "," : "") << row.tokens[i];
        trace << "]}\n" << std::flush;
        if (!trace) throw std::runtime_error("greedy trace write failed");
    }
    if (index == 0 || !list.eof()) throw std::runtime_error("empty or unreadable PCM list");
    if (cpu_affinity() != affinity) throw std::runtime_error("runner CPU affinity changed during inference");
    if (metrics_path) {
        std::ofstream metrics(metrics_path);
        metrics << "{\"threads\":" << threads << ",\"cpu_affinity\":[";
        for (size_t i = 0; i < affinity.size(); ++i) metrics << (i ? "," : "") << affinity[i];
        metrics << "],\"peak_rss_kib\":" << self_peak_rss_kib() << ",\"peak_rss_method\":\"runner VmHWM\""
                << ",\"numa_node\":" << numa_node << ",\"sentences\":" << index << ",\"audio_ctx\":" << frames
                << ",\"cross_cache_bytes\":" << pi_cross_bytes << "}\n";
        if (!metrics) throw std::runtime_error("could not write greedy process metrics");
    }
    if (steps_path) {
        std::ofstream timing(std::string(steps_path)+".cross");
        for(const auto &c:pi_clock_rows)timing<<c.tokens<<' '<<c.nodes<<' '<<c.us<<' '<<c.prepare<<' '<<c.key_ns<<'\n';
        if(!timing)throw std::runtime_error("failed writing cache clocks");
        std::ofstream steps(steps_path);
        steps << std::setprecision(12);
        for (double seconds : single_steps) steps << seconds << '\n';
        if (!steps) throw std::runtime_error("could not write greedy single-step timings");
    }
    whisper_print_timings(ctx.get());
    return 0;
}


int main(int argc, char ** argv) {
    log_startup_isa();
    if (argc > 1 && std::string(argv[1]) == "--free") {
        try {
            return run_free(argc, argv);
        } catch (const std::exception & error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    const bool timed = argc == 10 && std::string(argv[8]) == "--metrics";
    if (argc != 8 && !timed) {
        std::cerr << "usage: clpkv-runner --free MODEL PCM_LIST POLICY.i32 THREADS TRACE.jsonl [options]\n"
                     "       clpkv-runner MODEL INPUT.f32 (MEL_BINS|--pcm) TARGET.i32 PROMPT_LENGTH THREADS OUT.f32 [--metrics FILE]\n";
        return 2;
    }

    try {
        const auto audio = read_array<float>(argv[2]);
        const bool pcm = std::string(argv[3]) == "--pcm";
        const int mel_bins = pcm ? 0 : std::stoi(argv[3]);
        const auto target = read_array<whisper_token>(argv[4]);
        const int prefix = std::stoi(argv[5]);
        const int threads = std::stoi(argv[6]);
        if ((pcm ? audio.size() > pcm_limit : mel_bins <= 0 || audio.size() % mel_bins != 0) || prefix < 1
                || size_t(prefix) >= target.size() || threads < 1 || threads > 12) {
            throw std::runtime_error("invalid mel/prompt dimensions or thread count");
        }
        const auto affinity = timed ? cpu_affinity() : std::vector<int>{};
        if (timed && int(affinity.size()) != threads) {
            throw std::runtime_error("runner CPU affinity count differs from THREADS");
        }
        const auto ctx = load_model(argv[1], int64_t(target.size()) - 1, prefix);
        if (timed && cpu_affinity() != affinity) {
            throw std::runtime_error("runner CPU affinity changed during model load");
        }
        const int vocab = whisper_n_vocab(ctx.get());
        if (target.size() > size_t(whisper_n_text_ctx(ctx.get()))) {
            throw std::runtime_error("target exceeds model context");
        }
        for (const auto id : target) {
            if (id < 0 || id >= vocab) {
                throw std::runtime_error("target contains an invalid token ID");
            }
        }
        const int mel_rc = pcm ? whisper_pcm_to_mel(ctx.get(), audio.data(), int(audio.size()), threads)
            : whisper_set_mel(ctx.get(), audio.data(), int(audio.size() / mel_bins), mel_bins);
        if (mel_rc != 0 || whisper_encode(ctx.get(), 0, threads) != 0) {
            throw std::runtime_error("encoder failed");
        }
        std::ofstream out(argv[7], std::ios::binary);
        if (!out) {
            throw std::runtime_error("could not open logits output");
        }
        int offset = 0;
        int count = prefix;
        std::vector<decode_step> steps;
        int single_calls = 0, batched_tokens = 0, prompt_tokens = 0;
        double previous_ms = 0.0;
        // The feed is target[:-1]. The terminal token is predicted but never fed.
        while (size_t(offset + count) < target.size()) {
            int rc = 0;
            const auto * row = decode_last(ctx.get(), target.data() + offset, count, offset, threads, vocab, &rc);
            if (!row) {
                throw std::runtime_error("decoder failed");
            }
            if (timed) {
                if (count == 1) ++single_calls;
                else if (count < 16) batched_tokens += count;
                else prompt_tokens += count;
                // whisper_get_timings exposes cumulative averages; recover the
                // interval of this API call from the two cumulative totals.
                const std::unique_ptr<whisper_timings> t(whisper_get_timings(ctx.get()));
                const double ms = double(t->decode_ms) * single_calls + double(t->batchd_ms) * batched_tokens
                                + double(t->prompt_ms) * prompt_tokens;
                steps.push_back({offset, count, (ms - previous_ms) / 1000.0});
                previous_ms = ms;
            }
            write_logits(out, row, vocab);
            offset += count;
            count = 1;
        }
        std::cout << "logit rows=" << target.size() - prefix << " vocab=" << vocab << '\n';
        if (timed) {
            if (cpu_affinity() != affinity) throw std::runtime_error("runner CPU affinity changed during inference");
            whisper_print_timings(ctx.get()); // Includes the engine's model-load timer.
            const std::unique_ptr<whisper_timings> t(whisper_get_timings(ctx.get()));
            std::ofstream metrics(argv[9]);
            metrics << std::setprecision(12) << "{\"threads\":" << threads << ",\"cpu_affinity\":[";
            for (size_t i = 0; i < affinity.size(); ++i) metrics << (i ? "," : "") << affinity[i];
            metrics << "],\"peak_rss_kib\":" << self_peak_rss_kib() << ",\"peak_rss_method\":\"runner VmHWM\""
                    << ",\"encode_s\":" << double(t->encode_ms) / 1000.0 << ",\"decode_s\":" << previous_ms / 1000.0
                    << ",\"decode_steps\":[";
            for (size_t i = 0; i < steps.size(); ++i) {
                const auto & step = steps[i];
                metrics << (i ? "," : "") << "{\"offset\":" << step.offset << ",\"tokens\":" << step.tokens
                        << ",\"seconds\":" << step.seconds << "}";
            }
            metrics << "]";
            metrics << "}\n";
            if (!metrics) throw std::runtime_error("could not write runner metrics");
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
