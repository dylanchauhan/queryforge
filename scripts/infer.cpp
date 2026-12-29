// Persistent, single-request llama.cpp worker. Byte-counted UTF-8 input/output.
#include "llama.h"
#include <iostream>
#include <vector>
#include <string>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    auto vocab = llama_model_get_vocab(model);
    auto settings = llama_context_default_params();
    settings.n_ctx = 1280;
    settings.n_batch = 1024;
    settings.n_threads = settings.n_threads_batch = 4;
    auto ctx = llama_init_from_model(model, settings);
    if (!ctx) return 3;
    auto sampler = llama_sampler_init_greedy();
    std::cout << "ready" << std::endl;
    int length, limit;
    while (std::cin >> length >> limit) {
        if (length < 0 || length > 1000000 || limit < 0 || limit > 256) return 4;
        std::cin.get();
        std::string input(length, ' ');
        if (!std::cin.read(input.data(), length)) return 5;
        std::vector<llama_token> tokens(length + 8);
        int n = llama_tokenize(vocab, input.data(), length, tokens.data(), tokens.size(), false, true);
        if (n <= 0) return 6;
        if (!limit || n > 1024) {
            std::cout << n << " 0 0" << std::endl;
            continue;
        }
        llama_kv_cache_clear(ctx);
        llama_sampler_reset(sampler);
        auto batch = llama_batch_get_one(tokens.data(), n);
        std::vector<llama_token> output;
        output.reserve(limit);
        for (int i = 0; i < limit; ++i) {
            if (llama_decode(ctx, batch)) return 7;
            auto next = llama_sampler_sample(sampler, ctx, -1);
            if (llama_vocab_is_eog(vocab, next)) break;
            output.push_back(next);
            batch = llama_batch_get_one(&output.back(), 1);
        }
        std::vector<char> text(65536);
        int bytes = output.empty() ? 0 : llama_detokenize(vocab, output.data(), output.size(),
                                                       text.data(), text.size(), true, false);
        if (bytes < 0) return 8;
        std::cout << n << " " << output.size() << " " << bytes << "\n";
        std::cout.write(text.data(), bytes).flush();
    }
    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
