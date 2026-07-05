/* terminal_chat.cpp – Minimal llama.cpp terminal app with /load and /chat commands
// Compile (adjust paths if needed):
   g++ -std=c++11 -O2 -o terminal_chat main.cpp \
       -I./llama.cpp/include \
       -I./llama.cpp/ggml/include \
       ./llama.cpp/build/src/libllama.a \
       ./llama.cpp/build/ggml/src/libggml.a \
       ./llama.cpp/build/ggml/src/libggml-cpu.a \
       ./llama.cpp/build/ggml/src/libggml-base.a \
       -fopenmp -lpthread -ldl -lm -lstdc++
*/   

#include "llama.h"
#include <iostream>
#include <string>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <algorithm>

// Global model and context
static llama_model* g_model = nullptr;
static llama_context* g_ctx = nullptr;
static const llama_vocab* g_vocab = nullptr;

// Helper: trim leading/trailing spaces
static std::string trim(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\n\r");
    return s.substr(start, end - start + 1);
}

// ------------------------------------------------------------------
// Load a model and create a context
// ------------------------------------------------------------------
bool load_model(const std::string& model_path) {
    // Unload any previous model
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    g_vocab = nullptr;

    // Load model
    llama_model_params model_params = llama_model_default_params();
    g_model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!g_model) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return false;
    }
    g_vocab = llama_model_get_vocab(g_model);

    // Create context
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 2048;
    ctx_params.n_batch = 512;
    // Adjust threads as desired
    // ctx_params.n_threads = 4;
    g_ctx = llama_init_from_model(g_model, ctx_params);
    if (!g_ctx) {
        std::cerr << "Failed to create context\n";
        llama_model_free(g_model);
        g_model = nullptr;
        g_vocab = nullptr;
        return false;
    }
    std::cout << "Model loaded successfully.\n";
    return true;
}

// ------------------------------------------------------------------
// Generate a response for a given prompt (multiline)
// ------------------------------------------------------------------
std::string generate_response(const std::string& prompt) {
    if (!g_ctx || !g_vocab) {
        return "No model loaded. Use /load first.";
    }

    // Tokenize prompt (add BOS)
    std::vector<llama_token> tokens(prompt.size() + 2);
    int n_tokens = llama_tokenize(g_vocab, prompt.c_str(), prompt.size(),
                                  tokens.data(), tokens.size(), true, false);
    tokens.resize(n_tokens);

    // Decode prompt in one batch
    llama_batch batch = llama_batch_get_one(tokens.data(), n_tokens);
    if (llama_decode(g_ctx, batch) != 0) {
        return "Error processing prompt.";
    }

    // Generate tokens (greedy) with a max length
    const int max_tokens = 256;
    std::string response;
    const int n_vocab = llama_vocab_n_tokens(g_vocab);

    for (int i = 0; i < max_tokens; ++i) {
        float* logits = llama_get_logits_ith(g_ctx, -1);
        // Greedy
        llama_token next_id = 0;
        float max_logit = logits[0];
        for (int j = 1; j < n_vocab; ++j) {
            if (logits[j] > max_logit) {
                max_logit = logits[j];
                next_id = j;
            }
        }

        // Stop if EOS
        if (llama_vocab_is_eog(g_vocab, next_id)) break;

        // Convert token to piece
        char buf[128];
        int len = llama_token_to_piece(g_vocab, next_id, buf, sizeof(buf), 0, true);
        if (len < 0) {
            break;
        }
        std::string piece(buf, len);
        response += piece;
        std::cout << piece << std::flush;  // stream in real-time

        // Decode the next token
        llama_batch next_batch = llama_batch_get_one(&next_id, 1);
        if (llama_decode(g_ctx, next_batch) != 0) {
            break;
        }
    }
    std::cout << "\n";  // end response line
    return response;
}

// ------------------------------------------------------------------
// Main terminal loop
// ------------------------------------------------------------------
int main() {
    // Initialize backend
    llama_backend_init();

    std::string input;
    bool in_chat = false;
    std::string prompt_buffer;

    std::cout << "Terminal Chat with llama.cpp\n";
    std::cout << "Commands:\n";
    std::cout << "  /load <model.gguf>   - load a model\n";
    std::cout << "  /load                - prompt for model path\n";
    std::cout << "  /chat                - enter chat mode (multi-line). End lines with /0 to send.\n";
    std::cout << "  /exit                - quit the program\n";
    std::cout << "  (any other text outside chat is ignored)\n\n";

    while (true) {
        if (!in_chat) {
            std::cout << "> ";
        } else {
            // In chat mode, we don't show prompt to allow multiline
        }

        std::getline(std::cin, input);
        if (!std::cin) break;  // EOF

        if (input.empty()) continue;

        // Handle /exit first
        if (input == "/exit") {
            break;
        }

        // Handle /load command
        if (input.rfind("/load", 0) == 0) {
            std::string rest = input.substr(5); // skip "/load"
            rest = trim(rest);
            std::string model_path;
            if (rest.empty()) {
                std::cout << "Enter model path: ";
                std::getline(std::cin, model_path);
                if (!std::cin) break;
            } else {
                model_path = rest;
            }
            if (!load_model(model_path)) {
                std::cout << "Load failed.\n";
            }
            in_chat = false;  // exit chat if we were in it
            continue;
        }

        // Handle /chat command
        if (input == "/chat") {
            if (!g_model) {
                std::cout << "No model loaded. Use /load first.\n";
                continue;
            }
            in_chat = true;
            prompt_buffer.clear();
            std::cout << "Chat mode active. Type your message (end each line normally, send with a line ending with '/0')\n";
            continue;
        }

        // If we are in chat mode, accumulate lines
        if (in_chat) {
            // Check if the line ends with "/0"
            if (input.size() >= 2 && input.substr(input.size()-2) == "/0") {
                // Remove the "/0" and add the rest to the buffer
                std::string line = input.substr(0, input.size()-2);
                if (!line.empty()) {
                    if (!prompt_buffer.empty()) prompt_buffer += '\n';
                    prompt_buffer += line;
                }
                // Send the prompt
                if (prompt_buffer.empty()) {
                    std::cout << "Empty prompt, not sending.\n";
                } else {
                    std::cout << "Processing...\n";
                    generate_response(prompt_buffer);
                }
                // Clear buffer and stay in chat
                prompt_buffer.clear();
                std::cout << "\n";
                continue;
            } else {
                // Just accumulate
                if (!prompt_buffer.empty()) prompt_buffer += '\n';
                prompt_buffer += input;
                continue;
            }
        } else {
            // Outside chat mode, ignore other input
            std::cout << "Unknown command. Type /load or /chat.\n";
        }
    }

    // Cleanup
    if (g_ctx) { llama_free(g_ctx); }
    if (g_model) { llama_model_free(g_model); }
    llama_backend_free();
    std::cout << "Goodbye.\n";
    return 0;
}