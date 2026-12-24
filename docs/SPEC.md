# Project: Deploy Qwen4-35B-A3B Heretic v3 on Google Colab as an OpenAI-compatible inference backend

## 1. Objective

I have a Google AI Ultra subscription that provides 1,000 Google Colab compute units every month.

I want to utilize these compute units to run a powerful open-weight LLM on Google Colab and consume its inference API from my local coding harnesses and other applications.

The final solution should allow me to start a Colab notebook, initialize the model, obtain an authenticated API endpoint, and use it from my local machine without running the model locally.

Target clients:

- OpenCode
- Crush
- Other OpenAI-compatible coding harnesses
- Janitor AI, if compatible
- Python OpenAI SDK
- Any application supporting a custom OpenAI-compatible endpoint

## 2. Target model

Model: Qwen4-35B-A3B-Uncensored-Heretic-v3

Repository:
https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF

Original model:
https://huggingface.co/Qwen/Qwen4-35B-A3B

Preferred quantization: UD-IQ4_XS

Expected file sizes:

- Main model: approximately 20.52 GB
- N-gram embedding table: approximately 11.52 GB
- Total download: approximately 32.04 GB

Verify the latest repository documentation, exact filenames, model architecture, compatibility requirements, and available quantizations before implementing anything.

Do not assume that Qwen4 can be deployed identically to previous Qwen generations.

## 3. Hardware requirements

Primary runtime:

- Google Colab NVIDIA L4
- 24 GB GPU VRAM
- High-RAM runtime, preferably
- Single GPU

Secondary runtime:

- NVIDIA T4
- 16 GB GPU VRAM

Prioritize L4 performance and quality. T4 support should be provided as an optional fallback, with appropriate quantization and CPU expert offloading.

Automatically detect:

- GPU type
- Total and available VRAM
- Available system RAM
- Available disk space
- CUDA version
- GPU compute capability

Select a compatible configuration based on the detected hardware.

Do not silently downgrade model precision or context length. Clearly report the selected configuration.

## 4. Inference engine

Prefer llama.cpp with CUDA acceleration.

Repository:
https://github.com/ggml-org/llama.cpp

Investigate the latest stable or verified compatible revision supporting:

- Qwen4 architecture
- Split GGUF files
- N-gram embedding tables
- Mixture-of-experts inference
- CPU expert offloading
- Flash Attention
- Quantized KV cache
- Jinja chat templates
- Native tool calling
- Thinking/reasoning modes
- MTP speculative decoding
- OpenAI-compatible HTTP server

The model documentation specifies that Qwen4 requires llama.cpp support introduced in PR #33626 or later. Verify this requirement and pin a tested compatible revision.

Evaluate Ollama only if its current implementation fully supports this model architecture and its split GGUF requirements.

Do not introduce Ollama merely as an unnecessary additional layer. llama-server is sufficient if it exposes the required API.

Prefer a compatible precompiled CUDA binary when available. Otherwise, compile from source with GPU acceleration.

## 5. Memory optimization

The main objective is to retain the highest practical model quality while achieving good inference speed on the L4.

Investigate how the Qwen4 n-gram embedding table is placed in memory by llama.cpp.

Where supported:

- Keep the main model weights in GPU VRAM.
- Keep the n-gram embedding table in system RAM or memory-mapped local storage.
- Avoid unnecessary CPU expert offloading.
- Enable Flash Attention where supported.
- Use quantized KV cache when beneficial.
- Avoid loading unnecessary vision components.
- Use one inference slot initially.

Do not assume that the model file size equals total runtime VRAM consumption.

Account for model weights, CUDA allocations, KV cache, compute buffers, and speculative decoding overhead.

Provide selectable context lengths:

- 8,192
- 16,384
- 32,768 (preferred target)
- 65,536 (experimental)
- 131,072 (experimental)

Start with a conservative configuration, validate stability, and increase the context length based on actual measured memory availability.

Implement graceful recovery from CUDA out-of-memory errors.

If UD-IQ4_XS does not fit reliably, investigate limited CPU expert offloading or UD-Q3_K_XL before choosing more aggressive quantization.

## 6. Model download and persistent storage

Colab runtimes are ephemeral. I do not want to repeatedly download approximately 32 GB of model files whenever I restart a runtime.

Implement two storage modes:

1. Persistent Google Drive cache.
2. Temporary Colab local disk.

For persistent caching:

- Mount Google Drive using the official Colab mechanism.
- Create a dedicated model directory.
- Download only the required GGUF shards.
- Support interrupted download recovery.
- Verify file sizes and integrity.
- Avoid downloading the entire Hugging Face repository.
- Skip downloads when valid files already exist.
- Copy cached files to Colab local SSD before inference where beneficial.
- Avoid unnecessary duplicate storage consumption.

Benchmark loading directly from Google Drive versus copying to local storage.

Prefer local SSD during inference if memory-mapped embedding access from Google Drive causes performance problems.

Where practical, also cache the compiled llama.cpp binaries to reduce repeated initialization time.

## 7. OpenAI-compatible API

Expose the inference server through an OpenAI-compatible API.

Required endpoints:

- GET /health
- GET /v1/models
- POST /v1/chat/completions

Optional endpoints:

- POST /v1/completions
- POST /v1/responses, if genuinely supported

Use a stable model alias:

qwen4-35b-heretic

The API must support:

- Streaming through Server-Sent Events (SSE)
- Non-streaming completions
- Multi-turn conversations
- System messages
- Temperature and top_p
- Maximum output tokens
- Native tool calling
- Tool call IDs
- Tool results
- Structured JSON output where supported
- Reasoning content separation
- Proper finish reasons
- Meaningful HTTP error responses

Ensure that streaming responses are not buffered by an intermediate proxy.

Do not fabricate unsupported API functionality or silently ignore important request parameters.

## 8. Remote connectivity and authentication

I need to access the inference server from my local machine over the internet.

Investigate a secure and supported method of connecting my local harnesses to the Colab inference runtime.

Requirements:

- HTTPS
- Bearer API-key authentication
- No anonymous public access
- No hardcoded credentials
- Credentials stored using Colab Secrets and local environment variables
- Minimal setup overhead
- Private personal usage only
- No unnecessary intermediary servers

Investigate whether Google offers an officially supported connectivity mechanism suitable for this workflow.

Before implementing any external connectivity mechanism, verify its compliance with the current Google Colab FAQ and Paid Services Terms:

https://research.google.com/colaboratory/faq.html

https://research.google.com/colaboratory/tos_v3.html

My account has paid compute units, but do not assume this exempts me from all managed-runtime restrictions.

Do not implement prohibited proxy connections, anti-idle scripts, artificial keep-alive activity, or any mechanism that circumvents Colab restrictions.

If direct external connectivity is not permitted, clearly document the limitation and provide a compliant alternative, such as Colab Enterprise or a GPU runtime that explicitly permits private API hosting.

## 9. OpenCode integration

Provide a working configuration for OpenCode using the deployed OpenAI-compatible API.

Official documentation:

https://opencode.ai/docs/providers/

https://opencode.ai/docs/models/

Determine the installed OpenCode version and use the correct configuration schema. OpenCode V1 and V2 may use different provider configuration structures.

Do not overwrite my existing OpenCode configuration or remove configured providers.

The new provider should have:

- Provider ID: colab-qwen
- Display name: Google Colab Qwen
- Model ID: qwen4-35b-heretic
- Custom base URL ending in /v1
- API key supplied through an environment variable or supported credential mechanism
- Tool calling enabled, subject to successful validation
- Accurate context and output limits
- Appropriate request and streaming timeouts

The intended model reference is:

colab-qwen/qwen4-35b-heretic

Provide exact commands for selecting and testing the model in OpenCode.

Also provide an equivalent configuration for Crush and a generic OpenAI-compatible client configuration.

## 10. Reasoning and generation modes

Provide two configurable inference profiles.

### Coding and reasoning mode

- Thinking enabled
- Native tool calling
- Correct handling of reasoning content
- Model-author-recommended sampling parameters
- Suitable reasoning and output token budgets

### Fast chat mode

- Thinking disabled
- Reduced generation latency
- Model-author-recommended non-thinking sampling parameters

Use the official chat template rather than manually constructing special tokens.

Investigate MTP speculative decoding and enable it only if it improves measured throughput without causing instability or compatibility issues.

Make the profiles easily selectable without rebuilding the inference engine or downloading model weights again.

## 11. Performance benchmarking

Create a lightweight benchmarking utility measuring:

- Model initialization time
- Prompt processing speed
- Generation tokens per second
- Time to first token
- Total response latency
- GPU VRAM utilization
- Peak system RAM utilization
- Context scaling
- Streaming reliability

Compare configurations where feasible:

- UD-IQ4_XS versus UD-Q3_K_XL
- MTP enabled versus disabled
- Flash Attention enabled versus disabled
- Different supported KV cache precisions
- 8K, 16K and 32K contexts
- CPU expert offloading versus full GPU placement

Prioritize generation quality and practical tokens per compute unit rather than maximum benchmark speed alone.

Do not provide fabricated benchmark results. Clearly distinguish actual measurements from estimates.

## 12. Functional testing

Create automated smoke tests for:

- Server health
- Model discovery
- API authentication
- Basic text generation
- Streaming responses
- Multi-turn conversation
- System prompt adherence
- Python coding tasks
- JSON output
- Single tool calls
- Multiple sequential tool calls
- Tool result handling
- Reasoning mode
- Long-context processing
- Invalid requests
- Server restart and recovery

Test an actual OpenCode workflow involving reading a test file, modifying a small isolated project, and running its tests.

Tool calling is a critical acceptance criterion. A model that works for ordinary chat but fails at agentic tool calling is not sufficient.

Treat generated code and tool requests as untrusted. Test in an isolated workspace without exposing sensitive credentials or important files.

## 13. Colab notebook structure

Create a properly organized Google Colab notebook with the following sequential sections:

1. User configuration
2. Hardware detection
3. Optional Google Drive mounting
4. Dependency installation
5. llama.cpp installation or compilation
6. Model download and cache restoration
7. Memory configuration
8. Inference server startup
9. Health checks
10. Supported authenticated connectivity setup
11. API smoke tests
12. Performance benchmarks
13. Client configuration generation
14. Server shutdown and runtime cleanup

Keep user-configurable settings in a single cell wherever possible.

Avoid requiring manual modification of multiple cells whenever I restart the notebook.

## 14. Compute unit optimization

I have 1,000 compute units per month, so optimize for economical usage.

- Minimize repeated compilation.
- Minimize repeated downloads.
- Cache reusable dependencies where appropriate.
- Avoid expensive full-model loading during configuration validation.
- Stop the inference server cleanly when requested.
- Provide instructions for disconnecting and deleting the Colab runtime.
- Clearly display resource usage and elapsed runtime.
- Estimate compute unit consumption using a user-configurable hourly rate.

Do not assume Colab provides a fixed compute unit consumption rate or guaranteed runtime duration.

## 15. Deliverables

Create a project with approximately the following structure:

    qwen-colab-inference/
    ├── README.md
    ├── colab/
    │   └── qwen4_inference.ipynb
    ├── scripts/
    │   ├── install_llama_cpp.sh
    │   ├── download_model.py
    │   ├── start_server.py
    │   └── benchmark.py
    ├── clients/
    │   ├── opencode.example.json
    │   ├── crush.example.json
    │   ├── openai_client.py
    │   └── curl_examples.sh
    ├── tests/
    │   └── test_api.py
    ├── .env.example
    ├── .gitignore
    └── requirements.txt

You may adjust this structure where technically justified. Avoid unnecessary architectural complexity.

The Colab notebook should be as self-contained as reasonably possible.

## 16. Acceptance criteria

The project is considered complete when:

- The notebook can be opened and initialized in Google Colab.
- The model loads successfully on an L4.
- Both required GGUF shards are handled correctly.
- Persistent model caching works across runtime restarts.
- Inference uses GPU acceleration.
- The server exposes working OpenAI-compatible endpoints.
- Authenticated external access works through a permitted mechanism, if available.
- Streaming and tool calling work reliably.
- OpenCode can use the model for an actual coding task.
- The server can be shut down cleanly.
- Restarting the notebook requires minimal manual intervention.
- Limitations, hardware requirements and configuration choices are documented.

## 17. Implementation instructions

Before writing the implementation:

1. Research the current model architecture and repository documentation.
2. Verify inference engine compatibility.
3. Investigate n-gram embedding placement and GPU memory requirements.
4. Verify Colab restrictions and supported external connectivity.
5. Identify potential compatibility issues with OpenCode and Crush.
6. Produce a concise implementation plan.
7. Proceed with implementation and available testing.

Do not rely on outdated guides for older Qwen models.

Do not install the entire 32 GB model locally. Model downloads and GPU inference must happen inside Google Colab.

If you cannot access a real Colab GPU runtime, complete the implementation and local validation, then provide clearly documented Colab-side acceptance tests for me to execute. Do not claim GPU testing has been completed.

Favor simplicity, reproducibility, security, maintainability, and inference performance. Build a practical solution rather than merely providing an architecture proposal.
