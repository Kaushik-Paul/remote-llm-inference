# Model configs

One file per model, named `<alias>.toml`. To add a model, copy an existing file, change the values and check it:

```
python3 scripts/model_config.py <alias>
```

No code changes are needed. Unknown keys, wrong types and inconsistent values are errors.

| Key | Meaning |
|---|---|
| `alias`, `name` | The alias is the file name and the model ID in the API. The name is for display. |
| `repo`, `revision` | Hugging Face repo and full commit hash |
| `min_llama_cpp_build` | First llama.cpp build that supports the model |
| `server_args` | llama-server flags. Allowed at the top level (always used), per preset and per profile. |
| `capabilities` | `max_context`, and optionally `tool_calling`, `reasoning`, `reasoning_efforts` |
| `quantizations.<name>` | The files to download, with size and SHA-256. The first is the one passed to llama-server. |
| `gpus.<type>` | The default quantization and context, and the presets that are meant to work on that GPU |
| `profiles.<name>` | `description`, `sampling`, `chat_template_kwargs`, and `reasoning = true` if the model thinks in this profile |
| `speculative` | Optional. Flags that turn on speculative decoding. |

Sizes and SHA-256 values come from `https://huggingface.co/api/models/<repo>/tree/<revision>` (`size` and `lfs.oid`).

Only values marked as measured come from a real GPU. `estimated_vram_mib` is always an estimate, and can be left out.
