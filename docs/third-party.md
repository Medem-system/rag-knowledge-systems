# Model and dependency notices

The repository contains the demonstration source, synthetic corpus, measured traces and presentation. Installation obtains Python packages separately. The downloader retrieves model files at fixed revisions and checks their digests before use.

| Model | Pinned source | Upstream licence |
| --- | --- | --- |
| MiniLM sentence encoder, ONNX export | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | Apache-2.0 |
| Quantized Qwen generator | [mlx-community conversion](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/tree/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3) · [upstream Qwen model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Apache-2.0 |

## Python environment

The following declarations come from the installed distributions matching the lockfile. Consult each distribution's included licence and bundled-component notices when redistributing that distribution. Model weights, tokenizer assets, vendor binaries and package distributions are obtained separately.

| Distribution | Version | Licence declaration in package metadata |
| --- | --- | --- |
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| beautifulsoup4 | 4.15.0 | MIT License |
| certifi | 2026.11.20 | Mozilla Public License 2.0 (MPL 2.0) |
| charset-normalizer | 3.5.3 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| distro | 1.9.0 | Apache Software License |
| faiss-cpu | 1.16.1 | MIT |
| filelock | 4.7.0 | MIT |
| flatbuffers | 26.12.11 | Apache 2.0 |
| fsspec | 2026.9.0 | BSD-3-Clause |
| h11 | 0.16.0 | MIT License |
| hf-xet | 1.8.2 | Apache-2.0 |
| httpcore | 1.0.9 | BSD-3-Clause |
| httpcore2 | 2.18.2 | BSD-3-Clause |
| httpx | 0.29.0 | BSD-3-Clause |
| httpx2 | 2.18.2 | BSD-3-Clause |
| huggingface_hub | 2.8.0 | Apache Software License |
| idna | 3.22 | BSD-3-Clause |
| iniconfig | 2.3.1 | MIT |
| Jinja2 | 3.1.6 | BSD License |
| jsonpatch | 1.49 | BSD-3-Clause |
| jsonpointer | 3.13 | BSD-3-Clause |
| kernels | 0.19.3 | Apache-2.0 |
| langchain-core | 1.9.6 | MIT License |
| langchain-protocol | 0.0.22 | MIT License |
| langgraph | 1.3.6 | MIT |
| langgraph-checkpoint | 4.4.2 | MIT |
| langgraph-prebuilt | 1.2.0 | MIT |
| langgraph-sdk | 0.4.17 | MIT |
| langsmith | 0.18.3 | MIT |
| lxml | 6.2.1 | BSD-3-Clause |
| markdown-it-py | 4.4.0 | MIT License |
| MarkupSafe | 3.0.4 | BSD-3-Clause |
| mdurl | 0.1.2 | MIT License |
| meteorjson | 3.13.0 | MPL-2.0 AND (Apache-2.0 OR MIT) |
| mlx | 0.33.0 | MIT |
| mlx-lm | 0.30.7 | MIT |
| mlx-metal | 0.33.0 | MIT |
| numpy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| onnxruntime | 1.32.0 | MIT License |
| ormsgpack | 1.13.1 | Apache-2.0 OR MIT |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pluggy | 1.7.0 | MIT License |
| protobuf | 7.37.1 | BSD-3-Clause |
| pydantic | 2.14.4 | MIT |
| pydantic_core | 2.50.5 | MIT |
| Pygments | 2.21.1 | BSD-2-Clause |
| pytest | 9.2.0 | MIT |
| PyYAML | 6.0.5 | MIT License |
| rank-bm25 | 0.2.2 | Apache2.0 |
| regex | 2026.12.25 | Apache-2.0 AND CNRI-Python |
| requests | 2.34.2 | Apache Software License |
| requests-toolbelt | 1.0.0 | Apache Software License |
| rich | 15.0.0 | MIT License |
| safetensors | 0.8.0 | Apache Software License |
| sentencepiece | 0.2.3 | Apache-2.0 |
| shellingham | 1.5.4 | ISC License (ISCL) |
| sniffio | 1.3.1 | MIT License / Apache Software License |
| soupsieve | 4.1.6 | MIT |
| tenacity | 9.2.1 | Apache-2.0 |
| tokenizers | 0.23.3 | Apache Software License |
| tomlkit | 0.15.3 | MIT |
| tqdm | 4.70.2 | MPL-2.0 AND MIT |
| transformers | 5.27.1 | Apache 2.0 License |
| truststore | 0.10.5 | MIT |
| typer | 0.30.1 | MIT |
| typing-inspection | 0.4.5 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| urllib3 | 2.8.1 | MIT |
| uuid_utils | 1.3.0 | BSD-3-Clause |
| websockets | 17.4 | BSD-3-Clause |
| xxhash | 4.1.0 | BSD-2-Clause |
| zstandard | 0.26.0 | BSD-3-Clause |
