# Deployment Guide

## Option 1: Lightweight Local Demo (Zero GPU / Zero PyTorch Required)
Serves the Deterministic Astronomy Engine (Sūrya Siddhānta, Āryabhaṭīya, Modern Analytical Ephemeris, Pañcāṅga, Eclipses) + Sanskrit Transliterator + Citation-Grounded RAG over FastAPI or stdlib HTTP:
```bash
pip install -r requirements-deploy.txt
uvicorn deployment.app:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser.

## Option 2: Full Hybrid Mode (Fine-Tuned LFM2.5-230M + Astronomy Engine + RAG)
After exporting your fine-tuned model from Colab to `outputs/models/final_merged/` (or a Hugging Face repo ID):
```bash
export VEDIC_LLM_MODEL_PATH="outputs/models/final_merged"
uvicorn deployment.app:app --host 0.0.0.0 --port 8000
```

## Option 3: Docker
```bash
docker build -f deployment/Dockerfile -t vedic-astronomy-llm .
docker run -p 8000:8000 vedic-astronomy-llm
```

## Option 4: Quantization & Edge Export (Run in Colab)
- **Hugging Face Safetensors**: Default export in `scripts/export_model.py` (~461 MB BF16).
- **GGUF (`llama.cpp`)**: Use `convert_hf_to_gguf.py` from `llama.cpp` if `lfm2` architecture is supported in your pinned `llama.cpp` version; quantize to `Q4_K_M` / `Q8_0` for CPU/mobile inference.
- **MLX (Apple Silicon)**: Convert via `mlx_lm.convert --hf-path <model_dir> --quantize` for Mac inference.
- **ONNX**: Export via `optimum` only after validating `Lfm2ForCausalLM` dynamic-axis tracing support.
