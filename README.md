# Qwen-Image accuracy on AMD Instinct MI350X

These files contain generated images from the vLLM-Omni Weekly test fixtures and the corresponding Diffusers outputs. No model weights are included.

- [Layered base](layered-base/) uses vLLM-Omni `f700b5291f4299ef3b7553e52075f726291b82ca`.
- [Layered candidate](layered-head/) uses `77d3857cb1dec43ef791cd509ea03c7c33b3980a`.
- [Edit-2511 base](edit2511-base/) and [Edit-2511 candidate](edit2511-head/) produced identical images.
- [Single-image Edit](edit-single/) is the third Weekly control on the candidate.

| Layered image | Base PSNR | Candidate PSNR | Base SSIM | Candidate SSIM |
|---|---:|---:|---:|---:|
| 1 | 57.014809 | 57.061337 | 0.998536 | 0.998558 |
| 2 | 23.588337 | 38.378277 | 0.976447 | 0.985327 |
| 3 | 23.430243 | 37.193596 | 0.971966 | 0.979460 |

The Layered comparison uses the same RGBA input and the same Diffusers reference images on both revisions. Each output requires PSNR ≥ 30 dB and SSIM ≥ 0.97. The second and third images crossed the PSNR threshold. Edit-2511 measured mean absolute pixel error 0.01517033 and p99 0.22745098 on both revisions. Single-image Edit measured 0.984801 SSIM and 35.496788 dB PSNR.

### Reproduction

Use one MI350X per test with Python 3.12.16, PyTorch 2.13.0+rocm10.0.0, HIP 7.15.26333, vLLM 0.34.0rc1.dev897+g9c1d45c21, Diffusers 0.42.1 and Transformers 5.25.1. The test harness imports the repository checkout. Keep each model in its own process. The following are the upstream test nodes, with no changes to seeds, prompts, denoising steps, input resolution or acceptance thresholds.

| Model | Revision | Seed | Steps |
|---|---|---:|---:|
| Qwen/Qwen-Image-Layered | 8f0ca708dfff6ba1dd5f2d85d78f8c108a040bcf | 777 | 20 |
| Qwen/Qwen-Image-Edit-2511 | 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9 | 42 | 40 |
| Qwen/Qwen-Image-Edit | ac7f9318f633fc4b5778c59367c8128225f1e3de | 42 | 20 |

```bash
export VLLM_ROCM_USE_AITER=0 DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA
export MIOPEN_DEBUG_CONV_DIRECT=0 MIOPEN_DEBUG_CONV_GEMM=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export QWEN_IMAGE_LAYERED_MODEL=/weights/Qwen-Image-Layered
export QWEN_IMAGE_EDIT_2511_MODEL=/weights/Qwen-Image-Edit-2511
for node in \
  tests/e2e/accuracy/test_qwen_image_layered.py::test_qwen_image_layered_matches_diffusers \
  tests/e2e/accuracy/test_qwen_image_edit.py::test_qwen_image_edit_2511_matches_diffusers_pixelwise \
  tests/e2e/accuracy/test_qwen_image_edit.py::test_qwen_image_edit_single_matches_diffusers
do
  python -m pytest -p pytest_mock -p no:cacheprovider -o addopts= -q -s "$node" \
    -m "slow and diffusion and rocm and MI325 and cards_1" --run-level full_model
done
```

The experiment used local checkpoints and the repository's standard inputs, with the single Edit checkpoint available under its model ID. Results represent a single seeded comparison per revision, with a separate single Edit control on the candidate. GPU generation and reference inference ran as implemented in the upstream tests. These are local quality checks only. The MI300X target with vLLM 0.35.0 and upstream CI remain to be validated.
