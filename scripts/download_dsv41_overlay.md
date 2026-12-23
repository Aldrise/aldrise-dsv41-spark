# Optional DSV41 Speculative Drafter Overlays (`fp8_u11_spark_super.safetensors`)

ALDRISE Engine DSV41 V2 runs 100% standalone on unmodified stock [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights (including its built-in MTP drafter) with zero extra downloads required.

For higher speculative acceptance on `4× NVIDIA DGX Spark` (`GB10 sm_121a`)—especially on multi-turn thinking, code, and structured outputs—you can optionally load our **lossless hot-swappable MTP drafter overlay**:

| Release | File | Size | SHA-256 |
|---|---|---:|---|
| **`v2.0.1` (recommended)** | `fp8_u11_spark_super.safetensors` | `7,933,131,648` B (`7.39 GiB`) | `59c4db4dbc3ea2b8bbf80710b3646a1e9f1d1f21ad84a05a29df285cb84d8fc8` |
| `v2.0.0` | `fp8_u9_spark_think.safetensors` | `7,933,131,648` B (`7.39 GiB`) | `3cb9eacc7885291ad9da028e42a1f1b5fd80dbfc80abb3a3a767c0a926214b37` |

- **100% lossless target model:** The overlay only replaces speculative draft proposals (`DSV41_MTP_OVERLAY_HOT`). Every verified token is checked against unmodified stock `DeepSeek-V4.1-Flash-1214` weights (`0.000000 Δ` NLL, identical greedy distribution).
- **Zero `.pack` rebuild:** Because it loads via `DSV41_MTP_OVERLAY_HOT`, switching between stock MTP, `fp8_u9_spark_think.safetensors`, and `fp8_u11_spark_super.safetensors` keeps your existing `FastBoot` packed cache intact (`~28 s` boot).

## Download & Verify

Download the overlay from [`ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121`](https://huggingface.co/ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121) onto the same local path on all 4 Sparks (or a shared filesystem):

```bash
export OVERLAY_DIR="${OVERLAY_DIR:-$HOME/.cache/aldrise/dsv41/overlays}"
mkdir -p "$OVERLAY_DIR"
hf download ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121 \
  fp8_u11_spark_super.safetensors \
  --local-dir "$OVERLAY_DIR"
```

Verify the SHA-256 digest against [`SHA256SUMS.overlays`](../SHA256SUMS.overlays):

```bash
(cd "$OVERLAY_DIR" && sha256sum --ignore-missing --strict -c "$OLDPWD/SHA256SUMS.overlays")
```

Expected digests:

```text
3cb9eacc7885291ad9da028e42a1f1b5fd80dbfc80abb3a3a767c0a926214b37  fp8_u9_spark_think.safetensors
59c4db4dbc3ea2b8bbf80710b3646a1e9f1d1f21ad84a05a29df285cb84d8fc8  fp8_u11_spark_super.safetensors
```

## Launch With the Overlay

Pass `--mtp-overlay` to `scripts/aldrise_cluster.sh` (or export `DSV41_MTP_OVERLAY_HOT` in the environment):

```bash
./scripts/aldrise_cluster.sh start \
  --nodes localhost,10.77.1.2,10.77.2.2,10.77.3.2 \
  --head-ip 10.77.0.1 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --mtp-overlay "$OVERLAY_DIR/fp8_u11_spark_super.safetensors" \
  --preset-json configs/golden_w72_flags.json \
  --port 21888
```
