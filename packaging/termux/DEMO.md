# Termux demo (inference only)

This demo loads the already-trained SFT checkpoint. It does not train the model on the phone.

## 1. Install prerequisites

```sh
pkg update -y
pkg install -y git python unzip
```

Install PyTorch using a build that is compatible with your Termux/Python/Android environment. PyTorch availability differs across Termux devices; do not install a random wheel from an untrusted site.

## 2. Get the project

```sh
git clone https://github.com/NodescaleAi/Cluster-ai.git
cd Cluster-ai
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. Download the trained checkpoint artifact

Open the successful training run:

https://github.com/NodescaleAi/Cluster-ai/actions/runs/51025058728

Sign in to GitHub if asked, open **Artifacts**, and download `cluster-ai-native-training`. Extract the ZIP into a temporary folder on the phone.

The SFT checkpoint is inside:

`artifacts/native_sft/model/cluster_ai_sft_best.pt`

Copy that file into the repository at:

`artifacts/native_sft/model/cluster_ai_sft_best.pt`

Create the destination folder first if needed:

```sh
mkdir -p artifacts/native_sft/model
```

## 4. Run the multilingual demo

```sh
python demo_evaluate.py \
  --checkpoint artifacts/native_sft/model/cluster_ai_sft_best.pt \
  --prompts data/evaluation/demo_prompts_v1.jsonl \
  --output artifacts/termux_demo_report.json \
  --cpu
```

## 5. Start interactive chat

```sh
python chat.py \
  --checkpoint artifacts/native_sft/model/cluster_ai_sft_best.pt \
  --cpu \
  --max-new-tokens 96
```

Type `/exit` to quit.

## Notes

- The demo is CPU inference; performance depends on device RAM and CPU.
- This small model may produce incorrect, repetitive, or incoherent answers, especially in Hindi/Hinglish.
- Do not use it for medical, legal, financial, emergency, or other important decisions.
- The 9 demo prompts are for smoke testing only, not a rigorous benchmark.
- The native dataset and model artifacts have internal-training-only authorization in the current project metadata. Do not redistribute the dataset or model weights.
