# PostKD

**Output Distillation and Classifier Simplification for Lightweight Facial Expression Recognition**

This repository compares five StarNet-S1 students on RAF-DB and evaluates transfer to FERPlus without retraining. POSTER++ supplies training targets. The exported student runs on its own.

Start in the repository root. Use Python 3.10 or later for the aggregate checks. Training and plotting use separate environments.

## 1. Check the reported numbers without face images or model weights

```bash
python tools/verify_results.py
python -m unittest discover -s tests -p "test_reproduction.py"
```

The first command uses only the standard library. It reads the five recipes, 31 aggregate confusion matrices, footprint records and numeric summaries in `reference/`. It recomputes accuracy, mean class accuracy (macro recall), macro F1, class recall and matched-seed differences. All rates are percentages. Standard deviations use three seeds and a denominator of two. There is one teacher evaluation.

| Student | RAF-DB accuracy | FERPlus accuracy |
| --- | ---: | ---: |
| GAP-CE | 86.56 | 66.85 |
| GAP-KD | 89.23 | 66.93 |
| GAP-DKD | 89.35 | 66.34 |
| MSC-final | 88.49 | 65.42 |
| MSC-full | 88.42 | 64.41 |

These are checks of saved counts. They do not run a model. Parameter counts, MACs and serialized sizes are measurement records. The external comparisons in Table 5 and Fig. 5 are literature values, not remeasurements.

## 2. Regenerate the six figures

Use a fresh Python environment for the plots. The reference rendering used Matplotlib 3.10.8 and Arial. The scripts use DejaVu Sans if Arial is unavailable, which may change text layout.

```bash
python -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r requirements-figures.txt matplotlib==3.10.8
python figures/build_structure_ieee.py
python figures/build_results_ieee.py
python figures/build_teacher_figure6.py
deactivate
```

The scripts write Figs. 1–2, 3–5 and 6 respectively to `outputs/figures/`. They read only the architecture description and aggregate metrics. The contrast settings in Figs. 2 and 4 match the manuscript. Fig. 6 shows the teacher once and three source-training seeds per student.

## 3. Obtain the data and external weights

Obtain permission and use the original providers' terms. This repository contains no face images, per-image labels, per-image predictions, teacher checkpoints or student weights. The checksums in `reference/input_sha256.json` identify the expected input versions. They do not grant access or permission to redistribute the files.

- **RAF-DB.** Request the Basic seven-expression dataset from the [dataset team](http://www.whdeng.cn/RAF/model1.html#dataset). If that page is unavailable, see the [original paper and authors](https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.html) for the dataset source. Use the aligned images and original label file. Keep the provider's spelling `list_patition_label.txt`. Training requires the official 12,271 training and 3,068 test examples.
- **FERPlus.** Obtain the original `fer2013.csv` via the [FER2013 challenge](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data) under its terms and the matching [FERPlus vote CSV](https://github.com/microsoft/FERPlus/blob/ae2128abf776409c93e50cf7c9d87180673314e6/fer2013new.csv). The recorded experiment used a third-party copy of FER2013. Compare the input hashes and preserve the full original row order, including Training and PublicTest.
- **Student backbone.** Use the [StarNet-S1 ImageNet weights](https://huggingface.co/timm/starnet_s1.in1k) in safetensors format.
- **Teacher.** Follow the [POSTER_V2 provider instructions](https://github.com/Talented-Q/POSTER_V2) for the seven-class RAF-DB teacher, IR50 and MobileFaceNet weights. Use trusted sources. The legacy teacher loader uses Python pickle for checkpoint compatibility. See [PyTorch's model loading guidance](https://docs.pytorch.org/docs/stable/generated/torch.load.html).

Put the inputs at these paths relative to the repository root.

```text
data/RAF-DB/EmoLabel/list_patition_label.txt
data/RAF-DB/Image/aligned/
data/FERPlus/fer2013.csv
data/FERPlus/fer2013new.csv
assets/starnet_s1.in1k/model.safetensors
third_party/POSTER_V2/checkpoint/raf-db-model_best.pth
third_party/POSTER_V2/models/ir50.pth
third_party/POSTER_V2/models/pretrain/mobilefacenet_model_best.pth.tar
```

Use `python tools/check_inputs.py rafdb` for the label file and four pretrained assets. Use `python tools/check_inputs.py ferplus` for both CSVs. Investigate differences before evaluation. Line endings alone can affect CSV hashes. The image validation below checks the RAF-DB file layout and decodes the images.

## 4. Train, test and export the students

The training runner targets Linux, Python 3.10 and a CUDA GPU. The following shell commands use the CUDA 12.4 PyTorch wheels. Select a compatible build for your hardware. Do not install the plotting requirements into this environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python tools/check_inputs.py rafdb
python tools/check_readiness.py --dataset rafdb --verify-images
python tools/prepare_rafdb_split.py
python tools/run_rafdb_experiments.py --suite ablation --include-dkd
```

The split script creates `reports/rafdb_split_manifest.json` locally with a stratified split, seed 42 and duplicate control. Expect 10,429 training and 1,842 validation examples. The official test partition stays separate. The last command prints the plan without training. Expect 15 runs and no missing resources.

For an optional two-epoch training check use a separate smoke run. For the full experiment use the second command.

```bash
python tools/run_rafdb_experiments.py --suite ablation --include-dkd --smoke --execute
python tools/run_rafdb_experiments.py --suite ablation --include-dkd --execute
```

The paper configuration is `configs/rafdb_experiments.json`. The five methods use seeds 42, 2026 and 3407, 180 epochs, batch size 64 and two accumulation steps. Preserve both `--suite ablation` and `--include-dkd`. For an interrupted formal run, repeat the formal command with `--resume-existing` after confirming no other process is running in that directory. Use a fresh experiment root if the inputs changed.

Each formal run under `experiments/rafdb_paper/` contains the official test metrics and `export/student.ts`. The suite also writes aggregate summaries. Local outputs can contain paths, runtime metadata and per-example information. Keep them private. The runner omits the original automatic result archive step.

## 5. Run FERPlus evaluation

Use the training environment from step 4. The release includes a reconstructed evaluation entry point based on the recorded protocol. The original shared evaluator was missing. A full run against the licensed images is needed to establish numerical equivalence.

```bash
python tools/check_inputs.py ferplus
python tools/evaluate_ferplus.py --mode check
python tools/evaluate_ferplus.py --mode all
```

The check reads the two CSVs in lockstep and requires matching Usage values. Only PrivateTest enters the evaluation. Set votes of zero or one to zero across all ten labels, require a strict majority of the remaining votes, then exclude contempt, unknown and NF. The expected retained set has 3,137 images. The supports in model order are 396 surprise, 83 fear, 18 disgust, 893 happiness, 384 sadness, 273 anger and 1,090 neutral.

The evaluator replicates the 48 by 48 grayscale crop into RGB, resizes to 224 by 224 with PIL bilinear interpolation and applies ImageNet normalization. It uses CPU float32 without retraining, test-time augmentation or target adaptation. Run `--mode teacher` or `--mode students` for a subset. A custom suite directory can be passed with `--experiment-root`. Aggregate results go to `outputs/ferplus/`. The evaluator does not export per-image scores.

## 6. Tests and provenance

```bash
python -m unittest discover -s tests -p "test_rafdb_experiments.py"
python -m unittest discover -s tests -p "test_readiness.py"
python -m unittest discover -s tests -p "test_autodl_launcher.py"
python -m pytest -q tests
```

The full pytest suite requires the training dependencies. For the optional PyTorch launcher checks set `POSTKD_RUN_TORCH_TESTS=1`. The single-run helper includes auxiliary research recipes. Use the suite commands above to reproduce the paper.

See [third-party notices](THIRD_PARTY.md) for source acknowledgments and scope. The ignore file allows only the reviewed source and reference files. Do not force-add local data, checkpoints, credentials, logs or experiment directories.
