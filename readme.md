# Q-Study HSCI

This project trains hyperspectral image classification models and evaluates saved checkpoints without quantization.

## Quick Start

1. Train a model first.

```bash
python train.py --model mvit --dataset UP
```

2. Evaluate the saved model.

```bash
python eval.py --model mvit --dataset UP
```

## Notes

- `train.py` contains the training arguments.
- `eval.py` contains evaluation arguments and runs the model in its original precision.
- For Indian Pines, the training split is capped at 10 samples per class in the code.