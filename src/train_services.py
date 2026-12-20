"""Перенос адаптера «Транспорта» на «Услуги» в пределах того же фолда."""

import argparse

import torch

from dataset import data_dir, weight_path
from lora_train import train_fold


def main():
    """Обучает адаптеры «Услуг» с адаптеров «Транспорта» тех же фолдов."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folds", type=int, nargs="+", choices=range(4))
    args = cli.parse_args()
    root = data_dir()
    for fold in args.folds:
        train_fold("Services", fold, root, start_from=weight_path(f"lora_Transport_f{fold}.pt"))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
