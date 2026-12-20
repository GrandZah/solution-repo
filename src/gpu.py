"""Запуск одного скрипта в нескольких процессах, по процессу на видеокарту."""

import os
import subprocess
import sys

import torch

# Окружение процессов T-Decision: без ядер из Hugging Face Hub, память без дробления.
MODEL_ENV = {
    "TOKENIZERS_PARALLELISM": "false",
    "USE_HUB_KERNELS": "NO",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
}


def gpu_count():
    """Число видеокарт; без CUDA — ошибка."""
    count = torch.cuda.device_count()
    if not count:
        raise SystemExit("Нужна видеокарта с CUDA")
    return count


def run_on_gpus(script, jobs, what, extra_env=None):
    """Запускает script с аргументами каждого задания: волнами по числу видеокарт, по заданию на карту.

    Ошибка в любом процессе останавливает работу исключением, а не тихо.
    """
    count = gpu_count()
    # Номера карт берём из уже заданного ограничения, если оно есть.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    devices = visible if len(visible) == count and all(visible) else [str(gpu) for gpu in range(count)]
    for offset in range(0, len(jobs), count):
        processes = []
        for gpu, job_args in enumerate(jobs[offset : offset + count]):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[gpu], **(extra_env or {}))
            processes.append(subprocess.Popen([sys.executable, "-u", script, *job_args], env=env))
        codes = [process.wait() for process in processes]
        if any(codes):
            raise RuntimeError(f"Ошибка: {what}, коды завершения {codes}")
