import sys
import torch

def pick_file() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]

    # иначе открываем окно выбора файла
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Выберите файл модели",
        filetypes=[("PyTorch model", "*.pt *.pth"), ("Все файлы", "*.*")],
    )
    root.destroy()
    return path


path = pick_file()
if not path:
    sys.exit("Файл не выбран.")

try:
    ckpt = torch.load(path, map_location="cpu")
except Exception as e:
    sys.exit(f"Не удалось открыть файл: {e}")

print("Файл:", path)

if not isinstance(ckpt, dict):
    sys.exit(f"Внутри не словарь, а {type(ckpt).__name__}: {ckpt}")

print("Разделы:", list(ckpt.keys()))

if "window" in ckpt:
    print("Окно:", ckpt["window"])
if "mean" in ckpt and "std" in ckpt:
    print("Среднее и разброс:", ckpt["mean"], ckpt["std"])

for key in ("tail", "train_hist", "val_hist", "val_true", "val_pred", "val_base"):
    if key in ckpt:
        print(f"{key}: {len(ckpt[key])} значений")

if "state_dict" in ckpt:
    print("\nСлои сети:")
    for name, tensor in ckpt["state_dict"].items():
        print(" ", name, tuple(tensor.shape))