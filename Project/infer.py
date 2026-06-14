import argparse
from pathlib import Path
from typing import List

import torch
from PIL import Image

from model import VLADRFeatureExtractor


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description="Extract VLADR person ReID features.")
    parser.add_argument("--image", required=True, help="Input image path or image directory.")
    parser.add_argument("--output", default="_FEATURES", help="Directory used to save .pt features.")
    parser.add_argument("--model", default="_MODEL/model_best.pth.tar", help="Path to model_best.pth.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Inference device.")
    parser.add_argument("--no-normalize", action="store_true", help="Save raw 1280-D features.")
    return parser.parse_args()


def list_images(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    images = [p for p in sorted(path.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    if not images:
        raise FileNotFoundError(f"No images found in: {path}")
    return images


def preprocess(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((128, 256), Image.BICUBIC)
    tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
    tensor = tensor.view(256, 128, 3).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    return (tensor - mean) / std


def get_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict", "net"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    return checkpoint


def normalize_key(key: str) -> str:
    for prefix in ("module.base.", "base.", "module."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    return key


def load_weights(model: torch.nn.Module, model_path: Path) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weight not found: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu")
    state_dict = get_state_dict(checkpoint)
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Unsupported checkpoint format: {model_path}")

    current = model.state_dict()
    filtered = {}
    for key, value in state_dict.items():
        key = normalize_key(key)
        if key in current and getattr(value, "shape", None) == current[key].shape:
            filtered[key] = value

    loaded_visual = sum(k.startswith("image_encoder.") for k in filtered)
    if loaded_visual == 0:
        raise RuntimeError("No image_encoder weights were loaded. Please check model_best.pth.")

    model.load_state_dict(filtered, strict=False)
    # print(f"Loaded {len(filtered)} tensors from {model_path}")
    print(f"Model is ready, loaded from [{model_path}]")


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    image_path = Path(args.image)
    output_dir = Path(args.output)
    print(f"Extracted features will be saved at [{output_dir}]")
    model_path = Path(args.model)

    if not image_path.is_absolute():
        image_path = root / image_path
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    if not model_path.is_absolute():
        model_path = root / model_path

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    model = VLADRFeatureExtractor()
    load_weights(model, model_path)
    model.to(device).eval()

    images = list_images(image_path)
    from tqdm import tqdm
    with torch.no_grad():
        for img_path in tqdm(images, total=len(images), desc="Extracting"):
            image = preprocess(img_path).unsqueeze(0).to(device)
            feature = model(image, normalize=not args.no_normalize).squeeze(0).cpu()
            save_path = output_dir / f"{img_path.stem}.pt"
            torch.save(feature, save_path)
            # print(f"{img_path} -> {save_path}")


if __name__ == "__main__":
    main()
