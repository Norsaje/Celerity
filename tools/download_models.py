#!/usr/bin/env python
import argparse
import os
import sys

def download_ready(artifact_dir: str):
    try:
        from huggingface_hub import snapshot_download
    except Exception as e:
        print("Please pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    # Try known ONNX exports first
    candidates = [
        "onnx-community/clip-vit-base-patch32",
        "pcuenq/clip-vit-base-patch32-onnx",
    ]
    target_dir = os.path.abspath(artifact_dir)
    os.makedirs(target_dir, exist_ok=True)

    for repo in candidates:
        try:
            print(f"Attempting to download {repo} ...", file=sys.stderr)
            folder = snapshot_download(repo_id=repo, revision=None, local_dir=".models_tmp", local_dir_use_symlinks=False)
            # Heuristics: find image/text encoder ONNX files
            img = None; txt = None
            for root, _, files in os.walk(folder):
                for f in files:
                    if f.endswith('.onnx'):
                        p = os.path.join(root, f)
                        name = f.lower()
                        if 'text' in name or 'encode_text' in name or 'text_model' in name:
                            txt = p
                        elif 'vision' in name or 'image' in name or 'encode_image' in name:
                            img = p
            if img and txt:
                os.makedirs(target_dir, exist_ok=True)
                os.replace(img, os.path.join(target_dir, 'clip_img.onnx'))
                os.replace(txt, os.path.join(target_dir, 'clip_txt.onnx'))
                print("Saved models to", target_dir)
                return 0
        except Exception as e:
            print(f"Download from {repo} failed: {e}", file=sys.stderr)

    print("No ready-made ONNX models found automatically. Try --export.", file=sys.stderr)
    return 2

def export_from_hf(artifact_dir: str):
    # Requires: pip install 'optimum[onnxruntime]' transformers
    try:
        from optimum.exporters.onnx import export
        from optimum.exporters.tasks import TasksManager
        from transformers import CLIPProcessor, CLIPModel
    except Exception as e:
        print("Please pip install 'optimum[onnxruntime]' transformers", file=sys.stderr)
        sys.exit(1)

    import tempfile
    import shutil
    model_id = os.environ.get('CLIP_MODEL_ID', 'openai/clip-vit-base-patch32')
    work = tempfile.mkdtemp()
    try:
        print(f"Exporting {model_id} to ONNX ...", file=sys.stderr)
        # Export vision encoder
        task = "feature-extraction"
        export(
            model_name_or_path=model_id,
            output=os.path.join(work, 'image'),
            task=task,
            trust_remote_code=False,
            opset=17,
            monolith=False,
        )
        # Export text encoder separately
        export(
            model_name_or_path=model_id,
            output=os.path.join(work, 'text'),
            task=task,
            trust_remote_code=False,
            opset=17,
            monolith=False,
        )
        # Heuristic copy
        os.makedirs(artifact_dir, exist_ok=True)
        img_src = None; txt_src = None
        for root, _, files in os.walk(work):
            for f in files:
                if f.endswith('.onnx'):
                    p = os.path.join(root, f)
                    if 'vision' in f or 'image' in f:
                        img_src = p
                    elif 'text' in f:
                        txt_src = p
        if not (img_src and txt_src):
            raise RuntimeError('Failed to locate exported ONNX files')
        os.replace(img_src, os.path.join(artifact_dir, 'clip_img.onnx'))
        os.replace(txt_src, os.path.join(artifact_dir, 'clip_txt.onnx'))
        print("Saved models to", artifact_dir)
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='models/clip/onnx', help='Output directory')
    ap.add_argument('--mode', choices=['download','export'], default='download')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.mode == 'download':
        code = download_ready(args.out)
        sys.exit(code)
    else:
        code = export_from_hf(args.out)
        sys.exit(code)

if __name__ == '__main__':
    main()

