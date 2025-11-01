#!/usr/bin/env python
import argparse
import os
from onnxruntime.quantization import quantize_dynamic, QuantType

def quantize(in_path: str, out_path: str):
    print(f"Quantizing {in_path} -> {out_path}")
    quantize_dynamic(in_path, out_path, weight_type=QuantType.QInt8, optimize_model=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='models/clip/onnx', help='Directory with clip_img.onnx and clip_txt.onnx')
    ap.add_argument('--suffix', default='_int8', help='Suffix for quantized files')
    args = ap.parse_args()
    img = os.path.join(args.models, 'clip_img.onnx')
    txt = os.path.join(args.models, 'clip_txt.onnx')
    if not os.path.exists(img) or not os.path.exists(txt):
        raise SystemExit('Missing clip_img.onnx or clip_txt.onnx')
    quantize(img, os.path.join(args.models, f'clip_img{args.suffix}.onnx'))
    quantize(txt, os.path.join(args.models, f'clip_txt{args.suffix}.onnx'))

if __name__ == '__main__':
    main()

