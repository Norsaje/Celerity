#!/usr/bin/env python
import argparse
import sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--text', required=True)
    ap.add_argument('--model', default='openai/clip-vit-base-patch32')
    args = ap.parse_args()
    try:
        from transformers import CLIPTokenizerFast
        tok = CLIPTokenizerFast.from_pretrained(args.model)
    except Exception:
        from transformers import CLIPTokenizer as _CLIPTok
        tok = _CLIPTok.from_pretrained(args.model)
    tokens = tok(args.text, return_tensors='np', padding='max_length', truncation=True, max_length=77)
    ids = tokens['input_ids'].reshape(-1).tolist()
    mask = tokens['attention_mask'].reshape(-1).tolist()
    print(" ".join(str(x) for x in ids))
    print(" ".join(str(x) for x in mask))

if __name__ == '__main__':
    main()

