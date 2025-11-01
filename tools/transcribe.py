#!/usr/bin/env python
import argparse
import sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='tiny')
    ap.add_argument('--audio', required=True)
    args = ap.parse_args()
    try:
        from faster_whisper import WhisperModel
    except Exception:
        print("Please pip install faster-whisper", file=sys.stderr)
        sys.exit(1)
    model = WhisperModel(args.model, compute_type="int8")
    segments, info = model.transcribe(args.audio, vad_filter=True)
    out = []
    for seg in segments:
        out.append(seg.text)
    print(" ".join(out))

if __name__ == '__main__':
    main()

