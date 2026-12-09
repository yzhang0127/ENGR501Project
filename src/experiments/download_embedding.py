import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', default=(
        '/scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B'
    ))
    args = parser.parse_args()
    destination = Path(args.destination).expanduser()
    destination.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id='Qwen/Qwen3-Embedding-0.6B',
        local_dir=str(destination),
    )
    print(f'Embedding model downloaded to: {destination}')


if __name__ == '__main__':
    main()
