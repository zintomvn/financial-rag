"""Run one revision-pinned model service on a compatible GPU host."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('embedding', 'bge', 'qwen'), required=True)
    parser.add_argument('--gpu', default='0', help='Visible CUDA device IDs, e.g. 0 or 0,1')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int)
    parser.add_argument('--memory', type=float, help='GPU memory fraction for this process')
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parent / 'configs/serving.json')
    parser.add_argument('--dry-run', action='store_true', help='Print the command without starting inference')
    args = parser.parse_args()
    if args.port is not None and not 0 < args.port < 65536:
        parser.error('Port must be between 1 and 65535')
    if args.memory is not None and not 0 < args.memory <= 1:
        parser.error('Memory fraction must be in (0, 1]')
    if args.tensor_parallel_size < 1 or not args.gpu or any(not x.isdigit() for x in args.gpu.split(',')):
        parser.error('Use nonnegative GPU IDs and a positive tensor parallel size')
    if args.tensor_parallel_size > len(set(args.gpu.split(','))):
        parser.error('Tensor parallel size exceeds selected GPU count')
    from dotenv import load_dotenv
    from src.server.settings import load_settings
    from src.server.commands import command, serve
    settings = load_settings(args.config)
    load_dotenv(settings.root / '.env')
    if args.host not in ('127.0.0.1', 'localhost', '::1') and not os.environ.get(settings.engine.api_key_env):
        parser.error('Set VLLM_API_KEY before binding a network interface')
    model = settings.models[args.model]
    model = replace(model, port=args.port or model.port,
                    gpu_memory_utilization=args.memory if args.memory is not None else model.gpu_memory_utilization)
    settings = replace(settings, engine=replace(settings.engine, host=args.host,
                       tensor_parallel_size=args.tensor_parallel_size), models={**settings.models, args.model: model})
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if args.dry_run:
        print(json.dumps({'CUDA_VISIBLE_DEVICES': args.gpu, 'command': command(settings, args.model)}))
    else:
        serve(settings, args.model)


if __name__ == '__main__':
    main()
