"""Layout-controlled CodeT5+ embeddings for the project-represented cohorts.

The method view, comment removal and literal/blank-line abstraction reuse the
functions of the earlier representation experiment unchanged, so the vectors are
produced by the same label-blind recipe on a larger set of rows.
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = WORK / 'data_v1'
REPR = Path('/home/giuseppe/tesi/overleaf/mainmatter/5/experiments/rq4_representation')
NORM = Path('/home/giuseppe/tesi/overleaf/mainmatter/5/experiments/rq4_format_normalized')
sys.path.insert(0, str(REPR))
sys.path.insert(0, str(NORM))
import prepare_code as pc  # noqa: E402
import run_normalized as rn  # noqa: E402
import embed_code as ec  # noqa: E402
STRUCT = ['struct_' + name for name in pc.STRUCT_NAMES]


def view(item):
    row_id, code, language, name = item
    values, diagnostics = pc.code_views(code, language, name, row_id)
    values['code'] = rn.abstract(values['code']) if values['code'] else ''
    values['struct_lines'] = float(len(values['code'].splitlines())) if values['code'] else np.nan
    return row_id, values['code'], diagnostics.get('status', 'unknown'), \
        {k: values[k] for k in STRUCT}


def rows_for(lang):
    pool = pd.read_parquet(DATA / f'{lang}_pool.parquet',
                           columns=['row_id', 'project', 'bug_label', 'faulty_code',
                                    'function_name', 'frozen_development'])
    test = pd.read_parquet(DATA / f'{lang}_test.parquet',
                           columns=['row_id', 'project', 'bug_label', 'faulty_code',
                                    'function_name'])
    both = pool.groupby('project').bug_label.nunique()
    represented = set(both[both.eq(2)].index)
    keep = pool[pool.project.isin(represented) | pool.frozen_development]
    frame = pd.concat([keep.drop(columns=['frozen_development']), test], ignore_index=True)
    assert frame.row_id.is_unique
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--languages', default='cpp,java,python')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', default='embed_v1')
    arguments = parser.parse_args()
    out = WORK / arguments.output
    out.mkdir(parents=True, exist_ok=True)
    frames, receipt = {}, {}
    for lang in arguments.languages.split(','):
        frame = rows_for(lang)
        items = [(r, c, lang, n) for r, c, n in
                 zip(frame.row_id, frame.faulty_code.fillna('').astype(str),
                     frame.function_name.fillna('').astype(str))]
        started = time.time()
        with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
            results = list(pool.map(view, items, chunksize=64))
        codes = pd.DataFrame({'row_id': [r[0] for r in results], 'code': [r[1] for r in results],
                              'status': [r[2] for r in results]})
        structs = pd.DataFrame([r[3] for r in results])
        table = pd.concat([codes, structs], axis=1)
        table.to_parquet(out / f'code_{lang}.parquet', index=False)
        frames[lang] = table
        receipt[lang] = {'rows': int(len(table)), 'seconds': round(time.time() - started, 1),
                         'status': table.status.value_counts().to_dict(),
                         'empty_code': int(table.code.eq('').sum()),
                         'unique_code': int(table.code.nunique())}
        print('EXTRACTED', lang, json.dumps(receipt[lang]), flush=True)

    import torch
    from transformers import AutoTokenizer, T5Config
    torch.set_num_threads(arguments.threads)
    directory = WORK.parent / 'rq4_representation_20260907/codet5p_weights'
    configuration = json.loads((directory / 'config.json').read_text())
    config = T5Config(**{k: v for k, v in configuration.items()
                         if k not in ['model_type', 'architectures', 'auto_map']})
    model = ec.CodeEncoder(config)
    model.load_state_dict(torch.load(directory / 'pytorch_model.bin', map_location='cpu',
                                     weights_only=True), strict=True)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True,
                                              trust_remote_code=False)
    codes = list(dict.fromkeys(s for frame in frames.values() for s in frame.code if s))
    raw = tokenizer(codes, add_special_tokens=False, truncation=False)['input_ids']
    sequences = [tokenizer.build_inputs_with_special_tokens(
        ids if len(ids) <= 254 else ids[:127] + ids[-127:]) for ids in raw]
    assert max(map(len, sequences)) <= 256
    order = sorted(range(len(codes)), key=lambda i: len(sequences[i]))
    vectors = np.zeros((len(codes), 256), dtype=np.float32)
    started = time.time()
    with torch.inference_mode():
        for offset in range(0, len(order), arguments.batch_size):
            index = order[offset:offset + arguments.batch_size]
            batch = tokenizer.pad({'input_ids': [sequences[i] for i in index]}, padding=True,
                                  return_tensors='pt')
            vectors[index] = model(batch['input_ids'], batch['attention_mask']).numpy()
            if offset % (arguments.batch_size * 100) == 0:
                print('EMBED', offset + len(index), '/', len(order),
                      round(time.time() - started), 's', flush=True)
    assert np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    lookup = {code: i for i, code in enumerate(codes)}
    for lang, frame in frames.items():
        block = np.stack([vectors[lookup[s]] if s else np.zeros(256, dtype=np.float32)
                          for s in frame.code])
        np.savez_compressed(out / f'embeddings_{lang}.npz',
                            row_id=frame.row_id.to_numpy(dtype=str), vectors=block)
        receipt[lang]['truncated'] = int(sum(len(raw[lookup[s]]) > 254 for s in frame.code if s))
    receipt['model'] = {'name': ec.MODEL, 'revision': ec.REVISION, 'dimension': 256,
                        'unique_codes': len(codes), 'seconds': round(time.time() - started, 1),
                        'torch': torch.__version__}
    with (out / 'receipt.json').open('w') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print('DONE', json.dumps(receipt['model']), flush=True)


if __name__ == '__main__':
    main()
