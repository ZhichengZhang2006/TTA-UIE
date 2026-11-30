import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler

from datasets.manifest import duplicate_links, image_info, image_index, paired_directories


def read_manifest(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def prepare(root, legacy, output, workers=8):
    legacy_rows = read_manifest(legacy)
    source = {row['sha256_input']: row for row in legacy_rows}
    jobs = []
    for dataset, directory in [('LSUI', 'LSUI'), ('UIEB', 'UIEB'), ('UFO-120', 'UFO'),
                               ('EUVP-s', 'EUVP-s'), ('EUVP-d', 'EUVP-d')]:
        for inputs, references in paired_directories(Path(root) / directory):
            input_index, reference_index = image_index(inputs), image_index(references)
            split = inputs.parent.name
            for key in sorted(input_index.keys() & reference_index.keys()):
                jobs.append((dataset, split, key, input_index[key], reference_index[key]))

    def inspect(job):
        dataset, split, key, image_path, reference_path = job
        disk_split = split
        image_sha, size, image_phash, image_dhash = image_info(image_path)
        reference_sha, ref_size, ref_phash, ref_dhash = image_info(reference_path)
        alignment = 'native'
        if size != ref_size:
            if dataset != 'UFO-120' or ref_size[0] < size[0] or ref_size[1] < size[1]:
                raise ValueError(f'Unaligned pair {image_path}: {size}, {ref_size}')
            if abs(size[0] / size[1] - ref_size[0] / ref_size[1]) > 1e-3:
                raise ValueError(f'UFO aspect mismatch: {image_path}')
            alignment = 'reference_lanczos_to_input'
        old = source.get(image_sha, {}) if dataset == 'LSUI' else {}
        split = {'tune': 'val', 'utility_fit': 'test', 'risk_calib': 'sealed'}.get(
            old.get('split', split), old.get('split', split))
        if split not in ('train', 'val', 'test', 'sealed'):
            raise ValueError(f'Unrecognized split {split}: {image_path}')
        return dict(image_id=f'{dataset}:{image_path.parent.parent.name}:{key}',
                    input_path=str(image_path), reference_path=str(reference_path), dataset=dataset,
                    split=split, original_split=disk_split, source=str(image_path.parent.parent),
                    alignment=alignment, width=size[0], height=size[1],
                    sha256_input=image_sha, sha256_ref=reference_sha,
                    phash_input=f'{image_phash:016x}', phash_ref=f'{ref_phash:016x}',
                    dhash_input=f'{image_dhash:016x}', dhash_ref=f'{ref_dhash:016x}',
                    legacy_group=old.get('group_id', ''))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(inspect, jobs))
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left, right):
        parents[find(right)] = find(left)

    links = duplicate_links(rows)
    for left, right, _ in links:
        union(left, right)
    old_groups = {}
    for index, row in enumerate(rows):
        if row['legacy_group']:
            if row['legacy_group'] in old_groups:
                union(index, old_groups[row['legacy_group']])
            old_groups[row['legacy_group']] = index
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[find(index)].append(row)
    excluded, included = [], []
    for group in groups.values():
        splits = {row['split'] for row in group}
        group_id = min(row['image_id'] for row in group)
        for row in group:
            row['group_id'] = group_id
            row['duplicate_cluster'] = group_id
            row['exclusion'] = 'sealed_cluster' if 'sealed' in splits else (
                'cross_split_cluster' if len(splits) > 1 else '')
            (excluded if row['exclusion'] else included).append(row)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for name, records in [(output, included), (output.with_name('excluded.csv'), excluded)]:
        with name.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(records)
    counts = Counter((row['dataset'], row['split']) for row in included)
    summary = {'pairs': {'/'.join(key): value for key, value in counts.items()},
               'groups': {'/'.join(key): len({row['group_id'] for row in included
                          if (row['dataset'], row['split']) == key}) for key in counts},
               'excluded': len(excluded), 'duplicate_links': len(links),
               'manifest_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
               'independence': 'hash/near-duplicate audit; scene/crop review still required',
               'evaluation_scope': 'joint-domain heldout, not zero-shot; legacy LSUI utility reused'}
    output.with_suffix('.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


class Pairs(Dataset):
    def __init__(self, manifest, split, crop=256, augment=False):
        self.rows = [row for row in read_manifest(manifest) if row['split'] == split]
        if not self.rows:
            raise ValueError(f'Empty {split}')
        self.crop, self.augment = crop, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index, sample_seed = index
        else:
            sample_seed = index
        rng = random.Random(sample_seed)
        row = self.rows[index]
        with Image.open(row['input_path']) as handle:
            image = handle.convert('RGB')
        with Image.open(row['reference_path']) as handle:
            reference = handle.convert('RGB')
        if reference.size != image.size:
            if row['alignment'] != 'reference_lanczos_to_input':
                raise ValueError(row['image_id'])
            reference = reference.resize(image.size, Image.Resampling.LANCZOS)
        if self.augment:
            width, height = image.size
            scale = max(1., self.crop / min(width, height))
            if scale > 1:
                size = (max(self.crop, round(width * scale)), max(self.crop, round(height * scale)))
                image, reference = [value.resize(size, Image.Resampling.BICUBIC) for value in (image, reference)]
            left = rng.randint(0, image.width - self.crop)
            top = rng.randint(0, image.height - self.crop)
            box = (left, top, left + self.crop, top + self.crop)
            image, reference = image.crop(box), reference.crop(box)
            for operation in [Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
                              Image.Transpose.TRANSPOSE]:
                if rng.random() < .5:
                    image, reference = image.transpose(operation), reference.transpose(operation)
        else:
            image, reference = [value.resize((self.crop, self.crop), Image.Resampling.BILINEAR)
                                for value in (image, reference)]
        tensors = [torch.from_numpy(np.array(value, copy=True)).permute(2, 0, 1).float().div(255)
                   for value in (image, reference)]
        return *tensors, row['image_id'], row['group_id'], row['dataset']


class DomainSampler(Sampler):
    def __init__(self, rows, seed, start_sample, count):
        self.seed, self.start_sample, self.count = seed, start_sample, count
        self.domains = defaultdict(lambda: defaultdict(list))
        for index, row in enumerate(rows):
            self.domains[row['dataset']][row['group_id']].append(index)
        self.names = sorted(self.domains)
        self.weights = [len(self.domains[name]) ** .5 for name in self.names]

    def __iter__(self):
        for number in range(self.start_sample, self.start_sample + self.count):
            rng = random.Random(f'{self.seed}:{number}')
            name = rng.choices(self.names, weights=self.weights)[0]
            groups = self.domains[name]
            indices = groups[rng.choice(sorted(groups))]
            yield rng.choice(indices), rng.randrange(2**32)

    def __len__(self):
        return self.count


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/home/user/UnderWaterDataset')
    parser.add_argument('--legacy', default='/home/user/PR-TTA/manifests/manifest.csv')
    parser.add_argument('--output', default='manifests/v2/manifest.csv')
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.legacy, args.output), indent=2))
