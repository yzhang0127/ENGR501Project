import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--tracking', default='off')
    args = parser.parse_args()

    root = Path(args.root)
    records = []
    for index in range(10):
        path = root / f'sample_{index}_tracking_{args.tracking}' / 'answers.json'
        if path.exists():
            records.extend(json.loads(path.read_text(encoding='utf-8')))

    # Require all conversations and the expected published evaluation question count.
    counts = {}
    for index in range(10):
        path = root / f'sample_{index}_tracking_{args.tracking}' / 'metrics.json'
        if not path.exists():
            raise RuntimeError(f'Missing completed sample {index}: {path}')
        metrics = json.loads(path.read_text())
        counts[index] = int(metrics['questions'])
        sample_answers = root / f'sample_{index}_tracking_{args.tracking}' / 'answers.json'
        sample_rows = json.loads(sample_answers.read_text())
        for condition in ('memcore_off', 'no_memory'):
            indices = {row['qa_index'] for row in sample_rows if row['condition'] == condition}
            if len(indices) != counts[index]:
                raise RuntimeError(f'Sample {index} incomplete for {condition}: {len(indices)}/{counts[index]}')
    if sum(counts.values()) != 1986:
        raise RuntimeError(f'Expected 1986 LoCoMo questions; found {sum(counts.values())}. Dataset/schema mismatch.')

    grouped = defaultdict(list)
    categories = defaultdict(list)
    for record in records:
        grouped[record['condition']].append(record)
        categories[(record['condition'], str(record['category']))].append(record)

    results = {
        'sample_count': sum((root / f'sample_{index}_tracking_{args.tracking}' / 'answers.json').exists() for index in range(10)),
        'total_predictions': len(records),
        'conditions': {},
    }
    for condition, rows in grouped.items():
        results['conditions'][condition] = {
            'questions': len(rows),
            'mean_token_f1': sum(row['token_f1'] for row in rows) / len(rows),
            'by_category': {
                category: {
                    'questions': len(items),
                    'mean_token_f1': sum(item['token_f1'] for item in items) / len(items),
                }
                for (name, category), items in categories.items()
                if name == condition
            },
        }
    output = root / f'aggregate_tracking_{args.tracking}.json'
    output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
