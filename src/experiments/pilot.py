import argparse
import json
import re
import time
from pathlib import Path

from memcore import Memory, Models, Store
from locomo_scoring import locomo_f1


def sessions_for(sample):
    conversation = sample.get('conversation', {})
    return sorted(
        (key for key in conversation if re.fullmatch(r'session_\d+', key)),
        key=lambda key: int(key.split('_')[1]),
    )


def utterance(turn, index, session, timestamp):
    speaker = turn.get('speaker', 'Unknown')
    body = turn.get('text', turn.get('content', ''))
    dialogue_id = turn.get(
        'dia_id', turn.get('dialogue_id', f'{session}:{index}')
    )
    return {
        'source_id': str(dialogue_id),
        'session': session,
        'stamp': str(timestamp or ''),
        'text': f'{speaker}: {body}',
    }


def gold_ids(item):
    evidence = item.get('evidence', [])
    if isinstance(evidence, str):
        return re.findall(r'D\d+:\d+', evidence) or [
            value.strip() for value in re.split(r'[,;]', evidence)
            if value.strip()
        ]
    if isinstance(evidence, list):
        return [str(value) for value in evidence]
    return []


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--embed-model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--sample', type=int, default=6)
    parser.add_argument('--sessions', type=int, default=0)
    parser.add_argument('--max-questions', type=int, default=0)
    parser.add_argument('--recent-tokens', type=int, default=2000)
    parser.add_argument('--memory-tokens', type=int, default=0)
    parser.add_argument('--max-input-turns', type=int, default=0)
    parser.add_argument('--max-iterations', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--warmup-queries', default='')
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--architecture', choices=['prototype', 'paper'], default='paper')
    parser.add_argument('--evaluation-mode', choices=['full-memory', 'sliding'], default='full-memory')
    parser.add_argument('--lifecycle-visibility', choices=['on', 'off'], default='off')
    parser.add_argument('--lifecycle-ranking', choices=['on', 'off'], default='off')
    parser.add_argument('--lifecycle-tracking', choices=['on', 'off'], default='off')
    return parser.parse_args()


def load_pilot(data_path, sample_index, session_limit, turn_limit, question_limit):
    with open(data_path, encoding='utf-8') as handle:
        samples = json.load(handle)
    sample = samples[sample_index]
    keys = sessions_for(sample)[:session_limit] if session_limit else sessions_for(sample)
    if not keys:
        raise ValueError('No sessions parsed; inspect LoCoMo JSON schema')

    conversation = sample['conversation']
    turns = [
        utterance(turn, index, key, conversation.get(f'{key}_date_time'))
        for key in keys
        for index, turn in enumerate(conversation[key])
    ]
    if turn_limit:
        turns = turns[:turn_limit]

    questions = [
        (index, question, gold_ids(question))
        for index, question in enumerate(sample.get('qa', []))
    ]

    if question_limit:
        questions = questions[:question_limit]
    if not questions:
        raise ValueError('No questions present in selected LoCoMo conversation.')
    return sample, keys, turns, questions


def split_old_and_recent(turns, session_keys, model, recent_tokens):
    all_tokens = model.tokenizer.encode(
        '\n'.join(turn['text'] for turn in turns), add_special_tokens=False
    )
    recent = model.tokenizer.decode(all_tokens[-recent_tokens:])

    # Only full sessions older than the recent-context suffix enter the bank.
    old_turns = []
    cumulative = 0
    for session in session_keys:
        session_turns = [turn for turn in turns if turn['session'] == session]
        session_tokens = model.tokenizer.encode(
            '\n'.join(turn['text'] for turn in session_turns),
            add_special_tokens=False,
        )
        cumulative += len(session_tokens)
        if cumulative + 20 < len(all_tokens) - recent_tokens:
            old_turns.extend(session_turns)
    return old_turns, recent


def build_memory(output, model, old_turns, tracking, rebuild, architecture):
    path = output / 'memory.sqlite'
    if rebuild and path.exists():
        path.unlink()

    store = Store(str(path))
    memory = Memory(store, model, track_lifecycle=tracking,
                    paper_mode=(architecture == 'paper'))
    stored_source_ids = {source['source_id'] for source in store.all_sources()}

    for index, turn in enumerate(old_turns, 1):
        if turn['source_id'] in stored_source_ids:
            continue
        note_id, operation = memory.ingest(turn)
        print(
            f'Ingest {index}/{len(old_turns)} -> note {note_id} {operation}',
            flush=True,
        )
    store.rebuild_topics(model, paper_mode=(architecture == 'paper'))
    return memory


def warmup_memory(memory, output, queries_path, tracking):
    if not queries_path or not tracking:
        return

    marker_path = output / 'warmup_done.json'
    if marker_path.exists():
        previous = set(json.loads(marker_path.read_text()))
    else:
        previous = set()

    with open(queries_path, encoding='utf-8') as handle:
        queries = json.load(handle)
    for query in queries:
        if query in previous:
            continue
        memory.search(query, iterative=False, commit_access=True)
        previous.add(query)
        marker_path.write_text(json.dumps(sorted(previous), indent=2))


def conditions(tracking, visibility=False, ranking=False):
    variants = [
        ('no_memory', False, False, False),
        ('memcore_off', False, False, True),
    ]
    if tracking and visibility:
        variants.append(('memcore_lifecycle_visible', True, False, True))
    if tracking and ranking:
        variants.append(('memcore_lifecycle_rerank', visibility, True, True))
    return variants


def evaluate(memory, model, questions, recent, variants, output,
             memory_tokens, max_iterations):
    answer_path = output / 'answers.json'
    if answer_path.exists():
        answers = json.loads(answer_path.read_text())
    else:
        answers = []
    completed = {(row['qa_index'], row['condition']) for row in answers}

    # Test-question retrieval does not modify lifecycle counts.
    for index, question, gold_evidence in questions:
        for condition, visible, rerank, has_memory in variants:
            if (index, condition) in completed:
                continue
            memory.show = visible
            memory.rank = rerank
            start = time.time()

            notes = (
                memory.search(
                    question['question'],
                    final_k=20,
                    max_iters=max_iterations,
                    max_tokens=memory_tokens,
                    commit_access=False,
                )
                if has_memory else []
            )
            memory.answer_category = int(question['category'])
            prediction = memory.answer(question['question'], notes, recent)
            returned_ids = {
                source_id
                for note in notes
                for source_id in note['source_ids']
            }
            overlap = returned_ids.intersection(gold_evidence)
            reference = str(question.get('answer', ''))

            row = {
                'qa_index': index,
                'question': question['question'],
                'reference': reference,
                'category': str(question.get('category')),
                'evidence': gold_evidence,
                'condition': condition,
                'prediction': prediction,
                'token_f1': locomo_f1(prediction, reference, question['category']),
                'evidence_hit': bool(overlap) if gold_evidence else None,
                'evidence_recall': (len(overlap) / len(gold_evidence)
                                    if gold_evidence else None),
                'retrieved_source_ids': sorted(returned_ids),
                'retrieved_note_ids': [note['id'] for note in notes],
                'retrieved_tokens': sum(
                    len(model.tokenizer.encode(
                        note['rendered'], add_special_tokens=False
                    ))
                    for note in notes
                ),
                'elapsed_seconds': round(time.time() - start, 2),
            }
            answers.append(row)
            answer_path.write_text(json.dumps(answers, indent=2, ensure_ascii=False))
            completed.add((index, condition))
            print(
                f'Q{index} {condition}: F1={row["token_f1"]:.3f}, '
                f'evidence={row["evidence_recall"]}',
                flush=True,
            )
    return answers


def summarize(answers, questions, variants):
    selected_indices = {item[0] for item in questions}
    results = {}
    for condition, _, _, _ in variants:
        rows = [
            row for row in answers
            if row['condition'] == condition
            and row['qa_index'] in selected_indices
        ]
        if not rows:
            continue
        count = len(rows)
        has_memory = condition != 'no_memory'
        results[condition] = {
            'count': count,
            'mean_token_f1': sum(row['token_f1'] for row in rows) / count,
            'evidence_recall': (
                (sum(row['evidence_recall'] for row in rows
                     if row['evidence_recall'] is not None) /
                 max(1, sum(row['evidence_recall'] is not None for row in rows)))
                if has_memory else None
            ),
            'hit_rate': (
                (sum(row['evidence_hit'] for row in rows if row['evidence']) /
                 max(1, sum(bool(row['evidence']) for row in rows)))
                if has_memory else None
            ),
            'mean_retrieved_tokens': (
                sum(row['retrieved_tokens'] for row in rows) / count
            ),
        }
    by_category = {}
    for condition, _, _, _ in variants:
        for category in sorted({str(row['category']) for row in answers}):
            cat_rows = [row for row in answers if row['condition'] == condition
                        and row['qa_index'] in selected_indices
                        and str(row['category']) == category]
            if cat_rows:
                by_category.setdefault(condition, {})[category] = {
                    'questions': len(cat_rows),
                    'mean_token_f1': sum(row['token_f1'] for row in cat_rows) / len(cat_rows),
                }
    return results, by_category


def main():
    args = arguments()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    sample, keys, turns, questions = load_pilot(
        args.data, args.sample, args.sessions,
        args.max_input_turns, args.max_questions,
    )
    print(
        f'Sample={sample.get("sample_id")} sessions={len(keys)} '
        f'turns={len(turns)} supported_questions={len(questions)}',
        flush=True,
    )

    model = Models(args.model, args.embed_model, args.device,
                   paper_mode=(args.architecture == 'paper'))
    if args.evaluation_mode == 'full-memory':
        old_turns, recent = turns, ''
    else:
        old_turns, recent = split_old_and_recent(
            turns, keys, model, args.recent_tokens
        )
    recent_count = len(model.tokenizer.encode(recent, add_special_tokens=False))
    print(
        f'Old turns eligible for memory={len(old_turns)}; '
        f'recent context tokens={recent_count}',
        flush=True,
    )

    tracking = args.lifecycle_tracking == 'on'
    visibility = args.lifecycle_visibility == 'on'
    ranking = args.lifecycle_ranking == 'on'
    if (visibility or ranking) and not tracking:
        raise ValueError('Lifecycle visibility or ranking requires tracking')
    manifest = output / 'run_configuration.json'
    settings = {
        'architecture': args.architecture,
        'implementation_version': 'memcore-reproduction-v2',
        'embed_model': args.embed_model,
        'llm_model': args.model,
        'lifecycle_tracking': args.lifecycle_tracking,
        'lifecycle_visibility': args.lifecycle_visibility,
        'lifecycle_ranking': args.lifecycle_ranking,
        'recent_tokens': args.recent_tokens,
        'evaluation_mode': args.evaluation_mode,
        'sample': args.sample,
        'max_questions': args.max_questions,
        'max_iterations': args.max_iterations,
        'memory_tokens': args.memory_tokens,
        'sessions': args.sessions,
        'max_input_turns': args.max_input_turns,
    }
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        if not args.rebuild:
            raise ValueError('Output directory has different settings. Use a new output directory.')
        for artifact in ('answers.json', 'metrics.json', 'warmup_done.json'):
            (output / artifact).unlink(missing_ok=True)
    manifest.write_text(json.dumps(settings, indent=2))
    memory = build_memory(output, model, old_turns, tracking, args.rebuild, args.architecture)
    warmup_memory(memory, output, args.warmup_queries, tracking)

    variants = conditions(tracking, visibility, ranking)
    answers = evaluate(
        memory, model, questions, recent, variants, output,
        args.memory_tokens, args.max_iterations,
    )
    expected = {(index, condition) for index, _, _ in questions
                for condition, _, _, _ in variants}
    actual = {(row['qa_index'], row['condition']) for row in answers}
    if not expected.issubset(actual):
        raise RuntimeError(f'Incomplete evaluation: {len(expected - actual)} missing predictions')
    results, by_category = summarize(answers, questions, variants)
    (output / 'metrics.json').write_text(json.dumps({
        'sample': sample.get('sample_id'),
        'selected_sessions': keys,
        'old_turns': len(old_turns),
        'questions': len(questions),
        'evaluation_mode': args.evaluation_mode,
        'lifecycle_tracking': args.lifecycle_tracking,
        'metrics': results,
        'by_category': by_category,
    }, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
