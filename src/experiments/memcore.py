from __future__ import annotations

import collections
import json
import math
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import networkx as nx
from paper_prompts import (
    GATE_SYSTEM, INGEST_SYSTEM, gate_prompt, ingestion_prompt,
    link_context_prompt, merge_prompt, query_prompt, subquery_prompt, sufficiency_prompt,
)


def parse_json(text, default=None):
    text = text.strip()
    text = re.sub(r'^```(?:json)?|```$', '', text, flags=re.I | re.M).strip()

    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        start = text.find('{')
        end = text.rfind('}')
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except (json.JSONDecodeError, ValueError):
                pass

    return default if default is not None else {}


def tok(text):
    return re.findall(r'\b[\w]+\b', text.lower())


def f1(prediction, reference):
    predicted_tokens = tok(prediction)
    reference_tokens = tok(reference)

    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)

    overlap = sum(
        (collections.Counter(predicted_tokens) & collections.Counter(reference_tokens)).values()
    )
    return 2 * overlap / (len(predicted_tokens) + len(reference_tokens))


def safevec(values):
    vector = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-9)


def cos(first, second):
    return float(np.dot(first, second))


class Models:
    def __init__(self, llm_path, embed_path, device='cuda', max_model_len=32768, paper_mode=False):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            llm_path,
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
            device_map='auto' if device == 'cuda' else None,
            trust_remote_code=True,
        )
        self.model.eval()
        self.emb = SentenceTransformer(embed_path, device='cpu', trust_remote_code=True)
        self.paper_mode = paper_mode
        self.max_len = max_model_len
        self._embed_cache = {}

    def embed(self, text, query=False):
        cache_key = (text, query)
        if cache_key not in self._embed_cache:
            kwargs = {'normalize_embeddings': True, 'show_progress_bar': False}
            if query:
                kwargs['prompt_name'] = 'query'
            values = self.emb.encode(text, **kwargs)
            self._embed_cache[cache_key] = safevec(values)
        return self._embed_cache[cache_key]

    def ask(self, system, user, max_new_tokens=220, temperature=None):
        messages = [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user},
        ]
        template_options = {
            'tokenize': False,
            'add_generation_prompt': True,
        }
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, **template_options, enable_thinking=False
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(messages, **template_options)

        inputs = self.tokenizer(prompt, return_tensors='pt', truncation=False)
        if inputs['input_ids'].shape[-1] + max_new_tokens > self.max_len:
            raise ValueError('Prompt exceeds model context; reduce source/context length')

        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature is not None,
                **({'temperature': temperature} if temperature is not None else {}),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        prompt_length = inputs['input_ids'].shape[-1]
        return self.tokenizer.decode(
            output[0][prompt_length:], skip_special_tokens=True
        ).strip()


def refine_bounded_communities(graph, communities, minimum=3, maximum=15):
    groups = [set(group) for group in communities if group]
    # Large communities are split by graph partitioning, not alphabetic ordering.
    expanded = []
    for group in groups:
        pending = [group]
        while pending:
            current = pending.pop()
            if len(current) <= maximum:
                expanded.append(current)
                continue
            subgraph = graph.subgraph(current)
            if subgraph.number_of_edges():
                a, b = nx.community.kernighan_lin_bisection(subgraph, weight='weight', seed=42)
            else:
                ordered = sorted(current)
                a, b = ordered[:len(ordered)//2], ordered[len(ordered)//2:]
            pending.extend([set(a), set(b)])
    groups = expanded
    while len(groups) > 1 and any(len(group) < minimum for group in groups):
        index = min((i for i in range(len(groups)) if len(groups[i]) < minimum),
                    key=lambda i: (len(groups[i]), i))
        source = groups[index]
        candidates = [j for j in range(len(groups)) if j != index
                      and len(groups[j]) + len(source) <= maximum]
        if not candidates:
            break
        def affinity(target):
            return sum(graph.get_edge_data(a, b, {}).get('weight', 0)
                       for a in source for b in groups[target])
        best = max(candidates, key=lambda j: (affinity(j), -len(groups[j])))
        groups[best].update(source)
        groups.pop(index)
    if any(len(group) < minimum or len(group) > maximum for group in groups):
        # Size bounds can be infeasible for graphs with fewer than 3 keywords.
        if graph.number_of_nodes() >= minimum:
            raise ValueError('Could not satisfy Leiden size constraints; inspect keyword graph')
    return groups


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS notes(
                id INTEGER PRIMARY KEY,
                context TEXT NOT NULL,
                keywords TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created REAL NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_access REAL,
                rehearsal_count INTEGER NOT NULL DEFAULT 0,
                importance REAL
            );
            CREATE TABLE IF NOT EXISTS sources(
                id INTEGER PRIMARY KEY,
                source_id TEXT UNIQUE NOT NULL,
                note_id INTEGER NOT NULL,
                raw TEXT NOT NULL,
                session TEXT NOT NULL,
                stamp TEXT
            );
            CREATE TABLE IF NOT EXISTS edges(
                src INTEGER NOT NULL,
                dst INTEGER NOT NULL,
                relation TEXT NOT NULL,
                strength REAL NOT NULL,
                PRIMARY KEY(src, dst)
            );
            CREATE TABLE IF NOT EXISTS topics(
                id INTEGER PRIMARY KEY,
                keywords TEXT NOT NULL,
                embedding TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events(
                id INTEGER PRIMARY KEY,
                ts REAL,
                action TEXT,
                note_id INTEGER,
                detail TEXT
            );
            CREATE INDEX IF NOT EXISTS ix_sources_note ON sources(note_id);
        ''')
        self.db.commit()

    def notes(self):
        return [dict(row) for row in self.db.execute('SELECT * FROM notes')]

    def sources(self, note_id):
        query = 'SELECT * FROM sources WHERE note_id=? ORDER BY id'
        return [dict(row) for row in self.db.execute(query, (note_id,))]

    def all_sources(self):
        return [dict(row) for row in self.db.execute('SELECT * FROM sources')]

    def add(self, context, keys, embedding, source, importance=None):
        query = '''
            INSERT INTO notes(context, keywords, embedding, created, importance)
            VALUES (?, ?, ?, ?, ?)
        '''
        cursor = self.db.execute(
            query,
            (context, json.dumps(keys), json.dumps(embedding.tolist()),
             time.time(), importance),
        )
        note_id = cursor.lastrowid
        self.add_source(note_id, source)
        self.log('append', note_id, source['source_id'])
        self.db.commit()
        return note_id

    def add_source(self, note_id, source):
        query = '''
            INSERT OR IGNORE INTO sources(source_id, note_id, raw, session, stamp)
            VALUES (?, ?, ?, ?, ?)
        '''
        self.db.execute(
            query,
            (source['source_id'], note_id, source['text'],
             source['session'], source.get('stamp')),
        )

    def merge(self, note_id, context, keys, embedding, source):
        query = '''
            UPDATE notes SET context=?, keywords=?, embedding=? WHERE id=?
        '''
        self.db.execute(
            query,
            (context, json.dumps(keys), json.dumps(embedding.tolist()), note_id),
        )
        self.add_source(note_id, source)
        self.log('merge', note_id, source['source_id'])
        self.db.commit()

    def update_context(self, note_id, context, embedding):
        self.db.execute(
            'UPDATE notes SET context=?, embedding=? WHERE id=?',
            (context, json.dumps(embedding.tolist()), note_id),
        )
        self.db.commit()

    def link(self, first_id, second_id, relation, strength):
        if first_id == second_id:
            return
        lower, upper = sorted((int(first_id), int(second_id)))
        self.db.execute(
            'INSERT OR REPLACE INTO edges(src,dst,relation,strength) VALUES (?,?,?,?)',
            (lower, upper, relation, float(strength)),
        )
        self.log('link', first_id, f'{second_id}:{relation}')
        self.db.commit()

    def log(self, action, note_id, detail):
        self.db.execute(
            'INSERT INTO events(ts,action,note_id,detail) VALUES(?,?,?,?)',
            (time.time(), action, note_id, detail),
        )

    def touch(self, ids, enabled=False):
        if not enabled:
            return
        for note_id in set(ids):
            self.db.execute(
                'UPDATE notes SET access_count=access_count+1,last_access=? WHERE id=?',
                (time.time(), note_id),
            )
        self.db.commit()

    def rebuild_topics(self, models, paper_mode=False):
        graph = nx.Graph()
        for note in self.notes():
            keys = list(dict.fromkeys(json.loads(note['keywords'])))
            for keyword in keys:
                graph.add_node(keyword)
            for index, first in enumerate(keys):
                for second in keys[index + 1:]:
                    if graph.has_edge(first, second):
                        graph[first][second]['weight'] += 1
                    else:
                        graph.add_edge(first, second, weight=1)

        if not graph.nodes:
            return

        if paper_mode:
            try:
                import igraph as ig
                import leidenalg
            except ImportError as error:
                raise RuntimeError(
                    'Paper mode requires igraph and leidenalg. Install python-igraph and leidenalg from requirements.txt.'
                ) from error
            nodes = list(graph.nodes)
            index = {word: offset for offset, word in enumerate(nodes)}
            igraph = ig.Graph(n=len(nodes), edges=[
                (index[left], index[right]) for left, right in graph.edges
            ])
            weights = [graph[left][right].get('weight', 1.0)
                       for left, right in graph.edges]
            if igraph.ecount():
                partition = leidenalg.find_partition(
                    igraph, leidenalg.RBConfigurationVertexPartition,
                    weights=weights, resolution_parameter=1.0, seed=42,
                )
                clusters = [{nodes[position] for position in cluster}
                            for cluster in partition]
            else:
                clusters = [{node} for node in nodes]
        elif graph.number_of_edges():
            clusters = nx.algorithms.community.greedy_modularity_communities(
                graph, weight='weight'
            )
        else:
            clusters = [{node} for node in graph.nodes]

        # Enforce the paper's community size range using edge-aware refinement.
        # Leiden's published implementation does not directly solve this constrained objective.
        if paper_mode:
            clusters = refine_bounded_communities(graph, clusters, minimum=3, maximum=15)

        self.db.execute('DELETE FROM topics')
        for cluster in clusters:
            sorted_keys = sorted(cluster)
            embedding = models.embed(' '.join(sorted_keys))
            self.db.execute(
                'INSERT INTO topics(keywords,embedding) VALUES (?,?)',
                (json.dumps(sorted_keys), json.dumps(embedding.tolist())),
            )
        self.db.commit()



INGEST_SYS = (
    'Extract faithful factual memory notes. Return ONLY JSON. '
    'Never invent missing names, times, or facts.'
)


class Memory:
    def __init__(self, store, models, track_lifecycle=False, show_lifecycle=False, rank_lifecycle=False, paper_mode=False):
        self.db = store
        self.m = models
        self.paper_mode = paper_mode
        self.track = track_lifecycle
        self.show = show_lifecycle
        self.rank = rank_lifecycle
        if (self.show or self.rank) and not self.track:
            raise ValueError('Lifecycle visibility/ranking requires lifecycle tracking')

    def ingest(self, source, candidates=3):
        raw = source['text']
        timestamp = source.get('stamp') or 'unknown'
        prompt = (
            f'Speaker utterance (timestamp {timestamp}):\n{raw}\n'
            'Return {"context":"self-contained factual restatement", '
            '"keywords":["3-5 explicit concrete noun phrases"],'
            '"importance":0.0}. Pure greetings may have empty keywords.'
        )
        if self.paper_mode:
            prompt = ingestion_prompt(raw)
        result = parse_json(self.m.ask(
            INGEST_SYSTEM if self.paper_mode else INGEST_SYS, prompt, 240
        ))
        if not isinstance(result, dict):
            result = {}
        context = str(result.get('context') or raw).strip()
        keys = [
            str(value).strip().lower()
            for value in result.get('keywords', [])
            if str(value).strip()
        ][:5]
        if not keys and not self.paper_mode:
            keys = list(dict.fromkeys(tok(raw)))[:5]

        importance = None
        if self.track:
            try:
                importance = min(1.0, max(0.0, float(result.get('importance'))))
            except (TypeError, ValueError):
                importance = 0.5

        embedding = self.m.embed(context)
        ranked = sorted(
            self.db.notes(),
            key=lambda note: cos(
                embedding, safevec(json.loads(note['embedding']))
            ),
            reverse=True,
        )[:candidates]

        # Compare each candidate against the new note and select the strongest relation.
        choices = []
        if ranked:
            compact = [
                {'id': note['id'], 'context': note['context'],
                 'keywords': json.loads(note['keywords'])}
                for note in ranked
            ]
            if self.paper_mode:
                assessment = parse_json(self.m.ask(
                    GATE_SYSTEM, gate_prompt(raw, context, keys, json.dumps(compact)), 600
                ))
                # Qwen can return either {"candidates": [...]} or a bare list.
                if isinstance(assessment, dict):
                    choices = assessment.get('candidates', [])
                elif isinstance(assessment, list):
                    choices = assessment
                else:
                    choices = []
                if not isinstance(choices, list):
                    choices = []
            else:
                assessment = parse_json(self.m.ask(
                    'You manage evidence memory. Return JSON.',
                    gate_prompt(raw, context, keys, json.dumps(compact)), 600
                ))
                # Qwen can return either {"candidates": [...]} or a bare list.
                if isinstance(assessment, dict):
                    choices = assessment.get('candidates', [])
                elif isinstance(assessment, list):
                    choices = assessment
                else:
                    choices = []
                if not isinstance(choices, list):
                    choices = []
        matches = []
        valid_ids = {note['id'] for note in ranked}
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            try:
                candidate_id = int(choice['candidate_id'])
                strength = float(choice['connection_strength'])
            except (TypeError, ValueError, KeyError):
                continue
            if candidate_id not in valid_ids or not 0 <= strength <= 1:
                continue
            relation = str(choice.get('relation_type', 'RELATED_TO')).upper()
            if relation not in ('RELATED_TO', 'SUPPORTS', 'CONFLICTS'):
                continue
            matches.append((strength, candidate_id, relation))
        if not matches:
            return self.db.add(context, keys, embedding, source, importance), 'append'
        strength, candidate_id, relation = max(matches)
        if relation != 'CONFLICTS' and strength >= 0.7:
            old = next(note for note in ranked if note['id'] == candidate_id)
            merged = self.m.ask(
                'Combine factual contexts faithfully. Return only the new context.',
                merge_prompt(old['context'], context), 300,
            )
            all_keys = list(dict.fromkeys(json.loads(old['keywords']) + keys))
            self.db.merge(candidate_id, merged, all_keys, self.m.embed(merged), source)
            return candidate_id, 'merge'

        note_id = self.db.add(context, keys, embedding, source, importance)
        if relation == 'CONFLICTS' or strength >= 0.5:
            self.db.link(note_id, candidate_id, relation, strength)
            if strength >= 0.7 or relation == 'CONFLICTS':
                old = next(note for note in ranked if note['id'] == candidate_id)
                enriched = self.m.ask(
                    'Enrich context without inventing facts. Return only the new context.',
                    link_context_prompt(old['context'], context, relation), 280,
                )
                self.db.update_context(candidate_id, enriched, self.m.embed(enriched))
            return note_id, 'link'
        return note_id, 'append'



    def search(self, query, final_k=20, iterative=True, max_iters=3,max_tokens=2500, commit_access=False):
        seen = {}
        searches = []
        for iteration in range(max_iters if iterative else 1):
            current_query = query if iteration == 0 else searches[-1]
            prompt = (
                f'Query: {current_query}\n'
                'Return {"topic_desc":"under 8 words", '
                '"keywords":["3-5 specific entities"]}'
            )
            if self.paper_mode:
                prompt = query_prompt(current_query)
            parsed = parse_json(
                self.m.ask('Extract search intent. Return only JSON.', prompt, 220)
            )
            if not isinstance(parsed, dict):
                parsed = {}
            topic = str(parsed.get('topic_desc') or current_query)
            keys = [str(value) for value in parsed.get('keywords', []) if value][:5]
            if not keys:
                keys = [current_query]

            candidates = self._rank(topic, keys, final_k)
            for note_id, score in candidates:
                seen[note_id] = max(score, seen.get(note_id, 0))
            items = self._pack(seen, max_tokens, final_k)

            if not iterative or iteration == max_iters - 1:
                break

            context = '\n'.join(note['context'][:300] for note in items)
            prompt = (
                f'Question: {query}\nEvidence: {context}\n'
                'Return {"sufficient":true/false,"missing_info":"..."}'
            )
            if self.paper_mode:
                prompt = sufficiency_prompt(query, context, self.answer(query, items))
            check = parse_json(
                self.m.ask('Judge evidence sufficiency, not factual truth. '
                           'Return JSON.', prompt, 160)
            )
            if not isinstance(check, dict):
                check = {}
            if check.get('sufficient') is True:
                break

            missing = str(check.get('missing_info') or '')
            next_query = self.m.ask(
                'Write one short targeted search query, no explanation.',
                subquery_prompt(query, context, searches, missing)
                if self.paper_mode else
                f'Original: {query}\nMissing: {missing}\n'
                f'Previous searches: {searches}',
                100 if self.paper_mode else 60,
            )
            if not next_query or next_query in searches:
                break
            searches.append(next_query)

        if commit_access:
            self.db.touch([note['id'] for note in items], self.track)
        return items


    def _rank(self, topic, keys, final_k):
        notes = self.db.notes()
        if not notes:
            return []

        topics = [
            dict(row) for row in self.db.db.execute('SELECT * FROM topics')
        ]
        topic_vector = self.m.embed(topic, query=True)
        ranked_topics = sorted(
            topics,
            key=lambda group: cos(
                topic_vector, safevec(json.loads(group['embedding']))
            ),
            reverse=True,
        )[:3]
        topic_keys = {
            keyword
            for group in ranked_topics
            for keyword in json.loads(group['keywords'])
        }

        # Topic pathway.
        topic_ranking = [
            note['id']
            for note in sorted(
                notes,
                key=lambda note: len(set(json.loads(note['keywords'])) & topic_keys),
                reverse=True,
            )
            if set(json.loads(note['keywords'])) & topic_keys
        ]

        # Keyword pathway.
        all_keywords = {
            keyword for note in notes for keyword in json.loads(note['keywords'])
        }
        keyword_vectors = {
            keyword: self.m.embed(keyword) for keyword in all_keywords
        }
        keyword_matches = set()
        for word in keys:
            query_vector = self.m.embed(word, query=True)
            keyword_matches.update(
                sorted(
                    all_keywords,
                    key=lambda keyword: cos(query_vector, keyword_vectors[keyword]),
                    reverse=True,
                )[:10]
            )
        keyword_ranking = [
            note['id']
            for note in sorted(
                notes,
                key=lambda note: len(
                    set(json.loads(note['keywords'])) & keyword_matches
                ),
                reverse=True,
            )
            if set(json.loads(note['keywords'])) & keyword_matches
        ]

        # Dense fallback.
        dense_ranking = [
            note['id']
            for note in sorted(
                notes,
                key=lambda note: cos(
                    topic_vector, safevec(json.loads(note['embedding']))
                ),
                reverse=True,
            )[:max(20, final_k)]
        ]

        # Reciprocal rank fusion and one-hop neighbor expansion.
        scores = collections.defaultdict(float)
        for ranking in ((topic_ranking, keyword_ranking) if self.paper_mode
                        else (topic_ranking, keyword_ranking, dense_ranking)):
            for index, note_id in enumerate(ranking):
                scores[note_id] += 1 / (60 + index + 1)

        anchors = set(scores)
        edges = list(self.db.db.execute('SELECT * FROM edges'))
        edge_count = collections.Counter()
        for edge in edges:
            edge_count[edge['src']] += 1
            edge_count[edge['dst']] += 1
        anchors_scores = dict(scores)
        for edge in edges:
            first, second, strength = (
                edge['src'], edge['dst'], edge['strength']
            )
            if first in anchors:
                scores[second] += strength * anchors_scores[first] / (1+edge_count[first])
            if second in anchors:
                scores[first] += strength * anchors_scores[second] / (1+edge_count[second])

        # Lifecycle ranking is optional and does not change stored evidence.(unfinished for future work)
        if self.rank:
            lookup = {note['id']: note for note in notes}
            for note_id in scores:
                note = lookup[note_id]
                access_count = note['access_count']
                importance = note['importance'] or 0
                scores[note_id] *= 1 + min(
                    0.2, 0.025 * math.log1p(access_count) + 0.08 * importance
                )
        return sorted(
            scores.items(), key=lambda item: item[1], reverse=True
        )[:final_k]


    def _pack(self, scores, budget, final_k):
        notes_by_id = {note['id']: note for note in self.db.notes()}
        packed = []
        used_tokens = 0
        ranked_ids = sorted(scores, key=scores.get, reverse=True)[:final_k]

        for note_id in ranked_ids:
            note = notes_by_id[note_id]
            sources = self.db.sources(note_id)
            raw = ' '.join(source['raw'] for source in sources)
            metadata = ''
            if self.show:
                metadata = (
                    f' [importance={note["importance"]}, '
                    f'accessed={note["access_count"]}, '
                    f'rehearsed={note["rehearsal_count"]}]'
                )
            passage = f'NOTE {note_id}: {note["context"]}{metadata}\nRAW: {raw}'
            token_count = len(
                self.m.tokenizer.encode(passage, add_special_tokens=False)
            )
            if budget > 0 and used_tokens + token_count > budget:
                continue

            # Preserve source IDs; never silently truncate the raw evidence.
            note['rendered'] = passage
            note['source_ids'] = [source['source_id'] for source in sources]
            packed.append(note)
            used_tokens += token_count
        return packed

    def answer(self, question, notes, recent=''):
        evidence = '\n\n'.join(note['rendered'] for note in notes)
        prompt = (
            f'Recent context:\n{recent}\n\n'
            f'Retrieved memories:\n{evidence}\n\n'
            f'Question: {question}\n'
            'Provide a short direct answer. If unsupported, say "Not mentioned".'
        )
        return self.m.ask(
            'Answer only with evidence from the conversation. '
            'Be concise; do not speculate.',
            prompt,
            120,
            temperature=(0.5 if self.paper_mode and getattr(self, 'answer_category', None) == 5
                         else 0.7 if self.paper_mode else None),
        )
